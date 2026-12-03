"""Paired VLM output-interface inference on the frozen binary benchmark."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time


WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
LOCAL_VLM = WORK.parent / "local_vlm"
sys.path.insert(0, str(LOCAL_VLM))

import torch
from pydantic import ValidationError
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

import medical_specialist_eval as existing


SOURCE = Path(os.environ.get("MEDDM_B1_INPUT_DIR", str(WORK / "inputs")))
MODEL_ROOT = Path(os.environ.get("MEDDM_MODEL_ROOT", "./models"))
MODELS = {
    "Qwen2.5-VL-7B-Instruct": MODEL_ROOT / "qwen2_5_vl/Qwen2.5-VL-7B-Instruct",
    "Lingshu-32B": MODEL_ROOT / "Lingshu-32B",
}
SYSTEM_JSON = "Return exactly one JSON object matching the supplied JSON Schema."
SYSTEM_BINARY = "Return one word, Yes or No."
BINARY_INSTRUCTION = (
    "\nAnswer the medical question now. Reply with Yes if the event described in the question is "
    "present or occurs, and No otherwise. Return only Yes or No."
)


def cohort():
    source_hash = existing.sha(SOURCE / "inputs.jsonl")
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    assert source_hash == source_manifest["inputs_sha256"], source_hash
    rows = []
    with (SOURCE / "inputs.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["scope"] == "mm" and row["condition"] == "text_image" and row["kind"] == "noul":
                rows.append(row)
    assert len(rows) == len({row["item_id"] for row in rows}) == 6663
    return rows, source_hash


def select(rows, smoke, shard, shards):
    if smoke:
        first_by_task = {}
        for row in rows:
            first_by_task.setdefault(row["task"], row)
        assert len(first_by_task) == 12
        rows = list(first_by_task.values())
    return rows[shard::shards]


def shortest_prompt(row):
    system, user = (dict(message) for message in row["messages"])
    assert system["content"].count(SYSTEM_JSON) == 1
    system["content"] = system["content"].replace(SYSTEM_JSON, SYSTEM_BINARY)
    question, delimiter, _ = user["content"].partition(
        "\nReturn exactly one JSON object matching this JSON Schema:\n"
    )
    assert delimiter
    user["content"] = question + BINARY_INSTRUCTION
    return [system, user]


def token_ids(processor):
    tokenizer = processor.tokenizer
    prefix = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Reply with Yes or No."}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    base = tokenizer.encode(prefix, add_special_tokens=False)
    ids = {}
    for answer in ("Yes", "No"):
        joined = tokenizer.encode(prefix + answer, add_special_tokens=False)
        assert joined[:-1] == base, (answer, joined)
        ids[answer] = joined[-1]
    assert ids["Yes"] != ids["No"]
    return ids


def encode(processor, messages, image):
    system, user = (dict(message) for message in messages)
    user["content"] = [{"type": "text", "text": user["content"]}, {"type": "image", "image": image}]
    prompt = processor.apply_chat_template([system, user], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=True).to("cuda:0")
    return inputs, hashlib.sha256(prompt.encode()).hexdigest()


def infer(model, processor, row, messages, image, arm, answer_ids):
    is_binary = arm == "single_forward"
    output_budget = 1 if is_binary else existing.MAX_NEW_TOKENS
    torch.cuda.synchronize()
    total_start = time.perf_counter()
    inputs, prompt_hash = encode(processor, messages, image)
    input_tokens = inputs.input_ids.shape[-1]
    image_mask = inputs.input_ids == model.config.image_token_id
    image_tokens = int(image_mask.sum().item())
    assert image_tokens > 0
    assert input_tokens + output_budget <= model.config.max_position_embeddings
    torch.cuda.synchronize()
    model_start = time.perf_counter()
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=output_budget,
        use_cache=True,
        repetition_penalty=1.0,
        temperature=1.0,
        output_logits=is_binary,
        return_dict_in_generate=True,
    )
    torch.cuda.synchronize()
    model_seconds = time.perf_counter() - model_start
    ids = output.sequences[0, input_tokens:].tolist()
    result = {
        "status": "valid",
        "input_tokens": input_tokens,
        "image_tokens": image_tokens,
        "generated_tokens": len(ids),
        "returned_text_tokens": 0 if is_binary else len(ids),
        "prompt_sha256": prompt_hash,
        "model_seconds": model_seconds,
    }
    if is_binary:
        assert len(output.logits) == len(ids) == 1
        logits = output.logits[0][0]
        pair = logits[[answer_ids["No"], answer_ids["Yes"]]]
        assert torch.isfinite(pair).all()
        p_yes = pair.double().softmax(dim=0)[1].item()
        pair_mass = (pair.logsumexp(dim=0) - logits.logsumexp(dim=0)).exp().item()
        result.update(
            probability=p_yes, no_logit=pair[0].item(), yes_logit=pair[1].item(),
            yes_no_token_mass=pair_mass,
        )
    else:
        raw = processor.decode(ids, skip_special_tokens=True)
        result.update(raw_output=raw, finish_reason="length" if len(ids) >= output_budget else "stop")
        try:
            response, _, _ = existing.normalize(row, raw)
        except (ValueError, existing.backend.protocol.ProviderError, ValidationError) as error:
            result.update(status="invalid_output", reason=type(error).__name__)
        else:
            result["probability"] = response["probability"]
    result["seconds"] = time.perf_counter() - total_start
    return result


def worker(args):
    rows, source_hash = cohort()
    rows = select(rows, args.smoke, args.shard, args.shards)
    assert rows and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    output_dir = WORK / ("smoke" if args.smoke else "results") / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"shard-{args.shard:02d}"
    lock = stem.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data_path = stem.with_suffix(".jsonl")
    state_path = stem.with_suffix(".status.json")
    context = {
        "model": args.model, "source_sha256": source_hash, "shard": args.shard, "shards": args.shards,
        "smoke": args.smoke, "selected": len(rows), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "transformers": existing.backend.transformers.__version__,
        "worker_sha256": existing.sha(Path(__file__).resolve()),
    }
    done = {}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert all(state[k] == v for k, v in context.items()), "Resume state differs from this run"
    if data_path.exists():
        with data_path.open() as source:
            for line in source:
                record = json.loads(line)
                assert record["item_id"] not in done
                done[record["item_id"]] = record
        expected = {row["item_id"]: row["input_sha256"] for row in rows}
        assert all(expected[key] == value["input_sha256"] for key, value in done.items())
    remaining = [row for row in rows if row["item_id"] not in done]
    if not remaining:
        existing.save(state_path, dict(context, state="complete", completed=len(done)))
        return

    model_path = args.checkpoint or MODELS[args.model]
    existing.save(state_path, dict(context, state="loading", completed=len(done)))
    print("Loading", args.model, "shard", args.shard, "from", model_path, flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, low_cpu_mem_usage=True, local_files_only=True,
    ).eval()
    answer_ids = token_ids(processor)
    context["answer_token_ids"] = answer_ids
    print("Loaded", args.model, "shard", args.shard, "answer tokens", answer_ids, flush=True)
    with torch.inference_mode():
        # Warm both modes in this process and omit these timings from the benchmark.
        warmup = remaining[0]
        image, _ = existing.read_image(warmup)
        infer(model, processor, warmup, shortest_prompt(warmup), image, "single_forward", answer_ids)
        infer(model, processor, warmup, warmup["messages"], image, "json", answer_ids)
        with data_path.open("a", buffering=1) as output:
            for row in remaining:
                image, image_hash = existing.read_image(row)
                arm_messages = {"single_forward": shortest_prompt(row), "json": row["messages"]}
                # Alternate first arm by frozen input ordinal to balance ordering effects.
                order = tuple(arm_messages)
                if hashlib.sha256(row["item_id"].encode()).digest()[0] % 2:
                    order = tuple(reversed(order))
                results = {
                    arm: infer(model, processor, row, arm_messages[arm], image, arm, answer_ids)
                    for arm in order
                }
                record = {k: row[k] for k in ("item_id", "task", "input_sha256")}
                record.update(image_sha256=image_hash, order=order, **results)
                output.write(existing.canonical(record) + "\n")
                done[row["item_id"]] = record
                if len(done) % 25 == 0 or len(done) == len(rows):
                    counts = {arm: dict(Counter(r[arm]["status"] for r in done.values()))
                              for arm in arm_messages}
                    existing.save(state_path, dict(context, state="running", completed=len(done), counts=counts))
                    print(args.model, args.shard, len(done), "/", len(rows), counts, flush=True)
    existing.save(state_path, dict(context, state="complete", completed=len(done), counts=counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards
    worker(args)


if __name__ == "__main__":
    main()
