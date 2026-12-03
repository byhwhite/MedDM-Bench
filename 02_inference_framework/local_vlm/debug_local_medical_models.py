"""Offline, single-H20 smoke test using three frozen benchmark tasks; no gold."""
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import transformers
from PIL import Image, ImageOps
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get('MEDDM_MODEL_ROOT', './models'))
sys.path.insert(0, str(REPO_ROOT / '01_cohort_benchmark_builder/src'))
spec = importlib.util.spec_from_file_location('frozen_local_parser', REPO_ROOT / '02_inference_framework/image_pipeline/request_protocol.py')
protocol = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = protocol
spec.loader.exec_module(protocol)
from jev2llm_benchmark.schemas import BenchmarkItem


class InputTooLong(ValueError):
    """The complete input plus output budget exceeds the model context."""


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def samples(out):
    selection = json.loads((REPO_ROOT / '01_cohort_benchmark_builder/indexes/mimic_primary_key_index.csv').read_text())
    selected = set(selection['item_ids'] if isinstance(selection, dict) else selection)
    picked = {}
    with gzip.open(Path(os.environ.get('MEDDM_WORK_DIR', './work')) / 'staging/v3-mm-20261003/items.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            if row['item_id'] in selected and row['primitive'] not in picked:
                picked[row['primitive']] = row
            if len(picked) == 3:
                break
    assert set(picked) == {'noul', 'choice', 'score'}
    with gzip.open(Path(os.environ.get('MEDDM_WORK_DIR', './work')) / 'staging/v3-mm-20261003/cases_private.jsonl.gz', 'rt') as f:
        images = {r['case_id']: r['image'] for r in map(json.loads, f)}
    result = []
    for kind in ['noul', 'choice', 'score']:
        row = picked[kind]
        case_id, = [t[5:] for t in row['metadata']['tags'] if t.startswith('case:')]
        source = Path(os.environ.get('MEDDM_CXR_ROOT', './data/mimic-cxr-jpg')) / images[case_id]
        with Image.open(source) as im:
            im = im.convert('L')
            # Same deterministic image transform as the existing benchmark runner.
            scale = 1024 / max(im.size)
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            im.save(buffer, format='JPEG', quality=90)
        image_bytes = buffer.getvalue()
        path = out / (kind + '.jpg')
        path.write_bytes(image_bytes)
        result.append({'item': row, 'image': str(path), 'image_sha256': hashlib.sha256(image_bytes).hexdigest()})
    write_json(out / 'samples.json', result)
    return result


def load_lingshu(path):
    processor = transformers.AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    model, info = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 'cuda:0'}, low_cpu_mem_usage=True, local_files_only=True,
        output_loading_info=True)
    assert not any(info[k] for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']), info
    model.eval()

    def generate(messages, image, max_new_tokens):
        messages = [dict(m) for m in messages]
        parts = [{'type': 'text', 'text': messages[1]['content']}]
        if image is not None:
            parts.append({'type': 'image', 'image': image})
        messages[1]['content'] = parts
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image] if image is not None else None,
                           return_tensors='pt', padding=True).to('cuda:0')
        n = inputs.input_ids.shape[1]
        if n + max_new_tokens > model.config.max_position_embeddings:
            raise InputTooLong(f'{n} input + {max_new_tokens} output > {model.config.max_position_embeddings}')
        output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
                                repetition_penalty=1.0, temperature=1.0)
        ids = output[0, n:]
        return processor.decode(ids, skip_special_tokens=True), n, ids.tolist(), prompt
    return model, info, generate


def load_huatuo(path):
    sys.path.insert(0, str(MODELS / 'medevalkit'))
    from models.HuatuoGPT.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
    from models.HuatuoGPT.model.constants import IMAGE_TOKEN_INDEX
    config = LlavaConfig.from_pretrained(path, local_files_only=True)
    config.mm_vision_tower = str(path / 'vit/clip_vit_large_patch14_336')
    model, info = LlavaLlamaForCausalLM.from_pretrained(
        path, config=config, init_vision_encoder_from_ckpt=True, torch_dtype=torch.bfloat16,
        device_map={'': 'cuda:0'}, low_cpu_mem_usage=True, local_files_only=True,
        output_loading_info=True)
    assert not any(info[k] for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']), info
    model.eval()
    tokenizer = model.tokenizer
    processor = model.get_vision_tower().image_processor

    def generate(messages, image, max_new_tokens):
        # Official Huatuo template has user/assistant roles; prepend system instructions to user content.
        content = messages[0]['content'] + '\n\n' + messages[1]['content']
        if image is not None:
            content = '<image>\n' + content
        prompt = '<|user|>\n' + content + '\n<|assistant|>\n'
        chunks = [tokenizer(c, add_special_tokens=False).input_ids for c in prompt.split('<image>')]
        ids = chunks[0]
        for c in chunks[1:]:
            ids += [IMAGE_TOKEN_INDEX] + c
        inputs = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        pixels = None
        image_tokens = 0
        if image is not None:
            background = tuple(int(x * 255) for x in processor.image_mean)
            image = ImageOps.pad(image, (max(image.size), max(image.size)), color=background)
            pixels = processor.preprocess(image, return_tensors='pt')['pixel_values'].to('cuda:0', torch.bfloat16)
            image_tokens = model.get_vision_tower().num_patches - 1
        n = len(ids) + image_tokens
        if n + max_new_tokens > config.max_position_embeddings:
            raise InputTooLong(f'{n} input + {max_new_tokens} output > {config.max_position_embeddings}')
        output = model.generate(inputs, images=pixels, use_cache=True, do_sample=False,
                                max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0], skip_special_tokens=True).strip(), n, output[0].tolist(), prompt
    return model, info, generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['Lingshu-32B', 'HuatuoGPT-Vision-34B'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, default=MODELS)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = samples(out)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print('Loading', args.model, flush=True)
    model, info, generate = (load_lingshu if args.model == 'Lingshu-32B' else load_huatuo)(args.model_root / args.model)
    info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
    torch.cuda.synchronize()
    summary = {'model': args.model, 'torch': torch.__version__, 'transformers': transformers.__version__,
               'gpu': torch.cuda.get_device_name(), 'load_seconds': time.perf_counter() - started,
               'loading_info': info, 'dtype': 'bfloat16', 'device_map': model.hf_device_map,
               'attention_implementation': model.config._attn_implementation,
               'generation': {'do_sample': False, 'repetition_penalty': 1.0, 'max_new_tokens': 256},
               'model_path': str(args.model_root / args.model),
               'tests': [], 'status': 'running'}
    assert all(p.device.type == 'cuda' for p in model.parameters())
    assert all(torch.isfinite(p).all().item() for p in [model.get_input_embeddings().weight[:8]])
    write_json(out / 'summary.json', summary)
    print('Loaded', summary['load_seconds'], 'seconds', flush=True)
    for row in rows:
        item = BenchmarkItem.model_validate(row['item'])
        for condition in ['text', 'text_image']:
            messages = protocol.openai_messages(item)
            # Local generate() has no API response_format; supply the same schema explicitly.
            messages[1]['content'] += '\nReturn exactly one JSON object matching this JSON Schema:\n' + json.dumps(
                protocol.llm_response_schema(item), ensure_ascii=False, separators=(',', ':'))
            messages[1]['content'] += (
                '\nAnswer the medical question now. Do not repeat the schema or include explanations. '
                'Return only the completed answer object, starting with {"kind":"' + item.criteria.kind + '".'
            )
            if item.criteria.kind in ('choice', 'score'):
                messages[1]['content'] += (
                    ' The probabilities must be a categorical distribution over the mutually exclusive '
                    'options or levels, not cumulative probabilities. Their values must sum to 1.'
                )
            image = None
            if condition == 'text_image':
                messages[0]['content'] += ' The first frontal chest radiograph of this encounter is attached as an image. Use it together with the state.'
                image = Image.open(row['image']).convert('RGB')
            key = item.criteria.kind + '_' + condition
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            print('Generating', key, flush=True)
            with torch.inference_mode():
                raw, n, ids, prompt = generate(messages, image, 256)
            torch.cuda.synchronize()
            record = {'item_id': item.item_id, 'condition': condition, 'kind': item.criteria.kind,
                      'messages': messages, 'rendered_prompt': prompt, 'input_tokens': n,
                      'generated_token_ids': ids, 'generated_tokens': len(ids), 'max_new_tokens': 256,
                      'raw_output': raw, 'seconds': time.perf_counter() - started,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                      'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
            # Save raw output before parsing so failures remain directly reviewable.
            write_json(out / (key + '.json'), record)
            try:
                parsed = protocol.parse_llm_content(item, raw)
            except (protocol.ProviderError, ValidationError) as error:
                record.update(status='failed', error=str(error))
                print('FAILED', key, str(error), flush=True)
            else:
                record['parsed'] = parsed.model_dump(mode='json')
                record['status'] = 'passed'
            write_json(out / (key + '.json'), record)
            summary['tests'].append({k: record[k] for k in ['kind', 'condition', 'status', 'seconds', 'input_tokens', 'generated_tokens', 'peak_allocated_gib', 'peak_reserved_gib']})
            write_json(out / 'summary.json', summary)
            print(record['status'], key, record['seconds'], 'seconds', record['peak_allocated_gib'], 'GiB', flush=True)
    failed = [t for t in summary['tests'] if t['status'] != 'passed']
    summary['status'] = 'failed' if failed else 'passed'
    write_json(out / 'summary.json', summary)
    if failed:
        raise RuntimeError(f'{len(failed)}/{len(summary["tests"])} model responses failed validation; raw outputs saved in {out}')
    print('PASS', args.model, flush=True)


if __name__ == '__main__':
    main()
