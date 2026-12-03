"""Frozen local specialist evaluation: prepare inputs, run independent GPU shards, collect."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import debug_local_medical_models as backend
import torch
from PIL import Image
from pydantic import ValidationError

POLICY = 'medical-specialist-categorical-normalization-v1'
MODELS = ['Lingshu-32B', 'HuatuoGPT-Vision-34B']
MAX_NEW_TOKENS = 256


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(16 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def parser_item(row):
    if row['scope'] == 'mm':
        return backend.BenchmarkItem.model_validate(row['item'])
    criteria = backend.protocol.ChoiceCriteria(
        instructions='Select the single best answer to the question.',
        options=[{'id': k, 'label': v[:500], 'description': v[500:] or None}
                 for k, v in row['options'].items()])
    return SimpleNamespace(criteria=criteria, item_id=row['item_id'])


def messages_for(row):
    item = parser_item(row)
    schema = backend.protocol.llm_response_schema(item)
    if row['scope'] == 'mm':
        messages = backend.protocol.openai_messages(item)
        if row['condition'] == 'text_image':
            messages[0]['content'] += ' The first frontal chest radiograph of this encounter is attached as an image. Use it together with the state.'
        messages[1]['content'] += '\nReturn exactly one JSON object matching this JSON Schema:\n' + canonical(schema)
    else:
        # Same public question, option order and semantic instructions as the frozen public runner.
        messages = [{'role': 'system', 'content':
            'Answer the supplied medical question. Return one JSON object only, with exact field names. '
            'Include a probability for every option; probabilities must sum to 1. '
            'The selected option must have the highest probability. Required JSON Schema: ' +
            json.dumps(schema, separators=(',', ':'))},
            {'role': 'user', 'content': json.dumps({
                'state': {'question': row['question']}, 'question': {
                    'type': 'choice',
                    'instructions': 'Select the single best answer to the question in state. Use the supplied options exactly.',
                    'criteria': row['options']}}, ensure_ascii=False)}]
    messages[1]['content'] += (
        '\nAnswer the medical question now. Do not repeat the schema or include explanations. '
        'Return only the completed answer object, starting with {"kind":"' + item.criteria.kind + '".')
    if item.criteria.kind in ('choice', 'score'):
        messages[1]['content'] += (
            ' The probabilities must be a categorical distribution over the mutually exclusive '
            'options or levels, not cumulative probabilities. Their values must sum to 1.')
    return messages


def prepare(work):
    work.mkdir(parents=True, exist_ok=False)
    selected_path = ROOT / 'runs/mm-v3-formal-resume-20261007/selected_item_ids.json'
    selected = json.loads(selected_path.read_text())['item_ids']
    assert len(selected) == len(set(selected)) == 10021
    registry_path = ROOT / 'runs/mm-v3-formal-resume-20261007/selection_registry.json'
    registry = {r['item_id']: r for r in json.loads(registry_path.read_text())}
    assert set(selected) == set(registry)
    data = ROOT / 'staging/v3-mm-20261003'
    with gzip.open(data / 'items.jsonl.gz', 'rt') as f:
        items = {r['item_id']: r for r in map(json.loads, f) if r['item_id'] in registry}
    with gzip.open(data / 'cases_private.jsonl.gz', 'rt') as f:
        images = {r['case_id']: r['image'] for r in map(json.loads, f)}
    pins = {str(p.relative_to(ROOT)): sha(p) for p in [selected_path, registry_path, data / 'items.jsonl.gz', data / 'cases_private.jsonl.gz']}
    rows = []
    for item_id in selected:
        item, reg = items[item_id], registry[item_id]
        image = 'mimic-cxr-images/' + images[reg['case_id']]
        assert (ROOT / image).is_file()
        for condition in ['text', 'text_image']:
            rows.append({'key': 'mm/' + condition + '/' + item_id, 'scope': 'mm',
                         'condition': condition, 'task': reg['task'], 'item_id': item_id,
                         'kind': item['primitive'], 'item': item,
                         'image': image if condition == 'text_image' else None})
    for path in sorted((ROOT / 'runs/public-formal-20261004/data').glob('*.jsonl')):
        pins[str(path.relative_to(ROOT))] = sha(path)
        for line in path.open():
            r = json.loads(line)
            rows.append({'key': 'public/text/' + r['item_id'], 'scope': 'public',
                         'condition': 'text', 'task': r['dataset'], 'item_id': r['item_id'],
                         'kind': 'choice', 'question': r['question'], 'options': r['options'], 'image': None})
    assert len(rows) == 32549 and len({r['key'] for r in rows}) == len(rows)
    with (work / 'inputs.jsonl').open('x') as f:
        for i, row in enumerate(rows):
            row['ordinal'] = i
            row['messages'] = messages_for(row)
            row['input_sha256'] = hashlib.sha256(canonical(row).encode()).hexdigest()
            f.write(canonical(row) + '\n')
    # Smoke samples cover every task/configuration/input type, fixed before observing responses.
    smoke = {}
    for row in rows:
        smoke.setdefault((row['scope'], row['condition'], row['task']), row['key'])
    save(work / 'smoke_keys.json', list(smoke.values()))
    counts = Counter('/'.join((r['scope'], r['condition'], r['task'])) for r in rows)
    save(work / 'manifest.json', {'models': MODELS, 'requests_per_model': len(rows),
        'total_requests': 2 * len(rows), 'counts': dict(counts), 'source_pins': pins,
        'inputs_sha256': sha(work / 'inputs.jsonl'), 'normalization_policy': POLICY,
        'max_new_tokens': MAX_NEW_TOKENS, 'image_max_side': 1024, 'jpeg_quality': 90,
        'selected_without_gold': True, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    print(canonical({'prepared': len(rows), 'smoke': len(smoke), 'work': str(work)}), flush=True)


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate_json_key:' + key)
        result[key] = value
    return result


def decode_response(raw):
    return json.loads(backend.protocol._strip_fences(raw), object_pairs_hook=unique)


def normalize(row, raw):
    item = parser_item(row)
    body = decode_response(raw)
    if not isinstance(body, dict) or body.get('kind') != item.criteria.kind:
        raise ValueError('response_kind_mismatch')
    normalized = dict(body)
    mass = None
    if item.criteria.kind in ('choice', 'score'):
        expected = {o.id for o in item.criteria.options} if item.criteria.kind == 'choice' else {str(x.value) for x in item.criteria.levels}
        p = body.get('probabilities')
        if not isinstance(p, dict) or set(p) != expected:
            raise ValueError('probability_keys_invalid')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in p.values()):
            raise ValueError('probability_value_invalid')
        mass = math.fsum(p.values())
        if mass <= 0:
            raise ValueError('probability_sum_not_positive')
        normalized['probabilities'] = {k: v / mass for k, v in p.items()}
    response = backend.protocol.parse_llm_content(item, canonical(normalized)).model_dump(mode='json')
    if row['scope'] == 'public':
        p = response['probabilities']
        if p[response['option_id']] < max(p.values()) - 1e-8:
            raise ValueError('choice_argmax_mismatch')
    return response, mass, body


def read_image(row):
    if row['image'] is None:
        return None, None
    with Image.open(ROOT / row['image']) as im:
        im = im.convert('L')
        scale = 1024 / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=90)
    b = buf.getvalue()
    return Image.open(io.BytesIO(b)).convert('RGB'), hashlib.sha256(b).hexdigest()


def worker(args):
    work = args.work.resolve()
    manifest = json.loads((work / 'manifest.json').read_text())
    assert sha(work / 'inputs.jsonl') == manifest['inputs_sha256']
    rows = [json.loads(line) for line in (work / 'inputs.jsonl').open()]
    assert 0 <= args.shard < args.shards
    if args.smoke:
        keys = set(json.loads((work / 'smoke_keys.json').read_text()))
        rows = [r for r in rows if r['key'] in keys]
    rows = [r for i, r in enumerate(rows) if i % args.shards == args.shard]
    out = work / ('smoke' if args.smoke else 'results') / args.model
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f'shard-{args.shard:02d}'
    lock = prefix.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipts = prefix.with_suffix('.jsonl')
    done = {}
    if receipts.exists():
        for line in receipts.open():
            r = json.loads(line)
            assert r['key'] not in done
            done[r['key']] = r
    expected = {r['key']: r for r in rows}
    assert done.keys() <= expected.keys()
    for key, r in done.items():
        assert r['input_sha256'] == expected[key]['input_sha256'] and r['policy'] == POLICY
    remaining = [r for r in rows if r['key'] not in done]
    if not remaining:
        state_path = prefix.with_suffix('.status.json')
        state = json.loads(state_path.read_text())
        state.update(state='complete', completed=len(done), counts=dict(Counter(r['status'] for r in done.values())))
        save(state_path, state)
        print('ALREADY COMPLETE', args.model, args.shard, flush=True)
        return
    assert torch.cuda.device_count() == 1, 'Each worker must see exactly one GPU'
    torch.set_num_threads(4)
    torch.manual_seed(0)
    start = time.monotonic()
    print('Loading', args.model, 'shard', args.shard, 'remaining', len(remaining), flush=True)
    load = backend.load_lingshu if args.model == 'Lingshu-32B' else backend.load_huatuo
    model, info, generate = load(args.model_root / args.model)
    assert all(p.device.type == 'cuda' for p in model.parameters())
    state = {'model': args.model, 'shard': args.shard, 'shards': args.shards,
             'selected': len(rows), 'completed': len(done), 'state': 'running',
             'torch': torch.__version__, 'transformers': backend.transformers.__version__,
             'gpu': torch.cuda.get_device_name(), 'load_seconds': time.monotonic() - start,
             'policy': POLICY, 'input_manifest_sha256': sha(work / 'manifest.json')}
    save(prefix.with_suffix('.status.json'), state)
    counts = Counter(r['status'] for r in done.values())
    with receipts.open('a', buffering=1) as output:
        for row in remaining:
            image, image_hash = read_image(row)
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            record = {k: row[k] for k in ['key', 'ordinal', 'scope', 'condition', 'task', 'kind', 'item_id', 'input_sha256']}
            record.update(model=args.model, policy=POLICY, image_sha256=image_hash)
            try:
                with torch.inference_mode():
                    raw, n, ids, prompt = generate(row['messages'], image, MAX_NEW_TOKENS)
            except backend.InputTooLong as error:
                record.update(status='context_overflow', error=str(error))
            else:
                torch.cuda.synchronize()
                record.update(raw_output=raw, input_tokens=n, generated_tokens=len(ids), generated_token_ids=ids,
                              rendered_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                              finish_reason='length' if len(ids) >= MAX_NEW_TOKENS else 'stop')
                try:
                    response, mass, body = normalize(row, raw)
                except (ValueError, backend.protocol.ProviderError, ValidationError) as error:
                    record.update(status='invalid_output', error=str(error))
                else:
                    record.update(status='valid', response=response, original_probability_sum=mass,
                                  normalized=mass is not None and mass != 1.0,
                                  schema_missing_fields=sorted(set(backend.protocol.llm_response_schema(parser_item(row))['required']) - body.keys()))
            record.update(seconds=time.monotonic() - started,
                          peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
            output.write(canonical(record) + '\n')
            output.flush()
            os.fsync(output.fileno())
            counts[record['status']] += 1
            state.update(completed=state['completed'] + 1, counts=dict(counts),
                         last_key=row['key'], updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            save(prefix.with_suffix('.status.json'), state)
            if state['completed'] % 25 == 0 or record['status'] != 'valid' or args.smoke:
                print(canonical({k: state[k] for k in ['completed', 'selected', 'counts']}), flush=True)
    state['state'] = 'complete'
    save(prefix.with_suffix('.status.json'), state)
    print('COMPLETE', args.model, args.shard, dict(counts), flush=True)


def collect(args):
    work = args.work.resolve()
    rows = [json.loads(line) for line in (work / 'inputs.jsonl').open()]
    expected = {r['key']: r for r in rows}
    out = work / 'results' / args.model
    all_rows = {}
    for shard in range(args.shards):
        state = json.loads((out / f'shard-{shard:02d}.status.json').read_text())
        assert state['state'] == 'complete' and state['selected'] == state['completed']
        for line in (out / f'shard-{shard:02d}.jsonl').open():
            r = json.loads(line)
            assert r['key'] not in all_rows and r['input_sha256'] == expected[r['key']]['input_sha256']
            all_rows[r['key']] = r
    assert all_rows.keys() == expected.keys()
    groups = {}
    for row in all_rows.values():
        key = '/'.join([row['scope'], row['condition'], row['task']])
        groups.setdefault(key, Counter())[row['status']] += 1
    save(out / 'coverage.json', {k: dict(v) for k, v in groups.items()})
    predictions = {}
    for row in all_rows.values():
        if row['status'] == 'valid':
            key = '/'.join([row['scope'], row['condition'], row['task']])
            predictions.setdefault(key, {})[row['item_id']] = row['response']
    save(out / 'predictions.json', predictions)
    save(out / 'completion.json', {'model': args.model, 'completed': len(all_rows),
         'counts': dict(Counter(r['status'] for r in all_rows.values())), 'policy': POLICY,
         'inputs_sha256': sha(work / 'inputs.jsonl')})
    print('COLLECTED', args.model, len(all_rows), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'worker', 'collect'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--model-root', type=Path, default=backend.MODELS)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.work.resolve())
    elif args.action == 'worker':
        assert args.model is not None
        worker(args)
    else:
        assert args.model is not None
        collect(args)


if __name__ == '__main__':
    main()
