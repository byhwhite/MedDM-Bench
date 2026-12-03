"""Recompute existing and specialist models on identical, metric-specific support."""
import argparse
from collections import defaultdict
import csv
import fcntl
import gzip
import json
from pathlib import Path

import score_paper_main_v3 as s
from score_medical_specialists import compact

MODELS = ['Lingshu-32B', 'HuatuoGPT-Vision-34B']


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def points(groups, tasks):
    result = []
    for (scope, condition, task), arms in sorted(groups.items()):
        records = tasks[(scope, task)]
        kind = next(iter(records.values()))['primitive']
        for metric in s.PRIMARY[kind]:
            ids = sorted(i for i in records if all(s.available(fs[i], metric) for _, fs in arms.values()))
            for arm, (model, fs) in sorted(arms.items()):
                result.append(dict(arm_id=arm, model=model, scope=scope, condition=condition, task=task,
                                   primitive=kind, metric=metric, model_count=len(arms),
                                   support_type='full_model_metric_intersection', **s.point(fs, ids, records, metric)))
    return result


def reference(work):
    out = work / 'reference'
    out.mkdir(exist_ok=True)
    assert not (out / 'manifest.json').exists(), 'Reference already prepared'
    pins = s.Pins()
    prior = json.loads((s.ROOT / 'runs/paper-main-scoring-v3/manifest.json').read_text())
    for name, info in prior['sources'].items():
        pins.add(name, info['sha256'], 'paper-main-scoring-v3')
    tasks = s.load_data(pins)
    inventory_path = pins.check('runs/paper-scoring-sources-v1/source_inventory.csv')
    with inventory_path.open() as f:
        inventory = [r for r in csv.DictReader(f) if r['main_candidate'] == 'True'
                     and not r['reader'] and r['condition'] in ('text', 'text_image')]
    assert len(inventory) == 75
    native = {}
    for family in ('vlm', 'jev13', 'decision'):
        name = f'runs/paper-score-native-{family}-v1/native_scores.restricted.jsonl'
        for row in pins.lines(name):
            key = (row['arm_id'], row['item_id'])
            assert key not in native
            native[key] = row
    groups = defaultdict(dict)
    for arm in inventory:
        arm_id, scope, condition = arm['arm_id'], arm['scope'], arm['condition']
        pins.add(arm['source_predictions'], arm['sha256'], 'source_inventory')
        predictions = pins.read(arm['source_predictions'])
        for (sc, task), records in tasks.items():
            if sc != scope or (scope == 'public' and task != arm['dataset']):
                continue
            fs = {}
            for item_id, record in records.items():
                if item_id in predictions and record['primitive'] == 'score':
                    restored = native[(arm_id, item_id)]
                    if restored['status'] == 'restored':
                        if restored['provider_family'] == 'vlm':
                            assert restored['original_response'] == predictions[item_id]
                        elif 'historical_projection' in restored['evidence']:
                            assert restored['evidence']['historical_projection'] == predictions[item_id]
                    f = s.score_adapter(record, restored)
                else:
                    f = s.project(record, predictions.get(item_id))
                fs[item_id] = compact(f)
            groups[(scope, condition, task)][arm_id] = (arm['model'], fs)
    reproduced = points(groups, tasks)
    with (s.ROOT / 'runs/paper-main-scoring-v3/common_support.csv').open() as f:
        previous = {(r['arm_id'], r['task'], r['metric']): r for r in csv.DictReader(f)}
    for r in reproduced:
        old = previous[(r['arm_id'], r['task'], r['metric'])]
        assert r['metric_n'] == int(old['metric_n']) and r['support_sha256'] == old['support_sha256']
        assert abs(r['estimate'] - float(old['estimate'])) < 1e-12
    with gzip.open(out / 'features.jsonl.gz', 'wt') as f:
        for (scope, condition, task), arms in sorted(groups.items()):
            for arm, (model, features) in sorted(arms.items()):
                f.write(s.canonical(dict(scope=scope, condition=condition, task=task, arm_id=arm, model=model, features=features)) + '\n')
    save_csv(out / 'reproduced_common_support.csv', reproduced)
    (out / 'manifest.json').write_text(json.dumps({'status': 'verified', 'reproduced_points': len(reproduced),
        'features_sha256': s.sha(out / 'features.jsonl.gz'), 'sources': pins.observed}, indent=2) + '\n')
    print('REFERENCE VERIFIED', len(reproduced), 'common-support points', flush=True)


def combine(work):
    out = work / 'combined'
    out.mkdir(exist_ok=True)
    lock = (out / 'combine.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    pending = [m for m in MODELS if not (work / 'results' / m / 'scoring_manifest.json').is_file()]
    if pending:
        print('Combined tables waiting for completed scoring:', ', '.join(pending), flush=True)
        return
    ref = work / 'reference'
    assert s.sha(ref / 'features.jsonl.gz') == json.loads((ref / 'manifest.json').read_text())['features_sha256']
    groups = defaultdict(dict)
    with gzip.open(ref / 'features.jsonl.gz', 'rt') as f:
        for r in map(json.loads, f):
            groups[(r['scope'], r['condition'], r['task'])][r['arm_id']] = (r['model'], r['features'])
    for model in MODELS:
        model_dir = work / 'results' / model
        manifest = json.loads((model_dir / 'scoring_manifest.json').read_text())
        assert s.sha(model_dir / 'scoring_features.jsonl.gz') == manifest['features_sha256']
        with gzip.open(work / 'results' / model / 'scoring_features.jsonl.gz', 'rt') as f:
            for r in map(json.loads, f):
                group = groups[(r['scope'], r['condition'], r['task'])]
                arm = model + '/' + r['condition'] + ('/' + r['task'] if r['scope'] == 'public' else '')
                if arm not in group:
                    group[arm] = (model, {})
                assert r['item_id'] not in group[arm][1]
                group[arm][1][r['item_id']] = r['features']
    tasks = s.load_data(s.Pins())
    rows = points(groups, tasks)
    save_csv(out / 'common_support.csv', rows)
    for name, subset in [('table1_clinical.csv', [r for r in rows if r['scope'] == 'mm' and not r['task'].startswith('cxr_')]),
                         ('table2_public.csv', [r for r in rows if r['scope'] == 'public']),
                         ('cxr_findings.csv', [r for r in rows if r['task'].startswith('cxr_')])]:
        save_csv(out / name, subset)
    (out / 'manifest.json').write_text(json.dumps({'status': 'complete', 'rows': len(rows),
        'support': 'nine models for text/public, seven models for text+image; metric-specific intersection',
        'common_support_sha256': s.sha(out / 'common_support.csv'), 'reader_combinations_added': False}, indent=2) + '\n')
    print('COMBINED', len(rows), 'common-support points', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--prepare-reference', action='store_true')
    a = p.parse_args()
    (reference if a.prepare_reference else combine)(a.work.resolve())
