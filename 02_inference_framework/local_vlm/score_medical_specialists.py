"""Score completed specialist receipts; keep per-model supports explicit.

These exports are not the expanded common-support paper tables. Those require
both specialist jobs and recomputation of all existing models on the same IDs.
"""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path

import score_paper_main_v3 as scoring


def compact(f):
    keys = {'answer_valid', 'probability_complete', 'probability_valid', 'mass_kind', 'reason', 'y', 'p',
            'accuracy_at_0_5', 'auroc', 'average_precision', 'binary_brier', 'primary_accuracy',
            'accepted_accuracy', 'multiclass_brier', 'expected_clinical_mae', 'modal_accuracy',
            'raw_scalar_mapped_mae', 'derived_expected_clinical', 'derived_modal_clinical', 'scalar_mapping'}
    return {k: v for k, v in f.items() if k in keys}


def feature(record, response):
    if record['primitive'] != 'score' or response is None:
        return scoring.project(record, response)
    # Local VLM output uses the original clinical ESI levels, not zero-based indices.
    assert response['kind'] == 'score' and record['levels'] == [1, 2, 3, 4, 5]
    p = response['probabilities']
    assert set(p) == {'1', '2', '3', '4', '5'}
    assert all(scoring.numeric(v) and 0 <= v <= 1 for v in p.values())
    assert abs(math.fsum(p.values()) - 1) < 1e-8
    assert scoring.numeric(response['score']) and 1 <= response['score'] <= 5
    expected = math.fsum(int(k) * v for k, v in p.items())
    modal = min(int(k) for k, v in p.items() if v == max(p.values()))
    gold = record['gold']['value']
    return {'answer_valid': True, 'probability_complete': True, 'probability_valid': True,
            'mass_kind': 'sum1', 'reason': '', 'expected_clinical_mae': abs(expected - gold),
            'modal_accuracy': int(modal == gold), 'raw_scalar_mapped_mae': abs(response['score'] - gold),
            'derived_expected_clinical': expected, 'derived_modal_clinical': modal,
            'scalar_mapping': 'identity_clinical_esi'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--model', required=True, choices=['Lingshu-32B', 'HuatuoGPT-Vision-34B'])
    args = parser.parse_args()
    out = args.work.resolve() / 'results' / args.model
    completion = json.loads((out / 'completion.json').read_text())
    assert completion['completed'] == 32549
    pins = scoring.Pins()
    tasks = scoring.load_data(pins)
    predictions = json.loads((out / 'predictions.json').read_text())
    receipts = {}
    for path in sorted(out.glob('shard-*.jsonl')):
        for row in map(json.loads, path.open()):
            assert row['key'] not in receipts
            receipts[row['key']] = row
    assert len(receipts) == 32549
    points, feature_rows, coverage = [], [], []
    for (scope, task), records in sorted(tasks.items()):
        for condition in (['text', 'text_image'] if scope == 'mm' else ['text']):
            group = '/'.join([scope, condition, task])
            features = {}
            counts = Counter()
            for item_id, record in records.items():
                r = receipts['/'.join([scope, condition, item_id])]
                response = predictions.get(group, {}).get(item_id)
                assert (response is not None) == (r['status'] == 'valid')
                f = feature(record, response)
                features[item_id] = f
                counts[r['status']] += 1
                counts['scoring_answer_valid'] += int(f['answer_valid'])
                feature_rows.append({'scope': scope, 'condition': condition, 'task': task,
                                     'item_id': item_id, 'features': compact(f)})
            kind = next(iter(records.values()))['primitive']
            identity = dict(model=args.model, scope=scope, condition=condition, task=task)
            for metric in scoring.PRIMARY[kind]:
                ids = [i for i in records if scoring.available(features[i], metric)]
                points.append({**identity, 'metric': metric, 'support_type': 'model_available',
                               'selected': len(records), **scoring.point(features, ids, records, metric)})
            for point in scoring.selected_points(features, list(records), records, kind):
                points.append({**identity, **point})
            coverage.append({**identity, 'selected': len(records), **counts})
    with gzip.open(out / 'scoring_features.jsonl.gz', 'wt') as f:
        for row in feature_rows:
            f.write(scoring.canonical(row) + '\n')
    for name, rows in [('points.csv', points), ('scoring_coverage.csv', coverage)]:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out / name).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    manifest = {'model': args.model, 'status': 'complete', 'point_rows': len(points),
                'feature_rows': len(feature_rows), 'sources': pins.observed,
                'completion_sha256': scoring.sha(out / 'completion.json'),
                'predictions_sha256': scoring.sha(out / 'predictions.json'),
                'features_sha256': scoring.sha(out / 'scoring_features.jsonl.gz'),
                'support': 'per-model available and frozen-selected; not cross-model common support'}
    (out / 'scoring_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('SCORED', args.model, len(points), 'points', flush=True)


if __name__ == '__main__':
    main()
