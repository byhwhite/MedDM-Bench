"""Apply the author-approved explicit event-before-report rule to frozen scores.

Only text_report risk tasks are filtered. Source data and predictions stay frozen.
The output contains replacement scoring tables, not a new inference run.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import gzip
import hashlib
import importlib.util
import json
import math

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/paper-report-time-filter-20261102-v1'
BASE = 'runs/paper-main-scoring-v3/'
AUDIT = 'reports/temporal_cutoff_audit_20261101/local/task_audit.restricted.jsonl'
RISK = {'ed_critical', 'ed_return_72h', 'inp_death', 'inp_icu_after_24h'}
spec = importlib.util.spec_from_file_location('main_v3', ROOT / 'scripts/score_paper_main_v3.py')
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
pins = {}


def read(rel):
    data = (ROOT / rel).read_bytes()
    pins[rel] = hashlib.sha256(data).hexdigest()
    return data


def table(rel):
    return list(csv.DictReader(read(rel).decode().splitlines()))


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def same_point(old, new):
    for key in ('metric_n', 'cluster_n', 'support_sha256', 'estimate_status', 'infinite_count'):
        assert str(new[key]) == old[key], (key, old, new)
    if old['estimate']:
        assert math.isclose(float(old['estimate']), float(new['estimate']), abs_tol=1e-12), (old, new)
    else:
        assert new['estimate'] is None


def main():
    assert not OUT.exists(), f'Output already exists: {OUT}'
    baseline = json.loads(read(BASE + 'manifest.json'))
    registry = json.loads(read('runs/mm-v3-formal-resume-20261007/selection_registry.json'))
    audit = [json.loads(line) for line in read(AUDIT).splitlines()]
    assert {r['item_id'] for r in audit} == {r['item_id'] for r in registry}
    assert RISK <= {r['task'] for r in audit}
    assert sum(r['task'] in RISK for r in audit) == 4766
    # Use actual timestamps as well as the previous audit classification.
    excluded = []
    for row in audit:
        if row['task'] not in RISK:
            continue
        event, report = row['target_event_time'], row['report_charttime']
        conflict = bool(event and report and datetime.fromisoformat(event) < datetime.fromisoformat(report))
        assert conflict == (row['report_chart_vs_event'] == 'after')
        if conflict:
            excluded.append({k: row[k] for k in ('item_id', 'case_id', 'cluster_id', 'task',
                                                 'target_event_time', 'report_charttime', 'image_time')})
    assert len(excluded) == 1 and excluded[0]['task'] == 'ed_critical', excluded
    removed = {r['item_id'] for r in excluded}
    task = 'ed_critical'
    with gzip.open(ROOT / 'staging/v3-mm-20261003/gold.jsonl.gz', 'rt') as f:
        gold = {r['item_id']: r for r in map(json.loads, f)}
    read('staging/v3-mm-20261003/gold.jsonl.gz')
    records = {r['item_id']: {'primitive': r['primitive'], 'gold': gold[r['item_id']]['answer'],
                              'cluster': r['cluster_id']} for r in registry if r['task'] == task}
    ids = sorted(records)
    kept = sorted(set(ids) - removed)
    assert len(ids) == 2088 and len(kept) == 2087
    inventory = {r['arm_id']: r for r in table('runs/paper-scoring-sources-v1/source_inventory.csv')}
    names = ('points', 'common_support', 'paired', 'coverage', 'selected_points', 'raw_sensitivity')
    tables = {name: table(BASE + name + '.csv') for name in names}

    def affected(row):
        return row['condition'] == 'text_report' and row['task'] == task

    arms = sorted({r['arm_id'] for r in tables['points'] if affected(r)})
    assert len(arms) == 7
    features, predictions = {}, {}
    for arm in arms:
        source = inventory[arm]['source_predictions']
        predictions[arm] = json.loads(read(source))
        assert pins[source] == inventory[arm]['sha256']
        features[arm] = {}
        for i in ids:
            if i in predictions[arm]:
                features[arm][i] = S.project(records[i], predictions[arm][i])
            else:
                features[arm][i] = {'answer_valid': False, 'probability_complete': False,
                                   'probability_valid': False, 'mass_kind': 'missing_response',
                                   'reason': 'missing_frozen_response'}
    common_ids = {metric: [i for i in ids if all(S.available(features[a][i], metric) for a in arms)]
                  for metric in S.METRICS['noul']}
    comparisons, changed, reproduced = [], {}, 0
    for name in ('points', 'common_support'):
        changed[name] = 0
        for row in tables[name]:
            if not affected(row):
                continue
            fs, metric = features[row['arm_id']], row['metric']
            before_ids = ids if name == 'points' else common_ids[metric]
            same_point(row, S.point(fs, before_ids, records, metric))
            reproduced += 1
            after = S.point(fs, [i for i in before_ids if i not in removed], records, metric)
            if metric in S.PRIMARY['noul']:
                comparisons.append({'table': name, 'model': row['model'], 'metric': metric,
                                    'before_n': row['metric_n'], 'after_n': after['metric_n'],
                                    'before': row['estimate'], 'after': after['estimate'],
                                    'delta': float(after['estimate']) - float(row['estimate'])})
            row.update(after)
            changed[name] += 1
    changed['paired'] = 0
    for row in tables['paired']:
        if not affected(row):
            continue
        support = [i for i in common_ids[row['metric']] if i not in removed]
        assert row['support_sha256'] == S.support_hash(common_ids[row['metric']])
        identity = {k: row[k] or None for k in ('scope', 'condition', 'dataset', 'reader', 'task', 'metric',
                                              'left', 'right', 'support_type')}
        identity['support_sha256'] = S.support_hash(support)
        row.update(S.paired_bootstrap(features[row['left']], features[row['right']], support,
                                     records, row['metric'], identity))
        changed['paired'] += 1
        print('Recomputed paired', row['metric'], row['right'], flush=True)
    changed['coverage'] = 0
    for row in tables['coverage']:
        if not affected(row):
            continue
        arm = row['arm_id']
        fs = {i: features[arm][i] for i in kept}
        counts = Counter(f['mass_kind'] for f in fs.values())
        point = S.point(fs, kept, records, row['metric'])
        row.update(selected=len(kept), loaded=sum(i in predictions[arm] for i in kept),
                   selection_meaning='formal registry minus explicit event-before-report charttime conflicts; original queue retained',
                   **{k: sum(f[k] for f in fs.values()) for k in ('answer_valid', 'probability_complete', 'probability_valid')},
                   metric_n=point['metric_n'], cluster_n=point['cluster_n'],
                   converted_two_decimal_099=0, observed_two_decimal_099=0, observed_sum101=0,
                   missing_response=counts['missing_response'], metric_missing=len(kept)-point['metric_n'],
                   blocked_original_score=0)
        changed['coverage'] += 1
    changed['selected_points'] = 0
    for row in tables['selected_points']:
        if affected(row):
            row.update(S.selected_points(features[row['arm_id']], kept, {i: records[i] for i in kept}, 'noul')[0])
            row['support_type'] = 'condition_selected_after_charttime_filter'
            changed['selected_points'] += 1
    changed['raw_sensitivity'] = 0
    for row in tables['raw_sensitivity']:
        if affected(row):
            point = S.point(features[row['arm_id']], kept, records, row['metric'])
            value = point['estimate']
            row.update(normalized=value, raw=value,
                       normalized_minus_raw=0.0 if isinstance(value, (float, int)) and math.isfinite(value) else None,
                       metric_n=point['metric_n'], support_sha256=point['support_sha256'],
                       normalized_infinite_count=point['infinite_count'], raw_infinite_count=point['infinite_count'])
            changed['raw_sensitivity'] += 1
    # Every unchanged row must remain identical to the frozen baseline.
    unchanged = 0
    for name, rows in tables.items():
        old = table(BASE + name + '.csv')
        assert len(old) == len(rows)
        for a, b in zip(old, rows):
            if not affected(a):
                assert a == b
                unchanged += 1
    for rel, digest in pins.items():
        if rel in baseline['sources']:
            assert digest == baseline['sources'][rel]['sha256'], rel
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    OUT.mkdir(mode=0o700)
    save_json('exclusions.restricted.json', excluded)
    save_json('text_report_selection_registry.restricted.json', [r for r in registry if r['item_id'] not in removed])
    for name, rows in tables.items():
        save_csv(name + '.csv', rows)
    save_csv('before_after.csv', comparisons)
    summary = {'rule': 'text_report risk tasks: exclude only known target_event_time < report_charttime',
               'report_time_field': 'charttime', 'unknown_or_equal_time': 'retain',
               'excluded_by_task': dict(Counter(r['task'] for r in excluded)),
               'audited_by_task': dict(Counter(r['task'] for r in audit if r['task'] in RISK)),
               'report_condition_selected_before': len(registry), 'report_condition_selected_after': len(registry)-len(removed),
               'other_conditions_selected': len(registry), 'reproduced_points': reproduced,
               'recomputed_rows': changed, 'unchanged_rows_verified': unchanged,
               'paired_bootstrap_replicates': S.REPLICATES, 'new_model_inference': False,
               'source_data_modified': False, 'paper_artifacts_updated': False,
               'baseline': BASE.rstrip('/'), 'sources_sha256': pins,
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    summary['outputs'] = {p.name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                          for p in OUT.iterdir() if p.suffix in ('.csv', '.json')}
    save_json('manifest.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'sources_sha256'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
