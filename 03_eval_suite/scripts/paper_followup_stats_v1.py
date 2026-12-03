#!/usr/bin/env python3
"""Reproducible offline scoring; never imports or executes ZIP code or reads raw/.
Run: PYTHONPATH= /usr/local/conda/bin/python -I -S -B scripts/score_jev_unified_full_v1.py
An existing output directory is refused; use --output for a fresh rerun.
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/usr/local/conda/lib/python3.10/site-packages', str(ROOT / 'src')]
import numpy as np

PKG = ROOT / 'runs/jev-unified-workflow-v1/package'
LOCAL = PKG.parent / 'local'
ARMS = ('direct', 'guided_single', 'workflow')
SEED = 20261021
METRICS = {'noul': ('auroc', 'binary_brier', 'accuracy'),
           'choice': ('accepted_accuracy', 'primary_accuracy', 'multiclass_brier', 'logloss_point_only'),
           'score': ('expected_clinical_mae', 'raw_scalar_mapped_mae', 'modal_accuracy')}
HIGHER = {'auroc', 'accuracy', 'accepted_accuracy', 'primary_accuracy', 'modal_accuracy'}
HASHES = {}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    path = Path(path).resolve()
    b = path.read_bytes()
    HASHES[str(path.relative_to(ROOT))] = {'sha256': digest(b), 'bytes': len(b)}
    return b


def module(name, path):
    read(path)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


E = module('unified_frozen_e0', ROOT / 'scripts/analyze_visual_gain_20261017.py')
V = E.V
read(ROOT / 'scripts/verify_all_medical_points_20261016.py')
R = module('unified_trusted_runner', ROOT / 'scripts/jev_unified_workflow_v1/runner.py')


def loads(b):
    return R.load(b)


def save(out, name, obj):
    with (out / name).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def csvsave(out, name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def validate(answer, question, accepted=False):
    """Trusted strict parser; relaxed Choice is a separate recorded-data view."""
    obj = {'model': R.MODEL, 'answers': {'answer': answer}}
    try:
        R.parse(json.dumps(obj, allow_nan=False), {'answer': question})
        return None
    except ValueError as e:
        reason = str(e)
        if not accepted or question['type'] != 'choice' or reason not in ('probability_sum', 'choice_argmax'):
            return reason
    # Recheck all structural rules, without changing or normalizing the selected answer.
    p = answer.get('probabilities', {})
    if set(p) != set(question['criteria']) or any(not R.number(x) or not 0 <= x <= 1 for x in p.values()):
        return 'probability_keys_or_values'
    total = math.fsum(p.values())
    exact_sum = abs(total - 1) <= 1e-5
    rounded = all(abs(x * 100 - round(x * 100)) < 1e-7 for x in p.values())
    if not exact_sum and not (rounded and min(abs(total - .99), abs(total - 1.01)) <= 1e-8):
        return 'probability_sum_outside_external_tolerance'
    selected = answer.get('choice')
    if selected not in p or max(p.values()) - p[selected] > .01 + 1e-8:
        return 'choice_gap_outside_external_tolerance'
    return None


def project(record, a, q):
    kind = record['primitive']
    if kind == 'noul':
        f = V.features(record, {'kind': kind, 'probability': a['noul']})
        return {'y': f['y'], 'p': f['p'], 'accuracy': f['correct'],
                'binary_brier': (f['p'] - f['y']) ** 2, 'confidence': max(f['p'], 1 - f['p']),
                'risk': 1 - f['correct']}
    p = a['probabilities']
    normalized = abs(math.fsum(p.values()) - 1) <= 1e-5
    if kind == 'choice':
        f = V.features(record, {'kind': kind, 'option_id': a['choice'], 'probabilities': p if normalized else {}})
        return {'accepted_accuracy': f['correct'], 'multiclass_brier': f.get('brier'),
                'logloss_point_only': f.get('logloss'), 'confidence': p[a['choice']],
                'risk': 1 - f['correct'], 'sum_valid': normalized}
    levels = [v['value'] for v in q['criteria']]
    require(set(levels) == set(record['levels']), 'clinical_levels_mismatch')
    y = record['gold']['value']
    clinical = {str(levels[int(k)]): v for k, v in p.items()}
    # Affine index->clinical map is defined here (1,2,3,4,5), not a reinterpretation of wire scalar.
    slope = levels[1] - levels[0]
    affine = all(abs(v - (levels[0] + i * slope)) < 1e-12 for i, v in enumerate(levels))
    scalar = levels[0] + slope * a['score'] if affine else None
    expected = math.fsum(float(k) * v for k, v in clinical.items()) if normalized else None
    modal = min(float(k) for k, v in clinical.items() if v == max(clinical.values()))
    f = {'expected_clinical_mae': abs(expected - y) if expected is not None else None,
         'raw_scalar_mapped_mae': abs(scalar - y) if scalar is not None else None,
         'modal_accuracy': int(modal == y), 'confidence': max(p.values()),
         'risk': abs(expected - y) if expected is not None else None, 'sum_valid': normalized,
         'score_validation': R.score_validation(a['score'], p), 'clinical_probabilities': clinical,
         'expected_clinical_value': expected, 'mapped_scalar': scalar}
    if normalized and scalar is not None:
        vf = V.features(record, {'kind': 'score', 'score': scalar, 'probabilities': clinical})
        require(abs(vf['error'] - f['expected_clinical_mae']) < 1e-12 and vf['modal'] == f['modal_accuracy'], 'score_independent_feature_mismatch')
    return f


def auc(y, p, w):
    order = np.argsort(p, kind='stable')
    ys, ps, ws = y[order], p[order], w[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    pos = np.add.reduceat(ws * ys, starts)
    neg = np.add.reduceat(ws * (1 - ys), starts)
    denominator = pos.sum() * neg.sum()
    return float(np.sum(pos * (np.cumsum(neg) - neg / 2)) / denominator) if denominator else None


def metric(features, ids, name, weights=None):
    if not ids:
        return None
    w = np.ones(len(ids)) if weights is None else weights
    if not w.sum():
        return None
    if name == 'auroc':
        return auc(np.array([features[i]['y'] for i in ids]), np.array([features[i]['p'] for i in ids]), w)
    return float(np.dot(w, [features[i][name] for i in ids]) / w.sum())


def available(features, i, name):
    return i in features and (name == 'auroc' or features[i].get(name) is not None)


def bootstrap(features, ids, records, name, other, identity):
    a, b = features['workflow'], features[other]
    pointa, pointb = metric(a, ids, name), metric(b, ids, name)
    estimate = pointa - pointb if pointa is not None and pointb is not None else None
    clusters = sorted({records[i]['cluster'] for i in ids})
    k = len(clusters)
    seed = (SEED + int(digest(json.dumps(identity, separators=(',', ':')).encode())[:16], 16)) % (2 ** 63)
    row = {'estimate': estimate, 'lower': None, 'upper': None, 'valid_replicates': 0,
           'undefined_replicates': 2000, 'replicates': 2000, 'cluster_count': k, 'seed': seed,
           'workflow': pointa, 'comparator': pointb}
    if k < 2:
        return row
    code = {c: n for n, c in enumerate(clusters)}
    codes = np.array([code[records[i]['cluster']] for i in ids])
    rng = np.random.default_rng(seed)
    diffs = []
    if name != 'auroc':
        values = np.array([a[i][name] - b[i][name] for i in ids])
        sums = np.bincount(codes, weights=values, minlength=k)
        counts = np.bincount(codes, minlength=k)
        for _ in range(2000):
            w = rng.multinomial(k, np.full(k, 1 / k))
            den = float(w @ counts)
            if den:
                diffs.append(float(w @ sums / den))
    else:
        y = np.array([a[i]['y'] for i in ids])
        pa, pb = np.array([a[i]['p'] for i in ids]), np.array([b[i]['p'] for i in ids])
        for _ in range(2000):
            w = rng.multinomial(k, np.full(k, 1 / k))[codes]
            aa, bb = auc(y, pa, w), auc(y, pb, w)
            if aa is not None and bb is not None:
                diffs.append(aa - bb)
    row.update(valid_replicates=len(diffs), undefined_replicates=2000 - len(diffs))
    if diffs:
        row['lower'], row['upper'] = map(float, np.quantile(diffs, [.025, .975], method='linear'))
    return row


def analyze(task, kind, records, features, view):
    ids = sorted(set(records).intersection(*(set(features[a]) for a in ARMS)))
    points, pairs = [], []
    for name in METRICS[kind]:
        support = [i for i in ids if all(available(features[a], i, name) for a in ARMS)]
        for arm in ARMS:
            point = metric(features[arm], support, name)
            # Independent point formula: V's grouped AUC or math.fsum arithmetic mean.
            if point is not None:
                alt = V.binary_auc([features[arm][i]['y'] for i in support], [features[arm][i]['p'] for i in support]) if name == 'auroc' else math.fsum(features[arm][i][name] for i in support) / len(support)
                require(abs(point - alt) < 1e-12, 'independent_point_check')
            points.append({'view': view, 'task': task, 'primitive': kind, 'metric': name, 'arm': arm,
                           'n': len(support), 'common_valid': len(ids), 'estimate': point,
                           'clusters': len({records[i]['cluster'] for i in support}),
                           'positive_count': sum(features[arm][i]['y'] for i in support) if kind == 'noul' else None,
                           'support_sha256': digest('|'.join(support).encode())})
        if name == 'logloss_point_only':
            continue
        for other in ARMS[:2]:
            # Primary comparisons use the same three-arm metric-common support as the main table.
            # Reset seed per task+contrast, so metrics sharing support share exactly the same draws.
            ci = bootstrap(features, support, records, name, other, ['unified-v1', task, other])
            lo, hi = ci['lower'], ci['upper']
            direction = 'undefined' if lo is None else 'includes_zero' if lo <= 0 <= hi else ('improvement' if (lo > 0 if name in HIGHER else hi < 0) else 'deterioration')
            pairs.append({'view': view, 'task': task, 'primitive': kind, 'metric': name,
                          'contrast': 'workflow-' + other, 'n': len(support), 'higher_is_better': name in HIGHER,
                          'direction': direction, **ci})
    return points, pairs


def selective(task, records, features, sufficiency, view):
    f = features['workflow']
    ids = [i for i in sorted(records) if i in f and f[i].get('risk') is not None and sufficiency.get(i) is not None]
    rows = []
    for signal in ('evidence_sufficient', 'answer_confidence'):
        order = sorted(ids, key=lambda i: (-(sufficiency[i] if signal == 'evidence_sufficient' else f[i]['confidence']), digest(('selective-v1|' + i).encode())))
        risks = np.array([f[i]['risk'] for i in order])
        curve = np.cumsum(risks) / np.arange(1, len(risks) + 1)
        aurc = float(curve.mean()) if len(curve) else None
        for coverage in (.5, .7, .8, .9, 1.):
            n = math.ceil(len(ids) * coverage)
            rows.append({'view': view, 'task': task, 'signal': signal, 'requested_coverage': coverage,
                         'complete_support': len(ids), 'all_workflow_selected': len(records), 'retained': n,
                         'actual_coverage': n / len(ids) if ids else None,
                         'coverage_of_all_selected': n / len(records),
                         'risk': float(curve[n - 1]) if n else None, 'aurc_discrete_all_prefix_mean': aurc,
                         'support_sha256': digest('|'.join(ids).encode())})
    return rows


def fixtures():
    q = {'type': 'choice', 'criteria': {'A': {}, 'B': {}, 'C': {}}}
    a = {'type': 'choice', 'choice': 'B', 'probabilities': {'A': .5, 'B': .49, 'C': .01}}
    require(validate(a, q) == 'choice_argmax' and validate(a, q, True) is None, 'fixture_accepted_choice')
    b = {'type': 'choice', 'choice': 'A', 'probabilities': {'A': .5, 'B': .48, 'C': .01}}
    require(validate(b, q) == 'probability_sum' and validate(b, q, True) is None, 'fixture_unknown_sum')
    cr = {'primitive': 'choice', 'gold': {'option_id': 'A', 'acceptable_option_ids': ['B']}, 'options': ['A', 'B', 'C'], 'cluster': 'fixture'}
    require(project(cr, a, q)['accepted_accuracy'] == 1 and project(cr, b, q)['multiclass_brier'] is None, 'fixture_accepted_gold_unknown_brier')
    sq = {'type': 'score', 'criteria': [{'value': x} for x in range(1, 6)]}
    sa = {'type': 'score', 'score': 1., 'probabilities': {'0': 0., '1': 1., '2': 0., '3': 0., '4': 0.}}
    sr = {'primitive': 'score', 'gold': {'value': 2}, 'levels': list(range(1, 6)), 'cluster': 'fixture'}
    sf = project(sr, sa, sq)
    require(sf['expected_clinical_value'] == 2 and sf['mapped_scalar'] == 2 and sf['modal_accuracy'] == 1, 'fixture_score_index')
    require(auc(np.array([0, 1]), np.array([.5, .5]), np.ones(2)) == .5, 'fixture_auc_ties')
    ff = {a: {'u': {'accuracy': 1}} for a in ARMS}
    ff['direct'] = {}
    p, _ = analyze('fixture', 'noul', {'u': {'cluster': 'fixture'}}, ff, 'fixture')
    require(all(x['n'] == 0 and x['estimate'] is None for x in p), 'fixture_no_pair_missing')
    tied = {i: {'risk': j, 'confidence': .5} for j, i in enumerate(('u1', 'u2'))}
    ss = selective('fixture', {i: {} for i in tied}, {'workflow': tied}, dict.fromkeys(tied, .5), 'fixture')
    require([x['risk'] for x in ss[:5]] == [x['risk'] for x in ss[5:]], 'fixture_selective_ties')
    return {'passed': ['acceptedchoice', 'unknownsum_null_brier', 'scoreindex_0_to_1', 'auc_ties', 'selective_ties', 'nopairmissing'],
            'point_checks': 'all points independently recomputed by V.binary_auc or math.fsum; V.features for gold/probability semantics',
            'ci_independent_replay': False, 'ci_scope': '2000 draws computed once; not independently replayed in full'}


def load_frozen():
    pins = V.Pins(ROOT)
    pins.manifest(E.OLD + '/integration_manifest.json', E.OLD_SHA)
    pins.manifest(E.LEGACY, E.LEGACY_SHA)
    # Follow the frozen manifest -> analysis_config -> input_pins chain, without
    # loading historical predictions or their aggregate result tables.
    config = pins.read(E.LEGACY.rsplit('/', 1)[0] + '/analysis_config.json')
    pins.add_map(config['input_pins'])
    tasks, _, _ = V.load_frozen(pins)
    HASHES.update(pins.observed)
    return tasks


def time_subsets(mapping, records):
    path = ROOT / 'runs/jev-ed-readfirst-no-training-20261023-v3/local/time_audit.restricted.jsonl'
    if not path.is_file():
        return {}, {'status': 'no_local_time_table; full 2088 not audited'}
    times = {r['item_id']: r for r in map(loads, read(path).splitlines())}
    reverse = {m['item_id']: uid for uid, m in mapping.items() if m['task'] == 'ed_critical'}
    require(set(times) <= set(reverse), 'time_table_outside_task')
    all_ids, equal_ids, changed_ids = [], [], []
    for item, t in times.items():
        i = reverse[item]
        require(t['gold'] == records[i]['gold'].get('label'), 'time_original_gold_mismatch')
        all_ids.append(i)
        first = Decimal(t['first_icu']) if t['first_icu'] is not None else None
        exit_time = Decimal(t['ed_outtime'])
        equal = first is not None and first == exit_time
        if equal:
            equal_ids.append(i)
        strict = False if t['disposition'] == 'HOME' else True if t['disposition'] == 'EXPIRED' else bool(t['inpatient_death'] or (first is not None and exit_time < first <= exit_time + 43200))
        if strict != t['gold']:
            changed_ids.append(i)
    return {'time_audited_subset': all_ids, 'icu_equal_ed_exit_original_gold': equal_ids,
            'exclude_icu_equal_ed_exit_original_gold': sorted(set(all_ids) - set(equal_ids)),
            'definition_changed_original_gold': changed_ids}, {
            'available_time_rows': len(times), 'full_task_rows': len(reverse), 'equal_count': len(equal_ids),
            'definition_changed_count': len(changed_ids), 'gold_modified': False,
            'full_cohort_time_audit_complete': len(times) == len(reverse),
            'scope': 'available historical development subset only; no extrapolation to 2088'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT / 'runs/jev-unified-workflow-results-v1/analysis')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    tests = fixtures()
    if args.self_test:
        print(json.dumps(tests))
        return
    out = args.output.resolve()
    require(out.is_relative_to(ROOT) and not out.exists(), 'fresh_project_output_required')
    plan = loads(read(PKG / 'analysis_plan.json'))
    protocol = read(PKG / 'PROTOCOL_ZH.md')
    require(plan['bootstrap']['replicates'] == 2000 and plan['bootstrap']['seed_base'] == SEED and plan['primary_arms'] == list(ARMS), 'frozen_plan_mismatch')
    read(PKG / 'task_templates.json')
    audit = loads(read(LOCAL / 'build_audit.json'))
    mapping_rows = list(map(loads, read(LOCAL / 'unit_mapping.restricted.jsonl').splitlines()))
    mapping = {m['unit_id']: m for m in mapping_rows}
    require(len(mapping) == len(mapping_rows) == 10021, 'mapping_unique')
    units = {}
    for u in map(loads, read(PKG / 'units.jsonl').splitlines()):
        require(u['unit_id'] not in units, 'duplicate_unit')
        units[u['unit_id']] = {'task': u['task'], 'question': u['question']}
    require(set(units) == set(mapping), 'unit_mapping_bijection')
    require(len({m['item_id'] for m in mapping.values()}) == 10021, 'source_item_bijection')
    tasks = load_frozen()
    records = {}
    task_ids = defaultdict(list)
    for i, m in mapping.items():
        r = tasks[('mm', m['task'])][m['item_id']]
        require(r['cluster'] == m['cluster'] and r['primitive'] == m['primitive'] == units[i]['question']['type'] and m['task'] == units[i]['task'], 'frozen_mapping_mismatch')
        records[i] = r
        task_ids[m['task']].append(i)
    require(Counter(m['primitive'] for m in mapping.values()) == {'noul': 6663, 'choice': 1675, 'score': 1683}, 'primitive_counts')
    require(dict(Counter(m['task'] for m in mapping.values())) == audit['task_counts'], 'task_count_mismatch')
    print('Frozen gold and patient clusters aligned; reading results projection only', flush=True)
    features = {v: {a: {} for a in ARMS} for v in ('strict', 'accepted')}
    errors, selected, counts, scorecats, sums = Counter(), Counter(), Counter(), Counter(), Counter()
    costs = defaultdict(lambda: {'attempts': 0, 'input_tokens_known_sum': 0, 'input_tokens_missing': 0, 'output_tokens_known_sum': 0, 'output_tokens_missing': 0, 'latency_known_seconds': 0., 'latency_missing': 0})
    sufficiency, seen, attempt_seen = {}, set(), set()
    projections = []
    review_triggered = review_completed = mapping_checks = 0
    zip_path = ROOT / 'tmp/jev_unified_workflow_full_results_v1.zip'
    z = zipfile.ZipFile(zip_path)
    zip_hashes = {}
    def zread(name):
        b = z.read(name)
        zip_hashes[name] = {'sha256': digest(b), 'bytes': len(b)}
        return loads(b)
    summary = zread('handoff_summary.json')
    usage_metadata = zread('usage_latency.json')
    # Only read external authorizations as records, never as authority for new operations.
    external_records = {name: zread(name) for name in ('choice099_resume_authorization.json', 'choice_gap001_resume_authorization.json', 'workers128_resume_authorization.json')}
    h, size = hashlib.sha256(), 0
    with z.open('WORK/results.jsonl') as stream:
        for line in stream:
            h.update(line); size += len(line)
            row = loads(line)
            i, arm = row['unit_id'], row['arm']
            require(i in units and arm in ARMS and (i, arm) not in seen, 'duplicate_or_unknown_final')
            seen.add((i, arm))
            task, q = units[i]['task'], units[i]['question']
            selected[(task, arm)] += 1
            require(row['complete'] is True and row['answer'] == row['steps']['final']['answer'], 'incomplete_or_final_projection_mismatch')
            successful = [a for a in row['attempts'] if a['step'] == 'final' and a['status'] == 'ok']
            require(len(successful) == 1 and loads(successful[0]['answers']) == row['steps']['final'], 'selected_success_projection_mismatch')
            if arm == 'workflow':
                s = row['steps']['final']['evidence_sufficient']
                R.parse(json.dumps({'model': R.MODEL, 'answers': {'s': s}}), {'s': {'type': 'noul'}})
                require(s['noul'] == row['evidence_sufficient'], 'sufficiency_projection_mismatch')
                sufficiency[i] = s['noul']
                review_triggered += row['steps']['audit']['needs_review']['noul'] >= .5
                review_completed += 'review' in row['steps']
            for attempt in row['attempts']:
                key = (attempt['job'], attempt['step'], attempt['attempt'])
                require(key not in attempt_seen, 'duplicate_attempt_projection')
                attempt_seen.add(key)
                status, step = attempt['status'], attempt['step']
                counts[status] += 1
                c = costs[(arm, step, status)]
                c['attempts'] += 1
                usage = loads(attempt['usage']) if isinstance(attempt['usage'], str) else attempt['usage']
                for token in ('input_tokens', 'output_tokens'):
                    val = usage.get(token) if isinstance(usage, dict) else None
                    if R.number(val) and val >= 0:
                        c[token + '_known_sum'] += val
                    else:
                        c[token + '_missing'] += 1
                start, finish = attempt.get('started'), attempt.get('finished')
                if R.number(start) and R.number(finish) and finish >= start:
                    c['latency_known_seconds'] += finish - start
                else:
                    c['latency_missing'] += 1
            validity = {}
            for view in features:
                error = validate(row['answer'], q, view == 'accepted')
                validity[view] = error
                if error:
                    errors[(view, task, arm, error)] += 1
                else:
                    f = project(records[i], row['answer'], q)
                    features[view][arm][i] = f
                    if q['type'] == 'score':
                        scorecats[(view, arm, f['score_validation'])] += 1
                    if 'sum_valid' in f:
                        sums[(view, task, arm, str(f['sum_valid']))] += 1
            if q['type'] == 'score' and 'score_mapping' in row:
                f = features['accepted'][arm][i]
                sm = row['score_mapping']
                require(sm['raw_wire_score'] == row['answer']['score'] and sm['probabilities'] == f['clinical_probabilities'] and sm['validation'] == f['score_validation'] and sm['normalization_applied'] is False, 'external_score_mapping_mismatch')
                require(sm['expected_value'] == f['expected_clinical_value'] or (sm['expected_value'] is not None and f['expected_clinical_value'] is not None and abs(sm['expected_value'] - f['expected_clinical_value']) < 1e-12), 'external_score_expected_mismatch')
                mapping_checks += 1
            projections.append({'unit_hash': digest(i.encode()), 'task': task, 'arm': arm,
                                'raw_answer': {k: v for k, v in row['answer'].items() if k in ('type', 'noul', 'choice', 'score', 'probabilities', 'confidence')},
                                'evidence_sufficient': row['evidence_sufficient'], 'validation_error': validity})
    zip_hashes['WORK/results.jsonl'] = {'sha256': h.hexdigest(), 'bytes': size}
    require(len(seen) == 30063 and counts == Counter(summary['attempt_status']) and len(attempt_seen) == summary['attempts'], 'return_summary_reconciliation')
    require(review_triggered == review_completed == summary['review_triggered_jobs'] == 9691, 'review_reconciliation')
    require(len(attempt_seen) == 70208 and counts['ok'] == 69817, 'attempt_counts')
    points, pairs, coverage, selections = [], [], [], []
    for view in features:
        for task in sorted(task_ids):
            rec = {i: records[i] for i in task_ids[task]}
            kind = next(iter(rec.values()))['primitive']
            print('Scoring ' + view + ' ' + task, flush=True)
            pp, cc = analyze(task, kind, rec, features[view], view)
            points.extend(pp); pairs.extend(cc)
            selections.extend(selective(task, rec, features[view], sufficiency, view))
            for arm in ARMS:
                coverage.append({'view': view, 'task': task, 'primitive': kind, 'arm': arm,
                                 'selected': selected[(task, arm)], 'valid': len(set(rec) & set(features[view][arm])),
                                 'common_valid': len(set(rec).intersection(*(set(features[view][a]) for a in ARMS)))})
    time_sets, time_info = time_subsets(mapping, records)
    time_points, time_pairs = [], []
    for name, ids in time_sets.items():
        pp, cc = analyze('ed_critical/' + name, 'noul', {i: records[i] for i in ids}, features['strict'], 'strict_time_subset')
        time_points.extend(pp); time_pairs.extend(cc)
    cost_rows = [{'arm': a, 'step': s, 'status': st, **c} for (a, s, st), c in sorted(costs.items())]
    cost_totals = []
    for arm in ARMS:
        rows = [r for r in cost_rows if r['arm'] == arm]
        total = {'arm': arm, **{k: sum(r[k] for r in rows) for k in rows[0] if k not in ('arm', 'step', 'status')}}
        expected = usage_metadata['by_arm'][arm]
        require(total['attempts'] == expected['attempts'], 'usage_attempt_mismatch')
        for token in ('input_tokens', 'output_tokens'):
            require(total[token + '_known_sum'] == expected['usage'][token]['known_sum'] and total[token + '_missing'] == expected['usage'][token]['missing'], 'usage_metadata_mismatch')
        require(abs(total['latency_known_seconds'] - expected['latency']['known_seconds']) < 1e-6, 'latency_metadata_mismatch')
        cost_totals.append(total)
    for row in cost_rows + cost_totals:
        for token in ('input_tokens', 'output_tokens'):
            row[token + '_known_count'] = row['attempts'] - row[token + '_missing']
            if row[token + '_known_count'] == 0:
                row[token + '_known_sum'] = None
    results = {'status': 'provisional_inputs_pending_raw_audit', 'points': points, 'contrasts': pairs,
               'coverage': coverage, 'selective': selections, 'cost_by_arm_step_status': cost_rows, 'cost_totals': cost_totals,
               'review': {'triggered': review_triggered, 'completed': review_completed, 'selected': 10021, 'fraction': review_triggered / 10021},
               'validation_failures': [{'view': v, 'task': t, 'arm': a, 'reason': e, 'count': n} for (v, t, a, e), n in sorted(errors.items())],
               'probability_sum_support': [{'view': v, 'task': t, 'arm': a, 'sum_valid': s, 'count': n} for (v, t, a, s), n in sorted(sums.items())],
               'score_rounding': [{'view': v, 'arm': a, 'category': c, 'count': n} for (v, a, c), n in sorted(scorecats.items())],
               'score_mapping_crosschecked': mapping_checks, 'time_scope': time_info, 'time_points': time_points, 'time_contrasts': time_pairs,
               'verification': tests}
    out.mkdir(parents=True, exist_ok=False)
    save(out, 'results.json', results)
    for name, rows in [('points', points), ('contrasts', pairs), ('coverage', coverage), ('selective', selections), ('cost', cost_rows), ('cost_totals', cost_totals), ('validation_failures', results['validation_failures']), ('time_points', time_points), ('time_contrasts', time_pairs)]:
        csvsave(out, name + '.csv', rows)
    with (out / 'final_projections.jsonl').open('x') as f:
        for row in projections:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    save(out, 'fixture_verification.json', tests)
    report(out, results)
    read(Path(__file__))
    manifest = {'raw_audit_pending': True, 'status': 'provisional_inputs_pending_raw_audit',
                'local_sources': HASHES, 'zip_path': str(zip_path.relative_to(ROOT)), 'zip_member_sources': zip_hashes,
                'zip_whole_hash': None, 'zip_hash_reason': 'No 8GB raw reread; hashes cover consumed uncompressed members; whole archive/raw audit delegated',
                'zip_stat': {'bytes': zip_path.stat().st_size, 'mtime_ns': zip_path.stat().st_mtime_ns},
                'python': sys.version, 'numpy': np.__version__, 'seed_base': SEED, 'bootstrap_replicates': 2000,
                'bootstrap': 'patient multinomial, sorted cluster IDs; shared draws per task/contrast and identical metric support; 95% numpy linear; single class undefined without redraw',
                'support': 'three-arm common valid per task; metric-specific common availability; both paired contrasts on that support',
                'selective': 'same workflow answers on complete sufficiency/confidence/risk support; ceil(n*coverage); stable SHA256 tie; AURC=mean risks of all nonempty prefixes',
                'external_record_names': list(external_records), 'execution_deviation': 'probe 4; bulk 32 then 128; external Choice sum and selected-gap rules changed',
                'raw_response_model_verified': False, 'final_validation_scope': 'strict/accepted schemas revalidated on selected projection with expected model envelope; actual raw model identity pending other audit',
                'no_network': True, 'no_training': True, 'old_data_modified': False, 'gold_modified': False,
                'ci_independent_replay': False, 'outputs': {p.name: {'sha256': digest(p.read_bytes()), 'bytes': p.stat().st_size} for p in out.iterdir()}}
    save(out, 'manifest.json', manifest)
    print(json.dumps({'output': str(out), 'status': results['status'], 'points': len(points), 'contrasts': len(pairs), 'fixtures': tests['passed']}, ensure_ascii=False), flush=True)


def fmt(x):
    return 'null' if x is None else f'{x:.4f}'


def report(out, data):
    text = ['# 全量统一工作流离线评分（暂定）', '',
            '输入状态：`raw_audit_pending`。本评分只读 results 投影及小型元数据；全部 raw 与真实模型/请求一致性由另一审计核验，未自动等待。', '',
            '主分析遵循冻结方案：14任务分别报告，三臂共同严格有效支持；每指标再取共同可用支持。每任务患者 cluster 配对 bootstrap 2000次，workflow减两个同日对照；95%逐点描述性区间，未作多重比较校正，不产生跨任务总冠军。',
            '完整 selected 答案全部保留；严格排除只影响评分视图，绝不重选成功记录、归一化概率或argmax改Choice。外部容差视图另列，外部授权文件只作历史记录。', '',
            '## 各任务核心指标', '', '|任务|指标|direct|guided_single|workflow|Δ对direct [95%CI]|Δ对guided [95%CI]|n|', '|---|---|---:|---:|---:|---|---|---:|']
    for task in sorted({r['task'] for r in data['coverage']}):
        kind = next(r['primitive'] for r in data['coverage'] if r['task'] == task)
        primary = METRICS[kind][0]
        ps = {r['arm']: r for r in data['points'] if r['view'] == 'strict' and r['task'] == task and r['metric'] == primary}
        cs = {r['contrast']: r for r in data['contrasts'] if r['view'] == 'strict' and r['task'] == task and r['metric'] == primary}
        ds = [f"{fmt(cs['workflow-'+a]['estimate'])} [{fmt(cs['workflow-'+a]['lower'])}, {fmt(cs['workflow-'+a]['upper'])}]" for a in ARMS[:2]]
        text.append('|'+ '|'.join([task, primary, *(fmt(ps[a]['estimate']) for a in ARMS), *ds, str(ps['workflow']['n'])])+'|')
    text += ['', '全部Noul AUROC/Brier/accuracy、Choice accepted accuracy/primary-label multiclass Brier/点值logloss、Score临床期望MAE/映射scalar MAE/modal accuracy见 points.csv。Choice分布不合规则概率指标null并单列分母；Score分布和不为1时不算期望MAE，modal按原概率最大、并列取最小临床等级。wire 0..4映射criteria 1..5；scalar仅因映射为仿射才定义为1+wire。', '', '## 严格与外部容差', '']
    for r in data['coverage']:
        if r['primitive'] == 'choice':
            text.append(f"- {r['view']} / {r['arm']}：selected={r['selected']}，valid={r['valid']}，三臂common={r['common_valid']}。")
    text += ['', '## 全部区间排除零的结果（正负并列）', '']
    for r in data['contrasts']:
        if r['view'] == 'strict' and r['direction'] in ('improvement', 'deterioration'):
            text.append(f"- {r['task']} / {r['metric']} / {r['contrast']}：{r['direction']}，Δ={fmt(r['estimate'])} [{fmt(r['lower'])}, {fmt(r['upper'])}]，n={r['n']}。")
    text += ['', '其余全部差值与区间见 contrasts.csv，包含负结果、零交叉、有效及单类无效重采样次数。', '', '## 选择性', '', '|任务|完整支持|充分性AURC|答案置信度AURC|差值（负为充分性更好）|', '|---|---:|---:|---:|---:|']
    for task in sorted({r['task'] for r in data['selective']}):
        rr = {r['signal']: r for r in data['selective'] if r['view'] == 'strict' and r['task'] == task and r['requested_coverage'] == 1}
        a, b = rr['evidence_sufficient'], rr['answer_confidence']
        av, bv = a['aurc_discrete_all_prefix_mean'], b['aurc_discrete_all_prefix_mean']
        text.append(f"|{task}|{a['complete_support']}|{fmt(av)}|{fmt(bv)}|{fmt(av-bv) if av is not None and bv is not None else 'null'}|")
    text += ['', '比较固定同一个workflow最终答案，只改变排序信号；Noul置信度=max(p,1-p)、Choice=所选标签概率、Score=max概率。仅在两信号及风险完整同支持上评价；coverage采用ceil(n×目标比例)，并列按SHA256(selective-v1|unit_id)。selective.csv列出.5/.7/.8/.9/1实际覆盖与风险；AURC为全部非空前缀风险的算术均值，仅点值。充分性与答案同请求独立求值，不能把abstained字段解释成实际拒答。', '', '## 成本与执行偏差', '']
    for r in data['cost_totals']:
        text.append(f"- {r['arm']}：{r['attempts']} attempts；input已知{r['input_tokens_known_sum']}、缺失{r['input_tokens_missing']}；output已知{r['output_tokens_known_sum']}、缺失{r['output_tokens_missing']}；累计请求秒{r['latency_known_seconds']:.1f}。")
    text += [f"- review触发/完成均9691/10021（{9691/10021:.2%}）；总70208 attempts，69817 ok，381 unknown，10 failed。", '- cost.csv按arm/step/status计入所有失败与未知尝试；缺失usage不当作0。并行请求延迟之和不是wall time，未知token未估算为金额。', '- probe并发4；bulk从32提高到128；执行期间放宽Choice两位概率和.99/1.01及selected gap≤.01，属于相对冻结严格合同的偏差。', '', '## 时间、验证与解释范围', '',
             f"- 时间表范围：{json.dumps(data['time_scope'], ensure_ascii=False)}。time_points/contrasts只分析这个子集，原gold始终保留。不能把438开发样本/161等时病例解释成全2088已审计。",
             '- 全部点值用独立AUC分组公式或math.fsum双算；gold/accepted选项/临床等级语义用原V.features核对；人工fixture覆盖ties、unknownsum、scoreindex、acceptedchoice、nopairmissing。2000次区间已运行，但未全部独立重放。',
             '- 主基线为本轮direct/guided_single，未用旧成绩替代同日对照。历史探索与时间子集不构成独立外部验证。',
             '- 观察项更多不等于观察更准确；没有医生独立标注，不能将一致性当质量。指标改善不保证CVPR录用。', '', '## 复跑', '',
             '`PYTHONPATH= /usr/local/conda/bin/python -I -S -B scripts/score_jev_unified_full_v1.py --output runs/jev-unified-workflow-results-v1/analysis-rerun-NEW`', '',
             '输出目录必须尚不存在。脚本只加载本地可信site-packages/src及原冻结加载器，不执行ZIP代码；manifest记录消费文件/成员hash、环境和输出hash，整包/raw hash留给独立审计。']
    with (out / 'REPORT_ZH.md').open('x') as f:
        f.write('\n'.join(text) + '\n')


if __name__ == '__main__':
    main()
