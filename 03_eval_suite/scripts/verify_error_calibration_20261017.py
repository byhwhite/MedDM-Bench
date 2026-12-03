#!/usr/bin/env python3
"""新离线研究的独立公式、PAVA/Platt复算与预声明CI重放。"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SITE = '/usr/local/conda/lib/python3.10/site-packages'
sys.path.insert(0, SITE)
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


V = module('error_calibration_verifier_formulas', ROOT / 'scripts/verify_all_medical_points_20261016.py')


def require(ok, code):
    V.require(ok, code)


def equal(actual, expected, code='independent_metric_mismatch', tol=1e-9):
    if expected is None:
        require(actual is None, code)
    else:
        require(actual is not None and abs(actual - expected) <= tol * max(1, abs(expected)), code)


def check_intervals(row, cluster_count):
    require(set(row['ci']) == set(row['point']), 'ci_metric_set_changed')
    for name, interval in row['ci'].items():
        equal(interval['estimate'], row['point'][name])
        require(interval['cluster_count'] == cluster_count and interval['replicates'] == 2000
                and 0 <= interval['valid_replicates'] <= 2000
                and interval['quantile_method'] == 'linear', 'ci_structure_changed')
        if interval['valid_replicates']:
            require(interval['lower'] is not None and interval['upper'] is not None
                    and math.isfinite(interval['lower']) and math.isfinite(interval['upper'])
                    and interval['lower'] <= interval['upper'], 'ci_bounds_invalid')
        else:
            require(interval['lower'] is None and interval['upper'] is None, 'undefined_ci_has_bounds')


def metrics(y, p, counts=None, prevalence=None):
    """独立逐题直接公式；不调用producer的cluster汇总和metric函数。"""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if counts is None else np.asarray(counts, dtype=float).copy()
    if prevalence is not None:
        positive, negative = math.fsum(w[y == 1]), math.fsum(w[y == 0])
        if not positive or not negative:
            return {name: None for name in ('binary_brier', 'event_ece_10bins', 'logloss', 'accuracy', 'sensitivity', 'specificity', 'ppv', 'npv', 'predicted_positive_rate')}
        w *= np.where(y == 1, prevalence / positive, (1 - prevalence) / negative)
    total = math.fsum(w)
    def average(values):
        return math.fsum(w * values) / total if total else None
    def fraction(mask, denominator):
        den = math.fsum(w[denominator])
        return math.fsum(w[mask]) / den if den else None
    pred = p >= .5
    ece = 0.
    for index in range(10):
        lo, hi = index / 10, (index + 1) / 10
        mask = (p >= lo) & ((p <= hi) if index == 9 else (p < hi))
        ece += abs(math.fsum(w[mask] * (y[mask] - p[mask])))
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {'binary_brier': average((p - y) ** 2), 'event_ece_10bins': ece / total if total else None,
            'logloss': average(-(y * np.log(q) + (1 - y) * np.log1p(-q))), 'accuracy': average(pred == y),
            'sensitivity': fraction(pred & (y == 1), y == 1), 'specificity': fraction(~pred & (y == 0), y == 0),
            'ppv': fraction(pred & (y == 1), pred), 'npv': fraction(~pred & (y == 0), ~pred),
            'predicted_positive_rate': average(pred)}


def prior_adjust(p, prior, target):
    p, prior = np.asarray(p), np.asarray(prior)
    numerator = p * target * (1 - prior)
    denominator = numerator + (1 - p) * (1 - target) * prior
    return np.where(prior == target, p, numerator / denominator)


def pava_predict(train_p, y, test_p):
    """以相同输入值先聚合，再独立pool-adjacent-violators；插值并截端点。"""
    x, inverse = np.unique(np.asarray(train_p, dtype=float), return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse, weights=y)
    blocks = []
    for i, (n, total) in enumerate(zip(sizes, sums)):
        blocks.append([i, i + 1, int(n), float(total)])
        while len(blocks) >= 2 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            a, b = blocks[-2:]
            blocks[-2:] = [[a[0], b[1], a[2] + b[2], a[3] + b[3]]]
    fitted = np.empty(len(x))
    for start, end, n, total in blocks:
        fitted[start:end] = total / n
    return np.interp(test_p, x, fitted, left=fitted[0], right=fitted[-1])


def platt_predict(train_p, y, test_p):
    q = np.clip(train_p, 1e-6, 1 - 1e-6)
    x = np.log(q) - np.log1p(-q)
    y = np.asarray(y)
    def objective(theta):
        z = theta[0] * x + theta[1]
        loss = np.logaddexp(0, z).sum() - np.dot(y, z) + .5 * theta[0] ** 2
        residual = expit(z) - y
        gradient = np.asarray([np.dot(residual, x) + theta[0], residual.sum()])
        return loss, gradient
    result = minimize(objective, np.zeros(2), jac=True, method='BFGS', options={'gtol': 1e-7, 'maxiter': 5000})
    require(np.max(np.abs(objective(result.x)[1])) < 1e-4, 'independent_platt_not_converged')
    q = np.clip(test_p, 1e-6, 1 - 1e-6)
    return expit(result.x[0] * (np.log(q) - np.log1p(-q)) + result.x[1])


def verify(args):
    out = ROOT / args.out
    pins = V.Pins(ROOT)
    manifest = pins.manifest(str(args.out / 'analysis_manifest.json'), args.manifest_sha256)
    for name in manifest['files']:
        pins.check(name)
    read = lambda name: pins.read(str(args.out / name))
    config = read('analysis_config.json')
    for name, digest in config['code_sha256'].items():
        require(V.sha(ROOT / name) == digest, 'producer_code_changed')
    require(config['replicates'] == 2000 and config['folds'] == 5 and config['condition'] == 'text', 'frozen_method_changed')
    A = module('offline_error_loader', ROOT / 'scripts/analyze_error_calibration_20261017.py')
    source_pins, tasks, public, arms, groups, _ = A.load_inputs()  # 唯一复用数据加载，不复用新分析/校准公式。
    ev = read('public_evidence.restricted.json')
    by_public = {}
    for item in ev:
        by_public.setdefault(item['task'], {})[item['item_sha256']] = item
    required_public = {}
    for task in config['public_tasks']:
        selected = {a.spec['model']: a for a in arms.values() if a.spec['scope'] == 'public' and a.spec['dataset'] == task
                    and a.spec['model'] in ('JEV-1.14', 'GPT', 'Gemini') and not a.spec['partial'] and a.spec['parse_policy'] != 'rounding_supplemental'}
        ids = sorted(set.intersection(*(set(a.predictions) for a in selected.values())))
        require(set(by_public[task]) == {V.anonymous(i) for i in ids}, 'public_support_changed')
        required_public[task] = {'all': set(ids)}
        for gid, group in groups.items():
            if group['scope'] == 'public' and group['task'] == task and set(group['item_ids']) & set(ids):
                required_public[task][gid] = set(group['item_ids']) & set(ids)
        for i in ids:
            row = by_public[task][V.anonymous(i)]
            expected_groups = sorted(gid for gid, members in required_public[task].items() if i in members)
            require(sorted(row['groups']) == expected_groups, 'public_group_membership_changed')
            for model, arm in selected.items():
                f = V.features(tasks[('public', task)][i], arm.predictions[i])
                V.exact(row['models'][model], {k: f.get(k) for k in ('correct', 'available', 'confidence')}, 'public_source_feature_changed')
            expected_cluster = json.dumps([public[task][i]['source'][k] for k in ('file', 'split', 'row_index')], separators=(',', ':'))
            require(row['cluster'] == expected_cluster, 'public_cluster_changed')
    errors = read('public_errors.json')
    expected_keys = {(task, gid, model) for task, gs in required_public.items() for gid in gs for model in ('GPT', 'Gemini')}
    require(len(errors) == len(expected_keys) and {(r['task'], r['group_id'], r['right_model']) for r in errors} == expected_keys, 'public_error_keys_changed')
    public_metrics = 0
    public_ci_replayed = 0
    for row in errors:
        items = [x for x in by_public[row['task']].values() if row['group_id'] in x['groups']]
        left = [x['models']['JEV-1.14'] for x in items]
        right = [x['models'][row['right_model']] for x in items]
        n = len(items)
        require(row['n'] == n and row['cluster_count'] == len({x['cluster'] for x in items}), 'public_denominator_changed')
        check_intervals(row, row['cluster_count'])
        if row['group_id'] != 'all':
            require(row['dimension'] == groups[row['group_id']]['dimension'] and row['value'] == groups[row['group_id']]['value'], 'public_group_label_changed')
        wa, wb = [not x['correct'] for x in left], [not x['correct'] for x in right]
        counts = {'jev_wrong': sum(wa), 'other_wrong': sum(wb), 'both_wrong': sum(a and b for a, b in zip(wa, wb)),
                  'jev_only_wrong': sum(a and not b for a, b in zip(wa, wb)), 'other_only_wrong': sum(not a and b for a, b in zip(wa, wb)),
                  'both_correct': sum(not a and not b for a, b in zip(wa, wb))}
        for name, value in counts.items():
            equal(row[name], value)
        point = {'jev_error_rate': sum(wa) / n, 'other_error_rate': sum(wb) / n,
                 'accuracy_delta_jev_minus_other': (sum(wb) - sum(wa)) / n,
                 'both_wrong_rate': counts['both_wrong'] / n, 'jev_only_wrong_rate': counts['jev_only_wrong'] / n,
                 'other_only_wrong_rate': counts['other_only_wrong'] / n,
                 'error_jaccard': counts['both_wrong'] / sum(a or b for a, b in zip(wa, wb)) if any(a or b for a, b in zip(wa, wb)) else None,
                 'other_correct_given_jev_wrong': counts['jev_only_wrong'] / sum(wa) if sum(wa) else None}
        for prefix, obs, wrong in (('jev', left, wa), ('other', right, wb)):
            available = [j for j, x in enumerate(obs) if x['available']]
            for threshold in (.8, .9):
                high = [j for j in available if obs[j]['confidence'] >= threshold]
                hw = sum(wrong[j] for j in high)
                name = prefix + '_confidence_ge_' + str(threshold)
                point[name + '_wrong_rate'] = hw / len(available) if available else None
                point[name + '_error_given_high'] = hw / len(high) if high else None
                wrong_available = sum(wrong[j] for j in available)
                point[name + '_high_given_wrong'] = hw / wrong_available if wrong_available else None
            for lo, hi in zip((0, .5, .7, .8, .9), (.5, .7, .8, .9, 1)):
                members = [j for j in available if obs[j]['confidence'] >= lo and (obs[j]['confidence'] <= hi if hi == 1 else obs[j]['confidence'] < hi)]
                point[prefix + '_error_confidence_bin_' + str(lo) + '_' + str(hi)] = sum(wrong[j] for j in members) / len(members) if members else None
            err_conf = sorted(obs[j]['confidence'] for j in available if wrong[j])
            summary = row['confidence_summary'][prefix]
            require(summary['wrong_count'] == sum(wrong) and summary['wrong_probability_available'] == len(err_conf) and summary['probability_available'] == len(available), 'confidence_summary_count_changed')
            q = np.quantile(err_conf, [.25, .5, .75, .9]).tolist() if err_conf else None
            V.equal(summary['wrong_confidence_q25_q50_q75_q90'], q, 'confidence_quantile_changed')
        require(row['point'].keys() == point.keys(), 'public_metric_schema_changed')
        for name, value in point.items():
            equal(row['point'][name], value)
            equal(row['ci'][name]['estimate'], value)
            public_metrics += 1
        if row['group_id'] == 'all':
            identity = {k: row[k] for k in ('task', 'group_id', 'dimension', 'value', 'left_model', 'right_model')}
            label = json.dumps(('error-stratum', identity), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            seed = (20261012 + int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)) % 2 ** 63
            clusters = [x['cluster'] for x in items]
            replay = source_interval([int(b) - int(a) for a, b in zip(wa, wb)], clusters, seed)
            for field in ('estimate', 'lower', 'upper'):
                equal(row['ci']['accuracy_delta_jev_minus_other'][field], replay[field])
            public_ci_replayed += 1
    oof = read('oof_predictions.restricted.json')
    require({r['task'] for r in oof} == set(config['risk_tasks']) and len(oof) == 4, 'risk_task_set_changed')
    risk_data, risk_clusters = {}, {}
    audits = V.unique(read('fit_audit.json'), lambda r: r['task'])
    require(set(audits) == set(config['risk_tasks']), 'fit_audit_tasks_changed')
    global_fold = {}
    fitting_checked = 0
    for task_row in oof:
        task = task_row['task']
        selected = {a.spec['model']: a for a in arms.values() if a.spec['scope'] == 'mm' and a.spec['condition'] == 'text' and a.spec['reader'] is None
                    and a.spec['model'] in config['models'] and not a.spec['partial'] and a.spec['parse_policy'] != 'rounding_supplemental'}
        records = tasks[('mm', task)]
        ids = sorted(set(records) & set.intersection(*(set(a.predictions) for a in selected.values())))
        require(task_row['item_sha256'] == [V.anonymous(i) for i in ids], 'risk_item_support_changed')
        risk_clusters[task] = [records[i]['cluster'] for i in ids]
        clusters = [V.anonymous(c) for c in risk_clusters[task]]
        require(task_row['cluster_sha256'] == clusters, 'risk_patient_clusters_changed')
        folds, y = np.asarray(task_row['folds']), np.asarray(task_row['y'])
        expected_y = [V.features(records[i], selected[config['models'][0]].predictions[i])['y'] for i in ids]
        require(y.tolist() == expected_y, 'risk_gold_projection_changed')
        for c, fold in zip(clusters, folds):
            require(c not in global_fold or global_fold[c] == int(fold), 'patient_leakage_across_folds')
            global_fold[c] = int(fold)
        require(set(folds) == set(range(5)), 'five_folds_required')
        require(set(task_row['models']) == set(config['models']) == set(audits[task]['audit']), 'seven_oof_models_required')
        for model, values in task_row['models'].items():
            audit = audits[task]['audit'][model]
            require(audit['n'] == len(y) and audit['cluster_count'] == len(set(clusters)) and audit['fold_count'] == 5
                    and audit['oof_n'] == len(y) and audit['all_items_once'], 'fit_audit_support_changed')
            fold_audits = V.unique(audit['folds'], lambda r: int(r['fold']))
            require(set(fold_audits) == set(range(5)), 'fit_audit_fold_set_changed')
            raw = np.asarray(values['raw'])
            require(raw.tolist() == [selected[model].predictions[i]['probability'] for i in ids], 'raw_probability_changed')
            for fold in range(5):
                train, test = folds != fold, folds == fold
                require(set(np.asarray(clusters)[train]).isdisjoint(set(np.asarray(clusters)[test])), 'fold_patient_leakage')
                prior = float(np.mean(y[train]))
                for prefix, mask in (('train', train), ('test', test)):
                    expected_counts = {'n': int(mask.sum()), 'clusters': len(set(np.asarray(clusters)[mask])),
                                       'positive': int(y[mask].sum()), 'negative': int(mask.sum() - y[mask].sum())}
                    for name, count in expected_counts.items():
                        require(fold_audits[fold][prefix + '_' + name] == count, 'fit_audit_count_changed')
                equal(fold_audits[fold]['train_prior'], prior)
                require(np.allclose(np.asarray(values['prior_train'])[test], prior, atol=1e-15, rtol=0), 'test_prior_used')
                independent_iso = pava_predict(raw[train], y[train], raw[test])
                independent_platt = platt_predict(raw[train], y[train], raw[test])
                require(np.allclose(independent_iso, np.asarray(values['isotonic'])[test], atol=1e-10, rtol=0), 'independent_isotonic_mismatch')
                require(np.allclose(independent_platt, np.asarray(values['platt'])[test], atol=2e-5, rtol=0), 'independent_platt_mismatch')
                fitting_checked += 2
        risk_data[task] = task_row
    # cluster折分由全局原patient身份独立重建，不信任OOF中给出的fold。
    original_clusters = {records[i]['cluster'] for task in config['risk_tasks'] for records in [tasks[('mm', task)]]
                         for i in records if V.anonymous(records[i]['cluster']) in global_fold}
    ordered = sorted(original_clusters, key=lambda c: (hashlib.sha256(V.encode(['patient-fold', 20261012, c])).hexdigest(), c))
    require({V.anonymous(c): j % 5 for j, c in enumerate(ordered)} == global_fold, 'global_fold_assignment_changed')
    base, deltas, sensitivity = read('calibration.json'), read('calibration_deltas.json'), read('prevalence_sensitivity.json')
    require(len(base) == 84 and len(deltas) == 56 and len(sensitivity) == 840, 'risk_row_count_changed')
    expected_base = {(t, m, method) for t in config['risk_tasks'] for m in config['models'] for method in ('raw', 'platt', 'isotonic')}
    require({(r['task'], r['model'], r['method']) for r in base} == expected_base, 'base_result_keys_changed')
    require({(r['task'], r['model'], r['method']) for r in deltas} == {k for k in expected_base if k[2] != 'raw'}, 'delta_result_keys_changed')
    expected_sensitivity = {(*k, pi, regime) for k in expected_base for pi in (.01, .05, .1, .2, .5) for regime in ('unadjusted', 'prior_adjusted')}
    require({(r['task'], r['model'], r['method'], r['target_prevalence'], r['regime']) for r in sensitivity} == expected_sensitivity, 'sensitivity_result_keys_changed')
    seen, metric_count, replayed = set(), 0, 0
    base_points = {}
    for row in base + sensitivity:
        scenario = row in sensitivity
        task, model, calibration = row['task'], row['model'], row['method']
        target, regime = (row['target_prevalence'], row['regime']) if scenario else (None, 'base')
        identity = (task, model, calibration, target, regime)
        require(identity not in seen, 'duplicate_risk_result')
        seen.add(identity)
        data = risk_data[task]
        y, clusters = data['y'], data['cluster_sha256']
        require(row['n'] == len(y) and row['clusters'] == len(set(clusters)), 'risk_denominator_changed')
        equal(row['prevalence'], target if scenario else float(np.mean(y)))
        check_intervals(row, len(set(clusters)))
        values = data['models'][model]
        p = np.asarray(values[calibration])
        if regime == 'prior_adjusted':
            p = prior_adjust(p, values['prior_train'], target)
        expected = metrics(y, p, prevalence=target)
        require(row['point'].keys() == expected.keys(), 'risk_metric_set_changed')
        for name, value in expected.items():
            equal(row['point'][name], value)
            equal(row['ci'][name]['estimate'], value)
            metric_count += 1
        if not scenario:
            base_points[(task, model, calibration)] = expected
        names = ['binary_brier'] if not scenario else ['binary_brier'] if calibration == 'platt' and regime == 'prior_adjusted' and target == .05 else []
        if not scenario and calibration == 'platt':
            names.append('event_ece_10bins')
        if names:
            raw_clusters = risk_clusters[task]
            seed = (20261012 + int(hashlib.sha256(json.dumps(('risk-crossfit', task), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:16], 16)) % 2 ** 63
            replays = replay_metrics(y, p, raw_clusters, seed, names, target)
            for name, interval in replays.items():
                for field in ('estimate', 'lower', 'upper', 'valid_replicates'):
                    equal(row['ci'][name][field], interval[field])
                replayed += 1
    for row in deltas:
        task, model, calibration = row['task'], row['model'], row['method']
        data = risk_data[task]
        check_intervals(row, len(set(data['cluster_sha256'])))
        require(row['n'] == len(data['y']) and row['reference_method'] == 'raw' and row['contrast'] == 'calibrated_minus_raw', 'paired_denominator_changed')
        for name, value in base_points[(task, model, calibration)].items():
            raw = base_points[(task, model, 'raw')][name]
            equal(row['point'][name], None if value is None or raw is None else value - raw)
            metric_count += 1
        records = tasks[('mm', task)]
        raw_clusters = risk_clusters[task]
        seed = (20261012 + int(hashlib.sha256(json.dumps(('risk-crossfit', task), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:16], 16)) % 2 ** 63
        replay = replay_metrics(data['y'], data['models'][model][calibration], raw_clusters, seed, ['binary_brier'],
                                right=data['models'][model]['raw'])['binary_brier']
        for field in ('estimate', 'lower', 'upper', 'valid_replicates'):
            equal(row['ci']['binary_brier'][field], replay[field])
        replayed += 1
    source_pins.recheck()
    pins.recheck()
    return {'status': 'verified', 'public_rows': len(errors), 'public_metric_values': public_metrics,
            'public_main_accuracy_delta_ci_replayed': public_ci_replayed, 'risk_rows': len(base) + len(deltas) + len(sensitivity),
            'risk_metric_values': metric_count, 'independent_calibrator_folds_checked': fitting_checked,
            'risk_intervals_independently_replayed': replayed, 'replicates': 2000,
            'ci_scope': 'public总体4个accuracy差；risk全部84个Brier、28个Platt ECE、56个Brier paired差和28个5%先验校正Platt Brier；其余区间仅结构/点核对',
            'code_sha256': V.sha(Path(__file__)), 'source_prior_sha256': args.manifest_sha256, 'network_requests': 0}


def source_interval(values, clusters, seed):
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    c = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    totals = np.bincount(codes, weights=values)
    sizes = np.bincount(codes)
    samples = []
    for offset in range(0, 2000, 25):
        for weights in rng.multinomial(c, np.full(c, 1 / c), size=25):
            samples.append(np.dot(weights, totals) / np.dot(weights, sizes))
    return {'estimate': float(np.mean(values)), 'lower': float(np.quantile(samples, .025)), 'upper': float(np.quantile(samples, .975))}


def replay_metrics(y, p, clusters, seed, names, prevalence=None, right=None):
    y, p = np.asarray(y), np.asarray(p)
    right = None if right is None else np.asarray(right)
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    c = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in names}
    for offset in range(0, 2000, 25):
        weights = rng.multinomial(c, np.full(c, 1 / c), size=25)[:, codes].astype(float)
        if prevalence is not None:
            npos, nneg = weights[:, y == 1].sum(axis=1), weights[:, y == 0].sum(axis=1)
            weights *= np.where(y[None, :] == 1, prevalence / npos[:, None], (1 - prevalence) / nneg[:, None])
        total = weights.sum(axis=1)
        def calculate(prob, name):
            if name == 'binary_brier':
                return (weights * (prob - y) ** 2).sum(axis=1) / total
            result = np.zeros(25)
            for index in range(10):
                mask = (prob >= index / 10) & ((prob <= 1) if index == 9 else (prob < (index + 1) / 10))
                result += abs((weights[:, mask] * (y[mask] - prob[mask])).sum(axis=1))
            return result / total
        for name in names:
            value = calculate(p, name)
            if right is not None:
                value -= calculate(right, name)
            samples[name].extend(value.tolist())
    point = metrics(y, p, prevalence=prevalence)
    other = metrics(y, right, prevalence=prevalence) if right is not None else None
    return {name: {'estimate': point[name] - other[name] if other else point[name],
                   'lower': float(np.quantile(samples[name], .025, method='linear')),
                   'upper': float(np.quantile(samples[name], .975, method='linear')), 'valid_replicates': 2000} for name in names}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args(argv)
    try:
        report = verify(args)
        if args.write_report:
            descriptor = os.open(ROOT / args.out / 'independent_verification.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(V.encode(report))
        print(V.encode(report).decode(), end='')
        return 0
    except Exception as exc:
        import traceback
        frames = [{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                  for frame in traceback.extract_tb(exc.__traceback__)]
        print(json.dumps({'status': 'failed', 'code': getattr(exc, 'code', type(exc).__name__), 'frames': frames}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
