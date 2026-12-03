#!/usr/bin/env python3
"""困难公开题错误分层与MM风险交叉拟合校准；默认仅打印预设，不读真实数据。"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SITE = '/usr/local/conda/lib/python3.10/site-packages'
if SITE not in sys.path:
    sys.path.insert(0, SITE)
import numpy as np

MODELS = ('JEV', 'JEV-1.14', 'Microsoft decision-1', 'GPT', 'Gemini', 'DeepSeek', 'GLM')
TASKS = ('ed_critical', 'ed_return_72h', 'inp_death', 'inp_icu_after_24h')
PUBLIC_TASKS = ('medxpertqa_text', 'diagnosisarena')
SOURCE = 'runs/all-model-analysis-20261016-public-strict-v2'
SOURCE_SHA = '97a89de2bf8d236725dbe8564feff8042e9209debf71e6683042965f1219b5a2'
OLD = 'runs/all-model-result-integration-20261015-v1'
OLD_SHA = '8528c0dbd21e130cfeac03cecf2260fa9ac8dd1965af119287d3fdf7861ae7c0'
LEGACY_MANIFEST = 'runs/medical-result-analysis-20261012-ted63ltg/analysis_manifest.json'
LEGACY_SHA = '62669ff3db606ff773a4571d09e056f197209756af7e6e1a91f499cb55e891d1'
SEED = 20261012


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


V = module('error_calibration_independent_formulas', ROOT / 'scripts/verify_all_medical_points_20261016.py')


def method():
    return {'version': 'offline-error-calibration-20261017-v1', 'models': list(MODELS),
            'risk_tasks': list(TASKS), 'condition': 'text', 'public_tasks': list(PUBLIC_TASKS),
            'public_support': '每配置JEV-1.14/GPT/Gemini共同valid；置信度另核概率可用分母',
            'public_groups': '仅冻结v2原生元数据；不看题干、不用LLM生成错误原因',
            'high_confidence_thresholds': [.8, .9], 'primary_high_confidence': .9,
            'confidence_bin_edges': [0, .5, .7, .8, .9, 1],
            'risk_support': '每任务七主模型text共同有效题；相同支持、折、bootstrap draws',
            'folds': 5, 'fold_assignment': '全体风险共同题患者cluster SHA256排序后round-robin；不使用label，跨任务同patient同fold',
            'calibrators': ['raw', 'platt', 'isotonic'],
            'platt': {'input': 'logit(clip(p,1e-6,1-1e-6))', 'C': 1.0, 'solver': 'lbfgs', 'max_iter': 2000, 'tol': 1e-10},
            'isotonic': {'increasing': True, 'out_of_bounds': 'clip'},
            'decision_threshold': .5, 'threshold_rule': 'p>=0.5',
            'target_prevalences': [.01, .05, .10, .20, .50],
            'prevalence_regimes': ['unadjusted', 'prior_adjusted'],
            'prevalence_assumption': '指定情景而非真实发生率估计；假设label shift，P(x|y)不变；odds校正仅用各训练fold先验',
            'prevalence_evaluation': '每bootstrap replicate内按正负类条件重加权到指定发生率',
            'replicates': 2000, 'seed_base': SEED, 'confidence': .95,
            'bootstrap': 'cluster multinomial，percentile，linear quantile；public source cluster，MM patient cluster',
            'calibration_ci_scope': '固定OOF预测/训练规则的cluster评价不确定性；不在bootstrap内重拟合，不包含完整校准训练不确定性',
            'multiplicity': 'pointwise descriptive；不选最佳方法、不跨任务总排名',
            'independent_verification_plan': '全部A点、全部B点及分母；独立PAVA和正则logistic目标复算全部280个fold拟合；重放A总体4个accuracy差CI、B全部84个Brier/28个Platt ECE/56个Brier差/28个pi=5%先验校正Platt Brier CI；其余CI结构核验',
            'source_manifest': SOURCE + '/analysis_manifest.json', 'source_manifest_sha256': SOURCE_SHA,
            'network_requests': 0}


def stable_seed(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return (SEED + int(hashlib.sha256(raw.encode()).hexdigest()[:16], 16)) % 2 ** 63


def write(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(V.encode(value))


def write_rows(directory, name, rows):
    write(directory / (name + '.json'), rows)
    flat = []
    for row in rows:
        result = {}
        for key, value in row.items():
            if key == 'point':
                result.update(value)
            elif key == 'ci':
                for metric, interval in value.items():
                    result.update({metric + '_' + k: v for k, v in interval.items()})
            else:
                result[key] = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
        flat.append(result)
    columns = sorted(set().union(*(r.keys() for r in flat))) if flat else []
    with (directory / (name + '.csv')).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)


def load_inputs():
    pins = V.Pins(ROOT)
    pins.manifest(SOURCE + '/analysis_manifest.json', SOURCE_SHA)
    pins.manifest(OLD + '/integration_manifest.json', OLD_SHA)
    pins.manifest(LEGACY_MANIFEST, LEGACY_SHA)
    previous = pins.read(OLD + '/results.json')
    result = pins.read(SOURCE + '/results.json')
    baseline = pins.read(V.BASE)
    V.load_legacy_source_pins(pins, baseline)
    tasks, registry, public = V.load_frozen(pins)
    arms = V.load_predictions(pins, registry, public,
                              V.unique(previous['coverage_rows'], lambda r: r['arm_id']),
                              V.unique(baseline['coverage_rows'], lambda r: r['arm_id']))
    coverage = V.unique(result['coverage_rows'], lambda r: r['arm_id'])
    for aid, arm in arms.items():
        spec = coverage[aid]
        if arm.spec['source_predictions'] != spec['source_predictions']:
            V.require(aid.startswith(('public-gpt-', 'public-gemini-', 'public-deepseek-', 'public-glm-'))
                      and spec['parse_policy'] == 'strict' and not spec['partial'], 'unexpected_strict_overlay')
            predictions = pins.read(spec['source_predictions'])
            V.require(set(arm.predictions) <= set(predictions) <= arm.selected, 'overlay_membership_changed')
            for item, response in arm.predictions.items():
                V.exact(predictions[item], response, 'old_strict_changed')
            arm.predictions = predictions
            arm.spec = {k: spec[k] for k in V.SPEC}
    pins.manifest(V.CAP_MANIFEST, V.CAP_MANIFEST_SHA)
    pins.add(V.CAP, V.CAP_SHA)
    payload = pins.read(V.CAP)
    groups = V.validate_groups(payload, tasks)
    return pins, tasks, public, arms, groups, result


def folds_for_clusters(clusters):
    unique = sorted(set(clusters), key=lambda c: (hashlib.sha256(V.encode(['patient-fold', SEED, c])).hexdigest(), c))
    return {cluster: index % 5 for index, cluster in enumerate(unique)}


def ratio_summary(numerators, denominators, clusters, seed, replicates=2000):
    names = list(numerators)
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    k = int(codes.max()) + 1 if len(codes) else 0
    num = np.stack([np.bincount(codes, weights=np.asarray(numerators[m], dtype=float), minlength=k) for m in names], axis=1)
    den = np.stack([np.bincount(codes, weights=np.asarray(denominators[m], dtype=float), minlength=k) for m in names], axis=1)
    def values(weights):
        a, b = weights @ num, weights @ den
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)
    point = values(np.ones((1, k)))[0]
    samples = []
    if k >= 2:
        rng = np.random.default_rng(seed)
        for offset in range(0, replicates, 25):
            samples.append(values(rng.multinomial(k, np.full(k, 1 / k), size=min(25, replicates - offset))))
    sample = np.concatenate(samples) if samples else np.empty((0, len(names)))
    output, intervals = {}, {}
    for j, name in enumerate(names):
        estimate = float(point[j]) if np.isfinite(point[j]) else None
        available = sample[:, j][np.isfinite(sample[:, j])]
        bounds = np.quantile(available, [.025, .975], method='linear') if len(available) else (None, None)
        output[name] = estimate
        intervals[name] = {'estimate': estimate, 'lower': None if bounds[0] is None else float(bounds[0]),
                           'upper': None if bounds[1] is None else float(bounds[1]),
                           'replicates': replicates if k >= 2 else 0, 'valid_replicates': len(available),
                           'cluster_count': k, 'method': 'cluster_percentile', 'quantile_method': 'linear'}
    return output, intervals


def error_row(records, left, right, clusters, identity, replicates=2000):
    n = len(records)
    correct_a = np.asarray([x['correct'] for x in left], dtype=bool)
    correct_b = np.asarray([x['correct'] for x in right], dtype=bool)
    wrong_a, wrong_b = ~correct_a, ~correct_b
    one = np.ones(n)
    numerator = {'jev_error_rate': wrong_a, 'other_error_rate': wrong_b,
                 'accuracy_delta_jev_minus_other': correct_a.astype(float) - correct_b,
                 'both_wrong_rate': wrong_a & wrong_b, 'jev_only_wrong_rate': wrong_a & ~wrong_b,
                 'other_only_wrong_rate': wrong_b & ~wrong_a,
                 'error_jaccard': wrong_a & wrong_b, 'other_correct_given_jev_wrong': wrong_a & correct_b}
    denominator = {m: one for m in numerator}
    denominator['error_jaccard'] = wrong_a | wrong_b
    denominator['other_correct_given_jev_wrong'] = wrong_a
    confidence = {}
    for label, values, wrong in (('jev', left, wrong_a), ('other', right, wrong_b)):
        available = np.asarray([x['available'] for x in values], dtype=bool)
        scores = np.asarray([x.get('confidence', 0) for x in values])
        errors = scores[wrong & available]
        confidence[label] = {'wrong_count': int(wrong.sum()), 'probability_available': int(available.sum()),
                             'wrong_probability_available': len(errors),
                             'wrong_confidence_q25_q50_q75_q90': np.quantile(errors, [.25, .5, .75, .9]).tolist() if len(errors) else None}
        for threshold in (.8, .9):
            high = (scores >= threshold) & available
            prefix = label + '_confidence_ge_' + str(threshold)
            numerator[prefix + '_wrong_rate'] = high & wrong
            denominator[prefix + '_wrong_rate'] = available
            numerator[prefix + '_error_given_high'] = high & wrong
            denominator[prefix + '_error_given_high'] = high
            numerator[prefix + '_high_given_wrong'] = high & wrong
            denominator[prefix + '_high_given_wrong'] = wrong & available
        for lo, hi in zip((0, .5, .7, .8, .9), (.5, .7, .8, .9, 1)):
            selected = available & (scores >= lo) & ((scores <= hi) if hi == 1 else (scores < hi))
            name = label + '_error_confidence_bin_' + str(lo) + '_' + str(hi)
            numerator[name], denominator[name] = selected & wrong, selected
    point, ci = ratio_summary(numerator, denominator, clusters, stable_seed('error-stratum', identity), replicates)
    return {**identity, 'n': n, 'cluster_count': len(set(clusters)), 'small_sample': n < 30 or len(set(clusters)) < 30,
            'jev_wrong': int(wrong_a.sum()), 'other_wrong': int(wrong_b.sum()),
            'both_wrong': int((wrong_a & wrong_b).sum()), 'jev_only_wrong': int((wrong_a & ~wrong_b).sum()),
            'other_only_wrong': int((wrong_b & ~wrong_a).sum()), 'both_correct': int((correct_a & correct_b).sum()),
            'confidence_summary': confidence, 'point': point, 'ci': ci}


def public_errors(tasks, public, arms, groups, replicates=2000):
    output, evidence, coverage = [], [], []
    for task in PUBLIC_TASKS:
        candidates = V.unique([a for a in arms.values() if a.spec['scope'] == 'public' and a.spec['dataset'] == task
                               and a.spec['model'] in ('JEV-1.14', 'GPT', 'Gemini') and not a.spec['partial']
                               and a.spec['parse_policy'] != 'rounding_supplemental'], lambda a: a.spec['model'])
        V.require(set(candidates) == {'JEV-1.14', 'GPT', 'Gemini'}, 'error_model_scope')
        ids = sorted(set.intersection(*(set(a.predictions) for a in candidates.values())))
        records = tasks[('public', task)]
        obs = {m: {i: V.features(records[i], a.predictions[i]) for i in ids} for m, a in candidates.items()}
        strata = [('all', 'all', 'all', ids)]
        for gid, group in sorted(groups.items()):
            if group['scope'] == 'public' and group['task'] == task and group['item_ids']:
                members = sorted(set(ids) & set(group['item_ids']))
                if members:
                    strata.append((gid, group['dimension'], group['value'], members))
        coverage.append({'task': task, 'selected': len(records), 'common_valid': len(ids),
                         'own_valid': {m: len(a.predictions) for m, a in candidates.items()},
                         'native_dimensions': sorted({s[1] for s in strata if s[1] != 'all'}),
                         'no_native_stratum': len(strata) == 1})
        for gid, dimension, value, members in strata:
            clusters = [json.dumps([public[task][i]['source'][k] for k in ('file', 'split', 'row_index')], separators=(',', ':')) for i in members]
            for other in ('GPT', 'Gemini'):
                identity = {'task': task, 'group_id': gid, 'dimension': dimension, 'value': value, 'left_model': 'JEV-1.14', 'right_model': other}
                output.append(error_row([records[i] for i in members], [obs['JEV-1.14'][i] for i in members],
                                        [obs[other][i] for i in members], clusters, identity, replicates))
        for i in ids:
            evidence.append({'task': task, 'item_sha256': V.anonymous(i),
                             'cluster': json.dumps([public[task][i]['source'][k] for k in ('file', 'split', 'row_index')], separators=(',', ':')),
                             'groups': [gid for gid, _, _, members in strata if i in members],
                             'models': {m: {'correct': obs[m][i]['correct'], 'available': obs[m][i]['available'], 'confidence': obs[m][i].get('confidence')} for m in candidates}})
    return output, evidence, coverage


def execute(args):
    out = ROOT / args.out
    V.require(out.resolve().parent == ROOT / 'runs' and not out.exists() and not out.is_symlink(), 'new_direct_run_required')
    pins, tasks, public, arms, groups, source = load_inputs()
    V.require(set(TASKS) <= {t for s, t in tasks if s == 'mm'}, 'risk_task_ids_unverified')
    risk = {}
    all_clusters = set()
    for task in TASKS:
        selected = V.unique([a for a in arms.values() if a.spec['scope'] == 'mm' and a.spec['condition'] == 'text'
                             and a.spec['reader'] is None and a.spec['model'] in MODELS and not a.spec['partial']
                             and a.spec['parse_policy'] != 'rounding_supplemental'], lambda a: a.spec['model'])
        V.require(set(selected) == set(MODELS), 'seven_text_models_required')
        records = tasks[('mm', task)]
        ids = sorted(set(records) & set.intersection(*(set(a.predictions) for a in selected.values())))
        obs = {m: {i: V.features(records[i], a.predictions[i]) for i in ids} for m, a in selected.items()}
        clusters = [records[i]['cluster'] for i in ids]
        V.require(all(x['available'] for values in obs.values() for x in values.values()), 'risk_probability_missing')
        risk[task] = (selected, records, ids, obs, clusters)
        all_clusters.update(clusters)
    fold_map = folds_for_clusters(all_clusters)
    out.mkdir(mode=0o700)
    scripts = ('scripts/analyze_error_calibration_20261017.py', 'scripts/risk_crossfit_calibration_20261017.py',
               'tests/test_analyze_error_calibration_20261017.py', 'tests/test_risk_crossfit_calibration_20261017.py')
    config = {**method(), 'created_utc': datetime.now(timezone.utc).isoformat(), 'input_pins': dict(pins.observed),
              'code_sha256': {name: V.sha(ROOT / name) for name in scripts},
              'fold_map_sha256': V.anonymous(fold_map), 'source_results_sha256': V.sha(ROOT / SOURCE / 'results.json')}
    write(out / 'analysis_config.json', config)
    status = out / 'progress.jsonl'
    def progress(stage):
        with status.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'stage': stage, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    progress('config_frozen')
    errors, error_evidence, public_coverage = public_errors(tasks, public, arms, groups)
    write_rows(out, 'public_errors', errors)
    write(out / 'public_evidence.restricted.json', error_evidence)
    write(out / 'public_coverage.json', public_coverage)
    progress('public_errors_completed')
    B = module('risk_crossfit_engine', ROOT / 'scripts/risk_crossfit_calibration_20261017.py')
    base, delta, sensitivity, fit_audit, oof, risk_coverage = [], [], [], [], [], []
    for task, (selected, records, ids, obs, clusters) in risk.items():
        folds = [fold_map[c] for c in clusters]
        y = [obs[MODELS[0]][i]['y'] for i in ids]
        raw = {m: [obs[m][i]['p'] for i in ids] for m in MODELS}
        computed = B.analyze_task(task, raw, y, clusters, folds, stable_seed('risk-crossfit', task), replicates=2000)
        base.extend(computed['base_rows'])
        delta.extend(computed['delta_rows'])
        sensitivity.extend(computed['sensitivity_rows'])
        fit_audit.append({'task': task, 'audit': computed['fit_audit']})
        risk_coverage.append({'task': task, 'selected': len(records), 'common_valid': len(ids), 'clusters': len(set(clusters)),
                              'own_valid': {m: sum(i in a.predictions for i in records) for m, a in selected.items()},
                              'fold_counts': {str(f): folds.count(f) for f in range(5)}})
        oof.append({'task': task, 'item_sha256': [V.anonymous(i) for i in ids], 'cluster_sha256': [V.anonymous(c) for c in clusters],
                    'folds': folds, 'y': y, 'models': computed['predictions']})
        progress('risk_' + task + '_completed')
    for name, rows in (('calibration', base), ('calibration_deltas', delta), ('prevalence_sensitivity', sensitivity)):
        write_rows(out, name, rows)
    write(out / 'fit_audit.json', fit_audit)
    write(out / 'risk_coverage.json', risk_coverage)
    write(out / 'oof_predictions.restricted.json', oof)
    pins.recheck()
    for name, digest in config['code_sha256'].items():
        V.require(V.sha(ROOT / name) == digest, 'analysis_code_changed')
    progress('completed')
    files = {p.relative_to(ROOT).as_posix(): {'sha256': V.sha(p), 'bytes': p.stat().st_size} for p in out.iterdir() if p.is_file()}
    write(out / 'analysis_manifest.json', {'version': config['version'], 'files': files, 'input_pins': dict(pins.observed),
                                          'code_sha256': config['code_sha256'], 'network_requests': 0, 'old_files_modified': False})
    return {'completed': True, 'out': str(out), 'public_error_rows': len(errors), 'base_rows': len(base),
            'paired_delta_rows': len(delta), 'sensitivity_rows': len(sensitivity), 'network_requests': 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/error-calibration-analysis-20261017-v1'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({'executed': False, 'real_inputs_read': False, 'method': method()}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(execute(args), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
