#!/usr/bin/env python3
"""E0: frozen same-model text_image minus text; offline, new run only.

Default prints the method without reading real inputs. --execute reuses matching
2000-draw primary CIs and uses the existing bootstrap kernel for missing CIs.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SITE = '/usr/local/conda/lib/python3.10/site-packages'
SOURCE = 'runs/all-model-analysis-20261016-public-strict-v2'
SOURCE_SHA = '97a89de2bf8d236725dbe8564feff8042e9209debf71e6683042965f1219b5a2'
OLD = 'runs/all-model-result-integration-20261015-v1'
OLD_SHA = '8528c0dbd21e130cfeac03cecf2260fa9ac8dd1965af119287d3fdf7861ae7c0'
LEGACY = 'runs/medical-result-analysis-20261012-ted63ltg/analysis_manifest.json'
LEGACY_SHA = '62669ff3db606ff773a4571d09e056f197209756af7e6e1a91f499cb55e891d1'
OUT = 'runs/visual-gain-analysis-20261017-v1'
VERSION = 'visual-gain-analysis-20261017-v1'
EXPECTED_MODELS = ('JEV-1.14', 'GPT', 'Gemini', 'DeepSeek', 'GLM')
SEED = 20261012
METRICS = {
    'noul': ('accuracy', 'auroc', 'binary_brier', 'event_ece_10bins',
             'top_label_ece_10bins', 'logloss', 'auprc'),
    'choice': ('accuracy', 'primary_accuracy', 'multiclass_brier',
               'selected_label_ece_10bins', 'logloss'),
    'score': ('mae', 'modal_accuracy', 'rmse', 'raw_scalar_mae'),
}
HIGHER = frozenset(('accuracy', 'primary_accuracy', 'modal_accuracy', 'auroc', 'auprc'))
INTERVAL_FIELDS = ('estimate', 'lower', 'upper', 'valid_replicates', 'undefined_replicates',
                   'replicates', 'cluster_count', 'method', 'quantile_method', 'confidence',
                   'pointwise_descriptive', 'paired', 'undefined_reason')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


V = module('visual_gain_frozen_loader', ROOT / 'scripts/verify_all_medical_points_20261016.py')


def method():
    return {'version': VERSION, 'source_manifest': SOURCE + '/analysis_manifest.json',
            'source_manifest_sha256': SOURCE_SHA, 'direction': 'text_image minus text',
            'scope': 'mm; frozen main_model_order; reader=null; nonpartial; nonsupplemental; both actual arms',
            'expected_model_labels_not_substitutions': list(EXPECTED_MODELS),
            'expected_model_count': 5, 'expected_task_count': 14,
            'metrics_by_native_primitive': METRICS,
            'support': 'per-model pair common selected / valid; probability metrics use both-arm available intersection; not all-model common support',
            'score_support': 'expectation MAE/RMSE and min-level-tie modal accuracy on common distributions; raw_scalar_mae on common valid',
            'choice_support': 'accepted accuracy on common valid; primary accuracy also common valid; Brier/logloss/selected-label ECE on common probabilities, primary gold only',
            'binary': 'probability>=0.5; Brier=mean((p-y)^2), not doubled; AUROC only noul; tie half-credit',
            'ece': 'existing 10 equal-width bins, boundary to right; last bin includes 1; no recalibration',
            'bootstrap': 'patient cluster multinomial; same draw for both arms; 95% pointwise percentile; numpy linear quantile',
            'replicates': 2000, 'seed_base': SEED,
            'new_seed_parts': ['visual-gain-E0', 'left_arm', 'right_arm', 'task', 'metric'],
            'reuse': 'preserve complete existing interval values only after frozen arm identity, deterministic support, point, denominator and CI-method checks; source row hash and exact source rows exported',
            'undefined': 'no stable CI below 2 clusters; single-class AUROC null; no redraw of undefined replicates',
            'inference': 'descriptive same-model condition comparison, not clinical causal effect; no multiplicity-adjusted winner, equivalence, cross-task total or model ranking',
            'network_requests': 0}


def stable_seed(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return (SEED + int(hashlib.sha256(raw.encode()).hexdigest()[:16], 16)) % 2 ** 63


def kernel():
    for path in (SITE, str(ROOT / 'src')):
        if path not in sys.path:
            sys.path.insert(0, path)
    value = importlib.import_module('jev2llm_benchmark.analysis.bootstrap')
    V.require(Path(value.__file__).resolve() == ROOT / 'src/jev2llm_benchmark/analysis/bootstrap.py',
              'untrusted_bootstrap_module')
    return value


def load_inputs():
    # Same independent Pins/load_frozen/load_predictions chain as error-calibration
    # load_inputs; no calibration, capabilities, repair inputs or raw responses.
    pins = V.Pins(ROOT)
    pins.manifest(SOURCE + '/analysis_manifest.json', SOURCE_SHA)
    pins.manifest(OLD + '/integration_manifest.json', OLD_SHA)
    pins.manifest(LEGACY, LEGACY_SHA)
    previous = pins.read(OLD + '/results.json')
    source = pins.read(SOURCE + '/results.json')
    baseline = pins.read(V.BASE)
    V.load_legacy_source_pins(pins, baseline)
    tasks, registry, public = V.load_frozen(pins)
    arms = V.load_predictions(pins, registry, public,
                             V.unique(previous['coverage_rows'], lambda r: r['arm_id']),
                             V.unique(baseline['coverage_rows'], lambda r: r['arm_id']))
    return pins, tasks, arms, source


def select_pairs(arms, source):
    coverage = V.unique(source['coverage_rows'], lambda r: r['arm_id'])
    frozen = V.unique(source['config']['arm_specs'], lambda r: r['arm_id'])
    order = source['config']['main_model_order']
    V.require(len(order) == len(set(order)), 'duplicate_main_model')
    candidates = {}
    for aid, row in coverage.items():
        if (row['scope'] == 'mm' and row['model'] in order and row['reader'] is None
                and row['partial'] is False and row['parse_policy'] != 'rounding_supplemental'
                and row['condition'] in ('text', 'text_image')):
            key = (row['model'], row['condition'])
            V.require(key not in candidates, 'ambiguous_main_arm')
            V.exact({k: row[k] for k in V.SPEC}, frozen[aid], 'frozen_spec_mismatch')
            V.exact(arms[aid].spec, frozen[aid], 'loaded_spec_mismatch')
            candidates[key] = arms[aid]
    pairs = [(model, candidates[(model, 'text_image')], candidates[(model, 'text')])
             for model in order if all((model, condition) in candidates for condition in ('text', 'text_image'))]
    V.require(len(pairs) == 5, 'actual_complete_main_model_count_not_five')
    unavailable = [{'model': model, 'missing_conditions': [c for c in ('text', 'text_image')
                    if (model, c) not in candidates]} for model in order
                   if not all((model, c) in candidates for c in ('text', 'text_image'))]
    return pairs, unavailable


def probability_metric(kind, metric):
    return ((kind == 'choice' and metric not in ('accuracy', 'primary_accuracy'))
            or (kind == 'score' and metric != 'raw_scalar_mae'))


def support(records, left, right):
    kinds = {r['primitive'] for r in records.values()}
    V.require(len(kinds) == 1, 'task_primitive_not_unique')
    kind = next(iter(kinds))
    selected = sorted(set(records) & left.selected & right.selected)
    valid = sorted(set(selected) & set(left.predictions) & set(right.predictions))
    available = [i for i in valid if kind == 'noul' or
                 (left.predictions[i].get('probabilities') and right.predictions[i].get('probabilities'))]
    return kind, selected, valid, available


def coverage_row(model, task, records, left, right):
    kind, selected, valid, available = support(records, left, right)
    def count(ids):
        return len({records[i]['cluster'] for i in ids})
    own = {}
    for label, arm in (('text_image', left), ('text', right)):
        selected_arm = sorted(set(records) & arm.selected)
        valid_arm = sorted(set(selected_arm) & set(arm.predictions))
        available_arm = [i for i in valid_arm if kind == 'noul' or arm.predictions[i].get('probabilities')]
        own[label] = {'selected': len(selected_arm), 'valid': len(valid_arm), 'available': len(available_arm),
                      'selected_patient_clusters': count(selected_arm), 'valid_patient_clusters': count(valid_arm),
                      'available_patient_clusters': count(available_arm)}
    return {'model': model, 'task': task, 'primitive': kind,
            'left_arm': left.spec['arm_id'], 'right_arm': right.spec['arm_id'],
            'common_selected': len(selected), 'common_valid': len(valid), 'common_available': len(available),
            'selected_patient_clusters': count(selected), 'valid_patient_clusters': count(valid),
            'available_patient_clusters': count(available), 'own': own,
            'support_sha256': {name: V.anonymous(ids) for name, ids in
                               (('selected', selected), ('valid', valid), ('available', available))}}


def metric_kwargs(records, predictions, observations, ids, metric):
    """Thin arrays for the existing PreparedMetrics; never invent probabilities."""
    kind = next(iter(records.values()))['primitive']
    if metric in ('accuracy', 'primary_accuracy', 'modal_accuracy') and kind != 'noul':
        field = {'accuracy': 'correct', 'primary_accuracy': 'primary', 'modal_accuracy': 'modal'}[metric]
        return {'kind': 'binary', 'truth': [1] * len(ids),
                'prediction': [observations[i][field] for i in ids]}, 'accuracy'
    if kind == 'noul':
        return {'kind': 'binary', 'truth': [observations[i]['y'] for i in ids],
                'prediction': [observations[i]['p'] for i in ids]}, metric
    if kind == 'choice':
        options = sorted({k for r in records.values() for k in r['options']})
        codes = {k: j for j, k in enumerate(options)}
        # reshape is required for an empty probability support.
        np = importlib.import_module('numpy')
        return {'kind': 'choice', 'truth': [codes[observations[i]['y']] for i in ids],
                'prediction': [codes[predictions[i]['option_id']] for i in ids],
                'probabilities': np.asarray([[predictions[i]['probabilities'].get(k, 0.) for k in options]
                                              for i in ids], dtype=float).reshape(len(ids), len(options))}, metric
    y = [observations[i]['y'] for i in ids]
    if metric == 'raw_scalar_mae':
        return {'kind': 'score', 'truth': y, 'prediction': [observations[i]['scalar'] for i in ids]}, 'mae'
    expectation = []
    for i in ids:
        values = [(float(k), float(v)) for k, v in predictions[i]['probabilities'].items()]
        expectation.append(sum(level * p for level, p in values) / sum(p for _, p in values))
    return {'kind': 'score', 'truth': y, 'prediction': expectation}, metric


def matching_interval(row, identity, counts, estimate):
    if row is None:
        return None, 'source_pair_missing'
    for key, value in {**identity, **counts}.items():
        if row.get(key) != value:
            return None, 'source_identity_or_support_mismatch'
    try:
        V.equal(row.get('estimate'), estimate, 'source_pair_point_mismatch')
    except V.VerificationError:
        return None, 'source_pair_point_mismatch'
    if not (row.get('replicates') == 2000 and row.get('paired') is True
            and row.get('pointwise_descriptive') is True and row.get('confidence') == .95
            and row.get('quantile_method') == 'linear'
            and row.get('method') in ('cluster_percentile', 'paired patient/source-cluster bootstrap, pointwise 95% percentile')
            and set(INTERVAL_FIELDS) <= row.keys()):
        return None, 'source_ci_method_mismatch'
    if (row['valid_replicates'] + row['undefined_replicates'] != 2000
            or not 0 <= row['valid_replicates'] <= 2000):
        return None, 'source_ci_replicates_mismatch'
    if estimate is None or counts['cluster_count'] < 2:
        if row['lower'] is not None or row['upper'] is not None:
            return None, 'source_undefined_ci_has_bounds'
    elif not (row['valid_replicates'] > 0 and isinstance(row['lower'], (int, float))
              and isinstance(row['upper'], (int, float)) and math.isfinite(row['lower'])
              and math.isfinite(row['upper']) and row['lower'] <= row['upper']):
        return None, 'source_ci_bounds_invalid'
    return {key: copy.deepcopy(row[key]) for key in INTERVAL_FIELDS}, None


def interval(left, right, clusters, name, seed, replicates=2000):
    B = kernel()
    a, b = B.PreparedMetrics(**left).summary(metrics=[name])[name], B.PreparedMetrics(**right).summary(metrics=[name])[name]
    estimate = None if a is None or b is None else a - b
    k = len(set(clusters))
    if k >= 2:
        return B.resample_intervals(left, clusters, [name], seed=seed, replicates=replicates, paired_inputs=right)[name]
    return {'estimate': estimate, 'lower': None, 'upper': None, 'valid_replicates': 0,
            'undefined_replicates': 0, 'replicates': 0, 'cluster_count': k, 'method': 'no_ci',
            'quantile_method': 'linear', 'confidence': .95, 'pointwise_descriptive': True,
            'paired': True, 'undefined_reason': 'fewer_than_two_clusters'}


def direction_label(row):
    lo, hi = row['lower'], row['upper']
    if lo is None or hi is None:
        return 'undefined'
    if lo <= 0 <= hi:
        return 'includes_zero'
    improvement = lo > 0 if row['higher_is_better'] else hi < 0
    return 'improvement' if improvement else 'deterioration'


def analyze_pair(model, task, records, left, right, source_pairs, observations):
    B = kernel()
    kind, selected, valid, available = support(records, left, right)
    a, b = observations[left.spec['arm_id']], observations[right.spec['arm_id']]
    rows, reused = [], []
    for metric in METRICS[kind]:
        ids = available if probability_metric(kind, metric) else valid
        kwargs_a, name = metric_kwargs(records, left.predictions, a, ids, metric)
        kwargs_b, other_name = metric_kwargs(records, right.predictions, b, ids, metric)
        V.require(name == other_name and kwargs_a['truth'] == kwargs_b['truth'], 'paired_truth_mismatch')
        point_a = B.PreparedMetrics(**kwargs_a).summary(metrics=[name])[name]
        point_b = B.PreparedMetrics(**kwargs_b).summary(metrics=[name])[name]
        estimate = None if point_a is None or point_b is None else point_a - point_b
        # Every point is also checked against the existing independent primitive formulas.
        for obs, value in ((a, point_a), (b, point_b)):
            V.equal(value, V.summarize(records, obs, ids)['point'][metric], 'paired_metric_formula_mismatch')
        identity = {'scope': 'mm', 'left_arm': left.spec['arm_id'], 'right_arm': right.spec['arm_id'],
                    'task': task, 'metric': metric}
        counts = {'common_selected': len(selected), 'common_valid': len(valid),
                  'metric_common_valid': len(ids), 'cluster_count': len({records[i]['cluster'] for i in ids})}
        source_row = source_pairs.get(V.pair_key(identity))
        ci, reason = matching_interval(source_row, identity, counts, estimate)
        seed = None
        if ci is None:
            seed = stable_seed('visual-gain-E0', identity['left_arm'], identity['right_arm'], task, metric)
            ci = interval(kwargs_a, kwargs_b, [records[i]['cluster'] for i in ids], name, seed)
        else:
            reused.append(copy.deepcopy(source_row))
        row = {**identity, **counts, **ci, 'model': model, 'primitive': kind,
               'common_available': len(available), 'text_image_estimate': point_a, 'text_estimate': point_b,
               'higher_is_better': metric in HIGHER, 'small_sample': len(ids) < 30 or counts['cluster_count'] < 30,
               'ci_origin': 'reused_source_pair' if reason is None else 'existing_kernel_new_ci',
               'reuse_rejection_reason': reason, 'new_ci_seed': seed,
               'source_paired_row_sha256': V.anonymous(source_row) if reason is None else None,
               'metric_support_sha256': V.anonymous(ids),
               'positive_count': sum(a[i]['y'] for i in ids) if kind == 'noul' else None,
               'negative_count': sum(1 - a[i]['y'] for i in ids) if kind == 'noul' else None}
        row['ci_direction'] = direction_label(row)
        rows.append(row)
    return rows, reused


def write(path, value):
    with path.open('xb') as stream:
        stream.write(V.encode(value))


def write_rows(out, name, rows):
    write(out / (name + '.json'), rows)
    columns = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    with (out / (name + '.csv')).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)


def summary_rows(rows, models):
    output = []
    for model in models:
        for metric in sorted({r['metric'] for r in rows}):
            selected = [r for r in rows if r['model'] == model and r['metric'] == metric]
            for domain in ('all_applicable_tasks', 'cxr', 'non_cxr'):
                subset = [r for r in selected if domain == 'all_applicable_tasks' or
                          r['task'].startswith('cxr_') == (domain == 'cxr')]
                if subset:
                    output.append({'model': model, 'metric': metric, 'domain': domain, 'task_count': len(subset),
                                   **{label: sum(r['ci_direction'] == label for r in subset)
                                      for label in ('improvement', 'deterioration', 'includes_zero', 'undefined')}})
    return output


def report(config, coverage, rows, summaries):
    models = config['actual_models']
    def value(row):
        if row['estimate'] is None:
            return 'NA'
        bounds = 'NA' if row['lower'] is None else f"{row['lower']:+.4f},{row['upper']:+.4f}"
        return f"{row['estimate']:+.4f} [{bounds}]"
    lines = ['# E0：加入图像的配对增益（客观初步结论）', '',
             '- 来源 strict-v2 manifest SHA256：`' + SOURCE_SHA + '`。',
             '- 实际完整主臂模型：' + '、'.join(models) + '；保留原arm_id、parse_policy与来源路径，无造臂。',
             '- 核实14任务：8个胸片二元任务、4个临床风险二元任务、ed_disposition（choice）、ed_acuity（score）。仅12个二元任务报告ΔAUROC。',
             '- 所有Δ均为 text_image−text。accuracy/AUROC/AUPRC/modal accuracy正值较好；Brier/ECE/logloss/MAE/RMSE负值较好。',
             '- 每模型各自两臂配对共同valid；概率指标另取共同available。不是五模型全共同支持，不据此做跨模型公平排名。缺失未插补。逐行selected/valid/available与patient clusters见coverage和visual_gain。',
             f"- 输出{len(rows)}个指标差，复用{sum(r['ci_origin'] == 'reused_source_pair' for r in rows)}个已核身份/方向/支持/点估计的旧2000次CI；其余用原bootstrap核薄算2000次。配置先于评分与重采样冻结。", '']
    if not config['actual_models_match_expected_set']:
        lines += ['**注意：实际5模型与预期名单不同，已按原spec保留实际身份；未替补不存在的臂。**', '']
    lines += ['## ΔAUROC：全部适用任务与95%患者cluster CI', '',
              '|任务|' + '|'.join(models) + '|', '|---|' + '|'.join(['---'] * len(models)) + '|']
    lookup = {(r['model'], r['task'], r['metric']): r for r in rows}
    for task in sorted({r['task'] for r in rows if r['metric'] == 'auroc'}):
        lines.append('|' + task + '|' + '|'.join(value(lookup[(m, task, 'auroc')]) for m in models) + '|')
    lines += ['', '## 区间方向：不跨任务取总分，不作多重校正后的优势宣称', '',
              '下表为各指标适用任务中，95% pointwise CI完全偏向改善/恶化/包含0的任务个数；不是模型排名。', '',
              '|模型|指标|适用任务|改善|恶化|含0|未定义|', '|---|---|---|---|---|---|---|']
    for r in summaries:
        if r['domain'] == 'all_applicable_tasks' and r['metric'] in ('auroc', 'accuracy', 'binary_brier', 'event_ece_10bins', 'top_label_ece_10bins'):
            lines.append('|' + '|'.join(str(r[k]) for k in ('model', 'metric', 'task_count', 'improvement', 'deterioration', 'includes_zero', 'undefined')) + '|')
    lines += ['', '## 非二元任务（不计算AUROC）', '', '|模型|任务|指标|Δ [95%CI]|', '|---|---|---|---|']
    for r in rows:
        if r['primitive'] != 'noul':
            lines.append(f"|{r['model']}|{r['task']}|{r['metric']}|{value(r)}|")
    lines += ['', '## E0结论与边界', '']
    for model in models:
        parts = []
        for metric, domain, label in (('auroc', 'cxr', '胸片AUROC'),
                                     ('auroc', 'non_cxr', '临床风险AUROC'),
                                     ('event_ece_10bins', 'all_applicable_tasks', '二元事件ECE')):
            r = next(r for r in summaries if (r['model'], r['metric'], r['domain']) == (model, metric, domain))
            parts.append(f"{label}{r['task_count']}任务中改善{r['improvement']}、恶化{r['deterioration']}、含0 {r['includes_zero']}")
        cov = [r for r in coverage if r['model'] == model]
        parts.append(f"两臂共同valid合计{sum(r['common_valid'] for r in cov)}/{sum(r['common_selected'] for r in cov)}题（非独立患者数）")
        lines.append('- ' + model + '：' + '；'.join(parts) + '。')
    lines += [
              '- 加图的收益按任务、模型与指标分别读取上表；不能把胸片收益外推为所有临床风险任务或校准都改善。AUROC改善也不等于accuracy或ECE改善。',
              '- 这些是固定已有预测的同模型条件差，非患者接受图像检查的因果效应；95%区间为逐点描述性，未作多重比较校正，不把含0解读为等效。',
              '- 患者cluster重采样保留每个患者全部入选题，两臂共用抽样权重；不同任务不合成独立患者总样本。<30有效样本/cluster标small_sample，<2cluster无稳定CI，单类AUROC为空。',
              '- ECE沿用十等宽箱；choice的accepted accuracy与primary-gold概率评分分开；score使用原等级分布期望与最小等级tie-break，不将原生任务强行二元化。',
              '- 仅离线消费冻结投影与清单，网络/API/GPU请求0；不访问key、repair ledger或raw，不更改旧结果/报告/脚本。不在本任务内启动独立复核。',
              '- 完整逐指标两臂同支持点估计、差值、CI、分母、CI复用出处见visual_gain.json/CSV；配置与全部实际消费input pins、代码SHA见analysis_config.json及analysis_manifest.json。', '']
    return '\n'.join(lines)


def execute(args):
    out = ROOT / args.out
    V.require(out == ROOT / OUT and not out.exists() and not out.is_symlink(), 'new_default_run_required_no_overwrite')
    V.require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, 'isolated_no_site_no_bytecode_required')
    V.require(os.environ.get('PYTHONPATH') == '' and all(os.environ.get(k) == '1' for k in
              ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')),
              'empty_pythonpath_and_single_blas_threads_required')
    pins, tasks, arms, source = load_inputs()
    pairs, unavailable = select_pairs(arms, source)
    mm_tasks = {task: records for (scope, task), records in tasks.items() if scope == 'mm'}
    V.require(len(mm_tasks) == 14, 'actual_mm_task_count_not_fourteen')
    for _, left, right in pairs:
        frozen_ids = {i for records in mm_tasks.values() for i in records}
        V.require(left.selected == right.selected == frozen_ids, 'main_arm_frozen_selected_mismatch')
        pins.check(left.spec['source_predictions'])
        pins.check(right.spec['source_predictions'])
    coverage = [coverage_row(model, task, records, left, right) for model, left, right in pairs
                for task, records in sorted(mm_tasks.items())]
    scripts = ('scripts/analyze_visual_gain_20261017.py', 'tests/test_analyze_visual_gain_20261017.py',
               'scripts/verify_all_medical_points_20261016.py')
    config = {**method(), 'created_utc': datetime.now(timezone.utc).isoformat(),
              'actual_models': [p[0] for p in pairs],
              'actual_models_match_expected_set': {p[0] for p in pairs} == set(EXPECTED_MODELS),
              'unavailable_main_models': unavailable,
              'actual_arm_specs': [copy.deepcopy(a.spec) for _, left, right in pairs for a in (left, right)],
              'native_tasks': {task: next(iter(records.values()))['primitive'] for task, records in sorted(mm_tasks.items())},
              'planned_pair_support': coverage, 'input_pins': dict(pins.observed),
              'code_sha256': {name: V.sha(ROOT / name) for name in scripts},
              'runtime': {'executable': sys.executable, 'python': sys.version, 'trusted_site': SITE,
                          'trusted_src': str(ROOT / 'src'), 'isolated': True, 'no_site': True,
                          'bytecode_writes': False, 'blas_threads': 1}}
    out.mkdir(mode=0o700)
    write(out / 'analysis_config.json', config)
    def progress(stage):
        with (out / 'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'stage': stage, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    progress('config_frozen_before_scoring')
    source_metrics = V.unique(source['metric_rows'], lambda r: (r['arm_id'], r['task']))
    source_pairs = V.unique(source['paired_rows'], V.pair_key)
    output, reused = [], []
    for model, left, right in pairs:
        for task, records in sorted(mm_tasks.items()):
            observations = {}
            for arm in (left, right):
                aid = arm.spec['arm_id']
                observations[aid] = {i: V.features(record, arm.predictions[i]) for i, record in records.items()
                                     if i in arm.predictions}
                actual = V.summarize(records, observations[aid])
                prior = source_metrics[(aid, task)]
                for field in ('primitive', 'selected_count', 'valid_count', 'missing_count', 'metric_available', 'cluster_count', 'point'):
                    V.equal(actual[field], prior[field], 'frozen_source_metric_mismatch')
            rows, old_rows = analyze_pair(model, task, records, left, right, source_pairs, observations)
            output.extend(rows)
            reused.extend(old_rows)
            progress(model + '_' + task + '_completed')
    summaries = summary_rows(output, config['actual_models'])
    write_rows(out, 'coverage', coverage)
    write_rows(out, 'visual_gain', output)
    write_rows(out, 'direction_summary', summaries)
    write(out / 'reused_source_paired.json', reused)
    with (out / 'REPORT_ZH.md').open('x', encoding='utf-8') as stream:
        stream.write(report(config, coverage, output, summaries))
    pins.recheck()
    V.exact(config['input_pins'], pins.observed, 'post_freeze_input_set_changed')
    for name, digest in config['code_sha256'].items():
        V.require(V.sha(ROOT / name) == digest, 'analysis_code_changed')
    progress('completed')
    files = {p.relative_to(ROOT).as_posix(): {'sha256': V.sha(p), 'bytes': p.stat().st_size}
             for p in out.iterdir() if p.is_file()}
    manifest = {'version': VERSION, 'files': files, 'input_pins': dict(pins.observed),
                'source_manifest_sha256': SOURCE_SHA, 'code_sha256': config['code_sha256'],
                'rows': len(output), 'model_task_pairs': len(coverage), 'reused_ci_rows': len(reused),
                'new_ci_rows': len(output) - len(reused), 'configuration_frozen_before_scoring': True,
                'old_files_modified': False, 'network_requests': 0, 'independent_verification_performed': False}
    write(out / 'analysis_manifest.json', manifest)
    return {'completed': True, 'out': str(out), 'actual_models': config['actual_models'],
            **{k: manifest[k] for k in ('rows', 'model_task_pairs', 'reused_ci_rows', 'new_ci_rows', 'network_requests')},
            'manifest_sha256': V.sha(out / 'analysis_manifest.json')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--out', type=Path, default=Path(OUT))
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({'executed': False, 'real_inputs_read': False, 'method': method()}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(execute(args), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
