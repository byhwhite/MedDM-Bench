#!/usr/bin/env python3
"""E0独立复核：直接公式、冻结支持及60个AUROC与10个新增ECE区间。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SITE = '/usr/local/conda/lib/python3.10/site-packages'
sys.path.insert(0, SITE)
import numpy as np

OUT = ROOT / 'runs/visual-gain-analysis-20261017-v1'
SEED = 20261012
METRICS = {
    'noul': ('accuracy', 'auroc', 'binary_brier', 'event_ece_10bins',
             'top_label_ece_10bins', 'logloss', 'auprc'),
    'choice': ('accuracy', 'primary_accuracy', 'multiclass_brier',
               'selected_label_ece_10bins', 'logloss'),
    'score': ('mae', 'modal_accuracy', 'rmse', 'raw_scalar_mae'),
}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def require(condition, code):
    if not condition:
        raise ValueError(code)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def equal(actual, expected, code, tol=1e-9):
    if actual is None or expected is None:
        require(actual is expected, code)
    else:
        require(math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, abs_tol=tol, rel_tol=tol), code)


def ece(confidence, truth, weights=None):
    p, y = np.asarray(confidence, float), np.asarray(truth, float)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    if not len(w) or not w.sum():
        return None
    total = 0.
    for index in range(10):
        mask = (p >= index / 10) & ((p < (index + 1) / 10) if index < 9 else (p <= 1))
        total += abs(float(np.dot(w[mask], p[mask] - y[mask])))
    return total / w.sum()


def auc(y, p, weights=None):
    """按阈值构造ROC并作梯形积分；ties共享一个阈值。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    positives, negatives = np.dot(w, y), np.dot(w, 1 - y)
    if positives <= 0 or negatives <= 0:
        return None
    order = np.argsort(-p, kind='stable')
    ends = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    tpr = np.r_[0., np.cumsum(w[order] * y[order])[ends] / positives]
    fpr = np.r_[0., np.cumsum(w[order] * (1 - y[order]))[ends] / negatives]
    return float(np.trapz(tpr, fpr))


def average_precision(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not y.sum():
        return None
    order = np.argsort(-p, kind='stable')
    ends = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    tp = np.cumsum(y[order])[ends]
    precision = tp / (ends + 1)
    return float(np.dot(np.diff(np.r_[0., tp]) / y.sum(), precision))


def direct_metrics(records, predictions, ids):
    kind = next(iter(records.values()))['primitive']
    if not ids:
        return dict.fromkeys(METRICS[kind])
    if kind == 'noul':
        y = np.asarray([int(records[i]['gold']['label']) if records[i]['gold'].get('label') is not None
                        else int(records[i]['gold']['probability'] >= .5) for i in ids])
        p = np.asarray([predictions[i]['probability'] for i in ids])
        correct = (p >= .5) == y
        return {'accuracy': float(correct.mean()), 'auroc': auc(y, p),
                'binary_brier': float(np.mean((p - y) ** 2)),
                'event_ece_10bins': ece(p, y),
                'top_label_ece_10bins': ece(np.where(p >= .5, p, 1 - p), correct),
                'logloss': float(np.mean(-np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-15, 1 - 1e-15)))),
                'auprc': average_precision(y, p)}
    if kind == 'choice':
        accuracy, primary, brier, losses, confidence, correctness = [], [], [], [], [], []
        for i in ids:
            g, r = records[i]['gold'], predictions[i]
            chosen = r['option_id']
            accuracy.append(chosen in [g['option_id'], *g.get('acceptable_option_ids', [])])
            primary.append(chosen == g['option_id'])
            p = r.get('probabilities') or {}
            if p:
                brier.append(sum((value - int(option == g['option_id'])) ** 2 for option, value in p.items()))
                losses.append(-math.log(min(1 - 1e-15, max(1e-15, p[g['option_id']]))))
                confidence.append(p[chosen])
                correctness.append(chosen == g['option_id'])
        return {'accuracy': float(np.mean(accuracy)), 'primary_accuracy': float(np.mean(primary)),
                'multiclass_brier': float(np.mean(brier)) if brier else None,
                'selected_label_ece_10bins': ece(confidence, correctness),
                'logloss': float(np.mean(losses)) if losses else None}
    absolute, squared, modal, raw = [], [], [], []
    for i in ids:
        y, r = records[i]['gold']['value'], predictions[i]
        raw.append(abs(r['score'] - y))
        p = r.get('probabilities') or {}
        if p:
            mass = math.fsum(p.values())
            expectation = math.fsum(float(k) * v for k, v in p.items()) / mass
            absolute.append(abs(expectation - y))
            squared.append((expectation - y) ** 2)
            mode = min(float(k) for k, v in p.items() if v == max(p.values()))
            modal.append(mode == y)
    return {'mae': float(np.mean(absolute)) if absolute else None,
            'rmse': math.sqrt(float(np.mean(squared))) if squared else None,
            'modal_accuracy': float(np.mean(modal)) if modal else None,
            'raw_scalar_mae': float(np.mean(raw))}


def seed_for(row, source_row=None):
    if row['ci_origin'] == 'reused_source_pair':
        if 'family' not in source_row:
            label = source_row['contrast_id'] + '/' + row['task'] + '/' + row['metric']
        else:
            label = json.dumps(('paired', 'mm', row['left_arm'], row['right_arm'], row['task'], None,
                                row['metric']), ensure_ascii=False, separators=(',', ':'))
    else:
        label = json.dumps(('visual-gain-E0', row['left_arm'], row['right_arm'], row['task'], row['metric']),
                           ensure_ascii=False, separators=(',', ':'))
    seed = (SEED + int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)) % 2 ** 63
    if row['ci_origin'] != 'reused_source_pair':
        require(row['new_ci_seed'] == seed, 'new_seed_mismatch')
    return seed


def replay(y, left, right, clusters, metric, seed, replicates=2000):
    """独立逐题加权公式；不调用producer或既有bootstrap核。"""
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    n = len(set(clusters))
    rng = np.random.default_rng(seed)
    values = []
    for offset in range(0, replicates, 25):
        draws = rng.multinomial(n, np.full(n, 1 / n), size=min(25, replicates - offset))
        for counts in draws:
            w = counts[codes]
            if metric == 'auroc':
                a, b = auc(y, left, w), auc(y, right, w)
            elif metric == 'event_ece_10bins':
                a, b = ece(left, y, w), ece(right, y, w)
            else:
                raise ValueError('unsupported_replay_metric')
            if a is not None and b is not None:
                values.append(a - b)
    bounds = np.quantile(values, [.025, .975], method='linear') if values else [None, None]
    return bounds, len(values)


def verify(expected_sha):
    require(sys.flags.isolated and sys.flags.no_site and os.environ.get('PYTHONPATH') == '',
            'isolated_runtime_required')
    manifest_path = OUT / 'analysis_manifest.json'
    require(digest(manifest_path) == expected_sha, 'producer_manifest_anchor_mismatch')
    manifest = json.loads(manifest_path.read_bytes())
    for name, pin in manifest['files'].items():
        path = ROOT / name
        require(path.is_relative_to(OUT) and not path.is_symlink() and digest(path) == pin['sha256']
                and path.stat().st_size == pin['bytes'], 'producer_file_pin_mismatch')
    config = json.loads((OUT / 'analysis_config.json').read_bytes())
    rows = json.loads((OUT / 'visual_gain.json').read_bytes())
    coverage = json.loads((OUT / 'coverage.json').read_bytes())
    producer = module('visual_gain_data_loader_only', ROOT / 'scripts/analyze_visual_gain_20261017.py')
    # 只复用冻结数据载入，不使用producer的选臂、指标、区间或报告函数。
    pins, tasks, arms, source = producer.load_inputs()
    source_pairs = {(r['left_arm'], r['right_arm'], r['task'], r['metric']): r
                    for r in source['paired_rows'] if r['scope'] == 'mm'}
    by_model = {}
    for a in arms.values():
        s = a.spec
        if s['scope'] == 'mm' and s['reader'] is None and s['partial'] is False and s['parse_policy'] != 'rounding_supplemental':
            if s['condition'] in ('text', 'text_image'):
                require((s['model'], s['condition']) not in by_model, 'ambiguous_arm')
                by_model[(s['model'], s['condition'])] = a
    models = {m for m, c in by_model if (m, 'text_image') in by_model and (m, 'text') in by_model}
    require(models == {'JEV-1.14', 'GPT', 'Gemini', 'DeepSeek', 'GLM'}, 'actual_model_set_mismatch')
    mm = {task: r for (scope, task), r in tasks.items() if scope == 'mm'}
    require(len(mm) == 14, 'task_count_mismatch')
    lookup = {(r['model'], r['task'], r['metric']): r for r in rows}
    require(len(lookup) == len(rows), 'duplicate_metric_row')
    expected_keys = {(m, t, k) for m in models for t, r in mm.items()
                     for k in METRICS[next(iter(r.values()))['primitive']]}
    require(set(lookup) == expected_keys, 'metric_row_closure_mismatch')
    cov = {(r['model'], r['task']): r for r in coverage}
    require(len(cov) == len(coverage) == 70, 'coverage_row_closure_mismatch')
    # 事先限定：全部60个AUROC；每模型ED危重、肺不张各一个新增事件ECE（共10）。
    chosen = {key for key in expected_keys if key[2] == 'auroc' or
              (key[2] == 'event_ece_10bins' and key[1] in ('ed_critical', 'cxr_atelectasis'))}
    require(len(chosen) == 70, 'ci_selection_count_mismatch')
    plan = {'source_manifest_sha256': expected_sha, 'ci_replays': 70,
            'ci_scope': 'all 60 AUROC; event ECE on ed_critical and cxr_atelectasis for all five models',
            'all_point_rows': len(rows), 'replicates': 2000, 'network_requests': 0,
            'code_sha256': digest(__file__), 'test_sha256': digest(ROOT / 'tests/test_verify_visual_gain_20261017.py')}
    with (OUT / 'independent_verification_config.json').open('xb') as stream:
        stream.write(encode(plan))
    count, reused_count, ci_count = 0, 0, 0
    for model in sorted(models):
        a, b = by_model[(model, 'text_image')], by_model[(model, 'text')]
        for task, records in sorted(mm.items()):
            kind = next(iter(records.values()))['primitive']
            selected = sorted(set(records) & a.selected & b.selected)
            valid = sorted(set(selected) & a.predictions.keys() & b.predictions.keys())
            available = [i for i in valid if kind == 'noul' or
                         (a.predictions[i].get('probabilities') and b.predictions[i].get('probabilities'))]
            cr = cov[(model, task)]
            for field, value in (('common_selected', len(selected)), ('common_valid', len(valid)),
                                 ('common_available', len(available)),
                                 ('valid_patient_clusters', len({records[i]['cluster'] for i in valid})),
                                 ('available_patient_clusters', len({records[i]['cluster'] for i in available}))):
                require(cr[field] == value, 'coverage_denominator_mismatch')
            for metric in METRICS[kind]:
                row = lookup[(model, task, metric)]
                probability = (kind == 'choice' and metric not in ('accuracy', 'primary_accuracy')) or (kind == 'score' and metric != 'raw_scalar_mae')
                ids = available if probability else valid
                clusters = [records[i]['cluster'] for i in ids]
                n_clusters = len(set(clusters))
                require(row['left_arm'] == a.spec['arm_id'] and row['right_arm'] == b.spec['arm_id'], 'arm_direction_mismatch')
                require(row['primitive'] == kind and row['metric_common_valid'] == len(ids)
                        and row['cluster_count'] == n_clusters, 'metric_denominator_mismatch')
                require(row['metric_support_sha256'] == hashlib.sha256(encode(ids)).hexdigest(), 'support_fingerprint_mismatch')
                va = direct_metrics(records, a.predictions, ids)[metric]
                vb = direct_metrics(records, b.predictions, ids)[metric]
                delta = None if va is None or vb is None else va - vb
                equal(row['text_image_estimate'], va, 'image_point_mismatch')
                equal(row['text_estimate'], vb, 'text_point_mismatch')
                equal(row['estimate'], delta, 'paired_delta_mismatch')
                require(row['paired'] and row['replicates'] == 2000 and row['quantile_method'] == 'linear'
                        and row['valid_replicates'] + row['undefined_replicates'] == 2000,
                        'interval_structure_mismatch')
                source_row = source_pairs.get((row['left_arm'], row['right_arm'], task, metric))
                if row['ci_origin'] == 'reused_source_pair':
                    require(source_row is not None, 'reused_source_row_missing')
                    require(row['source_paired_row_sha256'] == hashlib.sha256(encode(source_row)).hexdigest(), 'source_row_fingerprint_mismatch')
                    for field in producer.INTERVAL_FIELDS:
                        require(row[field] == source_row[field], 'reused_interval_changed')
                    reused_count += 1
                if (model, task, metric) in chosen:
                    y = [int(records[i]['gold']['label']) if records[i]['gold'].get('label') is not None
                         else int(records[i]['gold']['probability'] >= .5) for i in ids]
                    pa = [a.predictions[i]['probability'] for i in ids]
                    pb = [b.predictions[i]['probability'] for i in ids]
                    bounds, defined = replay(y, pa, pb, clusters, metric, seed_for(row, source_row))
                    equal(row['lower'], bounds[0], 'independent_ci_lower_mismatch')
                    equal(row['upper'], bounds[1], 'independent_ci_upper_mismatch')
                    require(row['valid_replicates'] == defined, 'ci_valid_replicates_mismatch')
                    ci_count += 1
                count += 1
    with (OUT / 'visual_gain.csv').open(newline='', encoding='utf-8') as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == len(rows), 'csv_row_count_mismatch')
    for row, csv_row in zip(rows, csv_rows):
        for name in ('text_image_estimate', 'text_estimate', 'estimate', 'lower', 'upper'):
            equal(None if csv_row[name] == '' else float(csv_row[name]), row[name], 'csv_numeric_mismatch')
    pins.recheck()
    require(digest(manifest_path) == expected_sha and digest(__file__) == plan['code_sha256'], 'verification_inputs_changed')
    result = {**plan, 'status': 'verified', 'metric_rows_checked': count,
              'point_values_checked': 3 * count, 'coverage_rows_checked': len(coverage),
              'reused_intervals_exactly_preserved': reused_count, 'intervals_independently_replayed': ci_count,
              'csv_numeric_values_checked': 5 * count, 'restricted_records_copied': 0,
              'old_results_modified': False, 'limitations': 'Other CI endpoints structurally checked, not independently replayed.'}
    with (OUT / 'independent_verification.json').open('xb') as stream:
        stream.write(encode(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-manifest-sha256')
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({'executed': False, 'ci_replays': 70, 'real_inputs_read': False}))
        return 0
    require(args.expected_manifest_sha256 is not None, 'expected_manifest_required')
    print(json.dumps(verify(args.expected_manifest_sha256), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
