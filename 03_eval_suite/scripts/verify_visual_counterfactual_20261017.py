#!/usr/bin/env python3
"""E1–E3独立复核：ROC积分、原始概率、全部配对CI与预算；无模型调用。"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
WORK = ROOT / 'runs/visual-counterfactual-20261017-v1'
OUT = WORK / 'analysis-v1'
sys.path.insert(0, '/usr/local/conda/lib/python3.10/site-packages')
import numpy as np


def require(condition, code):
    if not condition:
        raise ValueError(code)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def equal(a, b, code):
    if a is None or b is None:
        require(a is b, code)
    else:
        require(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), code)


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unique(values, key):
    answer = {}
    for value in values:
        identity = key(value)
        require(identity not in answer, 'duplicate_identity')
        answer[identity] = value
    return answer


def auc(y, p, weights=None):
    """从阈值ROC作梯形积分，不调用producer的rank/tie实现。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    pos, neg = np.dot(w, y), np.dot(w, 1 - y)
    if pos <= 0 or neg <= 0:
        return None
    order = np.argsort(-p, kind='stable')
    ends = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    tpr = np.r_[0., np.cumsum(w[order] * y[order])[ends] / pos]
    fpr = np.r_[0., np.cumsum(w[order] * (1 - y[order]))[ends] / neg]
    return float(np.trapz(tpr, fpr))


def direct(y, original, changed, clusters, seed, replicates=2000):
    y, a, b = np.asarray(y, float), np.asarray(original, float), np.asarray(changed, float)
    first, second = auc(y, a), auc(y, b)
    flip = ((a >= .5) != (b >= .5)).astype(float)
    ac, bc = np.where(a >= .5, a, 1 - a), np.where(b >= .5, b, 1 - b)
    vectors = {'flip_rate': flip, 'delta_chosen_confidence': bc - ac,
               'delta_event_probability': b - a, 'mean_absolute_probability_shift': np.abs(b - a)}
    point = {name: float(v.sum() / len(v)) if len(v) else None for name, v in vectors.items()}
    point.update(original_auroc=first, counterfactual_auroc=second,
                 delta_auroc=None if first is None or second is None else second - first,
                 original_chosen_confidence=float(ac.mean()) if len(a) else None,
                 counterfactual_chosen_confidence=float(bc.mean()) if len(b) else None,
                 original_event_probability=float(a.mean()) if len(a) else None,
                 counterfactual_event_probability=float(b.mean()) if len(b) else None,
                 positive_to_negative=int(sum((a >= .5) & (b < .5))),
                 negative_to_positive=int(sum((a < .5) & (b >= .5))))
    names = sorted(set(clusters))
    codes = np.asarray([names.index(cluster) for cluster in clusters], dtype=int)
    samples = {name: [] for name in ('delta_auroc', *vectors)}
    k = len(names)
    if k >= 2:
        rng = np.random.default_rng(seed)
        for offset in range(0, replicates, 25):
            for draw in rng.multinomial(k, np.repeat(1. / k, k), size=min(25, replicates - offset)):
                w = draw[codes]
                left, right = auc(y, a, w), auc(y, b, w)
                if left is not None and right is not None:
                    samples['delta_auroc'].append(right - left)
                for name, vector in vectors.items():
                    samples[name].append(float(np.sum(w * vector) / np.sum(w)))
    intervals = {}
    for name, values in samples.items():
        bounds = np.quantile(values, [.025, .975], method='linear').tolist() if values else [None, None]
        intervals[name] = {'lower': bounds[0], 'upper': bounds[1], 'valid_replicates': len(values),
                           'undefined_replicates': replicates - len(values) if k >= 2 else 0,
                           'replicates': replicates if k >= 2 else 0}
    return point, intervals


def verify(expected_manifest):
    review = OUT / 'independent_review'
    require(not review.exists(), 'independent_review_already_exists')
    require(digest(OUT / 'analysis_manifest.json') == expected_manifest, 'analysis_anchor_mismatch')
    manifest = json.loads((OUT / 'analysis_manifest.json').read_bytes())
    require(manifest['status'] == 'completed' and manifest['groups'] == 96, 'analysis_not_completed')
    for name, pin in manifest['files'].items():
        require(Path(name).name == name and digest(OUT / name) == pin['sha256'] and (OUT / name).stat().st_size == pin['size_bytes'], 'analysis_file_changed')
    config = json.loads((OUT / 'analysis_config.json').read_bytes())
    require(config['replicates'] == 2000 and config['seed'] == 20261012 and config['batch'] == 25, 'analysis_method_changed')
    require(digest(ROOT / 'scripts/analyze_visual_counterfactual_20261017.py') == config['code_sha256']
            and digest(ROOT / 'tests/test_analyze_visual_counterfactual_20261017.py') == config['test_sha256'], 'analysis_code_changed')
    export = ROOT / config['api_export']
    require(export.parent == WORK / 'api' and digest(export / 'export_manifest.json') == config['expected_api_export_sha256'], 'api_export_anchor_mismatch')
    ep = json.loads((export / 'export_manifest.json').read_bytes())
    for name, pin in ep['files'].items():
        require(Path(name).name == name and digest(export / name) == pin['sha256'], 'api_prediction_file_changed')
    require(digest(WORK / 'inputs_manifest.json') == ep['inputs_manifest_sha256'] == config['inputs_manifest_sha256'], 'input_anchor_mismatch')
    inputs = json.loads((WORK / 'inputs_manifest.json').read_bytes())
    for name in ('local_mapping.restricted.jsonl', 'pairing.restricted.jsonl', 'pairing_plan.restricted.json'):
        require(digest(WORK / name) == inputs['files'][name]['sha256'], 'frozen_mapping_or_pairing_changed')
    mapping = unique(rows(WORK / 'local_mapping.restricted.jsonl'), lambda r: r['unit_id'])
    predictions = unique(rows(export / 'predictions.restricted.jsonl'), lambda r: (r['tag'], r['experiment'], r['unit_id']))
    paired = rows(WORK / 'pairing.restricted.jsonl')
    require(len(mapping) == 5691 and len(paired) == 3794 and len(predictions) == 22764, 'input_or_prediction_count_mismatch')
    for r in paired:
        a, b = r['target'], r['donor']
        require(r['experiment'] in ('E2', 'E3') and a['task'] == b['task'] and a['gold_label'] != b['gold_label']
                and a['cluster'] != b['cluster'] and a['subject'] != b['subject'], 'donor_constraint_failed')
        m = mapping[r['unit_id']]
        require(m['donor'] == b and all(m[k] == a[k] for k in a), 'pairing_mapping_disagrees')
    oldpath = ROOT / 'scripts/analyze_visual_gain_20261017.py'
    require(digest(oldpath) == '921744bc188e38730207ce41e6b9428d0d1183853bd6afdd56ef82013d9caebb', 'baseline_loader_changed')
    spec = importlib.util.spec_from_file_location('_independent_cf_baseline', oldpath)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    pins, tasks, arms, source = baseline.load_inputs()
    pairs, _ = baseline.select_pairs(arms, source)
    originals = {model: image for model, image, _ in pairs}
    result = json.loads((OUT / 'paired_metrics.json').read_bytes())
    tags = {'gpt': 'GPT', 'gemini': 'Gemini', 'deepseek': 'DeepSeek', 'glm': 'GLM'}
    task_names = {'cxr_atelectasis', 'cxr_cardiomegaly', 'cxr_consolidation', 'cxr_edema', 'cxr_lung_opacity',
                  'cxr_pleural_effusion', 'cxr_pneumothorax', 'cxr_support_devices'}
    keys = unique(result, lambda r: (r['tag'], r['experiment'], r['task']))
    require(set(keys) == {(tag, c, task) for tag in tags for c in ('E1', 'E2', 'E3') for task in task_names}, 'analysis_group_closure_invalid')
    total_intervals = 0
    for index, r in enumerate(result):
        require(r['model'] == tags[r['tag']], 'model_identity_changed')
        original = originals[r['model']]
        records = tasks[('mm', r['task'])]
        local = {m['item_id']: m for m in mapping.values() if m['experiment'] == r['experiment'] and m['task'] == r['task']}
        require(set(local) == set(records), 'recipient_selection_changed')
        changed = {item: predictions[(r['tag'], r['experiment'], m['unit_id'])] for item, m in local.items()}
        ids = sorted(set(records) & original.selected & set(original.predictions) & set(changed))
        require(r['selected'] == len(records) and r['common_valid'] == len(ids)
                and r['original_valid'] == len(set(records) & set(original.predictions))
                and r['counterfactual_valid'] == len(changed) and r['original_arm'] == original.spec['arm_id']
                and r['support_sha256'] == hashlib.sha256(encode(ids)).hexdigest(), 'paired_support_or_baseline_changed')
        y, a, b, clusters = [], [], [], []
        for item in ids:
            gold = records[item]['gold']
            truth = int(gold['label']) if gold.get('label') is not None else int(gold['probability'] >= .5)
            m, p = local[item], changed[item]
            require(truth == m['gold_label'] and records[item]['cluster'] == m['cluster']
                    and p['input_sha256'] == m['api_input_sha256'], 'gold_patient_or_input_mapping_changed')
            y.append(truth); a.append(original.predictions[item]['probability']); b.append(p['prediction']['probability']); clusters.append(m['cluster'])
        seed_label = json.dumps(('visual-counterfactual-P0', r['tag'], r['experiment'], r['task']), ensure_ascii=False, separators=(',', ':'))
        seed = (20261012 + int(hashlib.sha256(seed_label.encode()).hexdigest()[:16], 16)) % 2 ** 63
        require(r['seed'] == seed and r['patient_clusters'] == len(set(clusters)), 'seed_or_cluster_count_changed')
        point, intervals = direct(y, a, b, clusters, seed)
        for name, value in point.items():
            equal(r[name], value, 'point_replay_disagrees_' + name)
        require(set(r['intervals']) == set(intervals), 'interval_name_mismatch')
        for name, interval in intervals.items():
            for field, value in interval.items():
                equal(r['intervals'][name][field], value, 'interval_replay_disagrees_' + name + '_' + field)
            total_intervals += 1
        print(json.dumps({'phase': 'independent_replay', 'groups_done': index + 1, 'groups_total': 96}), flush=True)
    # 已结束的只读账本：独立检查预约顺序、六次预算与首有效后的零请求。
    status = json.loads((WORK / 'api/status.json').read_bytes())
    require(not status['running'] and status['phase'] == 'completed', 'api_controller_not_completed')
    db = sqlite3.connect('file:' + str(WORK / 'api/ledger.sqlite3') + '?mode=ro', uri=True)
    try:
        require(db.execute('PRAGMA quick_check').fetchone()[0] == 'ok', 'ledger_corrupt')
        reservations = db.execute('SELECT unit_id,attempt_no,id FROM reservations ORDER BY unit_id,attempt_no').fetchall()
        attempts = {rid: json.loads(record) for rid, record in db.execute('SELECT reservation_id,record_json FROM attempts')}
        require(len(reservations) == len(attempts) == status['reservations'], 'ledger_closure_invalid')
        used, successful = Counter(), set()
        for unit, ordinal, rid in reservations:
            used[unit] += 1
            require(unit not in successful and ordinal == used[unit] <= 6, 'budget_or_post_after_success')
            if attempts[rid]['prediction'] is not None:
                successful.add(unit)
        require(len(successful) == len(predictions) == 22764, 'ledger_success_count_mismatch')
        for p in predictions.values():
            require(attempts[p['reservation_id']]['prediction'] == p['prediction'], 'export_not_first_valid_attempt')
    finally:
        db.close()
    pins.recheck()
    require(digest(OUT / 'analysis_manifest.json') == expected_manifest, 'analysis_changed_during_review')
    review.mkdir(mode=0o700)
    receipt = {'status': 'completed', 'verified': True, 'groups_replayed': len(result), 'intervals_replayed': total_intervals,
               'bootstrap_replicates_per_group': 2000, 'auroc_formula': 'independent threshold ROC trapezoidal integral',
               'support_reconstructed': True, 'all_patient_constraints_checked': len(paired),
               'budget_and_first_valid_checked': len(reservations), 'raw_scope': 'producer full raw reparse/hash audit anchored in export verification; independent replay uses exported immutable original probabilities and SQL attempts',
               'analysis_manifest_sha256': expected_manifest, 'verifier_sha256': digest(__file__),
               'test_sha256': digest(ROOT / 'tests/test_analyze_visual_counterfactual_20261017.py'),
               'jev': 'pending external results, no imputation', 'network_requests': 0}
    target = review / 'verification.json'
    with target.open('xb') as stream:
        os.chmod(target, 0o600); stream.write(encode(receipt)); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-analysis-manifest-sha256')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'status': 'dry_run', 'network_requests': 0})); return
    require(sys.flags.isolated and sys.flags.no_site and os.environ.get('PYTHONPATH') == '', 'isolated_runtime_required')
    verify(args.expected_analysis_manifest_sha256)


if __name__ == '__main__':
    main()
