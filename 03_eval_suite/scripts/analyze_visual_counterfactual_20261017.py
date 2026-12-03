#!/usr/bin/env python3
"""四API E1–E3对原text_image的配对分析；不调用模型、不改旧结果。"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
WORK = ROOT / 'runs/visual-counterfactual-20261017-v1'
OUT = WORK / 'analysis-v1'
for path in ('/usr/local/conda/lib/python3.10/site-packages', str(ROOT / 'src')):
    if path not in sys.path:
        sys.path.insert(0, path)
import numpy as np
from jev2llm_benchmark.analysis.bootstrap import PreparedMetrics
MODELS = {'gpt': 'GPT', 'gemini': 'Gemini', 'deepseek': 'DeepSeek', 'glm': 'GLM'}
TASKS = ('cxr_atelectasis', 'cxr_cardiomegaly', 'cxr_consolidation', 'cxr_edema',
         'cxr_lung_opacity', 'cxr_pleural_effusion', 'cxr_pneumothorax', 'cxr_support_devices')
CONDITIONS = ('E1', 'E2', 'E3')
SEED = 20261012


def require(value, code):
    if not value:
        raise RuntimeError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')).encode() + b'\n'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('xb') as stream:
        os.chmod(path, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def dump(path, value):
    write(path, canonical(value))


def lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unique(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, 'duplicate_identity')
        result[identity] = row
    return result


def loader():
    path = ROOT / 'scripts/analyze_visual_gain_20261017.py'
    require(digest(path) == '921744bc188e38730207ce41e6b9428d0d1183853bd6afdd56ef82013d9caebb', 'frozen_E0_loader_changed')
    spec = importlib.util.spec_from_file_location('_counterfactual_baseline_loader', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_for(tag, experiment, task):
    label = json.dumps(('visual-counterfactual-P0', tag, experiment, task), ensure_ascii=False, separators=(',', ':'))
    return (SEED + int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)) % 2 ** 63


def metrics(y, original, changed, clusters, seed, replicates=2000):
    y, original, changed = (np.asarray(v, dtype=float) for v in (y, original, changed))
    require(len(y) == len(original) == len(changed) == len(clusters), 'paired_array_length_mismatch')
    left = PreparedMetrics('binary', y, changed)
    right = PreparedMetrics('binary', y, original)
    a, b = left.summary(metrics=['auroc'])['auroc'], right.summary(metrics=['auroc'])['auroc']
    flips = (changed >= .5) != (original >= .5)
    confidence_a, confidence_b = np.maximum(changed, 1 - changed), np.maximum(original, 1 - original)
    vectors = {'flip_rate': flips.astype(float), 'delta_chosen_confidence': confidence_a - confidence_b,
               'delta_event_probability': changed - original, 'mean_absolute_probability_shift': np.abs(changed - original)}
    point = {name: float(value.mean()) if len(value) else None for name, value in vectors.items()}
    point.update(original_auroc=b, counterfactual_auroc=a, delta_auroc=None if a is None or b is None else a - b,
                 original_chosen_confidence=float(confidence_b.mean()) if len(y) else None,
                 counterfactual_chosen_confidence=float(confidence_a.mean()) if len(y) else None,
                 original_event_probability=float(original.mean()) if len(y) else None,
                 counterfactual_event_probability=float(changed.mean()) if len(y) else None,
                 positive_to_negative=int(np.count_nonzero((original >= .5) & (changed < .5))),
                 negative_to_positive=int(np.count_nonzero((original < .5) & (changed >= .5))))
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    k = len(set(clusters))
    samples = {name: [] for name in ('delta_auroc', *vectors)}
    if k >= 2:
        rng = np.random.default_rng(seed)
        for offset in range(0, replicates, 25):
            draws = rng.multinomial(k, np.full(k, 1 / k), size=min(25, replicates - offset))
            for draw in draws:
                w = draw[codes]
                first, second = left.summary(w, ['auroc'])['auroc'], right.summary(w, ['auroc'])['auroc']
                if first is not None and second is not None:
                    samples['delta_auroc'].append(first - second)
                for name, value in vectors.items():
                    samples[name].append(float(np.dot(w, value) / w.sum()))
    intervals = {}
    for name, values in samples.items():
        bounds = np.quantile(values, [.025, .975], method='linear').tolist() if values and point[name] is not None else [None, None]
        intervals[name] = {'lower': bounds[0], 'upper': bounds[1], 'valid_replicates': len(values),
                           'undefined_replicates': replicates - len(values) if k >= 2 else 0,
                           'replicates': replicates if k >= 2 else 0}
    return point, intervals


def load_comparison(expected_export):
    latest = json.loads((WORK / 'api/latest_export.json').read_bytes())
    relative = latest['directory']
    require(Path(relative).name == relative and relative.startswith('export-'), 'export_path_invalid')
    export = WORK / 'api' / relative
    require(digest(export / 'export_manifest.json') == latest['manifest_sha256'] == expected_export, 'api_export_anchor_mismatch')
    em = json.loads((export / 'export_manifest.json').read_bytes())
    for name, pin in em['files'].items():
        require(Path(name).name == name and digest(export / name) == pin['sha256'] and (export / name).stat().st_size == pin['size_bytes'], 'api_export_file_changed')
    verification = json.loads((export / 'verification.json').read_bytes())
    status = json.loads((WORK / 'api/status.json').read_bytes())
    require(verification['verified'] and verification['selected'] == verification['strict_valid'] == 22764
            and verification['unsettled'] == 0 and not status['running'] and status['phase'] == 'completed', 'api_run_not_completed')
    require(digest(WORK / 'inputs_manifest.json') == em['inputs_manifest_sha256'], 'frozen_inputs_changed')
    manifest = json.loads((WORK / 'inputs_manifest.json').read_bytes())
    mapping_path = WORK / 'local_mapping.restricted.jsonl'
    require(digest(mapping_path) == manifest['files']['local_mapping.restricted.jsonl']['sha256'], 'local_mapping_pin_invalid')
    mapping = unique(lines(mapping_path), lambda r: r['unit_id'])
    predictions = unique(lines(export / 'predictions.restricted.jsonl'), lambda r: (r['tag'], r['experiment'], r['unit_id']))
    require(len(mapping) == 5691 and len(predictions) == 22764, 'prediction_or_mapping_closure_invalid')
    for (tag, experiment, unit), p in predictions.items():
        m = mapping[unit]
        require(tag in MODELS and p['experiment'] == experiment == m['experiment'] and p['task'] == m['task']
                and p['input_sha256'] == m['api_input_sha256'], 'counterfactual_prediction_mapping_mismatch')
        value = p['prediction']
        require(set(value) == {'kind', 'probability'} and value['kind'] == 'noul'
                and type(value['probability']) in (int, float) and np.isfinite(value['probability'])
                and 0 <= value['probability'] <= 1, 'counterfactual_prediction_not_strict')
    return mapping, predictions, export, em


def execute(expected_export):
    require(not OUT.exists(), 'analysis_output_already_exists')
    mapping, predictions, export, em = load_comparison(expected_export)
    OUT.mkdir(mode=0o700)
    config = {'version': 'visual-counterfactual-analysis-20261017-v1', 'expected_api_export_sha256': expected_export,
              'inputs_manifest_sha256': em['inputs_manifest_sha256'], 'api_export': str(export.relative_to(ROOT)),
              'source_strict_v2_sha256': '97a89de2bf8d236725dbe8564feff8042e9209debf71e6683042965f1219b5a2',
              'replicates': 2000, 'batch': 25, 'seed': SEED, 'cluster_order': 'np.unique unicode lexical',
              'method': 'paired patient-cluster multinomial percentile, 95% pointwise, numpy linear quantile',
              'difference': 'counterfactual minus original text_image on identical common valid item IDs',
              'decision': 'positive iff p>=0.5', 'chosen_confidence': 'max(p,1-p); not event probability',
              'flip_rate': 'fraction of original/changed thresholded binary answers that differ',
              'missing': 'no imputation; each model/condition/task has its own paired valid support',
              'donor_pairing': 'frozen; resample recipient patient clusters only; no donor reselection in bootstrap',
              'auroc_undefined': 'single-class draws are null and not redrawn', 'jev': 'pending external execution/results',
              'code_sha256': digest(__file__), 'test_sha256': digest(ROOT / 'tests/test_analyze_visual_counterfactual_20261017.py')}
    dump(OUT / 'analysis_config.json', config)
    data = loader()
    pins, tasks, arms, source = data.load_inputs()
    pairs, _ = data.select_pairs(arms, source)
    baseline = {model: image for model, image, _ in pairs if model in MODELS.values()}
    require(set(baseline) == set(MODELS.values()), 'baseline_model_range_mismatch')
    output = []
    for tag, model in MODELS.items():
        arm = baseline[model]
        for experiment in CONDITIONS:
            for task in TASKS:
                records = tasks[('mm', task)]
                targets = {m['item_id']: m for m in mapping.values() if m['experiment'] == experiment and m['task'] == task}
                require(set(targets) == set(records) and set(records) <= arm.selected, 'selected_target_support_mismatch')
                changed = {m['item_id']: predictions[(tag, experiment, unit)]['prediction'] for unit, m in mapping.items() if m['experiment'] == experiment and m['task'] == task}
                ids = sorted(set(records) & set(arm.predictions) & set(changed))
                y, original, perturbed, clusters = [], [], [], []
                for item in ids:
                    old = data.V.features(records[item], arm.predictions[item])
                    new = data.V.features(records[item], changed[item])
                    m = targets[item]
                    require(old['y'] == new['y'] == int(m['gold_label']) and old['cluster'] == m['cluster'], 'gold_or_patient_mapping_mismatch')
                    y.append(old['y']); original.append(old['p']); perturbed.append(new['p']); clusters.append(old['cluster'])
                seed = seed_for(tag, experiment, task)
                point, intervals = metrics(y, original, perturbed, clusters, seed)
                row = {'tag': tag, 'model': model, 'experiment': experiment, 'task': task, 'original_arm': arm.spec['arm_id'],
                       'selected': len(records), 'original_valid': len(set(records) & set(arm.predictions)),
                       'counterfactual_valid': len(changed), 'common_valid': len(ids), 'patient_clusters': len(set(clusters)),
                       'support_sha256': hashlib.sha256(canonical(ids)).hexdigest(), 'seed': seed, **point, 'intervals': intervals}
                output.append(row)
                print(json.dumps({'phase': 'paired_analysis', 'groups_done': len(output), 'groups_total': 96}), flush=True)
    pins.recheck()
    require(digest(__file__) == config['code_sha256'] and digest(export / 'export_manifest.json') == expected_export, 'source_changed_during_analysis')
    dump(OUT / 'paired_metrics.json', output)
    flat = []
    for row in output:
        value = {k: v for k, v in row.items() if k != 'intervals'}
        for name, interval in row['intervals'].items():
            value.update({name + '_' + k: v for k, v in interval.items()})
        flat.append(value)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
    writer.writeheader(); writer.writerows(flat)
    write(OUT / 'paired_metrics.csv', stream.getvalue().encode())
    pending = [{'model': 'JEV-1.14', 'experiment': c, 'task': t, 'status': 'pending_external_results'} for c in CONDITIONS for t in TASKS]
    dump(OUT / 'pending_jev.json', pending)
    def number(value):
        return '未定义' if value is None else f'{value:+.4f}'
    report = ['# 四API视觉反事实配对结果', '', 'JEV-1.14待原外部agent回收，本表无JEV反事实数值。',
              '差值均为反事实减原text_image；每行共同有效题，2000次患者cluster配对bootstrap，95%逐点percentile区间。',
              '答案以p≥0.5判阳；置信度为max(p,1-p)，事件概率变化另列。缺失不插补，不跨任务平均排名。', '']
    for c in CONDITIONS:
        report += ['## ' + c, '', '|模型|任务|共同题/患者cluster|ΔAUROC [95%CI]|翻转率|Δ所选答案置信度|Δ事件概率|', '|---|---|---:|---|---:|---:|---:|']
        for r in output:
            if r['experiment'] == c:
                ci = r['intervals']['delta_auroc']
                report.append(f"|{r['model']}|{r['task']}|{r['common_valid']}/{r['patient_clusters']}|{number(r['delta_auroc'])} [{number(ci['lower'])},{number(ci['upper'])}]|{r['flip_rate']:.2%}|{number(r['delta_chosen_confidence'])}|{number(r['delta_event_probability'])}|")
        report.append('')
    write(OUT / 'REPORT_ZH.md', ('\n'.join(report) + '\n').encode())
    names = ('analysis_config.json', 'paired_metrics.json', 'paired_metrics.csv', 'pending_jev.json', 'REPORT_ZH.md')
    manifest = {'version': config['version'], 'status': 'completed', 'groups': len(output), 'jev_pending_groups': len(pending),
                'files': {name: {'sha256': digest(OUT / name), 'size_bytes': (OUT / name).stat().st_size} for name in names},
                'network_requests': 0, 'old_results_modified': False}
    dump(OUT / 'analysis_manifest.json', manifest)
    print(json.dumps({'status': 'completed', 'groups': 96, 'analysis_manifest_sha256': digest(OUT / 'analysis_manifest.json')}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-api-export-sha256')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'status': 'dry_run', 'groups': 96, 'network_requests': 0})); return
    require(sys.flags.isolated and sys.flags.no_site and os.environ.get('PYTHONPATH') == '', 'isolated_runtime_required')
    execute(args.expected_api_export_sha256)


if __name__ == '__main__':
    main()
