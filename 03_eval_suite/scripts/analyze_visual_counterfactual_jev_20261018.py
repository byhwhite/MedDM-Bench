#!/usr/bin/env python3
"""JEV-1.14 E1–E3对原jev114-text_image的配对分析；复用四API分析的metrics/seed/基线加载，不调用模型。"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
PARENT = ROOT / 'scripts/analyze_visual_counterfactual_20261017.py'
PARENT_SHA = '05ae1c6610a8d18f599ab5c74f047423c1a61280ccdf2d604c86d0eebf57eb04'
RESULT_ZIP = ROOT / 'jev_visual_counterfactual_results_20261017_v1.zip'
RESULT_SHA = '232fd9eeee5505c1786f32c8377d092cec8f846009ba2d60eb66d8f0ce91b040'
INPUT_ZIP_SHA = '98fbd2fe173bf0998e6f72e2847c479d9a9248366fe0655059c6b527f5d4d887'

spec = importlib.util.spec_from_file_location('_cf_parent', PARENT)
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)
WORK, require, digest = p.WORK, p.require, p.digest
OUT = WORK / 'analysis-jev-v1'
TAG, MODEL, ARM = 'jev', 'JEV-1.14', 'jev114-text_image'


def load_jev():
    require(digest(PARENT) == PARENT_SHA, 'frozen_parent_analysis_changed')
    require(digest(RESULT_ZIP) == RESULT_SHA, 'jev_result_zip_changed')
    z = zipfile.ZipFile(RESULT_ZIP)
    config = json.loads(z.read('execution_config.json'))
    require(config['input_zip_sha256'] == INPUT_ZIP_SHA and config['model'] == 'jev-1.14.0', 'jev_execution_identity_invalid')
    require(config['input_manifest_sha256'] == digest(WORK / 'jev_package/manifest.json'), 'jev_input_manifest_mismatch')
    mapping = p.unique(p.lines(WORK / 'local_mapping.restricted.jsonl'), lambda r: r['unit_id'])
    attempts = [json.loads(l) for l in z.read('attempts.jsonl').decode().splitlines() if l.strip()]
    first = {}
    for a in sorted(attempts, key=lambda r: (r['opaqueunit'], r['attemptordinal'])):
        require(a['model'] == 'jev-1.14.0', 'jev_request_model_invalid')
        if a['opaqueunit'] in first or a['http'] != 200 or a['failure'] or a['unknown']:
            continue
        body = json.loads(a['finalraw'])
        answer = body['answers']['answer']
        v = answer.get('noul')
        require(body.get('model') == 'jev-1.14.0' and answer.get('type') == 'noul' and type(v) in (int, float)
                and math.isfinite(v) and 0 <= v <= 1, 'jev_raw_not_strict_noul')
        first[a['opaqueunit']] = (a, {'kind': 'noul', 'probability': v})
    successes = p.unique([json.loads(l) for l in z.read('successful_units.jsonl').decode().splitlines() if l.strip()],
                         lambda r: r['opaqueunit'])
    require(set(successes) == set(first) and set(first) <= set(mapping), 'jev_success_closure_invalid')
    predictions = {}
    for unit, (a, pred) in first.items():
        m, s = mapping[unit], successes[unit]
        require(a['inputhash'] == m['jev_input_sha256'] == s['inputhash'] and s['condition'] == m['experiment']
                and s['task'] == m['task'] and s['prediction'] == pred, 'jev_prediction_mapping_mismatch')
        predictions[unit] = pred
    return mapping, predictions, config, len(attempts)


def execute():
    require(not OUT.exists(), 'analysis_output_already_exists')
    mapping, predictions, run_config, n_attempts = load_jev()
    OUT.mkdir(mode=0o700)
    config = {'version': 'visual-counterfactual-analysis-jev-20261018-v1', 'parent_analysis_sha256': PARENT_SHA,
              'jev_result_zip_sha256': RESULT_SHA, 'jev_input_zip_sha256': INPUT_ZIP_SHA,
              'jev_run_id': run_config['run_id'], 'jev_max_attempts': run_config['max_attempts_per_unit'],
              'jev_attempt_records': n_attempts, 'jev_strict_successes': len(predictions),
              'original_arm': ARM, 'method': 'identical to parent: metrics(), seed_for(tag="jev"), 2000 patient-cluster replicates',
              'code_sha256': digest(__file__)}
    p.dump(OUT / 'analysis_config.json', config)
    data = p.loader()
    pins, tasks, arms, source = data.load_inputs()
    pairs, _ = data.select_pairs(arms, source)
    baseline = {model: image for model, image, _ in pairs}
    arm = baseline[MODEL]
    require(arm.spec['arm_id'] == ARM, 'jev_baseline_arm_mismatch')
    output = []
    for experiment in p.CONDITIONS:
        for task in p.TASKS:
            records = tasks[('mm', task)]
            targets = {m['item_id']: m for m in mapping.values() if m['experiment'] == experiment and m['task'] == task}
            require(set(targets) == set(records) and set(records) <= arm.selected, 'selected_target_support_mismatch')
            changed = {m['item_id']: predictions[u] for u, m in mapping.items()
                       if m['experiment'] == experiment and m['task'] == task and u in predictions}
            ids = sorted(set(records) & set(arm.predictions) & set(changed))
            y, original, perturbed, clusters = [], [], [], []
            for item in ids:
                old = data.V.features(records[item], arm.predictions[item])
                new = data.V.features(records[item], changed[item])
                m = targets[item]
                require(old['y'] == new['y'] == int(m['gold_label']) and old['cluster'] == m['cluster'], 'gold_or_patient_mapping_mismatch')
                y.append(old['y']); original.append(old['p']); perturbed.append(new['p']); clusters.append(old['cluster'])
            seed = p.seed_for(TAG, experiment, task)
            point, intervals = p.metrics(y, original, perturbed, clusters, seed)
            output.append({'tag': TAG, 'model': MODEL, 'experiment': experiment, 'task': task, 'original_arm': ARM,
                           'selected': len(records), 'original_valid': len(set(records) & set(arm.predictions)),
                           'counterfactual_valid': len(changed), 'common_valid': len(ids), 'patient_clusters': len(set(clusters)),
                           'support_sha256': hashlib.sha256(p.canonical(ids)).hexdigest(), 'seed': seed, **point, 'intervals': intervals})
            print(json.dumps({'phase': 'jev_paired_analysis', 'groups_done': len(output), 'groups_total': 24}), flush=True)
    pins.recheck()
    require(digest(__file__) == config['code_sha256'] and digest(RESULT_ZIP) == RESULT_SHA, 'source_changed_during_analysis')
    p.dump(OUT / 'paired_metrics.json', output)
    flat = []
    for row in output:
        value = {k: v for k, v in row.items() if k != 'intervals'}
        for name, interval in row['intervals'].items():
            value.update({name + '_' + k: v for k, v in interval.items()})
        flat.append(value)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
    writer.writeheader(); writer.writerows(flat)
    p.write(OUT / 'paired_metrics.csv', stream.getvalue().encode())
    num = lambda v: '未定义' if v is None else f'{v:+.4f}'
    report = ['# JEV-1.14视觉反事实配对结果', '',
              '差值为反事实减原jev114-text_image；共同有效题，2000次患者cluster配对bootstrap，95%逐点percentile区间。',
              '外部agent按用户指令每题最多5次（交付默认6次）；5691/5691严格有效，未插补。', '']
    for c in p.CONDITIONS:
        report += ['## ' + c, '', '|任务|共同题/患者cluster|ΔAUROC [95%CI]|翻转率|Δ所选答案置信度|Δ事件概率|', '|---|---:|---|---:|---:|---:|']
        for r in output:
            if r['experiment'] == c:
                ci = r['intervals']['delta_auroc']
                report.append(f"|{r['task']}|{r['common_valid']}/{r['patient_clusters']}|{num(r['delta_auroc'])} [{num(ci['lower'])},{num(ci['upper'])}]|{r['flip_rate']:.2%}|{num(r['delta_chosen_confidence'])}|{num(r['delta_event_probability'])}|")
        report.append('')
    p.write(OUT / 'REPORT_ZH.md', ('\n'.join(report) + '\n').encode())
    names = ('analysis_config.json', 'paired_metrics.json', 'paired_metrics.csv', 'REPORT_ZH.md')
    manifest = {'version': config['version'], 'status': 'completed', 'groups': len(output),
                'files': {n: {'sha256': digest(OUT / n), 'size_bytes': (OUT / n).stat().st_size} for n in names},
                'network_requests': 0, 'old_results_modified': False}
    p.dump(OUT / 'analysis_manifest.json', manifest)
    print(json.dumps({'status': 'completed', 'groups': len(output), 'analysis_manifest_sha256': digest(OUT / 'analysis_manifest.json')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    if not parser.parse_args().execute:
        print(json.dumps({'status': 'dry_run', 'groups': 24, 'network_requests': 0})); return
    require(sys.flags.isolated and sys.flags.no_site and os.environ.get('PYTHONPATH') == '', 'isolated_runtime_required')
    execute()


if __name__ == '__main__':
    main()
