#!/usr/bin/env python3
"""Offline paired patient bootstrap; fresh outputs only; no archive execution."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/usr/local/conda/lib/python3.10/site-packages', str(ROOT / 'src')]
import numpy as np
RUN = ROOT / 'runs/jev-unified-workflow-results-v1'
PKG = ROOT / 'runs/jev-unified-workflow-v1/package'
COV = (.5, .7, .8, .9, 1.)
B = 2000
SEED = 20261021
HASHES = {}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read(p, pin=None):
    p = Path(p).resolve()
    b = p.read_bytes()
    h = sha(b)
    require(pin is None or h == pin, 'hash_mismatch:' + str(p))
    HASHES[str(p.relative_to(ROOT))] = {'sha256': h, 'bytes': len(b)}
    return b

def load(p, pin=None):
    return json.loads(read(p, pin))

def rows(p, pin=None):
    return [json.loads(x) for x in read(p, pin).splitlines()]

def curve(risks, order, weights):
    # Copies of one unit are contiguous, in deterministic copy-index order.
    # All copies have identical signals/risk; ordering never uses gold.
    expanded = np.repeat(risks[order], weights[order])
    n = len(expanded)
    if not n:
        return None
    prefix = np.cumsum(expanded) / np.arange(1, n + 1)
    # A common summation order makes full-coverage equality exact numerically.
    prefix[-1] = np.dot(risks, weights) / n
    return np.r_[prefix.mean(), [prefix[math.ceil(n*c)-1] for c in COV]]

def ordering(ids, signals):
    return np.array(sorted(range(len(ids)), key=lambda j: (-signals[j], sha(('selective-v1|' + ids[j]).encode()))), dtype=int)

def literal(risks, order, weights):
    values = [float(risks[j]) for j in order for _ in range(int(weights[j]))]
    if not values:
        return None
    p = [math.fsum(values[:k])/k for k in range(1, len(values)+1)]
    return np.array([math.fsum(p)/len(p)] + [p[math.ceil(len(p)*c)-1] for c in COV])

def fixtures():
    ids = ['u1', 'u2', 'u3', 'u4', 'u5']
    risk = np.array([0., 1., .25, .75, 1.])
    codes = np.array([0, 0, 1, 2, 2])
    weights = np.array([2, 0, 1])[codes]
    a = ordering(ids, [.5]*5)
    b = ordering(ids, [.1, .9, .2, .8, .7])
    require(weights.tolist() == [2, 2, 0, 1, 1], 'whole_patient_fixture')
    for w in (weights, np.ones(5, dtype=int), np.array([1, 1, 1, 0, 0])):
        for o in (a, b):
            require(np.allclose(curve(risk, o, w), literal(risk, o, w), atol=1e-15, rtol=0), 'expanded_prefix_fixture')
        require(abs(curve(risk, a, w)[-1]-curve(risk, b, w)[-1]) < 1e-15, 'same_weights_fixture')
    require(curve(risk, a, np.zeros(5, dtype=int)) is None, 'empty_fixture')
    require(np.array_equal(a, ordering(ids, [.5]*5)), 'ties_fixture')
    require(np.allclose(curve(1-risk, a, weights), literal(1-risk, a, weights)), 'gold_independent_fixture')
    # Odd support: ceil(3*.5)=2; truncation would give zero here.
    require(curve(np.array([0.,1.,1.]), np.arange(3), np.ones(3,dtype=int))[1] == .5, 'ceil_fixture')
    return ['whole_patient_repetition', 'ties_copy_contiguity', 'signals_share_weights', 'ceil_odd_support', 'literal_all_prefix_AURC', 'empty_support', 'gold_independent_order']

def save(out, name, obj):
    with (out/name).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def csvsave(out, name, data):
    with (out/name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=RUN/'selective_uncertainty_v1')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    tests = fixtures()
    if args.self_test:
        print(json.dumps({'passed': tests})); return
    out = args.output.resolve()
    require(out.is_relative_to(ROOT) and not out.exists(), 'fresh_project_output_required')
    for protected in ('analysis', 'audit', 'process', 'verified_delivery'):
        require(not out.is_relative_to((RUN/protected).resolve()), 'protected_output')
    done = load(RUN/'verified_delivery/completion.json')
    require(done['raw_audit_pending'] is False and done['final_validity_matched'] == 30063, 'completion')
    audit = load(RUN/'audit/run-20261022T154941-1135050/audit_summary.json', done['audit_summary_sha256'])
    require(audit['anomalies'] == [], 'audit_anomalies')
    manifest = load(RUN/'analysis/manifest.json', done['analysis_manifest_sha256'])
    # Pin every executable scoring dependency before import.
    for p in ('scripts/score_jev_unified_full_v1.py', 'scripts/analyze_visual_gain_20261017.py', 'scripts/verify_all_medical_points_20261016.py', 'scripts/jev_unified_workflow_v1/runner.py'):
        pin = manifest['local_sources'].get(p)
        if pin is None:
            require(p == 'scripts/score_jev_unified_full_v1.py', 'missing_source_pin')
            pin = {'sha256': manifest['script_sha256']}
        read(ROOT/p, pin['sha256'])
    spec = importlib.util.spec_from_file_location('trusted_selective_source', ROOT/'scripts/score_jev_unified_full_v1.py')
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    def frozen(p):
        return read(p, manifest['local_sources'][str(p.relative_to(ROOT))]['sha256'])
    plan = json.loads(frozen(PKG/'analysis_plan.json'))
    require(plan['bootstrap']['replicates'] == B and plan['bootstrap']['seed_base'] == SEED, 'plan')
    mapping_rows = [json.loads(x) for x in frozen(PKG.parent/'local/unit_mapping.restricted.jsonl').splitlines()]
    mapping = {m['unit_id']:m for m in mapping_rows}
    reverse = {sha(i.encode()): i for i in mapping}
    require(len(mapping) == len(reverse) == len(mapping_rows) == 10021, 'mapping_bijection')
    units = {u['unit_id']:u for u in map(json.loads, frozen(PKG/'units.jsonl').splitlines())}
    tasks = S.load_frozen()
    records = {}
    for i,m in mapping.items():
        r = tasks[('mm',m['task'])][m['item_id']]
        require(r['cluster'] == m['cluster'] and r['primitive'] == m['primitive'] == units[i]['question']['type'], 'frozen_alignment')
        records[i] = r
    proj = rows(RUN/'analysis/final_projections.jsonl', manifest['outputs']['final_projections.jsonl']['sha256'])
    old = list(csv.DictReader(read(RUN/'analysis/selective.csv', manifest['outputs']['selective.csv']['sha256']).decode().splitlines()))
    load(RUN/'analysis/results.json', manifest['outputs']['results.json']['sha256'])
    flags = rows(RUN/'audit/run-20261022T154941-1135050/per_final_validity.restricted.jsonl')
    flags = {(sha(r['unit_id'].encode()),r['arm']):r for r in flags}
    features, suff = {}, {}
    seen = set()
    for p in proj:
        key = (p['unit_hash'],p['arm'])
        require(key not in seen, 'duplicate_projection'); seen.add(key)
        i = reverse[p['unit_hash']]; m = mapping[i]; a = flags[key]
        require(p['task'] == m['task'] == a['task'], 'task_alignment')
        require((p['validation_error']['strict'] is None) == a['strict'] and (p['validation_error']['accepted'] is None) == a['tolerant'], 'auditfinalflags')
        for view in ('strict','accepted'):
            require(S.validate(p['raw_answer'], units[i]['question'], view=='accepted') == p['validation_error'][view], 'parser_replay')
        if p['arm'] == 'workflow':
            suff[i] = p['evidence_sufficient']
            require(isinstance(suff[i], (int,float)) and 0 <= suff[i] <= 1, 'invalid_sufficiency')
            if p['validation_error']['strict'] is None:
                features[i] = S.project(records[i],p['raw_answer'],units[i]['question'])
    require(len(seen) == len(flags) == 30063 and len(suff) == 10021, 'projection_count')
    results, thresholds, checks, draw_records = [], [], [], []
    boot_arrays = {}
    for task in sorted({m['task'] for m in mapping.values()}):
        selected = sorted(i for i,m in mapping.items() if m['task']==task)
        ids = [i for i in selected if i in features and features[i]['risk'] is not None and suff[i] is not None]
        n = len(ids)
        clusters = sorted({records[i]['cluster'] for i in selected})
        code = {c:j for j,c in enumerate(clusters)}
        codes = np.array([code[records[i]['cluster']] for i in ids], dtype=int)
        risk = np.array([features[i]['risk'] for i in ids])
        sigs = [np.array([suff[i] for i in ids]), np.array([features[i]['confidence'] for i in ids])]
        orders = [ordering(ids,s) for s in sigs]
        points = [curve(risk,o,np.ones(n,dtype=int)) for o in orders]
        require(all(np.allclose(p,literal(risk,o,np.ones(n,dtype=int)),atol=1e-12,rtol=0) for p,o in zip(points,orders)), 'independent_point')
        for j,signal in enumerate(('evidence_sufficient','answer_confidence')):
            for ci,c in enumerate(COV):
                row = next(r for r in old if r['view']=='strict' and r['task']==task and r['signal']==signal and float(r['requested_coverage'])==c)
                require(int(row['complete_support'])==n and row['support_sha256']==sha('|'.join(ids).encode()) and int(row['retained']) == math.ceil(n*c), 'point_support')
                err = max(abs(points[j][ci+1]-float(row['risk'])),abs(points[j][0]-float(row['aurc_discrete_all_prefix_mean'])))
                require(err < 1e-12,'original_point_mismatch')
                checks.append({'task':task,'signal':signal,'coverage':c,'absolute_error_max':err})
            keep = sigs[j] >= .5
            thresholds.append({'task':task,'signal':signal,'threshold':.5,'support':n,'retained':int(keep.sum()),'coverage_valid_support':float(keep.mean()),'coverage_all_selected':float(keep.sum()/len(selected)),'risk':float(risk[keep].mean()) if keep.any() else None,'all_workflow_selected':len(selected),'all_workflow_suff_ge_half':sum(suff[i]>=.5 for i in selected),'all_workflow_suff_ge_half_coverage':sum(suff[i]>=.5 for i in selected)/len(selected)})
        seed = (SEED + int(sha(('selective-patient-v1|'+task).encode())[:16],16)) % (2**63)
        rng = np.random.default_rng(seed)
        samples = np.full((B,2,6),np.nan)
        sizes = np.zeros(B,dtype=int); draw_hash = hashlib.sha256()
        for b in range(B):
            weights = rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)))
            draw_hash.update(weights.astype('<i8').tobytes())
            w = weights[codes]; sizes[b] = w.sum()
            if sizes[b]:
                for j,o in enumerate(orders): samples[b,j] = curve(risk,o,w)
        valid = np.isfinite(samples).all(axis=(1,2))
        boot_arrays[task] = samples
        boot_arrays[task+'__support_sizes'] = sizes
        support_clusters = len(set(codes.tolist()))
        draw_records.append({'task':task,'seed':seed,'sampling_clusters_all_selected':len(clusters),'support_clusters':support_clusters,'support':n,'selected':len(selected),'strict_invalid':sum(i not in features for i in selected),'risk_unavailable':sum(i in features and features[i]['risk'] is None for i in selected),'valid_replicates':int(valid.sum()),'empty_support_replicates':int((sizes==0).sum()),'draw_sha256':draw_hash.hexdigest(),'resampled_rows_min':int(sizes.min()),'resampled_rows_max':int(sizes.max()),'sparse_warning':support_clusters<100 or n<100})
        for k,metric in enumerate(('aurc',)+tuple('risk_'+str(c) for c in COV)):
            d = samples[valid,0,k]-samples[valid,1,k]
            lo,hi = np.quantile(d,[.025,.975],method='linear') if len(d) and support_clusters>=2 else (None,None)
            results.append({'view':'strict','task':task,'primitive':mapping[selected[0]]['primitive'],'metric':metric,'coverage':None if k==0 else COV[k-1],'n':n,'patients':support_clusters,'evidence_sufficient':float(points[0][k]),'answer_confidence':float(points[1][k]),'difference':float(points[0][k]-points[1][k]),'lower':None if lo is None else float(lo),'upper':None if hi is None else float(hi),'valid_replicates':int(valid.sum()),'empty_support_replicates':int((sizes==0).sum()),'direction':'undefined' if lo is None else 'sufficiency_worse' if lo>0 else 'sufficiency_better' if hi<0 else 'includes_zero'})
        print(json.dumps({'task':task,'n':n,'patients':support_clusters,'bootstrap':B,'aurc':results[-6]}),flush=True)
    require(len(results)==84 and len(checks)==140, 'task_count')
    out.mkdir()
    config = {'replicates':B,'seed_base':SEED,'coverages':COV,'view':'strict','contrast':'evidence_sufficient - answer_confidence; positive is worse','sampling':'Within each task sample K patients with replacement from all selected patients; multinomial integer weights shared by both signals and all metrics. Retain all supported rows of each drawn patient. No redraw for empty support. Tasks have deterministic separate seeds.','ordering':'descending signal, SHA256(selective-v1|opaque unit_id), copy index; identical-unit copies contiguous, gold independent','coverage':'ceil(resampled supported row count * requested coverage); 1.0 differences exactly zero','aurc':'arithmetic mean of risks at EVERY nonempty prefix after exact integer expansion; no trapezoid approximation','interval':'pointwise percentile 95%, numpy linear; no multiplicity adjustment','choice':'strict parser; correctness uses frozen acceptable_option_ids as original scoring, not a new primary-label-only metric; accepted parser sensitivity not run','score':'clinical expected absolute error; sum outside 1e-5 excluded, never normalized','threshold':'fixed >=0.5 separately, no outcome-based optimization','runtime':{'python':sys.version,'numpy':np.__version__,'isolated':sys.flags.isolated,'no_site':sys.flags.no_site,'dont_write_bytecode':sys.dont_write_bytecode},'reproduce':f'PYTHONPATH= /usr/local/conda/bin/python -I -S -B {Path(__file__).resolve()} --output {RUN}/selective_uncertainty_v1_rerun_NEW'}
    save(out,'config.json',config)
    save(out,'results.json',{'comparisons':results,'draws':draw_records,'thresholds':thresholds,'point_checks':checks,'fixtures':tests})
    csvsave(out,'comparisons.csv',results); csvsave(out,'threshold_coverage.csv',thresholds); csvsave(out,'draws.csv',draw_records)
    with (out/'bootstrap_replicates.npz').open('xb') as f: np.savez_compressed(f,**boot_arrays)
    lines = ['# 患者配对 bootstrap：选择性评价','', '主视图 strict，同一个 workflow 最终答案。差值=充分性排序−答案 confidence 排序，正值为充分性较差。14任务、2000次患者整簇配对抽样。区间为逐点描述，相关覆盖率不作为独立胜负，也不支持跨模型优越结论。','', '每task从全部已选患者有放回抽取同样数量患者；每次将该患者所有可用题按整数次数复制，两种排序共享权重。支持不足导致空样本时记录而不重抽。按信号降序及冻结 SHA 排序，同unit复制连续排列；每次在重抽样行上重新计算ceil(n×coverage)，AURC严格平均全部非空前缀风险。','', 'strict指答案解析；Choice判分沿用冻结可接受标签集合。未运行accepted解析敏感性，不混合两视图。Score概率和不满足原1e-5容差时排除概率风险，无归一化。','', '独立math.fsum逐前缀点值及140行原selective.csv比对全部通过；30063条投影解析及审计标记重核。复用已完成归档审计，本次未重读8GB raw，也未再次完整评分。','', '|任务|行/患者|AURC差 [95%CI]|风险差CI全正的coverage|风险差CI全负的coverage|','|---|---:|---|---|---|']
    for d in draw_records:
        rr = [r for r in results if r['task']==d['task']]; a=rr[0]
        fmt=lambda x: 'NA' if x is None else f'{x:.6f}'
        lines.append(f"|{d['task']}|{d['support']}/{d['support_clusters']}|{fmt(a['difference'])} [{fmt(a['lower'])}, {fmt(a['upper'])}]|{','.join(str(r['coverage']) for r in rr[1:] if r['direction']=='sufficiency_worse') or '无'}|{','.join(str(r['coverage']) for r in rr[1:] if r['direction']=='sufficiency_better') or '无'}|")
    lines += ['', '正区间的具体任务/覆盖率支持充分性排序较差；含零区间的不确定性保留，负区间支持该处充分性较好。100%覆盖时两者风险完全相同。任务结论需逐项阅读上表，不汇总为独立wins。', '', '固定阈值统计见threshold_coverage.csv：每task两种信号>=0.5的覆盖/风险，以及所有workflow充分性>=0.5覆盖。固定阈值弃权并不等于匹配覆盖率排序；排序仅决定固定数量保留项。', '', '小样本警示：'+ '; '.join(f"{d['task']}={d['support']}行/{d['support_clusters']}患者" for d in draw_records if d['sparse_warning'])+'。这些经验bootstrap区间对个别患者敏感。', '', f"有效重复数范围 {min(d['valid_replicates'] for d in draw_records)}–{max(d['valid_replicates'] for d in draw_records)}；空支持合计 {sum(d['empty_support_replicates'] for d in draw_records)}。未按最终分数选阈值。", '', '测试覆盖整患者重复、ties与复制顺序、两信号共用权重、奇数coverage向上取整、逐前缀AURC及空支持。bootstrap原始复现数组保存在NPZ；全2000次未用第二套实现独立重跑。', '', '复现：`'+config['reproduce']+'`。只写新目录，未联网/API/训练/修改gold/更新reports入口。']
    with (out/'REPORT_ZH.md').open('x') as f: f.write('\n'.join(lines)+'\n')
    HASHES.update(S.HASHES)
    read(Path(__file__))
    outputs={p.name:{'sha256':sha(p.read_bytes()),'bytes':p.stat().st_size} for p in sorted(out.iterdir())}
    save(out,'manifest.json',{'inputs':HASHES,'outputs':outputs,'source_audit_reused':True,'source_archive_reread':False,'new_model_calls':0})
    print('COMPLETED '+str(out),flush=True)

if __name__ == '__main__':
    main()
