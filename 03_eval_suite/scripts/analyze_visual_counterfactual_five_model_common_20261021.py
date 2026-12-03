#!/usr/bin/env python3
"""Offline five-model common-support counterfactual analysis; new output only.
Run: PYTHONPATH= /usr/local/conda/bin/python -I -S -B SCRIPT --execute
"""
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'runs/visual-counterfactual-five-model-common-20261021-v1'
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('five_model_jev_loader', ROOT / 'scripts/analyze_visual_counterfactual_jev_20261018.py')
J = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = J
spec.loader.exec_module(J)
p, np = J.p, J.p.np
EXPECTED = [269, 253, 232, 270, 268, 248, 52, 271]
EXPORT_SHA = '98e5d0d4efddf0c241d8502adc40135e39d6988ba0fb375acae830888950627c'


def close(a, b):
    p.require((a is None and b is None) or (a is not None and b is not None and abs(a-b) < 1e-11), 'independent_point_mismatch')


def independent_auc(y, score, weights=None):
    """Independent O(n_positive*n_negative) tie-half-credit definition."""
    y, score = np.asarray(y), np.asarray(score)
    w = np.ones(len(y)) if weights is None else np.asarray(weights)
    pos, neg = y == 1, y == 0
    denominator = w[pos].sum() * w[neg].sum()
    if not denominator:
        return None
    difference = score[pos, None] - score[None, neg]
    return float(np.sum(((difference > 0) + .5 * (difference == 0)) * w[pos, None] * w[None, neg]) / denominator)


def fixture():
    cases = [([0,1,0,1], [.1,.9,.5,.5], [1,2,3,4]), ([1,1], [.2,.8], [1,1]),
             ([0,1], [.5,.5], [1,1]), ([0,1], [1,0], [1,1])]
    results = []
    for y, score, w in cases:
        a = independent_auc(y, score, w)
        b = p.PreparedMetrics('binary', y, score).summary(np.asarray(w), ['auroc'])['auroc']
        close(a,b)
        complement = independent_auc(1-np.asarray(y),score,w)
        if a is not None:
            close(complement,1-a)
        results.append({'y':y,'p':score,'weights':w,'auroc':a,'complement_auroc':complement})
    close(results[2]['auroc'], .5)
    close(results[3]['auroc'], 0.)
    return {'status':'passed','cases':results,'checks':['weighted ties','single class undefined','label complement','reversed ranking']}


def calculate(y, original, changed, clusters, seed, donor=False):
    y, a, b = map(lambda v: np.asarray(v, dtype=float), (y,original,changed))
    left, right = p.PreparedMetrics('binary',y,b), p.PreparedMetrics('binary',y,a)
    vectors = {'flip_rate': ((a>=.5)!=(b>=.5)).astype(float),
               'delta_chosen_confidence':np.maximum(b,1-b)-np.maximum(a,1-a),
               'delta_event_probability':b-a,'mean_absolute_probability_shift':np.abs(b-a),
               'delta_accuracy':((b>=.5)==y).astype(float)-((a>=.5)==y).astype(float),
               'delta_binary_brier':(b-y)**2-(a-y)**2}
    def evaluate(w):
        aa = right.summary(w,['auroc'])['auroc']; bb = left.summary(w,['auroc'])['auroc']
        result = {'original_auroc':aa,'changed_auroc':bb,'delta_auroc':None if aa is None or bb is None else bb-aa}
        result.update({name:float(np.dot(w,v)/w.sum()) for name,v in vectors.items()})
        if donor:
            result['donor_auroc'] = None if bb is None else 1-bb
            result['donor_accuracy'] = float(np.dot(w,(b>=.5)==(1-y))/w.sum())
        return result
    point = evaluate(np.ones(len(y)))
    close(point['original_auroc'], independent_auc(y,a))
    close(point['changed_auroc'], independent_auc(y,b))
    close(point['delta_event_probability'],sum(float(v-u) for u,v in zip(a,b))/len(y))
    close(point['flip_rate'],sum((u>=.5)!=(v>=.5) for u,v in zip(a,b))/len(y))
    _, codes = np.unique(np.asarray(clusters,dtype=str),return_inverse=True)
    k = len(set(clusters)); samples = {name:[] for name in point}
    rng = np.random.default_rng(seed)
    if k >= 2:
        for start in range(0,2000,25):
            for draw in rng.multinomial(k,np.full(k,1/k),size=min(25,2000-start)):
                for name,value in evaluate(draw[codes]).items():
                    if value is not None:
                        samples[name].append(value)
    intervals = {}
    for name, values in samples.items():
        bounds = np.quantile(values,[.025,.975],method='linear').tolist() if values and point[name] is not None else [None,None]
        intervals[name] = {'estimate':point[name],'lower':bounds[0],'upper':bounds[1],
                           'valid_replicates':len(values),'undefined_replicates':2000-len(values) if k>=2 else 0,
                           'replicates':2000 if k>=2 else 0}
    return point, intervals


def csv_write(path, rows):
    flattened=[]
    for row in rows:
        value={k:v for k,v in row.items() if k!='intervals'}
        for metric, interval in row.get('intervals',{}).items():
            value.update({metric+'_'+k:v for k,v in interval.items()})
        flattened.append(value)
    fields=list(dict.fromkeys(k for r in flattened for k in r))
    stream=io.StringIO(newline=''); writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader(); writer.writerows(flattened); p.write(path,stream.getvalue().encode())


def execute(out):
    p.require(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and os.environ.get('PYTHONPATH')=='', 'isolated_runtime_required')
    p.require(not out.exists(),'new_output_required')
    audit_pins={}
    def pin(path):
        path=Path(path); audit_pins[str(path)]=p.digest(path)
    historical={}; checked_products=0
    for name in ('analysis-v1','analysis-jev-v1'):
        folder=p.WORK/name; mf=folder/'analysis_manifest.json'; pin(mf)
        manifest=json.loads(mf.read_bytes())
        for file, metadata in manifest['files'].items():
            path=folder/file
            p.require(p.digest(path)==metadata['sha256'] and path.stat().st_size==metadata['size_bytes'],'historical_product_changed')
            pin(path); checked_products+=1
        historical[name]=json.loads((folder/'paired_metrics.json').read_bytes())
    for name in ('method.freeze.json','local_mapping.restricted.jsonl','pairing_plan.restricted.json','inputs_manifest.json','api/latest_export.json'):
        pin(p.WORK/name)
    for path in (Path(__file__),J.PARENT,ROOT/'scripts/analyze_visual_counterfactual_jev_20261018.py',ROOT/'scripts/analyze_visual_gain_20261017.py',J.RESULT_ZIP):
        pin(path)
    mapping, predictions, export, em=p.load_comparison(EXPORT_SHA)
    jev_mapping, jev_predictions, jev_config, attempts=J.load_jev()
    p.require(mapping==jev_mapping and attempts==5727 and len(jev_predictions)==5691,'jev_identity_counts_mismatch')
    pin(export/'export_manifest.json'); pin(export/'predictions.restricted.jsonl'); pin(export/'verification.json')
    frozen=json.loads((p.WORK/'inputs_manifest.json').read_bytes())
    for name in ('method.freeze.json','pairing_plan.restricted.json'):
        p.require(p.digest(p.WORK/name)==frozen['files'][name]['sha256'],'frozen_pairing_changed')
    plan=json.loads((p.WORK/'pairing_plan.restricted.json').read_bytes())
    plan_by=p.unique(plan['pairs'],lambda r:(r['experiment'],r['target']['item_id']))
    targets={}
    for m in mapping.values():
        targets[(m['experiment'],m['task'],m['item_id'])]=m
        if m['experiment'] in ('E2','E3'):
            pair=plan_by[(m['experiment'],m['item_id'])]
            d=m['donor']; p.require(d==pair['donor'] and pair['target']['cluster']==m['cluster'],'donor_plan_mismatch')
            p.require(int(d['gold_label'])==1-int(m['gold_label']) and d['task']==m['task'] and d['cluster']!=m['cluster'] and d['subject']!=m['subject'],'opposite_donor_identity_mismatch')
    data=p.loader(); pins,tasks,arms,source=data.load_inputs(); pairs,_=data.select_pairs(arms,source)
    baseline={model:(image,text) for model,image,text in pairs}
    changed={}
    for (tag,experiment,unit),row in predictions.items():
        m=mapping[unit]; changed[(p.MODELS[tag],experiment,m['item_id'])]=row['prediction']['probability']
    for unit,row in jev_predictions.items():
        m=mapping[unit]; changed[('JEV-1.14',m['experiment'],m['item_id'])]=row['probability']
    history_checks=0
    for rows in historical.values():
        for r in rows:
            model,experiment,task=r['model'],r['experiment'],r['task']; records=tasks[('mm',task)]; image,_=baseline[model]
            ids=sorted(i for i in records if i in image.predictions and (model,experiment,i) in changed)
            p.require(len(ids)==r['common_valid'] and hashlib.sha256(p.canonical(ids)).hexdigest()==r['support_sha256'],'historical_support_mismatch')
            f=[data.V.features(records[i],image.predictions[i]) for i in ids]
            y=[x['y'] for x in f]; a=[x['p'] for x in f]; b=[changed[(model,experiment,i)] for i in ids]
            close(independent_auc(y,a),r['original_auroc']); close(independent_auc(y,b),r['counterfactual_auroc'])
            close(sum((x>=.5)!=(z>=.5) for x,z in zip(a,b))/len(ids),r['flip_rate']); history_checks+=1
    e0_path=ROOT/'runs/visual-gain-analysis-20261017-v1/visual_gain.json'; pin(e0_path)
    e0=[r for r in json.loads(e0_path.read_bytes()) if r['task'] in p.TASKS]
    for r in e0:
        if r['metric']!='auroc': continue
        image,text=baseline[r['model']]; records=tasks[('mm',r['task'])]
        ids=sorted(set(records)&set(image.predictions)&set(text.predictions))
        y=[data.V.features(records[i],image.predictions[i])['y'] for i in ids]
        a=[data.V.features(records[i],image.predictions[i])['p'] for i in ids]
        b=[data.V.features(records[i],text.predictions[i])['p'] for i in ids]
        close(independent_auc(y,a)-independent_auc(y,b),r['estimate'])
        p.require(len(ids)==r['common_valid'],'historical_e0_support_mismatch'); history_checks+=1
    supports={}; coverage=[]
    for task,expected in zip(p.TASKS,EXPECTED):
        records=tasks[('mm',task)]; ids=set(records)
        for model,(image,text) in baseline.items():
            own=set(records)&set(image.predictions)&set(text.predictions)&image.selected&text.selected
            for condition in p.CONDITIONS:
                own &= {i for i in records if (model,condition,i) in changed}
            coverage.append({'model':model,'task':task,'own_all_four_conditions':len(own)})
            ids &= own
        ids=sorted(ids); p.require(len(ids)==expected,'common_support_count_mismatch'); supports[task]=ids
    out.mkdir(mode=0o700)
    p.dump(out/'fixture_results.json',fixture())
    config={'version':out.name,'replicates':2000,'seed_base':20261012,'seed_parts':['five-model-common-v1','model','experiment','task'],
            'support':'all five models text + text_image + E1/E2/E3 valid intersection per task; no imputation',
            'E0_direction':'text_image minus text','E1_E2_E3_direction':'counterfactual minus original text_image',
            'method':'paired recipient-patient multinomial bootstrap; fixed donor; 95% pointwise percentile, numpy linear quantile',
            'undefined':'single-class AUROC replicate omitted, counted, never redrawn; no CI below two clusters',
            'dependency_limit':'recipient-donor crossed dependence unresolved; donor-patient equal weights are point sensitivity only',
            'donor_weight':'each recipient row weight=1/(number of rows reusing that donor patient within model/task/common support)',
            'E2_labels':'donor label = 1 - recipient label; AUROC donor = 1 - recipient AUROC, not independent evidence',
            'E3':'real opposite-label donor report; artificial conflict, report dependence and report-derived label source confounded',
            'E1':'out-of-distribution constant gray image, cannot establish localization',
            'C1':'only JEV 106 dev has C1/image-only; excluded from five-model comparison',
            'ranking':'no across-task total winner, no multiplicity correction; descriptive intervals',
            'network_requests':0,'model_calls':0,'training':False,'command':f'PYTHONPATH= /usr/local/conda/bin/python -I -S -B {Path(__file__).resolve()} --execute --out NEW_ABSOLUTE_RUN_PATH'}
    p.dump(out/'analysis_config.json',config)
    p.dump(out/'historical_own_support.json',{'counterfactual':historical,'E0':e0})
    p.dump(out/'common_support.restricted.json',supports)
    csv_write(out/'coverage.csv',coverage)
    rows=[]; sensitivity=[]
    for model,(image,text) in baseline.items():
        for task in p.TASKS:
            records=tasks[('mm',task)]; ids=supports[task]
            features=[data.V.features(records[i],image.predictions[i]) for i in ids]
            y=[f['y'] for f in features]; original=[f['p'] for f in features]; clusters=[f['cluster'] for f in features]
            for experiment in ('E0',*p.CONDITIONS):
                if experiment=='E0':
                    a=[data.V.features(records[i],text.predictions[i])['p'] for i in ids]; b=original
                else:
                    a=original; b=[changed[(model,experiment,i)] for i in ids]
                    for i,label,cluster in zip(ids,y,clusters):
                        m=targets[(experiment,task,i)]
                        p.require(label==int(m['gold_label']) and cluster==m['cluster'],'label_cluster_mismatch')
                seed=data.stable_seed('five-model-common-v1',model,experiment,task)
                point,intervals=calculate(y,a,b,clusters,seed,experiment=='E2')
                row={'model':model,'task':task,'experiment':experiment,'n':len(ids),'patient_clusters':len(set(clusters)),
                     'positive_count':sum(y),'support_sha256':hashlib.sha256(p.canonical(ids)).hexdigest(),'seed':seed,**point,'intervals':intervals}
                rows.append(row)
                if experiment in ('E2','E3'):
                    donors=[targets[(experiment,task,i)]['donor'] for i in ids]
                    counts=Counter(d['cluster'] for d in donors); item_counts=Counter(d['item_id'] for d in donors)
                    weights=np.asarray([1/counts[d['cluster']] for d in donors])
                    labels=np.asarray([int(d['gold_label']) for d in donors])
                    recipient=independent_auc(y,b,weights); donor=independent_auc(labels,b,weights)
                    close(recipient+donor,1.)
                    close(donor,p.PreparedMetrics('binary',labels,b).summary(weights,['auroc'])['auroc'])
                    sensitivity.append({'model':model,'task':task,'experiment':experiment,'n':len(ids),
                        'donor_patients':len(counts),'donor_items':len(item_counts),'max_donor_patient_reuse':max(counts.values()),
                        'max_donor_item_reuse':max(item_counts.values()),'unweighted_donor_auroc':independent_auc(labels,b),
                        'donor_patient_equal_auroc':donor,'recipient_patient_equal_donor_weights_auroc':recipient,
                        'weighted_delta_recipient_auroc':recipient-independent_auc(y,a,weights),
                        'weighted_flip_rate':float(np.average((np.asarray(a)>=.5)!=(np.asarray(b)>=.5),weights=weights)),
                        'weight_sum':float(weights.sum()),'ci':None,'crossed_dependence_resolved':False})
                print(json.dumps({'phase':'common_support_bootstrap','groups_done':len(rows),'groups_total':160}),flush=True)
    p.require(len(rows)==160 and history_checks==160,'group_closure_failed')
    p.dump(out/'common_metrics.json',rows); csv_write(out/'common_metrics.csv',rows)
    p.dump(out/'donor_sensitivity.json',sensitivity); csv_write(out/'donor_sensitivity.csv',sensitivity)
    verification={'status':'passed','common_groups_independently_checked':160,'historical_own_support_groups_checked':history_checks,
                  'historical_products_hash_verified':checked_products,'donor_sensitivity_groups_checked':len(sensitivity),
                  'point_method':'pairwise positive-negative weighted comparisons with half credit for ties; separate from PreparedMetrics rank implementation',
                  'api':json.loads((export/'verification.json').read_bytes()),'jev':{'zip_sha256':J.RESULT_SHA,'attempts':attempts,'first_valid':len(jev_predictions),'identity_and_input_hash_verified':True},
                  'common_support_counts':EXPECTED,'common_support_total':sum(EXPECTED)}
    p.dump(out/'independent_verification.json',verification)
    fmt=lambda v:'未定义' if v is None else f'{v:.4f}'
    report=['# 五模型统一视觉反事实分析','',
      '五模型共同支持八任务：'+ '/'.join(map(str,EXPECTED))+'，共1863题；160组均重新计算2000次受者患者配对bootstrap，固定供者，95%逐点percentile CI。',
      'E0为text_image减text；E1/E2/E3为反事实减text_image。历史各模型自己的支持及原CI保留在historical_own_support.json，与本次共同支持分开。',
      'CI尚未解决受者与重复供者之间的交叉依赖；供者患者等权仅为点值敏感性，不是依赖修正。单类AUROC重采样保留为未定义计数，不补抽。',
      'E2供者标签恰为1−受者标签，因此供者AUROC=1−受者AUROC，两者非独立；按受者标签下降不能直接叫一般错误。',
      'E3为人工构造的相反标签真实供者报告，反映报告依赖；gold来自报告抽标签/双labeler一致性和报告冲突过滤，存在标签来源与报告内容的耦合。',
      'E1为分布外恒灰图，变化不能证明病灶定位。仅JEV 106 dev具C1/纯图，不可填充其他模型或纳入五模型比较。',
      '不跨任务平均排名；保留跨零CI、负向结果与任务差异。所有CI是描述性逐点区间，未校正多重比较。','',
      '|模型|E2供者AUROC范围（八任务）|','|---|---|']
    for model in baseline:
        vals=[r['donor_auroc'] for r in rows if r['model']==model and r['experiment']=='E2']
        report.append(f'|{model}|{min(vals):.3f}–{max(vals):.3f}|')
    ds=next(r for r in sensitivity if r['model']=='DeepSeek' and r['task']=='cxr_pneumothorax' and r['experiment']=='E2')
    report+=['',f"DeepSeek气胸E2供者AUROC {ds['unweighted_donor_auroc']:.3f}，供者患者等权后{ds['donor_patient_equal_auroc']:.3f}；方向对重复供者权重敏感。",'',
             '|模型|任务|条件|题/患者|原AUROC|变化后AUROC|ΔAUROC [95%CI]|翻转率|','|---|---|---|---:|---:|---:|---|---:|']
    for r in rows:
        ci=r['intervals']['delta_auroc']
        report.append(f"|{r['model']}|{r['task']}|{r['experiment']}|{r['n']}/{r['patient_clusters']}|{fmt(r['original_auroc'])}|{fmt(r['changed_auroc'])}|{fmt(r['delta_auroc'])} [{fmt(ci['lower'])}, {fmt(ci['upper'])}]|{r['flip_rate']:.2%}|")
    report+=['','完整指标、有效/未定义重采样次数见common_metrics.json/CSV；E2供者AUROC及其CI明确与受者AUROC互补。供者等权E2/E3点值见donor_sensitivity.json/CSV。',
             '审计：四API有效22764、预约22805、unsettled=0；JEV ZIP身份和首次有效核对5691/5727 attempts；9份历史产物哈希一致。历史160组及共同160组AUROC由独立成对排序公式核验，fixture覆盖ties、单类、反向与加权。']
    p.write(out/'REPORT_ZH.md',('\n'.join(report)+'\n').encode())
    pins.recheck()
    for path,sha in audit_pins.items():
        p.require(p.digest(path)==sha,'source_changed_during_run')
    p.dump(out/'source_audit.json',{'sha256':audit_pins,'upstream_loader_pins_rechecked':True})
    files={file.name:{'sha256':p.digest(file),'size_bytes':file.stat().st_size} for file in sorted(out.iterdir()) if file.is_file()}
    p.dump(out/'analysis_manifest.json',{'status':'completed','version':out.name,'groups':len(rows),'new_bootstrap_replicates_per_group':2000,
                                     'files':files,'network_requests':0,'old_files_modified':False})
    print(json.dumps({'status':'completed','out':str(out),'groups':len(rows),'verification':verification},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true'); parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    if args.execute:
        p.require(args.out.is_absolute() and args.out.parent.resolve()==(ROOT/'runs').resolve(),'output_must_be_new_run_under_runs')
        execute(args.out)
    else:
        print(json.dumps({'status':'dry_run','groups':160,'replicates':2000,'out':str(args.out)}))
