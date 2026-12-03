"""Paired patient-cluster evaluation and CART baseline. No model selection."""
from traditional_baselines_common import *
from collections import defaultdict
import argparse,warnings
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score,average_precision_score

B=2000
METRICS=['auroc','auprc','brier','sensitivity','specificity','accuracy']

def cart(age,rr,hr,dbp):
    # Contiguous intervals extend the integer-boundary definition to real measurements.
    return (0 if age<55 else 4 if age<70 else 9)+(0 if rr<21 else 8 if rr<24 else 12 if rr<26 else 15 if rr<30 else 22)+(0 if hr<110 else 4 if hr<140 else 13)+(0 if dbp>=50 else 4 if dbp>=40 else 6 if dbp>=35 else 13)

def cart_predictions(rows):
    valid=[];missing=[]
    for r in rows:
        if r['task']!='ed_critical':continue
        s=r['state'];v=s['triage_vital_signs'];age=s['demographics']['age_years']
        # Topcoded age is unambiguously in CART's >=70 category.
        if age=='89 or older':age=89
        values=[age]+[v.get(k) for k in ['breathing_rate_per_min','heart_rate_bpm','diastolic_bp_mmhg']]
        if any(x is None for x in values):missing.append(r['item_id']);continue
        assert all(np.isfinite(x) for x in values)
        valid.append((r,cart(*values)))
    scores=np.array([v for r,v in valid],float);y=np.array([r['y'] for r,v in valid]);fold=np.array([r['fold'] for r,v in valid]);p=np.full(len(y),np.nan);audit=[]
    for k in range(5):
        tr=fold!=k;te=fold==k
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            m=LogisticRegression(C=1.,max_iter=2000,tol=1e-10).fit(scores[tr,None],y[tr])
        p[te]=m.predict_proba(scores[te,None])[:,1]
        audit.append(dict(fold=k,train_n=int(tr.sum()),test_n=int(te.sum()),slope=float(m.coef_[0,0]),intercept=float(m.intercept_[0])))
    result=[]
    for j,(r,s) in enumerate(valid):
        result += [dict(item_id=r['item_id'],task='ed_critical',model='CART-raw',score=float(s),y=r['y']),dict(item_id=r['item_id'],task='ed_critical',model='CART-OOF',p=float(p[j]),y=r['y'])]
    dump(WORK/'cart/predictions.restricted.json',result)
    dump(WORK/'cart/audit.json',dict(complete=len(valid),missing=len(missing),folds=audit,missing_ids_sha256=anon(sorted(missing)),definition_source='nliulab/mimic4ed-benchmark@091ed6f7ee6b94437766044cd38672fcdc504f52/Benchmark_scripts/helpers.py#add_score_CART'))
    return result

def weights(clusters,name):
    u,c=np.unique(clusters,return_inverse=True)
    seed=int(anon(['bootstrap',SEED,name])[:12],16)
    w=np.random.default_rng(seed).multinomial(len(u),np.full(len(u),1/len(u)),size=B)
    return np.vstack([np.ones(len(c)),w[:,c]])

def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)

def stats(y,p,w,probability=True,decision=None):
    y=np.asarray(y);p=np.asarray(p);order=np.argsort(p,kind='stable');ps=p[order];ys=y[order];ww=w[:,order]
    starts=np.r_[0,np.flatnonzero(np.diff(ps)!=0)+1]
    pos=np.add.reduceat(ww*ys,starts,axis=1);neg=np.add.reduceat(ww*(1-ys),starts,axis=1)
    auc=divide((pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1),pos.sum(axis=1)*neg.sum(axis=1))
    pos=pos[:,::-1];neg=neg[:,::-1]
    precision=divide(np.cumsum(pos,axis=1),np.cumsum(pos+neg,axis=1))
    ap=divide(np.nansum(pos*precision,axis=1),pos.sum(axis=1))
    assert abs(auc[0]-roc_auc_score(y,p))<1e-12
    assert abs(ap[0]-average_precision_score(y,p))<1e-12
    out=dict(auroc=auc,auprc=ap)
    if probability:
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        d=p>=.5 if decision is None else decision
        out.update(brier=(w@((p-y)**2))/w.sum(axis=1),sensitivity=divide(w@(d*y),w@y),specificity=divide(w@((~d)*(1-y)),w@(1-y)),accuracy=(w@(d==y))/w.sum(axis=1))
    return out

def interval(x):
    valid=x[1:][np.isfinite(x[1:])];assert len(valid)>0
    a,b=np.quantile(valid,[.025,.975]);return dict(estimate=float(x[0]),ci_low=float(a),ci_high=float(b),valid_boot=len(valid))

def references():
    groups=defaultdict(dict);pins={}
    path=ROOT/'runs/medical-specialist-eval-20261102-v1/reference/features.jsonl.gz'
    manifest=json.loads((path.parent/'manifest.json').read_text());assert sha(path)==manifest['features_sha256'];pins[str(path.relative_to(ROOT))]=sha(path)
    def add(model,condition,task,i,f):
        if f['answer_valid'] and f['probability_valid'] and f['probability_complete']:
            groups[condition,task].setdefault(model,{})[i]=dict(p=f['p'],y=f['y'])
    with gzip.open(path,'rt') as f:
        for r in map(json.loads,f):
            if r['scope']=='mm' and (r['task'] in RISK or r['task'] in CXR) and r['condition'] in ['text','text_image']:
                for i,v in r['features'].items():add(r['model'],r['condition'],r['task'],i,v)
    for model in ['Lingshu-32B','HuatuoGPT-Vision-34B']:
        path=ROOT/'runs/medical-specialist-eval-20261102-v1/results'/model/'scoring_features.jsonl.gz'
        assert sha(path)==json.loads((path.parent/'scoring_manifest.json').read_text())['features_sha256'];pins[str(path.relative_to(ROOT))]=sha(path)
        with gzip.open(path,'rt') as f:
            for r in map(json.loads,f):
                if r['scope']=='mm' and (r['task'] in RISK or r['task'] in CXR) and r['condition'] in ['text','text_image']:
                    add(model,r['condition'],r['task'],r['item_id'],r['features'])
    return groups,pins

def evaluate_panel(name,task,models,reg,metrics,paired,supports):
    ids=sorted(set.intersection(*(set(v) for v in models.values())))
    assert ids
    y=np.array([reg[i]['y'] for i in ids]);clusters=[reg[i]['cluster_id'] for i in ids]
    w=weights(clusters,name+':'+task);cache={}
    base=dict(panel=name,task=task,n=len(ids),patients=len(set(clusters)),positive=int(y.sum()),support_sha256=anon(ids))
    supports.append(dict(**base,item_ids=ids))
    for model,fs in models.items():
        assert all(fs[i]['y']==reg[i]['y'] for i in ids),(name,task,model)
        isprob='p' in fs[ids[0]];p=np.array([fs[i]['p' if isprob else 'score'] for i in ids])
        ss=stats(y,p,w,isprob);cache[model]=ss
        for metric,v in ss.items():metrics.append(dict(**base,model=model,metric=metric,**interval(v)))
    for left in ['LR','CatBoost','CART-raw','CART-OOF','DenseNet121-CheXpert']:
        if left not in cache:continue
        for right in ['JEV-1.14','GPT','GPT-reader','Gemini-reader','DeepSeek-reader','GLM-reader']:
            if right not in cache:continue
            for metric in cache[left].keys()&cache[right].keys():paired.append(dict(**base,left=left,right=right,metric=metric,**interval(cache[left][metric]-cache[right][metric])))
    print(name,task,len(ids),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--part',choices=['risk','cxr'],required=True);a=ap.parse_args()
    rows=load();reg={r['item_id']:r for r in rows};groups,pins=references();metrics=[];paired=[];supports=[]
    if a.part=='risk':
        cartrows=cart_predictions(rows);new=defaultdict(dict)
        oldcal_path=ROOT/'runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json'
        pins[str(oldcal_path.relative_to(ROOT))]=sha(oldcal_path)
        oldcal={r['task']:r for r in json.loads(oldcal_path.read_text())}
        unhashed={anon(i):i for i in reg}
        for task in RISK:
            path=WORK/'tabular'/task/'predictions.restricted.json';pins[str(path.relative_to(ROOT))]=sha(path)
            for r in json.loads(path.read_text()):new[task].setdefault(r['model'],{})[r['item_id']]=r
            evaluate_panel('risk_full',task,new[task],reg,metrics,paired,supports)
            old=groups['text',task].copy()
            if task.startswith('inp_'):old.pop('HuatuoGPT-Vision-34B')
            evaluate_panel('table2a',task,dict(old,**new[task]),reg,metrics,paired,supports)
            cr=oldcal[task];cal={}
            for model in ['JEV-1.14','GPT']:
                cal[model]={unhashed[h]:dict(y=int(y),p=float(p)) for h,y,p in zip(cr['item_sha256'],cr['y'],cr['models'][model]['platt'])}
            evaluate_panel('risk_calibrated_reference',task,dict(cal,**new[task]),reg,metrics,paired,supports)
        cc={m:{r['item_id']:r for r in cartrows if r['model']==m} for m in ['CART-raw','CART-OOF']}
        evaluate_panel('cart_complete','ed_critical',cc,reg,metrics,paired,supports)
        mm={m:groups['text','ed_critical'][m] for m in ['JEV-1.14','GPT']};mm.update(new['ed_critical']);mm.update(cc)
        evaluate_panel('cart_matched','ed_critical',mm,reg,metrics,paired,supports)
    else:
        path=WORK/'cxr/predictions.restricted.json';pins[str(path.relative_to(ROOT))]=sha(path);new=defaultdict(dict)
        for r in json.loads(path.read_text()):new[r['task']][r['item_id']]=r
        readers={}
        for reader in ['gpt','gemini','deepseek','glm']:
            path=ROOT/f'runs/reader-alignment-20261010/{reader}/readings.json';pins[str(path.relative_to(ROOT))]=sha(path);readers[reader]=json.loads(path.read_text())
        for task in CXR:
            cls={'DenseNet121-CheXpert':new[task]}
            evaluate_panel('cxr_full',task,cls,reg,metrics,paired,supports)
            evaluate_panel('table2c',task,dict(groups['text_image',task],**cls),reg,metrics,paired,supports)
            label='Pleural Effusion' if task=='cxr_pleural_effusion' else CXR[task]
            rr={}
            for key,name in [('gpt','GPT'),('gemini','Gemini'),('deepseek','DeepSeek'),('glm','GLM')]:
                rr[name+'-reader']={r['item_id']:dict(y=r['y'],p=readers[key][r['case_id']]['finding_probabilities'][label]) for r in rows if r['task']==task}
            evaluate_panel('image_only',task,dict(rr,**cls),reg,metrics,paired,supports)
    out=WORK/'scores';out.mkdir(exist_ok=True)
    savecsv(out/f'{a.part}_metrics.csv',metrics);savecsv(out/f'{a.part}_paired.csv',paired)
    dump(out/f'{a.part}_supports.restricted.json',supports)
    dump(out/f'{a.part}_manifest.json',dict(sources=pins,bootstrap=B,seed=SEED,interval='patient-cluster paired percentile; fitted OOF predictions held fixed; no multiplicity correction',metric_rows=len(metrics),paired_rows=len(paired)))

if __name__=='__main__':main()
