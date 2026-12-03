#!/usr/bin/env python3
"""Execute the three offline analyses in tmp/aditional—analyze.docx. No model calls."""
from pathlib import Path
import csv, gzip, hashlib, importlib.util, json, sys, warnings, zipfile
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/additional_analysis_20261105'
MODELS = ['JEV-1.14', 'GPT', 'Gemini', 'DeepSeek', 'GLM']
READERS = ['gpt', 'gemini', 'deepseek', 'glm']
DOWNSTREAM = ['JEV', 'JEV-1.14', 'Microsoft decision-1']
CXR = ['cxr_atelectasis','cxr_cardiomegaly','cxr_consolidation','cxr_edema','cxr_lung_opacity','cxr_pleural_effusion','cxr_pneumothorax','cxr_support_devices']
RISK = ['ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']
LABELS = ['Atelectasis','Cardiomegaly','Consolidation','Edema','Lung opacity','Pleural effusion','Pneumothorax','Support devices','ED critical','72h ED return','Inpatient death','ICU after 24h']
B = 2000
PINS = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()


def source(relative, expected=None):
    path=ROOT/relative; value=digest(path)
    if expected is not None: assert value==expected, f'Hash mismatch: {relative}'
    PINS[str(relative)]={'sha256':value,'bytes':path.stat().st_size,'verified_prior_pin':expected is not None}
    return path


def read(relative, expected=None):
    return json.loads(source(relative,expected).read_text())


def anonymous(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()


def seed(name): return int(hashlib.sha256(('20261105:'+name).encode()).hexdigest()[:12],16)


def save(name, rows):
    assert rows
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def weights(clusters, name):
    u,c=np.unique(np.asarray(clusters,dtype=str),return_inverse=True)
    w=np.random.default_rng(seed(name)).multinomial(len(u),np.full(len(u),1/len(u)),size=B)
    return np.vstack([np.ones(len(c)), w[:,c]])


def ratio(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)


def metric(row,name,values):
    values=np.asarray(values); assert np.isfinite(values[0]),(name,values[0])
    boot=values[1:]; valid=boot[np.isfinite(boot)]; assert len(valid)>0
    lo,hi=np.quantile(valid,[.025,.975])
    row.update({name:float(values[0]),name+'_lo':float(lo),name+'_hi':float(hi),name+'_valid_boot':int(len(valid))})


def aucs(y,p,w):
    order=np.argsort(p,kind='stable'); ys=np.asarray(y)[order]; ps=np.asarray(p)[order]; ww=w[:,order]
    starts=np.r_[0,np.flatnonzero(np.diff(ps)!=0)+1]
    pos=np.add.reduceat(ww*ys,starts,axis=1); neg=np.add.reduceat(ww*(1-ys),starts,axis=1)
    numerator=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)
    return ratio(numerator,pos.sum(axis=1)*neg.sum(axis=1))


def threshold90(negative):
    negative=np.sort(negative); assert len(negative)>0
    # p>=t is positive: move strictly above the ceil(0.9*n)-th negative.
    return float(np.nextafter(negative[int(np.ceil(.9*len(negative)))-1], np.inf))


def crossfit(y,p,folds):
    q=np.full(len(y),np.nan); decision=np.zeros(len(y),bool); audit=[]
    # Clipping only makes the logit finite; raw scores/decisions are unchanged.
    pc=np.clip(p,1e-6,1-1e-6); x=(np.log(pc)-np.log1p(-pc))[:,None]
    for fold in range(5):
        te=folds==fold;tr=~te;assert te.any() and len(np.unique(y[tr]))==2
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-10).fit(x[tr],y[tr])
        q[te]=lr.predict_proba(x[te])[:,1]
        threshold=threshold90(p[tr & (y==0)]); decision[te]=p[te]>=threshold
        audit.append(dict(fold=fold,train_n=int(tr.sum()),test_n=int(te.sum()),train_positive=int(y[tr].sum()),test_positive=int(y[te].sum()),threshold=threshold,train_specificity=float((p[tr&(y==0)]<threshold).mean()),platt_slope=float(lr.coef_[0,0]),platt_intercept=float(lr.intercept_[0])))
    assert np.isfinite(q).all()
    return q,decision,audit


def classify(y,p,q,d,w):
    result={}; raw=p>=.5;cal=q>=.5
    pos=w@y; neg=w@(1-y)
    for label,pred in [('raw',raw),('platt',cal),('oof90',d)]:
        result[label+'_sensitivity']=ratio(w@(pred*y),pos)
        result[label+'_fnr']=1-result[label+'_sensitivity']
        result[label+'_specificity']=ratio(w@((~pred)*(1-y)),neg)
    result['platt_net_sensitivity_gain']=result['platt_sensitivity']-result['raw_sensitivity']
    result['platt_recovered_fraction_of_raw_fn']=ratio(w@(y*(~raw)*cal),w@(y*(~raw)))
    result['platt_new_fn_fraction_of_positive']=ratio(w@(y*raw*(~cal)),pos)
    return result


def decompose(x,w):
    # Balanced record x reader x downstream fixed-effects ANOVA after record centering.
    n,r,d=x.shape; z=x-x.mean(axis=(1,2),keepdims=True)
    mean=(w@z.reshape(n,-1)/w.sum(axis=1)[:,None]).reshape(-1,r,d)
    reader=mean.mean(axis=2); downstream=mean.mean(axis=1)
    inter=mean-reader[:,:,None]-downstream[:,None,:]
    component=np.stack([d*(reader**2).sum(axis=1),r*(downstream**2).sum(axis=1),(inter**2).sum(axis=(1,2))],axis=1)
    total=(w@(z*z).sum(axis=(1,2)))/w.sum(axis=1)
    explained=component.sum(axis=1)
    assert np.all(explained<=total+1e-12)
    # Complement: let each record have its own reader/downstream effects before summing SS.
    a=z.mean(axis=2);b=z.mean(axis=1);h=z-a[:,:,None]-b[:,None,:]
    local=np.stack([d*(a*a).sum(axis=1),r*(b*b).sum(axis=1),(h*h).sum(axis=(1,2))],axis=1)
    assert np.allclose(local.sum(axis=1),(z*z).sum(axis=(1,2)),rtol=1e-10,atol=1e-12)
    localmean=w@local/w.sum(axis=1)[:,None]
    result={'module_explained_fraction':ratio(explained,total),'residual_fraction':1-ratio(explained,total),'within_record_rms':np.sqrt(total/(r*d))}
    for j,k in enumerate(['reader','downstream','interaction']):
        result[k+'_share']=ratio(component[:,j],explained)
        result[k+'_of_total']=ratio(component[:,j],total)
        result['recordwise_'+k+'_share']=ratio(localmean[:,j],total)
    result['reader_minus_downstream_share']=result['reader_share']-result['downstream_share']
    result['recordwise_reader_minus_downstream_share']=result['recordwise_reader_share']-result['recordwise_downstream_share']
    return result


def selfcheck():
    y=np.array([0,1,0,1,0]);p=np.array([.2,.2,.4,.9,.4]);w=np.array([[1,1,1,1,1],[2,1,3,4,2]])
    for k in range(2): assert abs(aucs(y,p,w)[k]-roc_auc_score(y,p,sample_weight=w[k]))<1e-12
    for neg in [np.arange(10)/10,np.array([.1]*5+[.9]*5),np.ones(3)]:
        assert np.mean(neg<threshold90(neg))>=.9
    x=np.arange(6)[:,None,None]*.01+np.array([-.1,.1])[None,:,None]+np.array([-.03,0,.03])[None,None,:]
    z=decompose(x,np.ones((2,6)));assert abs(z['interaction_share'][0])<1e-20 and abs(z['module_explained_fraction'][0]-1)<1e-12
    x=np.zeros((4,2,2));x[0]=[[.1,-.1],[-.1,.1]];x[1:]=x[0]
    z=decompose(x,np.ones((2,4)));assert abs(z['interaction_share'][0]-1)<1e-12
    return {'weighted_tied_auc_vs_sklearn':True,'threshold_ties_and_all_one_scores':True,'known_additive_and_interaction_decomposition':True}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks=selfcheck()
    doc=source('tmp/aditional—analyze.docx');xml=ET.fromstring(zipfile.ZipFile(doc).read('word/document.xml'));ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    paragraphs=[''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in xml.findall('.//w:p',ns)]
    (OUT/'REQUEST_EXTRACTED.txt').write_text('\n'.join(paragraphs)+'\n')
    ref=read('runs/medical-specialist-eval-20261102-v1/reference/manifest.json')
    registry=read('runs/mm-v3-formal-resume-20261007/selection_registry.json',ref['sources']['runs/mm-v3-formal-resume-20261007/selection_registry.json']['sha256'])
    registry={r['item_id']:r for r in registry}
    tasks={t:sorted(i for i,r in registry.items() if r['task']==t) for t in CXR+RISK}
    gold={}; gold_field={}
    gp='staging/v3-mm-20261003/gold.jsonl.gz'
    with gzip.open(source(gp,ref['sources'][gp]['sha256']),'rt') as f:
        for line in f:
            g=json.loads(line)
            if g['item_id'] in registry and registry[g['item_id']]['task'] in tasks:
                gold[g['item_id']]=int(g['answer']['label'])
                if registry[g['item_id']]['task'] in CXR:gold_field[g['item_id']]=g['rule_output']['chexpert_column']
    features={}
    with gzip.open(source('runs/medical-specialist-eval-20261102-v1/reference/features.jsonl.gz',ref['features_sha256']),'rt') as f:
        for line in f:
            r=json.loads(line)
            if r['scope']=='mm' and r['task'] in CXR and r['condition']=='text_image' and r['model'] in MODELS:
                features[r['task'],r['model']]=r['features']
    assert len(features)==40
    old=read('runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json')
    oldfold={}
    for r in old:
        for c,fold in zip(r['cluster_sha256'],r['folds']):
            assert c not in oldfold or oldfold[c]==int(fold)
            oldfold[c]=int(fold)
    allclusters={registry[i]['cluster_id'] for t in CXR for i in tasks[t]}
    new=sorted([c for c in allclusters if anonymous(c) not in oldfold],key=lambda c:(anonymous(['patient-fold',20261012,c]),c))
    newfold={c:j%5 for j,c in enumerate(new)}
    foldmap={c:oldfold[anonymous(c)] if anonymous(c) in oldfold else newfold[c] for c in allclusters}
    foldmeta={'existing_risk_patients':len(oldfold),'cxr_patients':len(allclusters),'cxr_existing_assignment':len(allclusters)-len(new),'new_cxr_patients':len(new),'cxr_counts_per_fold':{k:sum(f==k for f in foldmap.values()) for k in range(5)}}
    a1=[];coverage=[];audit=[];contrasts=[];oof=[];riskrows=[];support=[]
    for task in CXR:
        valid={m:{i for i,v in features[task,m].items() if v['answer_valid'] and v['probability_valid'] and v['probability_complete']} for m in MODELS}
        ids=sorted(set(tasks[task]).intersection(*(valid[m] for m in MODELS)))
        y=np.array([gold[i] for i in ids]);clusters=[registry[i]['cluster_id'] for i in ids];folds=np.array([foldmap[c] for c in clusters]);w=weights(clusters,'a1:'+task)
        support.extend({'analysis':'A1','task':task,'item_sha256':anonymous(i),'cluster_sha256':anonymous(registry[i]['cluster_id']),'fold':int(folds[k])} for k,i in enumerate(ids))
        cache={}
        for m in MODELS:
            fs=features[task,m];assert set(fs)<=set(tasks[task])
            coverage.append(dict(task=task,model=m,selected=len(tasks[task]),valid=len(valid[m]),field_completeness=len(valid[m])/len(tasks[task]),common_n=len(ids)))
            p=np.array([fs[i]['p'] for i in ids]);assert np.all(y==[fs[i]['y'] for i in ids]);q,d,aa=crossfit(y,p,folds)
            audit.extend(dict(task=task,model=m,**a) for a in aa)
            rr=dict(task=task,model=m,n=len(ids),patients=len(set(clusters)),positive=int(y.sum()),negative=int((1-y).sum()),raw_fn=int(((p<.5)&(y==1)).sum()),platt_fn=int(((q<.5)&(y==1)).sum()),raw_fn_recovered=int(((p<.5)&(q>=.5)&(y==1)).sum()),new_fn_after_platt=int(((p>=.5)&(q<.5)&(y==1)).sum()),field_completeness=len(valid[m])/len(tasks[task]))
            cc=classify(y,p,q,d,w);cache[m]=cc
            for k,v in cc.items():
                if np.isfinite(v[0]): metric(rr,k,v)
                else: rr[k]=None
            metric(rr,'raw_auroc',aucs(y,p,w));a1.append(rr)
            for k,i in enumerate(ids): oof.append(dict(task=task,model=m,item_sha256=anonymous(i),cluster_sha256=anonymous(clusters[k]),fold=int(folds[k]),y=int(y[k]),raw=float(p[k]),platt=float(q[k]),oof90_positive=bool(d[k])))
        for m in MODELS[1:]:
            rr=dict(task=task,left='JEV-1.14',right=m,n=len(ids))
            for k in ['raw_sensitivity','platt_sensitivity','oof90_sensitivity','oof90_specificity']:
                metric(rr,k+'_gap',cache['JEV-1.14'][k]-cache[m][k])
            metric(rr,'oof90_minus_raw_gap',cache['JEV-1.14']['oof90_sensitivity']-cache[m]['oof90_sensitivity']-cache['JEV-1.14']['raw_sensitivity']+cache[m]['raw_sensitivity'])
            contrasts.append(rr)
        print('A1',task,len(ids),flush=True)
    # Reuse, rather than refit, the pre-existing four risk OOF calibration arrays.
    for r in old:
        y=np.array(r['y']);w=weights(r['cluster_sha256'],'risk_oof:'+r['task'])
        for m,pred in r['models'].items():
            p=np.array(pred['raw']);q=np.array(pred['platt']);cc=classify(y,p,q,p>=.5,w)
            rr=dict(task=r['task'],model=m,n=len(y),positive=int(y.sum()),raw_fn=int(((p<.5)&(y==1)).sum()),platt_fn=int(((q<.5)&(y==1)).sum()))
            for k,v in cc.items():
                if not k.startswith('oof90') and np.isfinite(v[0]):metric(rr,k,v)
            riskrows.append(rr)
    mainpins=read('runs/paper-main-scoring-v3/manifest.json')['sources'];readercomplete=[];reader_semantics=[]
    expected_fields={'No Finding','Enlarged Cardiomediastinum','Cardiomegaly','Lung Opacity','Lung Lesion','Edema','Consolidation','Pneumonia','Atelectasis','Pneumothorax','Pleural Effusion','Pleural Other','Fracture','Support Devices'}
    for reader in READERS:
        f=f'runs/local-systemone-20261010/frozen/tasks/reading_{reader}.jsonl';cases={};records=0
        for line in source(f,mainpins[f]['sha256']).read_text().splitlines():
            r=json.loads(line);probs=r['state']['chest_radiograph_ai_reading']['finding_probabilities'];assert set(probs)<=expected_fields
            if r['case_id'] in cases: assert probs==cases[r['case_id']]
            cases[r['case_id']]=probs;records+=1
        valid=lambda v:type(v) in (float,int) and np.isfinite(v) and 0<=v<=1
        counts=[sum(valid(v) for v in p.values()) for p in cases.values()]
        readercomplete.append(dict(reader=reader,task_records=records,unique_cases=len(cases),requested_per_case=14,requested_fields=14*len(cases),valid_fields=sum(counts),complete_cases=sum(c==14 for c in counts),field_completeness=sum(counts)/(14*len(cases))))
        for task in CXR:
            ids=tasks[task]; y=np.array([gold[i] for i in ids]);p=np.array([cases[registry[i]['case_id']][gold_field[i]] for i in ids]);clusters=[registry[i]['cluster_id'] for i in ids]
            w=weights(clusters,'reader_semantics:'+task);positive=p>=.5
            rr=dict(task=task,reader=reader,n=len(ids),positive=int(y.sum()),fn=int(((~positive)&(y==1)).sum()))
            for k,v in [('raw_sensitivity',ratio(w@(positive*y),w@y)),('raw_fnr',ratio(w@((~positive)*y),w@y)),('raw_specificity',ratio(w@((~positive)*(1-y)),w@(1-y))),('raw_auroc',aucs(y,p,w))]:metric(rr,k,v)
            reader_semantics.append(rr)
    save('A1_cxr_metrics',a1);save('A1_field_completeness',coverage);save('A1_paired_model_contrasts',contrasts);save('A1_fold_fit_audit',audit);save('A1_reader_joint_completeness',readercomplete);save('A1_existing_risk_oof',riskrows)
    save('A1_reader_joint_semantics',reader_semantics)
    with gzip.open(OUT/'A1_oof_predictions.hashed.jsonl.gz','wt') as f:
        for r in oof:f.write(json.dumps(r)+'\n')
    dump('fold_assignment_summary.json',foldmeta)
    # Full 4 x 3 grid plus 4 x 2 sensitivity excluding the historical JEV 1.13 arm.
    inv='runs/paper-scoring-sources-v1/source_inventory.csv';preds={}
    for r in csv.DictReader(source(inv,ref['sources'][inv]['sha256']).open()):
        if r['main_candidate']=='True' and r['condition']=='reading' and r['model'] in DOWNSTREAM:
            preds[r['reader'],r['model']]=read(r['source_predictions'],r['sha256'])
    assert len(preds)==12
    a2=[];a2cells=[]
    for task in CXR+RISK:
        ids=sorted(i for i in tasks[task] if all(i in p and p[i].get('kind')=='noul' and type(p[i].get('probability')) in (int,float) and np.isfinite(p[i]['probability']) and 0<=p[i]['probability']<=1 for p in preds.values()))
        clusters=[registry[i]['cluster_id'] for i in ids];x=np.array([[[preds[r,d][i]['probability'] for d in DOWNSTREAM] for r in READERS] for i in ids]);w=weights(clusters,'a2:'+task)
        support.extend({'analysis':'A2','task':task,'item_sha256':anonymous(i),'cluster_sha256':anonymous(registry[i]['cluster_id']),'fold':''} for i in ids)
        for name,xx in [('4x3',x),('4x2_audited',x[:,:,1:])]:
            rr=dict(task=task,grid=name,selected=len(tasks[task]),n=len(ids),patients=len(set(clusters)),positive=sum(gold[i] for i in ids))
            for k,v in decompose(xx,w).items(): metric(rr,k,v)
            a2.append(rr)
        for r,reader in enumerate(READERS):
            for d,down in enumerate(DOWNSTREAM):a2cells.append(dict(task=task,reader=reader,downstream=down,n=len(ids),mean_probability=float(x[:,r,d].mean()),auroc=float(roc_auc_score([gold[i] for i in ids],x[:,r,d]))))
        print('A2',task,len(ids),flush=True)
    save('A2_variance_decomposition',a2);save('A2_cell_means_and_auroc',a2cells)
    # Frozen successful counterfactual outputs, with existing source hash verification.
    jp=source('scripts/analyze_visual_counterfactual_jev_20261018.py');spec=importlib.util.spec_from_file_location('additional_cf_loader',jp);J=importlib.util.module_from_spec(spec);sys.modules[spec.name]=J;spec.loader.exec_module(J)
    mapping,jpred,_,_=J.load_jev();mapping_api,apred,export,_=J.p.load_comparison('98e5d0d4efddf0c241d8502adc40135e39d6988ba0fb375acae830888950627c');assert mapping==mapping_api
    source('jev_visual_counterfactual_results_20261017_v1.zip',J.RESULT_SHA)
    source('scripts/analyze_visual_counterfactual_20261017.py',J.PARENT_SHA)
    source('runs/visual-counterfactual-20261017-v1/local_mapping.restricted.jsonl','b70972f3e07ba8cb28aa6465ea46d14070ce9ed80dcac2675aac7dfecefdc2d1')
    source(str((export/'predictions.restricted.jsonl').relative_to(J.ROOT)),'3b26a9c0fac51d1dbbebaa1ff09b3f492aa133c292ccb94902e7d0c8bf955439')
    common=read('runs/visual-counterfactual-five-model-common-20261021-v1/common_support.restricted.json')
    prior=list(csv.DictReader(source('runs/visual-counterfactual-five-model-common-20261021-v1/common_metrics.csv').open()))
    prior={(r['task'],r['model'],r['experiment']):r for r in prior}
    lookup={(m['experiment'],m['item_id']):u for u,m in mapping.items()};a3=[];a3contrast=[]
    for task in CXR:
        ids=common[task];y=np.array([gold[i] for i in ids]);clusters=[registry[i]['cluster_id'] for i in ids];w=weights(clusters,'a3:'+task);cache={}
        support.extend({'analysis':'A3','task':task,'item_sha256':anonymous(i),'cluster_sha256':anonymous(registry[i]['cluster_id']),'fold':''} for i in ids)
        for model in MODELS:
            ps={}
            for exp in ['E2','E3']:
                units=[lookup[exp,i] for i in ids]
                assert all(mapping[u]['gold_label']==bool(y[k]) and mapping[u]['cluster']==clusters[k] for k,u in enumerate(units))
                ps[exp]=np.array([jpred[u]['probability'] if model=='JEV-1.14' else apred[model.lower(),exp,u]['prediction']['probability'] for u in units])
            a=aucs(y,ps['E2'],w);b=aucs(y,ps['E3'],w);delta=b-a
            assert abs(a[0]-float(prior[task,model,'E2']['changed_auroc']))<1e-12
            assert abs(b[0]-float(prior[task,model,'E3']['changed_auroc']))<1e-12
            p=ps['E3'];high=np.maximum(p,1-p)>=.9;wrong=(p>=.5)!=y;hc=high&wrong
            cache[model]={'delta':delta,'high_conf_error_all':ratio(w@hc,w.sum(axis=1))}
            rr=dict(task=task,model=model,n=len(ids),patients=len(set(clusters)),positive=int(y.sum()),E3_high_conf_n=int(high.sum()),E3_high_conf_wrong_n=int(hc.sum()))
            for k,v in [('E2_auroc',a),('E3_auroc',b),('delta_auroc_E3_minus_E2',delta),('E3_high_conf_error_all',ratio(w@hc,w.sum(axis=1))),('E3_error_given_high_conf',ratio(w@hc,w@high)),('E3_high_conf_fraction',ratio(w@high,w.sum(axis=1))),('E3_error_rate',ratio(w@wrong,w.sum(axis=1)))]:
                if np.isfinite(v[0]):metric(rr,k,v)
                else:rr[k]=None
            a3.append(rr)
        for m in MODELS[1:]:
            rr=dict(task=task,left='JEV-1.14',right=m,n=len(ids))
            metric(rr,'difference_in_delta',cache['JEV-1.14']['delta']-cache[m]['delta'])
            metric(rr,'E3_high_conf_error_gap',cache['JEV-1.14']['high_conf_error_all']-cache[m]['high_conf_error_all'])
            a3contrast.append(rr)
        print('A3',task,len(ids),flush=True)
    save('A3_E2_E3_paired',a3);save('A3_between_model_paired',a3contrast);save('analysis_support.hashed',support)
    checks.update({'E2_E3_auroc_points_reproduced':80,'all_bootstraps_patient_clustered':True,'no_patient_fold_overlap':True,'reader_unique_cases_deduplicated':True})
    dump('verification.json',checks)
    makeplots(a1,a2,a3)
    source(str(Path(__file__).relative_to(ROOT)))
    dump('manifest.json',dict(version='additional-docx-20261105-v1',replicates=B,confidence=.95,seed_rule='first 12 SHA256 hex of 20261105:analysis:task',bootstrap='paired patient cluster multinomial; percentile; 2000; fixed fitted OOF predictions and fixed donor assignments',folds=foldmeta,network_or_model_calls=0,sources=PINS,outputs={p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in OUT.iterdir() if p.is_file() and p.name not in ['manifest.json','REPORT_ZH.md']}))
    print('DONE',OUT,flush=True)


def makeplots(a1,a2,a3):
    colors=['#176B8B','#D4533D','#8A65AD','#2B967A','#BC8B26']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,4,figsize=(15,6.4),sharex=True)
    for ax,task,label in zip(axes.flat,CXR,LABELS):
        for j,m in enumerate(MODELS):
            r=next(r for r in a1 if r['task']==task and r['model']==m);a=r['raw_sensitivity'];b=r['oof90_sensitivity']
            ax.plot([a,b],[j,j],color=colors[j],lw=2);ax.scatter(a,j,facecolors='white',edgecolors=colors[j],s=44,zorder=3);ax.scatter(b,j,color=colors[j],s=34,zorder=3)
            ax.text(1.015,j,f"{100*r['field_completeness']:.1f}%",fontsize=8,va='center',transform=ax.get_yaxis_transform())
        ax.set(yticks=range(5),yticklabels=MODELS,xlim=(-.03,1.03),title=label,xlabel='Sensitivity');ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    fig.suptitle('Raw threshold 0.5 (open) to held-out sensitivity at train specificity 90% (filled)\nRight annotations: valid-field coverage on all selected task records',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(OUT/'A1_sensitivity_dumbbell.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'A1_sensitivity_dumbbell.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    rows=[next(r for r in a2 if r['task']==t and r['grid']=='4x3') for t in CXR+RISK];bottom=np.zeros(12)
    for k,c,label in [('reader','#338BA5','Reader'),('downstream','#D89640','Downstream'),('interaction','#8E6AA5','Interaction')]:
        v=np.array([r[k+'_share'] for r in rows]);axes[0].bar(range(12),v,bottom=bottom,color=c,label=label);bottom+=v
    axes[0].set(ylabel='Share of explained module variation',ylim=(0,1));axes[0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.15))
    axes[1].bar(range(12),[r['module_explained_fraction'] for r in rows],color='#5E7482');axes[1].set(ylabel='Explained / all\nwithin-record variation',ylim=(0,1),xticks=range(12),xticklabels=LABELS)
    for ax in axes:ax.axvline(7.5,color='black',ls='--',lw=1);ax.grid(axis='y',alpha=.15)
    plt.setp(axes[1].get_xticklabels(),rotation=35,ha='right');fig.tight_layout();fig.savefig(OUT/'A2_variance_decomposition.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'A2_variance_decomposition.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True,gridspec_kw={'height_ratios':[2,1]});bottom=np.zeros(12)
    for k,c,label in [('reader','#338BA5','Reader'),('downstream','#D89640','Downstream'),('interaction','#8E6AA5','Interaction')]:
        v=np.array([r['recordwise_'+k+'_share'] for r in rows]);axes[0].bar(range(12),v,bottom=bottom,color=c,label=label);bottom+=v
    axes[0].set(ylabel='Share of all within-record variation',ylim=(0,1));axes[0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.15))
    key='recordwise_reader_minus_downstream_share';v=np.array([r[key] for r in rows]);lo=np.array([r[key+'_lo'] for r in rows]);hi=np.array([r[key+'_hi'] for r in rows])
    axes[1].errorbar(range(12),v,yerr=[v-lo,hi-v],fmt='o',color='#334F5C');axes[1].axhline(0,color='black',lw=1,ls='--');axes[1].set(ylabel='Reader minus downstream\nshare (paired 95% CI)',xticks=range(12),xticklabels=LABELS)
    for ax in axes:ax.axvline(7.5,color='black',ls='--',lw=1);ax.grid(axis='y',alpha=.15)
    plt.setp(axes[1].get_xticklabels(),rotation=35,ha='right');fig.suptitle('Complementary decomposition: allow module effects to vary by record',y=1.02);fig.tight_layout();fig.savefig(OUT/'A2_recordwise_decomposition.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'A2_recordwise_decomposition.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,7),sharey=True)
    for j,m in enumerate(MODELS):
        rows=[next(r for r in a3 if r['task']==t and r['model']==m) for t in CXR];yy=np.arange(8)+(j-2)*.13
        for ax,key in zip(axes,['delta_auroc_E3_minus_E2','E3_high_conf_error_all']):
            v=np.array([r[key] for r in rows]);lo=np.array([r[key+'_lo'] for r in rows]);hi=np.array([r[key+'_hi'] for r in rows])
            ax.errorbar(v,yy,xerr=[v-lo,hi-v],fmt='o',color=colors[j],markersize=3.5,lw=1,label=m)
    axes[0].set(yticks=range(8),yticklabels=LABELS[:8],xlabel='AUROC(E3) - AUROC(E2)',title='Paired recipient-label discrimination');axes[0].axvline(0,color='black',ls='--',lw=1)
    axes[1].set(xlabel='High-confidence wrong / all recipient records',title='E3 high-confidence errors (confidence >= 0.9)',xlim=(0,1));axes[1].legend(loc='upper left',bbox_to_anchor=(1,1))
    for ax in axes:ax.axhspan(6.5,7.5,color='#F3E8C9',alpha=.5);ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis();fig.tight_layout();fig.savefig(OUT/'A3_E2_E3_forest.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'A3_E2_E3_forest.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()
