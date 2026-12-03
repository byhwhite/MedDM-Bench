"""Frozen cohort and feature contract for the 2026-11-09 baseline supplement."""
from pathlib import Path
import csv, gzip, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'runs/traditional-baselines-20261109-v1'
RISK = ['ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']
CXR = {'cxr_atelectasis':'Atelectasis','cxr_cardiomegaly':'Cardiomegaly',
       'cxr_consolidation':'Consolidation','cxr_edema':'Edema',
       'cxr_lung_opacity':'Lung Opacity','cxr_pleural_effusion':'Effusion',
       'cxr_pneumothorax':'Pneumothorax'}
WEIGHT = ROOT.parents[1] / 'all_open_projects/cxr_segmentation/torchxrayvision/chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt'
SEED = 20261109

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def anon(x):
    return hashlib.sha256((json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()

def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def savecsv(p,rows):
    assert rows
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def load():
    return json.loads((WORK/'cohort.restricted.json').read_text())

def extract(state):
    """Numeric leaves, categorical/multihot leaves, and complaint bag of words.

    No metadata, outcomes, reference report, image identifiers, or gold enter here.
    Lab rows are keyed by test+unit, not arbitrary list position.
    """
    numeric={};categorical={};texts=[]
    def walk(v,path):
        if v is None:return
        if path=='demographics.age_years':
            topcoded=v=='89 or older'
            assert topcoded or isinstance(v,(int,float)),v
            numeric['demographics.age_lower_bound_years']=89. if topcoded else float(v)
            numeric['demographics.age_topcoded']=float(topcoded)
            return
        if isinstance(v,(int,float)):
            assert np.isfinite(v),(path,v)
            numeric[path]=float(v)
        elif isinstance(v,str):
            if path.endswith('chief_complaint'):texts.append(v)
            else:categorical[path]=v
        elif isinstance(v,dict):
            for k,x in v.items():walk(x,path+'.'+k if path else k)
        elif isinstance(v,list):
            if path=='laboratory_results_first_24h':
                seen=set()
                for lab in v:
                    key=lab['test']+' ['+lab['unit']+']';assert key not in seen;seen.add(key)
                    for k,x in lab.items():
                        if k not in ('test','unit'):walk(x,path+'.'+key+'.'+k)
            else:
                assert all(isinstance(x,str) for x in v),path
                categorical[path+'.list_present']=1.
                for x in set(v):categorical[path+'='+x]=1.
        else:raise TypeError((path,type(v)))
    for k,v in state.items():
        if k not in ('setting','time_anchor','observation_window_hours'):walk(v,k)
    return numeric,categorical,' '.join(texts)

def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json',
           ROOT/'staging/v3-mm-20261003/items.jsonl.gz',ROOT/'staging/v3-mm-20261003/gold.jsonl.gz',
           ROOT/'staging/v3-mm-20261003/cases_private.jsonl.gz',
           ROOT/'runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json']
    reg=json.loads(paths[0].read_text());reg={r['item_id']:r for r in reg if r['task'] in RISK or r['task'] in CXR}
    with gzip.open(paths[1],'rt') as f:items={r['item_id']:r for r in map(json.loads,f) if r['item_id'] in reg}
    with gzip.open(paths[2],'rt') as f:gold={r['item_id']:int(r['answer']['label']) for r in map(json.loads,f) if r['item_id'] in reg}
    with gzip.open(paths[3],'rt') as f:images={r['case_id']:r['image'] for r in map(json.loads,f)}
    old={}
    for r in json.loads(paths[4].read_text()):
        for c,k in zip(r['cluster_sha256'],r['folds']):
            assert c not in old or old[c]==k
            old[c]=int(k)
    clusters=sorted({r['cluster_id'] for r in reg.values()})
    new=sorted([c for c in clusters if anon(c) not in old],key=lambda c:(anon(['baseline-new-patient',SEED,c]),c))
    add={c:i%5 for i,c in enumerate(new)}
    folds={c:old[anon(c)] if anon(c) in old else add[c] for c in clusters}
    rows=[]
    for i,r in sorted(reg.items()):
        row=dict(r,y=gold[i],fold=folds[r['cluster_id']],state=items[i]['state'],image='mimic-cxr-images/'+images[r['case_id']])
        if r['task'] in RISK:extract(row['state'])
        rows.append(row)
    dump(WORK/'cohort.restricted.json',rows)
    counts={t:dict(n=sum(r['task']==t for r in rows),patients=len({r['cluster_id'] for r in rows if r['task']==t}),positive=sum(r['y'] for r in rows if r['task']==t)) for t in RISK+list(CXR)}
    dump(WORK/'input_manifest.json',dict(sources={str(p.relative_to(ROOT)):sha(p) for p in paths},cohort_sha256=sha(WORK/'cohort.restricted.json'),counts=counts,old_fold_patients=len(old),new_fold_patients=len(new),seed=SEED,fold_policy='retain all historical risk assignments; deterministic label-independent allocation for additional patients'))
    savecsv(WORK/'fold_audit.csv',[dict(task=t,fold=k,n=sum(r['task']==t and r['fold']==k for r in rows),positive=sum(r['y'] for r in rows if r['task']==t and r['fold']==k),patients=len({r['cluster_id'] for r in rows if r['task']==t and r['fold']==k})) for t in RISK+list(CXR) for k in range(5)])
    print(json.dumps(counts),flush=True)

if __name__=='__main__':prepare()
