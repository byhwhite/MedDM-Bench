import os
#!/usr/bin/env python3
"""Offline evidence selection. No training, network or frozen-result writes."""
import sys
sys.path.insert(0, '/usr/local/conda/lib/python3.10/site-packages')
import numpy as np
import collections, csv, gzip, hashlib, json, re, sqlite3, zipfile, tempfile, socket
from pathlib import Path
ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
OUT = ROOT / 'runs/jev-evidence-selection-offline-v1'
INPUTS = {}
B, SEED = 2000, 20261021

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def track(p):
    INPUTS[str(p.relative_to(ROOT))] = sha(p)
    return p

def lines(p):
    return [json.loads(x) for x in track(p).read_text().splitlines() if x.strip()]

def dump(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))

def auc(y,p,w):
    pos=y==1; neg=~pos
    den=w[:,pos].sum(1)*w[:,neg].sum(1)
    pair=(p[pos,None]>p[None,neg]).astype(float)+.5*(p[pos,None]==p[None,neg])
    num=np.einsum('bi,ij,bj->b',w[:,pos],pair,w[:,neg],optimize=False)
    return np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)

def metrics(y,p,w):
    den=w.sum(1)
    return {'accuracy':w@((p>=.5)==y)/den,'brier':w@((p-y)**2)/den,'auroc':auc(y,p,w)}

def summary(a):
    v=a[1:]; v=v[np.isfinite(v)]
    return {'value':float(a[0]) if np.isfinite(a[0]) else None,'lo':float(np.quantile(v,.025)) if len(v) else None,'hi':float(np.quantile(v,.975)) if len(v) else None,'valid_bootstrap':len(v)}

def weights(clusters,rng):
    _,code=np.unique(clusters,return_inverse=True); k=code.max()+1
    return np.vstack([np.ones(len(code)),rng.multinomial(k,np.full(k,1/k),size=B)[:,code]])

def load_archive(tag,label,date,folder,meta,lm,sig,audit):
    path=track(ROOT/f'tmp/jev_{label}_results_{date}_v1.zip')
    expected={'pilot':'37032c5b01fae807167b14816597f870219d53527d8d8a942057cd7214b4612d',
        'cfd':'3c6dc329f8dcfe907a9996aefda2bd21ec5fbc72f4c5c191a67c48a23280470b',
        'racr':'e057e64a3808d739eb170547bf789d0e9f5d9fb7689f2f0ced465f5a9809d0ee'}
    assert sha(path)==expected[tag], 'archive_changed'
    z=zipfile.ZipFile(path)
    assert len(z.namelist())==len(set(z.namelist())), 'duplicate_archive_path'
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
    names=[n for n in z.namelist() if n.endswith('WORK/results.jsonl')]; assert len(names)==1
    rows=[json.loads(x) for x in z.read(names[0]).splitlines() if x.strip()]
    with tempfile.TemporaryDirectory(prefix='jev-ledger-readonly-') as td:
        path=Path(td)/'ledger.sqlite3'
        path.write_bytes(z.read(next(n for n in z.namelist() if n.endswith('WORK/ledger.sqlite3'))))
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True); db.row_factory=sqlite3.Row
        calls=[dict(r) for r in db.execute('select * from calls')]; db.close()
    seen=set()
    for call in calls:
        ident=call.get('call_key',call.get('request_id'))
        if call['status']!='ok': continue
        assert ident not in seen, 'duplicate_success'
        seen.add(ident)
        raw_name='WORK/'+call['raw_path']
        raw=json.loads(z.read(raw_name))
        assert raw['model']=='jev-1.14.0', 'model_changed'
        stored=json.loads(call['answers'])
        for key,value in stored.items():
            answer=raw['answers'][key]
            if answer['type']=='noul':
                assert type(value) in (int,float) and np.isfinite(value) and 0<=value<=1
                assert value==answer['noul'], 'raw_ledger_disagree'
    times={k:[r[k] for r in calls if r.get(k) is not None] for k in calls[0] if any(t in k for t in ('time','created','updated','start','finish'))}
    audit['archives'][tag]={'rows':len(rows),'calls':len(calls),'statuses':dict(collections.Counter(r['status'] for r in calls)),'time_ranges':{k:[min(v),max(v)] for k,v in times.items()},'unknown_usage':sum(not r.get('usage') or r.get('usage')=='null' for r in calls),'ledger_columns':list(calls[0])}
    if tag=='pilot':
        for r in rows:
            m=lm[r['unit_id']]
            value=r['final_noul']
            call=next(c for c in calls if c.get('call_key')==r['unit_id']+'|'+r['method']+'|final' and c['status']=='ok')
            assert value==json.loads(call['answers'])['answer']
            sig[m['item_id'],m['condition']][r['method']]=value
        return
    rr={r['request_id']:r for r in rows}; assert len(rr)==len(rows)
    good={r['request_id']:json.loads(r['answers']) for r in calls if r['status']=='ok'}
    assert set(rr)==set(good) and all(rr[k]['noul']==good[k]['answer'] for k in rr)
    mapping=lines(folder/'local/request_mapping.restricted.jsonl'); assert {m['request_id'] for m in mapping}==set(rr)
    audit['archives'][tag]['kinds']=dict(collections.Counter(m['kind']+':'+m['condition'] for m in mapping))
    pairs=collections.defaultdict(list)
    for m in mapping:
        assert m['item_id'] in meta
        p=rr[m['request_id']]['noul']; assert 0<=p<=1
        if m['kind']=='pair': pairs[m['item_id']].append(p); continue
        cs=(('C0','C1','C3') if tag=='cfd' else ('C0','C3')) if m['condition']=='*' else (m['condition'],)
        for c in cs: sig[m['item_id'],c][m['kind']]=p
    if tag=='racr':
        for i in meta:
            assert len(pairs[i])==6
            for c in ('C0','C3'):
                s=sig[i,c]; s['RACR_icl']=s['icl_img']; s['RACR_pair']=float(np.mean(pairs[i])); s['RACR']=(s['icl_img']+s['RACR_pair'])/2


def main():
    from sklearn.metrics import roc_auc_score
    def deny(*args,**kwargs): raise RuntimeError('offline_network_forbidden')
    socket.socket=socket.create_connection=socket.getaddrinfo=deny
    assert not OUT.exists(), 'output_exists'
    pilot=ROOT/'runs/jev-agent-pilot-20261019-v1'
    lm={r['unit_id']:r for r in lines(pilot/'local/unit_mapping.restricted.jsonl')}
    meta={m['item_id']:m for m in lm.values()}
    assert len(meta)==106 and len({m['cluster'] for m in meta.values()})==101
    sig=collections.defaultdict(dict); audit={'archives':{}}
    for tag,label,date,folder in [('pilot','agent_pilot','20261019',pilot),
        ('cfd','cfd','20261019',ROOT/'runs/jev-cfd-20261019-v1'),
        ('racr','racr','20261020',ROOT/'runs/jev-racr-20261020-v1')]:
        load_archive(tag,label,date,folder,meta,lm,sig,audit)
    rows=[]; differences=[]; disagreements=[]; signal_diagnostics=[]; max_error=0.
    rng=np.random.default_rng(SEED)
    for task in sorted({m['task'] for m in meta.values()}):
        ids=sorted(i for i,m in meta.items() if m['task']==task)
        y=np.array([int(meta[i]['gold_label']) for i in ids])
        cl=np.array([str(meta[i]['cluster']) for i in ids])
        w=weights(cl,rng)
        for cond in ('C0','C1','C3'):
            def values(key): return np.array([sig[i,cond][key] for i in ids])
            img,txt,direct,roi=map(values,('img','txt','direct','roi'))
            conflict=((txt>=.5)!=(roi>=.5)) & (np.abs(txt-roi)>=.5)
            if cond!='C0': conflict |= values('consistency')<.5
            methods={'image':img,'direct':direct,'CFD_rule':np.where(conflict,roi,direct),
                'gap_gate':np.where(np.abs(img-txt)>=.5,img,direct)}
            estimates={m:metrics(y,p,w) for m,p in methods.items()}
            for method,p in methods.items():
                max_error=max(max_error,abs(estimates[method]['auroc'][0]-roc_auc_score(y,p)))
                rows.append({'task':task,'condition':cond,'method':method,'n':len(ids),
                    **{name:summary(v) for name,v in estimates[method].items()}})
                if method!='image':
                    differences.append({'task':task,'condition':cond,'method':method,'reference':'image',
                        **{name:summary(v-estimates['image'][name]) for name,v in estimates[method].items()}})
            for other,p in [('text',txt),('direct',direct)]:
                different=(img>=.5)!=(p>=.5)
                correct_img=(img>=.5)==y; correct_other=(p>=.5)==y
                disagreements.append({'task':task,'condition':cond,'other':other,'n':len(ids),
                    'disagreements':int(different.sum()),'image_right_on_disagreement':int((different&correct_img).sum()),
                    'other_right_on_disagreement':int((different&correct_other).sum()),
                    'both_wrong':int((~correct_img&~correct_other).sum()),
                    'oracle_accuracy_posthoc':float((correct_img|correct_other).mean())})
                signals={'confidence_difference':np.abs(img-.5)-np.abs(p-.5),
                    'image_text_probability_gap':np.abs(img-txt)}
                if cond!='C0': signals['report_conflict_probability']=1-values('consistency')
                target=correct_img[different].astype(int)
                for name,score in signals.items():
                    estimate=auc(target,score[different],w[:,different])
                    signal_diagnostics.append({'task':task,'condition':cond,'other':other,
                        'signal':name,'disagreement_n':int(different.sum()),
                        'image_correct_n':int(target.sum()),
                        'selection_auroc_posthoc':summary(estimate)})
    assert max_error<1e-12
    OUT.mkdir(mode=0o700)
    config={'replicates':B,'seed':SEED,'difference':'method minus image',
        'gate':'abs(p_img-p_txt)>=0.5 selects image; otherwise direct',
        'status':'exploratory_dev_only','network_calls':0,'training':False,
        'ci':'paired recipient patient-cluster percentile; pointwise; no threshold tuning',
        'limitations':['C1 report-derived labels','pure-image predictions reused across conditions',
            'reference dependence not resolved','no source wording or view selector evaluation']}
    dump('config.json',config); dump('results.json',{'metrics':rows,'paired':differences,'disagreements':disagreements,
        'signal_diagnostics':signal_diagnostics})
    dump('audit.json',dict(audit,independent_auc_max_error=max_error,script_sha256=sha(Path(__file__))))
    dump('input_hashes.json',INPUTS)
    flat=[]
    for row in rows:
        flat.append({**{k:row[k] for k in ('task','condition','method','n')},
            **{name+'_'+k:v for name in ('auroc','accuracy','brier') for k,v in row[name].items()}})
    with (OUT/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for name,digest in INPUTS.items(): assert sha(ROOT/name)==digest, 'input_changed'
    dump('manifest.json',{'status':'completed','files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}})
    print(json.dumps({'status':'completed','groups':len(rows),'paired':len(differences),
        'patients':101,'auc_independent_max_error':max_error,'output':str(OUT)}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT,help='New output directory; existing paths are refused')
    OUT=parser.parse_args().out
    main()
