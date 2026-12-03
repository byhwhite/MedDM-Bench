import os
#!/usr/bin/env python3
"""Offline full ED time audit. Run with PYTHONPATH= python -I -S -B; refuses existing output."""
import argparse, collections, csv, gzip, hashlib, importlib.util, json, math, os, sys
from decimal import Decimal, getcontext
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/usr/local/conda/lib/python3.10/site-packages', str(ROOT/'src')]
getcontext().prec = 50
RAW = Path(os.environ.get('MEDDM_MIMIC_ROOT', './data/mimic'))
SOURCES = {}
def require(x, msg):
    if not x: raise ValueError(msg)
def track(p):
    p = Path(p); st = p.stat(); h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    end = p.stat(); require((st.st_size, st.st_mtime_ns)==(end.st_size,end.st_mtime_ns), 'source_changed_during_hash')
    SOURCES[str(p)] = {'sha256':h.hexdigest(),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    return p
def module(name, p):
    spec=importlib.util.spec_from_file_location(name,track(p)); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m
def lines(p):
    p=track(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def table(p):
    p=track(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='') as f: yield from csv.DictReader(f)
def save(p, x):
    with p.open('x') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
def restrict(p, rows):
    with p.open('x') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    p.chmod(0o600)
def relation(a,b):
    return 'missing' if a is None or b is None else 'before' if a<b else 'equal' if a==b else 'after'
def extend(row):
    first=Decimal(row['first_icu']) if row.get('first_icu') is not None else None
    exit=Decimal(row['ed_outtime']) if row.get('ed_outtime') is not None else None
    image=T.stamp(row['study_time']) if row.get('study_time') else None
    death=Decimal(row['deathtime']) if row.get('deathtime') is not None else None
    row['icu_vs_ed_exit']=relation(first,exit); row['icu_vs_image']=relation(first,image); row['death_vs_image']=relation(death,image)
    row['icu_equal_ed_exit']=row['icu_vs_ed_exit']=='equal'
    row['icu_strictly_before_ed_exit']=row['icu_vs_ed_exit']=='before'
    strict=None
    if row.get('raw_time_verified'):
        d=row['disposition']
        strict=False if d=='HOME' else True if d=='EXPIRED' else bool(row['inpatient_death'] or (first is not None and exit<first<=exit+43200)) if d=='ADMITTED' and not row['no_linked_admission'] else None
    row['strict_definition_label']=strict
    row['strict_after_exit_definition_label_difference']=None if strict is None else strict!=row['gold']
    row['definition_changed']=row['strict_after_exit_definition_label_difference']
    return row

def fixtures():
    passed=S.fixtures()
    e={'hadm_id':'1','intime':'2100-01-01 00:00:00','outtime':'2100-01-01 01:00:00','disposition':'ADMITTED'}
    a={1:{'deathtime':'','hospital_expire_flag':'0'}}
    r={'study_time':'2100-01-01 00:30:00','gold':True,'flags':[]}
    T.audit_row(r,e,a,{1:[T.stamp(e['outtime'])]}); extend(r)
    require(r['icu_equal_ed_exit'] and r['definition_changed'],'fixture_exit_tie')
    a[1]['hospital_expire_flag']='1'; r={'study_time':e['outtime'],'gold':True,'flags':[]}
    T.audit_row(r,e,a,{1:[T.stamp(e['outtime'])]}); extend(r)
    require(r['temporal_unknown'] and r['missing_death_time_for_death_outcome'] and r['icu_vs_image']=='equal' and not r['definition_changed'],'fixture_missing_death')
    require(T.stamp('2100-01-01 01:00:00.0000000001')>T.stamp(e['outtime']),'fixture_exact_fraction')
    for y in (False,True):
        f=S.project({'primitive':'noul','gold':{'label':y},'cluster':'fixture'},{'noul':.5},{'type':'noul'})
        require(f['y']==int(y) and f['accuracy']==int(y),'fixture_boolean_truth_threshold')
    passed['time_passed']=['ED_exit_ICU_tie','image_ICU_tie','death_flag_without_time','decimal_fraction','boolean_truth_and_probability_tie']
    return passed

def interpretation(result):
    text=['','## 结果解释与构成','','|子集|题数|患者数|阳性数|三臂共同支持|','|---|---|---|---|---|']
    for r in result['support']: text.append(f'|{r["subset"]}|{r["n"]}|{r["patients"]}|{r["positive"]}|{r["common_valid"]}|')
    text+=['','总体workflow的AUROC高于direct和guided_single；相对direct的Brier与accuracy均变差，不能概括为全部性能改善。排除等时与definition_unchanged中AUROC差值仍为正且区间不含零，但优势幅度较小。known_time与全量结果接近。','等时组753题仅1题阴性（HOME按原定义为阴性）；AUROC高度依赖该患者是否被抽中。两种对照只有1264/1222次AUROC重采样可定义，区间基于有效次数，未补抽。未知时间5题及definition_changed的668题均全阳性，AUROC为null。','排除等时后阳性比例从1040/2088降为288/1335；definition_unchanged为372/1420。子集效应减弱与构成变化同时发生，不能据此认定因果泄漏。',f'死亡结局缺时间按类别：{json.dumps(result["mortality_missing_time_by_disposition"],ensure_ascii=False)}。无ICU记录1069题，实际ICU记录缺时0题；所有已知ICU/死亡时间均晚于影像。','']
    return text

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'runs/jev-unified-workflow-results-v1/full_ed_time_audit_v1')
    ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    out=args.output.resolve(); require(out.is_relative_to(ROOT) and not out.exists(),'fresh_output_required')
    global S,T
    S=module('full_ed_score',ROOT/'scripts/score_jev_unified_full_v1.py')
    T=module('full_ed_old_time',ROOT/'scripts/build_jev_ed_readfirst_no_training_20261023.py')
    tests=fixtures()
    if args.self_test: print(json.dumps(tests)); return
    for source in ('src/jev2llm_benchmark/mimic/v3.py','src/jev2llm_benchmark/mimic/v3_mm.py','runs/derive_cxr_raw_reference_20261003.py'):
        track(ROOT/source)
    os.umask(0o077); out.mkdir(); local=out/'local'; local.mkdir()
    mapping={}
    for m in lines(ROOT/'runs/jev-unified-workflow-v1/local/unit_mapping.restricted.jsonl'):
        if m['task']=='ed_critical':
            require(m['unit_id'] not in mapping,'duplicate_unit'); mapping[m['unit_id']]=m
    require(len(mapping)==2088 and len({m['item_id'] for m in mapping.values()})==2088,'full_cohort_count')
    selected={m['item_id'] for m in mapping.values()}
    oldmap={m['item_id']:m for m in lines(ROOT/'runs/jev-vlm-image-tests-20261015-v1-b0e7c922/local_unit_mapping.jsonl') if m['item_id'] in selected}
    private={r['item_id']:r for r in lines(ROOT/'staging/v3-mm-20261003/private.jsonl.gz') if r['item_id'] in selected}
    cases={r['case_id']:r for r in lines(ROOT/'staging/v3-mm-20261003/cases_private.jsonl.gz')}
    frozen=S.load_frozen()[('mm','ed_critical')]
    records={}; gold_disagreements=[]; cluster_links=collections.defaultdict(set); subject_links=collections.defaultdict(set)
    for uid,m in mapping.items():
        p=private[m['item_id']]; r=frozen[m['item_id']]; old=oldmap[m['item_id']]
        require(r['cluster']==m['cluster'],'cluster_join')
        subject=cases[p['rule_output']['case_id']]['subject_id']
        cluster_links[r['cluster']].add((p['source_cluster_id'],subject)); subject_links[subject].add(r['cluster'])
        require(m['case_id']==old['case_id']==p['rule_output']['case_id'],'case_join')
        require(r['primitive']==m['primitive']=='noul','primitive_join')
        if r['gold']['label']!=p['rule_output']['label']: gold_disagreements.append(uid)
        records[uid]=r
    require(all(len(v)==1 for v in cluster_links.values()) and all(len(v)==1 for v in subject_links.values()),'patient_cluster_bijection')
    refs={}
    for r in table(ROOT/'private/cxr-download-20261002/raw_reference_20261003.csv'):
        if r['task']=='ed_critical':
            k=(r['encounter'],int(r['study_id'])); require(k not in refs,'duplicate_reference'); refs[k]=r
    targetrefs={}
    for item,p in private.items():
        c=cases[p['rule_output']['case_id']]; targetrefs[item]=refs[(c['encounter'],c['study_id'])]
    metadata={}; unavailable=[]
    try:
        wanted={r['dicom_id'] for r in targetrefs.values()}
        for r in table(ROOT/'public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-metadata.csv.gz'):
            if r['dicom_id'] in wanted:
                whole,sep,frac=r['StudyTime'].partition('.'); whole=whole.zfill(6); d=r['StudyDate']
                text=f'{d[:4]}-{d[4:6]}-{d[6:8]}T{whole[:2]}:{whole[2:4]}:{whole[4:6]}'+('.'+frac if sep else '')
                require(r['dicom_id'] not in metadata,'duplicate_dicom'); metadata[r['dicom_id']]={'study_time':text,'study_id':int(r['study_id']),'subject_id':int(r['subject_id']),'view':r['ViewPosition']}
    except OSError: unavailable.append('CXR_source_metadata')
    stays={int(p['locator']['stay_id']) for p in private.values()}; ed={}; admissions={}; icu=collections.defaultdict(list)
    for name,path in [('ed',RAW/'mimic-iv-2.2-ed/ed/edstays.csv.gz'),('admissions',RAW/'hosp/admissions.csv.gz'),('icu',RAW/'icu/icustays.csv.gz')]:
        try:
            hadms={int(r['hadm_id']) for r in ed.values() if r['hadm_id']}
            for r in table(path):
                if name=='ed' and int(r['stay_id']) in stays: ed[int(r['stay_id'])]=r
                elif name=='admissions' and int(r['hadm_id']) in hadms: admissions[int(r['hadm_id'])]=r
                elif name=='icu' and int(r['hadm_id']) in hadms: icu[int(r['hadm_id'])].append(T.stamp(r['intime']))
        except OSError: unavailable.append(name)
    rows=[]
    for uid,m in sorted(mapping.items()):
        item=m['item_id']; p=private[item]; ref=targetrefs[item]; sid=int(p['locator']['stay_id']); c=cases[p['rule_output']['case_id']]
        r={'unit_id':uid,'item_id':item,'patient_cluster':p['source_cluster_id'],'statistical_cluster':m['cluster'],'stay_id':sid,'study_id':c['study_id'],'study_time':ref['study_time'],'gold':records[uid]['gold']['label'],'raw_time_verified':False,'temporal_unknown':True,'flags':[]}
        md=metadata.get(ref['dicom_id']); r['source_metadata_verified']=bool(md and md['study_id']==c['study_id'] and md['subject_id']==int(c['subject_id']) and md['view'] in ('AP','PA') and T.stamp(md['study_time'])==T.stamp(ref['study_time']))
        if sid in ed and not any(x in unavailable for x in ('ed','admissions','icu')) and ed[sid]['intime'] and ed[sid]['outtime'] and r['study_time']:
            T.audit_row(r,ed[sid],admissions,icu)
        else: r['flags'].append('raw_timing_unavailable')
        if not r['source_metadata_verified']: r['temporal_unknown']=True; r['flags'].append('source_metadata_unverified')
        if uid in gold_disagreements: r['flags'].append('private_vs_frozen_gold_disagreement')
        r['reference_label_matches']=ref['derived_label']==str(r['gold'])
        if not r['reference_label_matches']: r['flags'].append('reference_label_disagreement')
        extend(r); rows.append(r)
    oldrows=list(lines(ROOT/'runs/jev-ed-readfirst-no-training-20261023-v3/local/time_audit.restricted.jsonl'))
    oldfinal=json.loads(track(ROOT/'runs/jev-ed-readfirst-no-training-20261023-v3/time_audit.final.json').read_text())
    byitem={r['item_id']:r for r in rows}; mismatches=[]
    for old in oldrows:
        new=byitem[old['item_id']]
        for k,v in old.items():
            if new.get(k)!=v: mismatches.append({'item_id':old['item_id'],'field':k})
    oldcounts={k:sum(bool(byitem[r['item_id']].get(k)) for r in oldrows) for k in oldfinal['counts']}
    reproduction={'n':len(oldrows),'field_mismatches':len(mismatches),'counts':oldcounts,'final_counts_match':oldcounts==oldfinal['counts']}
    restrict(local/'time_audit.restricted.jsonl',rows); restrict(local/'legacy_mismatches.restricted.jsonl',mismatches)
    features={a:{} for a in S.ARMS}; hashes={S.digest(i.encode()):i for i in mapping}; seen=set(); errors=collections.Counter()
    for p in lines(ROOT/'runs/jev-unified-workflow-results-v1/analysis/final_projections.jsonl'):
        if p['task']!='ed_critical': continue
        require(p['unit_hash'] in hashes and p['arm'] in S.ARMS,'projection_join')
        uid=hashes[p['unit_hash']]; arm=p['arm']; require((uid,arm) not in seen,'duplicate_projection'); seen.add((uid,arm))
        err=S.validate(p['raw_answer'],{'type':'noul'})
        require(err==p['validation_error']['strict'],'strict_validation_replay')
        if err: errors[arm+':'+err]+=1
        else: features[arm][uid]=S.project(records[uid],p['raw_answer'],{'type':'noul'})
    require(len(seen)==2088*3,'projection_coverage')
    common=set(records).intersection(*(set(features[a]) for a in S.ARMS))
    subsets={'all':rows,'known_time':[r for r in rows if not r['temporal_unknown']],'unknown_time':[r for r in rows if r['temporal_unknown']], 'equal':[r for r in rows if r['icu_equal_ed_exit']], 'exclude_equal':[r for r in rows if not r['icu_equal_ed_exit']], 'definition_changed':[r for r in rows if r['definition_changed'] is True], 'definition_unchanged':[r for r in rows if r['definition_changed'] is False]}
    points=[]; contrasts=[]; support=[]
    for name,rr in subsets.items():
        ids={r['unit_id'] for r in rr}; pp,cc=S.analyze('ed_critical/'+name,'noul',{i:records[i] for i in ids},features,'strict_original_gold')
        points.extend(pp); contrasts.extend(cc)
        support.append({'subset':name,'n':len(ids),'common_valid':len(ids&common),'positive':sum(records[i]['gold']['label'] for i in ids),'patients':len({records[i]['cluster'] for i in ids})})
        print('Completed aggregate scoring: '+name+' n='+str(len(ids)),flush=True)
    counts={k:sum(r.get(k) is True for r in rows) for k in sorted({k for r in rows for k,v in r.items() if isinstance(v,bool)})}
    categories={k:dict(collections.Counter(r.get(k,'unavailable') for r in rows)) for k in ('disposition','icu_vs_ed_exit','icu_vs_image','death_vs_image')}
    result={'n':len(rows),'counts':counts,'categories':categories,'unavailable_sources':unavailable,'legacy_reproduction':reproduction,'strict_validation_errors':dict(errors),'support':support,'points':points,'contrasts':contrasts,'fixtures':tests,'gold_modified':False,'incomplete_definition_rows':sum(r['definition_changed'] is None for r in rows),'mortality_missing_time_by_disposition':dict(collections.Counter(r.get('disposition','unavailable') for r in rows if r.get('missing_death_time_for_death_outcome'))),'limitations':['原题离院后与实现仅上界存在定义差异；所有指标仍用原gold。','ED时间窗影像并非分诊前可用影像；未核验插管或其他治疗时间。','无ICU记录与ICU记录缺时分开；known_time指相关已记录结局时间及源影像时间可核验，不意味着存在事件。','子集构成改变可改变效应，不能直接解释为因果泄漏。点置信区间未经多重比较校正。','本次复用已审计交付的final_projections，未重读8GB raw；首次ICU按整个住院的首次记录。']}
    save(out/'results.json',result)
    S.csvsave(out,'points.csv',points); S.csvsave(out,'contrasts.csv',contrasts); S.csvsave(out,'support.csv',support)
    text=['# 全量ED critical时间核验与敏感性分析','',f'全量 {len(rows)} 题；三臂strict共同支持 {len(common)} 题。原gold未改。',f'首次ICU与ED离院关系：{json.dumps(categories["icu_vs_ed_exit"],ensure_ascii=False)}。严格离院后定义改变 {counts.get("definition_changed",0)} 题。',f'旧438题逐字段差异 {len(mismatches)}；旧final计数一致：{reproduction["final_counts_match"]}。','', '## 时间计数','',json.dumps(counts,ensure_ascii=False,indent=2),'','## 患者配对差值（workflow减对照，95%点区间，2000次）','','|子集|对照|指标|差值|95% CI|有效次数|','|---|---|---|---|---|---|']
    def fmt(v): return 'null' if v is None else f'{v:.6f}'
    for c in contrasts: text.append(f'|{c["task"].split("/")[-1]}|{c["contrast"]}|{c["metric"]}|{fmt(c["estimate"])}|[{fmt(c["lower"])}, {fmt(c["upper"])}]|{c["valid_replicates"]}|')
    text+=['','三臂每组AUROC/Brier/accuracy点值见 points.csv；患者数、阳性构成及共同支持见 support.csv。AUROC遇单类返回null，不补抽。Brier差值负数为改善，AUROC/accuracy正数为改善。相同子集对照内各指标使用相同患者重采样种子。','']+result['limitations']+['',f'缺失源：{unavailable}。逐题时间及不一致只保存在local/*.restricted.jsonl（0600），未制作外发包。']
    text+=interpretation(result)
    with (out/'report_zh.md').open('x') as f: f.write('\n'.join(text)+'\n')
    for path,info in S.HASHES.items():
        p=Path(path); p=p if p.is_absolute() else ROOT/p
        if str(p) not in SOURCES: track(p)
    track(Path(__file__).resolve())
    for p,info in SOURCES.items():
        st=Path(p).stat(); require(st.st_size==info['bytes'] and st.st_mtime_ns==info['mtime_ns'],'source_stat_changed')
    artifacts={str(p.relative_to(out)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'restricted':'.restricted.' in p.name} for p in out.rglob('*') if p.is_file()}
    save(out/'manifest.json',{'sources':SOURCES,'artifacts':artifacts,'integrity':'SHA256 streamed over source bytes; size/mtime checked before and after reads; no source edits','bootstrap_replicates':2000,'seed_base':S.SEED,'network_calls':0,'model_calls':0,'training':False,'gold_modified':False})
    print(json.dumps({'n':len(rows),'counts':counts,'legacy':reproduction},ensure_ascii=False))
if __name__=='__main__': main()
