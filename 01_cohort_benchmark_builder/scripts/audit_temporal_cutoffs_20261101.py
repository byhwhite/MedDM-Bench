import os
"""Audit frozen MedDM inputs against raw event and availability times; no model calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse, csv, gzip, hashlib, json, os, sys, time
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get('MEDDM_MIMIC_ROOT', './data/mimic'))
MM=ROOT/'staging/v3-mm-20261003'
OUT=ROOT/'reports/temporal_cutoff_audit_20261101'
LOCAL=OUT/'local'
sys.path.insert(0,str(ROOT/'src'))
from jev2llm_benchmark.mimic import v3
RISK=['ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def gz(name,key):
 with gzip.open(MM/(name+'.jsonl.gz'),'rt') as f:rows=list(map(json.loads,f))
 d={r[key]:r for r in rows};assert len(d)==len(rows);return d
def base():
 reg=json.loads((ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json').read_text())
 assert len(reg)==10021 and len({r['item_id'] for r in reg})==10021
 data={n:gz(n,k) for n,k in [('items','item_id'),('gold','item_id'),('private','item_id'),('cases','case_id'),('cases_private','case_id')]}
 assembly=json.loads((MM/'assembly_manifest.json').read_text())
 for n in data:assert sha(MM/(n+'.jsonl.gz'))==assembly['files_sha256'][n],n
 for r in reg:
  i,c=r['item_id'],r['case_id'];assert data['private'][i]['rule_output']['case_id']==c
  assert data['gold'][i]['rule_output']['task']==r['task']
 return reg,data

def extract():
 assert not OUT.exists(),'Use a fresh audit directory; preserve completed evidence.'
 os.umask(0o077);OUT.mkdir();LOCAL.mkdir()
 reg,data=base();cases={r['case_id'] for r in reg};cp=data['cases_private']
 subjects={str(cp[c]['subject_id']) for c in cases}
 inp={c for c in cases if data['cases'][c]['track']=='inpatient'}
 inpsub={str(cp[c]['subject_id']) for c in inp};hadms={cp[c]['encounter'].split(':')[1] for c in inp}
 noteids={cp[c]['report_match']['note_id'] for c in cases if cp[c]['report_match']}
 specs={
 'radiology':(RAW/'mimic-iv-2.2-note/note/radiology.csv.gz','note_id',noteids,['note_id','subject_id','hadm_id','charttime','storetime']),
 'labs':(RAW/'hosp/labevents.csv.gz','subject_id',inpsub,['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom','flag']),
 'prescriptions':(RAW/'hosp/prescriptions.csv.gz','hadm_id',hadms,['subject_id','hadm_id','pharmacy_id','poe_id','poe_seq','starttime','stoptime','drug']),
 'orders':(RAW/'hosp/poe.csv.gz','hadm_id',hadms,['poe_id','poe_seq','subject_id','hadm_id','ordertime','order_type','transaction_type']),
 'pharmacy':(RAW/'hosp/pharmacy.csv.gz','hadm_id',hadms,['subject_id','hadm_id','pharmacy_id','poe_id','entertime','verifiedtime']),
 'edstays':(RAW/'mimic-iv-2.2-ed/ed/edstays.csv.gz','subject_id',subjects,['subject_id','hadm_id','stay_id','intime','outtime','disposition']),
 'admissions':(RAW/'hosp/admissions.csv.gz','subject_id',subjects,['subject_id','hadm_id','admittime','dischtime','deathtime','hospital_expire_flag']),
 'icu':(RAW/'icu/icustays.csv.gz','subject_id',subjects,['subject_id','hadm_id','stay_id','intime','outtime']),
 'ed_diagnosis':(RAW/'mimic-iv-2.2-ed/ed/diagnosis.csv.gz','subject_id',subjects,['subject_id','stay_id','seq_num','icd_code','icd_version','icd_title']),
 'transfers':(RAW/'hosp/transfers.csv.gz','hadm_id',hadms,['subject_id','hadm_id','transfer_id','careunit','intime','outtime']),
 'cxr':(ROOT/'public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-metadata.csv.gz','subject_id',subjects,['dicom_id','subject_id','study_id','ViewPosition','StudyDate','StudyTime']),
 }
 panel=pd.read_csv(RAW/'hosp/d_labitems.csv.gz');panel=panel[panel.label.isin(v3.LAB_PANEL)&(panel.fluid=='Blood')]
 panel.to_csv(LOCAL/'lab_dictionary.csv',index=False);itemids=pa.array(panel.itemid.astype(str).tolist())
 def one(pair):
  name,(path,key,wanted,cols)=pair;st=path.stat();start=time.monotonic()
  reader=pacsv.open_csv(path,read_options=pacsv.ReadOptions(block_size=1<<25),parse_options=pacsv.ParseOptions(newlines_in_values=True),convert_options=pacsv.ConvertOptions(include_columns=cols,column_types={c:pa.string() for c in cols},strings_can_be_null=False))
  keys=pa.array(sorted(wanted));parts=[];n=0
  for b in reader:
   mask=pc.is_in(b[key],value_set=keys)
   if name=='labs':mask=pc.and_(mask,pc.is_in(b['itemid'],value_set=itemids))
   picked=b.filter(mask)
   if len(picked):parts.append(picked)
   n+=len(b)
  table=pa.Table.from_batches(parts,schema=reader.schema);dest=LOCAL/(name+'.parquet');pq.write_table(table,dest)
  end=path.stat();assert (st.st_size,st.st_mtime_ns)==(end.st_size,end.st_mtime_ns)
  print(f'{name}: scanned {n:,}, selected {len(table):,}, {time.monotonic()-start:.1f}s',flush=True)
  return name,{'source':str(path),'source_bytes':st.st_size,'source_mtime_ns':st.st_mtime_ns,'source_sha256':sha(path),'scanned_rows':n,'selected_rows':len(table),'columns':cols,'extracted_sha256':sha(dest)}
 with ThreadPoolExecutor(max_workers=3) as pool:manifest=dict(pool.map(one,specs.items()))
 manifest['frozen_sources']={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json',MM/'assembly_manifest.json',*[MM/(n+'.jsonl.gz') for n in data]]}
 dump(OUT/'extraction_manifest.json',manifest)
 print('Extraction complete.',flush=True)

def frame(name,times=()):
 d=pd.read_parquet(LOCAL/(name+'.parquet'))
 for c in times:d[c]=pd.to_datetime(d[c].replace('',None))
 return d

def compare(a,b):
 if pd.isna(a) or pd.isna(b):return 'unknown'
 return 'before' if a<b else 'equal' if a==b else 'after'

def minutes(a,b):return None if pd.isna(a) or pd.isna(b) else float((a-b).total_seconds()/60)
def iso(x):return None if pd.isna(x) else x.isoformat()
def clinical_labs(g):
 result=[]
 for test,h in g.groupby('test',sort=False):
  units=h.valueuom.dropna()
  z={'test':test,'first':float(h.valuenum.iloc[0]),'last':float(h.valuenum.iloc[-1]),'n_measurements':len(h),'any_abnormal_flag':bool((h.flag=='abnormal').any())}
  if len(units):z['unit']=units.iloc[0]
  result.append(z)
 order={n:i for i,n in enumerate(v3.LAB_PANEL)}
 return sorted(result,key=lambda x:order[x['test']])

def analyze():
 os.umask(0o077);reg,data=base();cp=data['cases_private'];items=data['items'];gold=data['gold']
 manifest=json.loads((OUT/'extraction_manifest.json').read_text())
 for name,info in manifest.items():
  if name=='frozen_sources':continue
  assert sha(LOCAL/(name+'.parquet'))==info['extracted_sha256'],name
  st=Path(info['source']).stat();assert (st.st_size,st.st_mtime_ns)==(info['source_bytes'],info['source_mtime_ns'])
 ed=frame('edstays',['intime','outtime']);adm=frame('admissions',['admittime','dischtime','deathtime']);icu=frame('icu',['intime','outtime'])
 ed=ed.sort_values(['subject_id','intime']);ed['next_intime']=ed.groupby('subject_id').intime.shift(-1)
 edidx=ed.set_index('stay_id');adidx=adm.set_index('hadm_id');firsticu=icu.groupby('hadm_id').intime.min()
 reports=frame('radiology',['charttime','storetime']).set_index('note_id');assert reports.index.is_unique
 md=frame('cxr');md['study_time']=pd.to_datetime(md.StudyDate+md.StudyTime.str.split('.').str[0].str.zfill(6),format='%Y%m%d%H%M%S')
 md=md[md.ViewPosition.isin(['PA','AP'])].sort_values(['study_id','ViewPosition'],ascending=[True,False]).drop_duplicates('study_id').set_index('study_id')
 dx=frame('ed_diagnosis');dx['seq_num']=dx.seq_num.astype(int);dx=dx.sort_values(['stay_id','seq_num']);dx_by=dx.groupby('stay_id')
 lab=frame('labs',['charttime','storetime']);lab['valuenum']=pd.to_numeric(lab.valuenum.replace('',None));labdict=pd.read_csv(LOCAL/'lab_dictionary.csv',dtype={'itemid':str}).set_index('itemid').label.to_dict();lab['test']=lab.itemid.map(labdict);lab_by=lab.groupby('subject_id')
 med=frame('prescriptions',['starttime','stoptime']);order=frame('orders',['ordertime']);assert not order.duplicated(['poe_id','poe_seq']).any()
 med=med.merge(order[['poe_id','poe_seq','ordertime']],on=['poe_id','poe_seq'],how='left',validate='many_to_one')
 pharmacy=frame('pharmacy',['entertime','verifiedtime']);assert pharmacy.pharmacy_id.is_unique
 med=med.merge(pharmacy[['pharmacy_id','entertime']],on='pharmacy_id',how='left',validate='many_to_one');med_by=med.groupby('hadm_id')
 transfers=frame('transfers',['intime','outtime']);tr_by=transfers.groupby('hadm_id')
 case_items={}
 for r in reg:case_items.setdefault(r['case_id'],[]).append(r)
 case_rows=[];lab_rows=[];med_rows=[];state_diffs=[];source_mismatches=[]
 for cid,rr in case_items.items():
  c=cp[cid];track=data['cases'][cid]['track'];kind,eid=c['encounter'].split(':');subject=str(c['subject_id']);study=md.loc[str(c['study_id'])]
  assert study.subject_id==subject
  image=study.study_time; e=edidx.loc[eid] if track=='ed' else None
  hadm=e.hadm_id if e is not None else eid
  admission=adidx.loc[hadm] if hadm else None
  start=e.intime if track=='ed' else admission.admittime-pd.Timedelta(hours=12)
  cutoff=e.outtime if track=='ed' else admission.admittime+pd.Timedelta(hours=24)
  r={'case_id':cid,'subject_id':subject,'encounter':c['encounter'],'track':track,'image_time':iso(image),'window_start':iso(start),'window_end':iso(cutoff),'image_in_window':bool(start<=image<=cutoff),'image_matches_selected_dicom':Path(c['image']).stem==study.dicom_id,'report_present':bool(c['report_match'])}
  if c['report_match']:
   note=reports.loc[c['report_match']['note_id']];assert note.subject_id==subject
   assert note.charttime==pd.Timestamp(c['report_match']['charttime'])
   assert abs((note.charttime-image).total_seconds())<=7200
   r.update(note_id=c['report_match']['note_id'],report_charttime=iso(note.charttime),report_storetime=iso(note.storetime),report_chart_vs_cutoff=compare(note.charttime,cutoff),report_store_vs_cutoff=compare(note.storetime,cutoff),report_store_vs_image=compare(note.storetime,image),report_store_vs_chart=compare(note.storetime,note.charttime),report_chart_minutes_after_cutoff=minutes(note.charttime,cutoff),report_store_minutes_after_cutoff=minutes(note.storetime,cutoff),report_store_minutes_after_image=minutes(note.storetime,image))
  state=items[rr[0]['item_id']]['state']
  assert all({k:v for k,v in items[z['item_id']]['state'].items() if k not in ('ed_disposition','hospital_course')}=={k:v for k,v in state.items() if k not in ('ed_disposition','hospital_course')} for z in rr),'case shared state differs'
  if track=='inpatient':
   # Reconstruct exactly the lab input, then remove results not available by the cutoff.
   lg=lab_by.get_group(subject);lg=lg[(lg.charttime>=start)&(lg.charttime<=cutoff)&lg.valuenum.notna()].sort_values(['test','charttime'])
   original=clinical_labs(lg);frozen=state['laboratory_results_first_24h']
   if original!=frozen:source_mismatches.append({'case_id':cid,'field':'laboratory_results_first_24h','frozen':frozen,'reconstructed':original})
   safe=lg[lg.storetime.notna()&(lg.storetime<=cutoff)];safe_state=clinical_labs(safe)
   changed_tests=[x['test'] for x in original if next((z for z in safe_state if z['test']==x['test']),None)!=x]
   numeric_changed=[x['test'] for x in original if (lambda z:z is None or z['first']!=x['first'] or z['last']!=x['last'])(next((z for z in safe_state if z['test']==x['test']),None))]
   r.update(lab_rows=len(lg),lab_late_rows=int((lg.storetime>cutoff).sum()),lab_unknown_rows=int(lg.storetime.isna().sum()),lab_input_changes=bool(original!=safe_state),lab_numeric_changes=bool(numeric_changed),lab_changed_tests=changed_tests,lab_numeric_changed_tests=numeric_changed)
   for z in lg.itertuples():lab_rows.append({'case_id':cid,'labevent_id':z.labevent_id,'test':z.test,'charttime':iso(z.charttime),'storetime':iso(z.storetime),'cutoff':iso(cutoff),'store_vs_cutoff':compare(z.storetime,cutoff),'store_minutes_after_cutoff':minutes(z.storetime,cutoff)})
   # Match the exact ordered diagnosis list in the frozen input to its source ED stay.
   titles=state.get('ed_presentation',{}).get('ed_diagnoses',[]);r['ed_diagnosis_present']=bool(titles);r['ed_diagnosis_time_status']='not_present'
   if titles:
    linked=ed[ed.hadm_id==hadm];matches=[]
    for z in linked.itertuples():
     if z.stay_id in dx_by.groups:
      candidate=[str(t).strip().capitalize() for t in dx_by.get_group(z.stay_id).icd_title.tolist()][:6]
      if candidate==titles:matches.append(z)
    assert matches,'Cannot trace frozen ED diagnosis titles'
    matched=max(matches,key=lambda z:z.intime)
    r.update(ed_diagnosis_source_stay=matched.stay_id,ed_diagnosis_source_matches=len(matches),ed_diagnosis_ed_exit_vs_cutoff=compare(matched.outtime,cutoff),ed_diagnosis_ed_arrival_vs_cutoff=compare(matched.intime,cutoff),ed_diagnosis_time_status='unverifiable_post_discharge_billing_codes')
   # Prescribed start time and, where available, the linked order-entry time.
   mg=med_by.get_group(hadm) if hadm in med_by.groups else med.iloc[:0]
   mg=mg[(mg.starttime>=admission.admittime)&(mg.starttime<=cutoff)&(mg.drug!='')].sort_values(['hadm_id','starttime'])
   mednames=list(dict.fromkeys(x.strip() for x in mg.drug if x.strip()))[:30]
   if mednames!=state['medications_started_first_24h']:source_mismatches.append({'case_id':cid,'field':'medications_started_first_24h','frozen':state['medications_started_first_24h'],'reconstructed':mednames})
   statuses={};entry_statuses={}
   for name in mednames:
    rows=mg[mg.drug.str.strip()==name]
    statuses[name]='available' if (rows.ordertime<=cutoff).any() else 'unknown' if rows.ordertime.isna().any() else 'late'
    entry_statuses[name]='available' if ((rows.ordertime<=cutoff)|(rows.entertime<=cutoff)).any() else 'unknown' if (rows.ordertime.isna()&rows.entertime.isna()).any() else 'late'
   r.update(medication_names=len(mednames),medication_late_names=sum(v=='late' for v in statuses.values()),medication_unknown_names=sum(v=='unknown' for v in statuses.values()),medication_entry_late_names=sum(v=='late' for v in entry_statuses.values()),medication_entry_unknown_names=sum(v=='unknown' for v in entry_statuses.values()),medication_entry_late_list=[k for k,v in entry_statuses.items() if v=='late'])
   for z in mg.itertuples():med_rows.append({'case_id':cid,'poe_id':z.poe_id,'poe_seq':z.poe_seq,'starttime':iso(z.starttime),'ordertime':iso(z.ordertime),'pharmacy_entertime':iso(z.entertime),'pharmacy_entry_vs_cutoff':compare(z.entertime,cutoff),'order_vs_cutoff':compare(z.ordertime,cutoff),'included_name':z.drug.strip() in mednames})
   tr=tr_by.get_group(hadm);tr=tr[(tr.intime<=cutoff)&(tr.careunit!='')&(tr.careunit!='UNKNOWN')].sort_values('intime')
   r['care_unit_reproduced']=bool(len(tr) and tr.careunit.iloc[-1]==state.get('care_unit_at_hour_24'))
   if original!=safe_state or titles:
    state_diffs.append({'case_id':cid,'original_labs':frozen,'cutoff_available_labs':safe_state,'remove_ed_diagnoses':bool(titles)})
  case_rows.append(r)
 cr={r['case_id']:r for r in case_rows};task_rows=[]
 for z in reg:
  cid=z['case_id'];c=cp[cid];r=dict(cr[cid]);task=z['task'];label=gold[z['item_id']]['rule_output']['label']
  r.update(item_id=z['item_id'],task=task,cluster_id=z['cluster_id'],label=label)
  image=pd.Timestamp(r['image_time']);cutoff=pd.Timestamp(r['window_end']);event=pd.NaT;unknown=False
  kind,eid=c['encounter'].split(':');e=edidx.loc[eid] if kind=='stay_id' else None;hadm=e.hadm_id if e is not None else eid;a=adidx.loc[hadm] if hadm else None
  if task=='ed_critical':
   qualifying=[]
   if e.disposition=='EXPIRED':unknown=a is None or pd.isna(a.deathtime)
   if e.disposition in ('ADMITTED','EXPIRED') and a is not None:
    if a.hospital_expire_flag=='1':
     if pd.notna(a.deathtime):qualifying.append(a.deathtime)
     else:unknown=True
    first=firsticu.get(hadm,pd.NaT)
    if pd.notna(first) and first<=e.outtime+pd.Timedelta(hours=12):qualifying.append(first)
   event=min(qualifying) if qualifying else pd.NaT
   r['prediction_anchor_kind']='image_time';anchor=image
  elif task=='ed_return_72h':
   if label:event=e.next_intime
   r['prediction_anchor_kind']='ed_departure';anchor=e.outtime
  elif task in ('inp_death','inp_icu_after_24h'):
   if label:event=a.deathtime if task=='inp_death' else firsticu.get(hadm,pd.NaT)
   r['prediction_anchor_kind']='admission_plus_24h';anchor=cutoff
  else:
   r['prediction_anchor_kind']='retrospective_image_or_record_task';anchor=pd.NaT
  if task in RISK:
   r.update(prediction_anchor=iso(anchor),target_event_time=iso(event),positive_event_time_unknown=bool(label and (unknown or pd.isna(event))),event_vs_anchor=compare(event,anchor),event_vs_image=compare(event,image))
   if r['report_present']:
    chart=pd.Timestamp(r['report_charttime']);stored=pd.Timestamp(r['report_storetime']) if r['report_storetime'] else pd.NaT
    r.update(report_chart_vs_anchor=compare(chart,anchor),report_store_vs_anchor=compare(stored,anchor),report_chart_vs_event=compare(chart,event),report_store_vs_event=compare(stored,event))
   r['availability_status']='not_certified_due_to_unverifiable_diagnoses' if r.get('ed_diagnosis_present') else 'requires_condition_specific_check'
  task_rows.append(r)
 for name,rows in [('case_audit',case_rows),('task_audit',task_rows),('lab_audit',lab_rows),('medication_audit',med_rows),('candidate_input_changes',state_diffs),('source_reconstruction_mismatches',source_mismatches)]:
  with (LOCAL/(name+'.restricted.jsonl')).open('w') as f:
   for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
 print('Cases',len(case_rows),'tasks',len(task_rows),'reconstruction mismatches',len(source_mismatches),flush=True)
 summary={'formal_tasks':len(reg),'formal_cases':len(case_rows),'risk_tasks':sum(r['task'] in RISK for r in task_rows),'input_reconstruction_mismatches':len(source_mismatches),'image_window_violations':sum(not r['image_in_window'] for r in case_rows),'image_dicom_mismatches':sum(not r['image_matches_selected_dicom'] for r in case_rows),'case_counts_by_track':dict(Counter(r['track'] for r in case_rows)),'by_task':{}}
 for t in sorted({r['task'] for r in task_rows}):
  rr=[r for r in task_rows if r['task']==t]
  summary['by_task'][t]={'n':len(rr),'cases':len({r['case_id'] for r in rr}),'patients':len({r['cluster_id'] for r in rr}),'counts':{k:dict(Counter(str(r.get(k,'not_applicable')) for r in rr)) for k in ['report_store_vs_chart','report_store_vs_image','report_chart_vs_cutoff','report_store_vs_cutoff','report_chart_vs_anchor','report_store_vs_anchor','report_chart_vs_event','report_store_vs_event','event_vs_anchor','event_vs_image','positive_event_time_unknown','ed_diagnosis_present','ed_diagnosis_ed_exit_vs_cutoff','lab_input_changes','lab_numeric_changes','medication_late_names','medication_unknown_names','medication_entry_late_names','medication_entry_unknown_names']}}
 summary['inpatient_unique_cases']={'n':sum(r['track']=='inpatient' for r in case_rows),'with_diagnoses':sum(r.get('ed_diagnosis_present',False) for r in case_rows),'with_late_labs':sum(r.get('lab_late_rows',0)>0 for r in case_rows),'with_unknown_labs':sum(r.get('lab_unknown_rows',0)>0 for r in case_rows),'lab_input_changes':sum(r.get('lab_input_changes',False) for r in case_rows),'lab_numeric_changes':sum(r.get('lab_numeric_changes',False) for r in case_rows),'medication_late_names_cases':sum(r.get('medication_late_names',0)>0 for r in case_rows),'medication_unknown_names_cases':sum(r.get('medication_unknown_names',0)>0 for r in case_rows),'medication_entry_late_names_cases':sum(r.get('medication_entry_late_names',0)>0 for r in case_rows),'medication_entry_unknown_names_cases':sum(r.get('medication_entry_unknown_names',0)>0 for r in case_rows),'care_unit_mismatches':sum(r.get('care_unit_reproduced') is False for r in case_rows)}
 summary['new_model_calls']=0;summary['source_data_changed']=False;summary['original_gold_changed']=False
 dump(OUT/'summary.json',summary)
 print(json.dumps({k:v for k,v in summary.items() if k!='by_task'},ensure_ascii=False,indent=2),flush=True)
 assert not source_mismatches,'Input reconstruction differs: inspect restricted source_reconstruction_mismatches before interpreting.'

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['extract','analyze']);args=ap.parse_args()
 if args.stage=='extract':extract()
 else:analyze()
