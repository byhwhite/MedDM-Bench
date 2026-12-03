"""Validate and summarize the completed temporal audit; prepare candidate input diffs only."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from decimal import Decimal
import csv,gzip,hashlib,importlib.util,json,os
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/temporal_cutoff_audit_20261101';LOCAL=OUT/'local'
os.umask(0o077)
def read(name):return [json.loads(l) for l in (LOCAL/(name+'.restricted.jsonl')).read_text().splitlines()]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def independent_relation(a,b):
 if a is None or b is None:return 'unknown'
 a=datetime.fromisoformat(a);b=datetime.fromisoformat(b)
 return 'before' if a<b else 'equal' if a==b else 'after'
cases=read('case_audit');tasks=read('task_audit');labs=read('lab_audit');medrows=read('medication_audit');diffs=read('candidate_input_changes')
summary=json.loads((OUT/'summary.json').read_text());assert summary['input_reconstruction_mismatches']==0
reg=json.loads((ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json').read_text());assert {r['item_id'] for r in reg}=={r['item_id'] for r in tasks}
assert len({r['case_id'] for r in cases})==7515 and len(tasks)==10021
bycase={r['case_id']:r for r in cases};bytask={t:[r for r in tasks if r['task']==t] for t in sorted({r['task'] for r in tasks})}
checks=0
for r in cases:
 for source,target,key in [('report_charttime','window_end','report_chart_vs_cutoff'),('report_storetime','window_end','report_store_vs_cutoff'),('report_storetime','report_charttime','report_store_vs_chart'),('report_storetime','image_time','report_store_vs_image')]:
  assert independent_relation(r.get(source),r.get(target))==r[key];checks+=1
for r in tasks:
 if r['task'] not in ['ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']:continue
 for source,target,key in [('report_charttime','prediction_anchor','report_chart_vs_anchor'),('report_storetime','prediction_anchor','report_store_vs_anchor'),('report_charttime','target_event_time','report_chart_vs_event'),('report_storetime','target_event_time','report_store_vs_event'),('target_event_time','prediction_anchor','event_vs_anchor')]:
  assert independent_relation(r.get(source),r.get(target))==r[key];checks+=1
for r in labs:
 assert independent_relation(r['storetime'],r['cutoff'])==r['store_vs_cutoff'];checks+=1
for r in medrows:
 assert independent_relation(r['ordertime'],bycase[r['case_id']]['window_end'])==r['order_vs_cutoff'];checks+=1
 assert independent_relation(r['pharmacy_entertime'],bycase[r['case_id']]['window_end'])==r['pharmacy_entry_vs_cutoff'];checks+=1
spec=importlib.util.spec_from_file_location('temporal_audit',ROOT/'scripts/audit_temporal_cutoffs_20261101.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
cut=pd.Timestamp('2100-01-01 12:00:00')
for delta,want in [(-1,'before'),(0,'equal'),(1,'after')]:assert module.compare(cut+pd.Timedelta(seconds=delta),cut)==want
assert module.compare(pd.NaT,cut)=='unknown' and module.compare(cut,pd.NaT)=='unknown'
# Prior ED audit is an independent full-cohort check, not just the older 438-item pilot.
oldpath=ROOT/'runs/jev-unified-workflow-results-v1/full_ed_time_audit_v1/local/time_audit.restricted.jsonl';old={r['item_id']:r for r in map(json.loads,oldpath.read_text().splitlines())}
assert set(old)=={r['item_id'] for r in bytask['ed_critical']}
# The builder truncates DICOM fractional seconds; separately verify exact source times.
def decimal_stamp(s):
 whole,sep,frac=s.replace('T',' ').partition('.')
 d=datetime.strptime(whole,'%Y-%m-%d %H:%M:%S')-datetime(1970,1,1)
 return Decimal(d.days*86400+d.seconds)+(Decimal('0.'+frac) if sep else Decimal(0))
with gzip.open(ROOT/'staging/v3-mm-20261003/cases_private.jsonl.gz','rt') as f:private_cases={r['case_id']:r for r in map(json.loads,f)}
metadata=pd.read_parquet(LOCAL/'cxr.parquet').set_index('dicom_id');exact_images={};fractional_projection_differences=0
for r in cases:
 c=private_cases[r['case_id']];md=metadata.loc[Path(c['image']).stem];whole,sep,frac=md.StudyTime.partition('.');whole=whole.zfill(6);date=md.StudyDate
 stamp=f'{date[:4]}-{date[4:6]}-{date[6:8]} {whole[:2]}:{whole[2:4]}:{whole[4:6]}'+('.'+frac if sep else '')
 raw=decimal_stamp(stamp);frozen=decimal_stamp(r['image_time']);assert 0<=raw-frozen<1
 assert (decimal_stamp(r['window_start'])<=raw<=decimal_stamp(r['window_end']))==r['image_in_window']
 exact_images[r['case_id']]=raw
 if r['report_storetime']:
  stored=decimal_stamp(r['report_storetime']);rel='before' if stored<raw else 'after' if stored>raw else 'equal'
  fractional_projection_differences+=rel!=r['report_store_vs_image']
for r in bytask['ed_critical']:
 o=old[r['item_id']];assert o['gold']==r['label'] and decimal_stamp(o['study_time'])==exact_images[r['case_id']]
 assert decimal_stamp(r['report_storetime'])>exact_images[r['case_id']]
 if r['target_event_time']:assert decimal_stamp(r['target_event_time'])>exact_images[r['case_id']]
 assert not o['icu_at_or_before_image'] and not o['death_at_or_before_image']
assert sum(o['missing_death_time_for_death_outcome'] for o in old.values())==sum(r['positive_event_time_unknown'] for r in bytask['ed_critical'])==5
# Candidate structured input: keep cohort/targets/images unchanged; no calls and no source overwrite.
with gzip.open(ROOT/'staging/v3-mm-20261003/items.jsonl.gz','rt') as f:items={r['item_id']:r for r in map(json.loads,f)}
ld={r['case_id']:r['cutoff_available_labs'] for r in diffs}
med=pd.read_parquet(LOCAL/'prescriptions.parquet');orders=pd.read_parquet(LOCAL/'orders.parquet');pharmacy=pd.read_parquet(LOCAL/'pharmacy.parquet')
med=med.merge(orders[['poe_id','poe_seq','ordertime']],on=['poe_id','poe_seq'],how='left',validate='many_to_one').merge(pharmacy[['pharmacy_id','entertime']],on='pharmacy_id',how='left',validate='many_to_one')
for c in ['starttime','ordertime','entertime']:med[c]=pd.to_datetime(med[c].replace('',None))
mgroups=med.groupby('hadm_id');candidate=[];input_summary=[]
for r in tasks:
 if not r['task'].startswith('inp_'):continue
 before=items[r['item_id']]['state'];after=json.loads(json.dumps(before));changed=[]
 if r['ed_diagnosis_present']:
  del after['ed_presentation']['ed_diagnoses'];changed.append('ed_diagnoses')
 if r['case_id'] in ld:after['laboratory_results_first_24h']=ld[r['case_id']]
 if after['laboratory_results_first_24h']!=before['laboratory_results_first_24h']:changed.append('laboratory_results_first_24h')
 hadm=r['encounter'].split(':')[1];cut=pd.Timestamp(r['window_end']);admit=cut-pd.Timedelta(hours=24)
 m=mgroups.get_group(hadm) if hadm in mgroups.groups else med.iloc[:0]
 m=m[(m.starttime>=admit)&(m.starttime<=cut)&(m.drug!='')&((m.ordertime<=cut)|(m.entertime<=cut))].sort_values(['hadm_id','starttime'])
 after['medications_started_first_24h']=list(dict.fromkeys(x.strip() for x in m.drug if x.strip()))[:30]
 if after['medications_started_first_24h']!=before['medications_started_first_24h']:changed.append('medications_started_first_24h')
 candidate.append({'item_id':r['item_id'],'case_id':r['case_id'],'task':r['task'],'changed_fields':changed,'original_state_sha256':hashlib.sha256(json.dumps(before,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'candidate_state':after})
for t in ['inp_death','inp_icu_after_24h']:
 rr=[r for r in candidate if r['task']==t]
 input_summary.append({'task':t,'n':len(rr),'any_change':sum(bool(r['changed_fields']) for r in rr),'diagnosis_removed':sum('ed_diagnoses' in r['changed_fields'] for r in rr),'lab_changed':sum('laboratory_results_first_24h' in r['changed_fields'] for r in rr),'medication_field_changed':sum('medications_started_first_24h' in r['changed_fields'] for r in rr)})
with (LOCAL/'candidate_inpatient_inputs.restricted.jsonl').open('w') as f:
 for r in candidate:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
# Explicit denominators and mutually separate findings, no sum across overlapping tasks.
rows=[]
for t in ['ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']:
 rr=bytask[t];rows.append({'task':t,'n':len(rr),'patients':len({r['cluster_id'] for r in rr}),'positive':sum(r['label'] for r in rr),'report_chart_after_cutoff':sum(r['report_chart_vs_cutoff']=='after' for r in rr),'report_store_after_cutoff':sum(r['report_store_vs_cutoff']=='after' for r in rr),'report_store_after_anchor':sum(r['report_store_vs_anchor']=='after' for r in rr),'positive_with_known_event':sum(r['label'] and r['target_event_time'] is not None for r in rr),'report_chart_at_or_after_known_event':sum(r['report_chart_vs_event'] in ('equal','after') for r in rr),'report_store_at_or_after_known_event':sum(r['report_store_vs_event'] in ('equal','after') for r in rr),'incomplete_positive_event_times':sum(r['positive_event_time_unknown'] for r in rr),'diagnosis_time_unverifiable':sum(r.get('ed_diagnosis_present',False) for r in rr),'lab_input_changes':sum(r.get('lab_input_changes',False) for r in rr),'lab_first_last_or_presence_changes':sum(r.get('lab_numeric_changes',False) for r in rr),'late_medication_names_present':sum(r.get('medication_entry_late_names',0)>0 for r in rr)})
with (OUT/'risk_task_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'candidate_input_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(input_summary[0]));w.writeheader();w.writerows(input_summary)
late_lab=[r['store_minutes_after_cutoff'] for r in labs if r['store_vs_cutoff']=='after'];lags=pd.Series(late_lab)
extra={'candidate_inputs':input_summary,'independent_time_relation_checks':checks,'boundary_fixtures':5,'exact_dicom_fractional_times_verified':len(exact_images),'report_vs_image_precision_relation_differences':fractional_projection_differences,'legacy_full_ed_items_reproduced':len(old),'lab_late_linked_rows':len(late_lab),'lab_late_unique_source_rows':len({r['labevent_id'] for r in labs if r['store_vs_cutoff']=='after'}),'lab_late_minutes_quantiles':{str(k):float(v) for k,v in lags.quantile([0,.5,.9,1]).items()},'report_store_before_chart_cases':sum(r['report_store_vs_chart']=='before' for r in cases),'positive_cases_with_event_at_or_before_anchor':sum(r.get('event_vs_anchor') in ('before','equal') for r in tasks),'risk_summary':rows}
dump(OUT/'verified_findings.json',extra)
names={'ed_critical':'急诊危重','ed_return_72h':'72小时返诊','inp_death':'院内死亡','inp_icu_after_24h':'24小时后 ICU'}
report=['# 正式集合时间截点核查','', '**结论：需要补充严格时间输入对照，但不需要否定整个基准。** 胸片窗口和已知目标事件顺序检查通过；真实报告完成时间、住院检验结果可用时间，以及无法逐条定时的急诊编码诊断是实际需要处理的项目。另有少量处方名称在截点后才有订单／药房录入依据。未运行新模型，尚不能判断这些输入变化对成绩的影响。','', '## 核查范围与方法','', '以正式 selection_registry 为唯一集合，覆盖10,021条任务、7,515个病例，重点分析4,766条风险任务。逐项连接原始胸片元数据、急诊／住院／ICU记录、报告、检验、处方、医生订单与药房记录。1,580个住院病例的检验汇总、药名列表和病区均复现实际冻结输入；所有病例图像和报告对应关系通过检查。','', '院内死亡和后续 ICU 的截点为入院后24小时；返诊为急诊离院；急诊危重的原图输入时点为胸片时刻，同时另外列出急诊离院边界。ESI、处置和影像发现维持记录恢复／影像任务定位，不将它们误作前瞻风险实验。','', '## 1. 真实报告的时间','', '|任务|任务数|报告记录时间超过边界|报告完成入库超过边界|报告完成不早于已知目标事件|','|---|---:|---:|---:|---:|']
for r in rows:report.append(f"|{names[r['task']]}|{r['n']}|{r['report_chart_after_cutoff']}|{r['report_store_after_cutoff']}|{r['report_store_at_or_after_known_event']}|")
report += ['', '本表急诊边界为离院，住院边界为入院后24小时。急诊危重另以胸片时刻检查：2,088份报告均在胸片后完成，这是正常报告流程，不能将其全部称为已泄露结局。更直接的发现是：146条任务的报告完成不早于已知目标事件，其中145条晚于、1条等时；该任务有1,036条阳性记录具有可确定的已知目标事件时间。返诊与后续 ICU 分别有3条和7条报告完成晚于目标事件，死亡任务为0条。这个检查证明时间顺序冲突，不证明报告文字直接泄露了答案，也不量化成绩影响。','', '住院报告的 charttime 均在24小时截点内；因此审稿人提出的“仅按charttime检查+2小时窗口越界”在这两项任务中没有实际样本。真正存在的差异来自 storetime：死亡23/817、后续ICU29/808。', '', '报告 charttime 是内容对应的记录时间，不保证全文已经写完；storetime 通常对应完成、签署并入库。本次把最终报告的完成时间作为严格可用性依据。[MIMIC报告字段说明](https://mimic.mit.edu/docs/iv/modules/note/radiology.html)', '', '另有1个病例的storetime早于charttime，涉及1条返诊及1条ESI任务，已经单列在逐条记录中；没有裁剪时间或填补默认值。','', '## 2. 住院临床文本','', '|项目|院内死亡（817条）|后续 ICU（808条）|含义|','|---|---:|---:|---|']
a,b=rows[2:]
report += [f"|无逐条时间的急诊诊断|{a['diagnosis_time_unverifiable']}|{b['diagnosis_time_unverifiable']}|无法证明这些最终编码在24小时截点前可用|",f"|按结果可用时间筛选会改变检验输入|{a['lab_input_changes']}|{b['lab_input_changes']}|原先按采样时间入选，但结果在截点后才可用|",f"|其中首末数值或检验项目发生变化|{a['lab_first_last_or_presence_changes']}|{b['lab_first_last_or_presence_changes']}|其余仅计数、标记等汇总字段改变|",f"|存在应移除的晚录入药名|{a['late_medication_names_present']}|{b['late_medication_names_present']}|按医生订单或药房录入的最早可核实依据筛选|",'', '各行存在重叠，不能相加。按不同病例去重，住院集合共1,580例：1,201例含急诊诊断，162例检验输入改变，31例包含需移除的晚录入药名。', '', '**急诊诊断。** 已逐项匹配实际输入的诊断列表，1,201例均唯一对应一个源急诊就诊。MIMIC将此表定义为急诊离院后确定的计费编码，而不是实时诊断日志，表中没有时间字段。原构建代码注释把它当作入院前已知信息，这一假设没有充分依据。死亡任务有7条、后续ICU有3条甚至在24小时截点时尚未离开关联急诊；其余离院较早者也不能仅据离院时间认证编码当时可用。[官方说明](https://mimic.mit.edu/docs/iv/modules/ed/diagnosis.html)', '', '**检验。** 原程序使用采样相关charttime筛选并形成first、last、测量次数和异常标记；严格时间版本应同时要求storetime不晚于截点。所有涉及的检验storetime均有值。本次按原生成规则重建后逐字段比较，差异已经落实到实际输入，而不是仅发现某些未使用的原始行超时。[官方检验时间说明](https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html)', '', '**药物。** 处方starttime是规定的开始时间，不能自动视作录入时间。单看POE订单会标出557例，但联合pharmacy.entertime后只剩31例存在晚录入药名；未将前者直接认定为泄漏。候选版本在原开始时间窗口内保留截点前已有订单或药房录入依据的行，再按原顺序生成最多30个药名。由于重排和补入原30名之后的药物，整个字段变化数与“删除晚录入药名”的数量可能不同，见下表。[订单时间](https://mimic.mit.edu/docs/iv/modules/hosp/poe.html)、[药房录入时间](https://mimic.mit.edu/docs/iv/modules/hosp/pharmacy.html)', '', '## 3. 检查通过的部分及精确边界','', '- 7,515个病例的胸片均在原定窗口内，实际图像与选中影像标识一致。', '- 风险任务中所有可确定的已知目标事件都晚于对应观察时点；没有发现死亡／ICU已知发生时间不晚于所用胸片的急诊危重记录。', '- 原有全量2,088条急诊时间核查已复核一致。原生成器按秒截取影像时间，本次另用原始DICOM小数秒精度核对，影像窗口及急诊事件先后结论不变。5条阳性记录的死亡时间不完整，其中1条仍有已知ICU时点，另4条不能确定目标事件时间，不能视为通过完整时间认证。', '- 住院病区字段均来自截点前转科记录，并复现冻结输入；转科表不提供独立录入时间，本次只核验事件时间。', '- 急诊诊断作为器官分组元数据不进入急诊模型输入；本次无法定时的问题针对住院state.ed_presentation.ed_diagnoses这个实际输入字段，不是要求删除用于分层的全部诊断标签。', '', '## 4. 已准备的最小后续实验输入','', '保留病例、问题、标签与图像，删除住院急诊编码诊断，按结果可用时间重建检验，按订单／药房时间重建药名列表。候选输入保存在 local/candidate_inpatient_inputs.restricted.jsonl，尚未替换正式数据或提交模型。','', '|任务|总条数|至少一个字段变化|删除诊断|检验字段变化|药名整个字段变化|','|---|---:|---:|---:|---:|---:|']
for r in input_summary:report.append(f"|{names[r['task']]}|{r['n']}|{r['any_change']}|{r['diagnosis_removed']}|{r['lab_changed']}|{r['medication_field_changed']}|")
report += ['', '优先在院内死亡与后续ICU上运行原输入／严格时间输入的同病例对照，报告AUROC、Brier和模型间差值。共享reader的输出只来自图像，可以复用；需要重跑的是接收改后临床文本的下游模型。未改变输入的记录可复用原预测，前提是完整请求协议相同。','', '真实报告条件单独处理：可先报告截点前已有完成报告的子集，并在同一子集比较各模型；这只能说明子集结果，不能将选样变化解释成去泄漏的因果效应。若把预测时点移到报告完成时刻，需重新定义仍未发生的目标事件及输入观察窗，属于另一个协议，不宜混用。', '', '当前核查足以决定需要做严格时间敏感性实验；它尚不能说明原模型排序失效，也不能宣称原结果已验证不受影响。ESI、处置、公开QA及纯图像reader输出不需要因本次核查整体重跑；住院图像任务若也更换临床上下文，则相应下游输入会变化。','', '## 复现与文件','', '```bash','/usr/local/conda/bin/python scripts/audit_temporal_cutoffs_20261101.py extract','/usr/local/conda/bin/python scripts/audit_temporal_cutoffs_20261101.py analyze','/usr/local/conda/bin/python scripts/report_temporal_cutoffs_20261101.py','```','', 'extract要求新输出目录；已完成提取时直接执行analyze及报告脚本。源数据只读；临时分析输出可以重建。extraction_manifest.json记录原始文件SHA256及提取列，risk_task_summary.csv提供任务汇总，verified_findings.json提供核验结果。local下为本地逐病例时间、源记录和候选输入，不作为论文公开附件。', '', f'独立使用Python datetime核对{checks:,}项时间关系；边界测试覆盖早于、等于、晚于及时间缺失。原始输入重建差异为0；未进行模型推理、拟合或bootstrap，未改变gold、正式集合或论文。']
(OUT/'REPORT_ZH.md').write_text('\n'.join(report)+'\n')
# Pin all frozen artifacts after analysis, and preserve existing inputs.
extraction=json.loads((OUT/'extraction_manifest.json').read_text())
for path,digest in extraction['frozen_sources'].items():assert sha(ROOT/path)==digest,path
for name,info in extraction.items():
 if name=='frozen_sources':continue
 assert sha(LOCAL/(name+'.parquet'))==info['extracted_sha256'],name
 st=Path(info['source']).stat();assert (st.st_size,st.st_mtime_ns)==(info['source_bytes'],info['source_mtime_ns'])
manifest={'status':'completed','raw_source_files':11,'independent_time_checks':checks,'input_reconstruction_mismatches':0,'model_calls':0,'gold_modified':False,'formal_cohort_modified':False,'manuscript_modified':False,'scripts':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/audit_temporal_cutoffs_20261101.py',Path(__file__).resolve()]},'artifacts':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}}
dump(OUT/'manifest.json',manifest)
print(json.dumps({'status':'completed','checks':checks,'risk_summary':rows,'candidate_inputs':input_summary},ensure_ascii=False,indent=2))
