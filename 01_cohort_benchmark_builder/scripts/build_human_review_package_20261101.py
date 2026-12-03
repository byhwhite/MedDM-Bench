import os
"""Build a fixed, offline human-review assignment package; never changes benchmark data."""
from pathlib import Path
import csv, gzip, hashlib, html, importlib.util, json, os, shutil, sys, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/human_review_20261101'
WORK = OUT / '_work'
PACK = OUT / '任务包'
COORD = OUT / '协调人材料'
RAW = Path(os.environ.get('MEDDM_MIMIC_ROOT', './data/mimic'))
SEED = 'meddm-human-review-20261101-v1'
MM = ROOT / 'staging/v3-mm-20261003'
NAMES = dict(zip(['cxr_atelectasis','cxr_cardiomegaly','cxr_consolidation','cxr_edema','cxr_lung_opacity','cxr_pleural_effusion','cxr_pneumothorax','cxr_support_devices','ed_critical','ed_return_72h','inp_death','inp_icu_after_24h','ed_disposition','ed_acuity'], ['肺不张','心脏增大','肺实变','肺水肿','肺部阴影','胸腔积液','气胸','支持装置','急诊危重','72 小时返诊','院内死亡','24 小时后 ICU','处置记录恢复','ESI 记录恢复']))
DEFS = {
 'ed_critical':'HOME 记阴性；EXPIRED 记阳性；ADMITTED 且关联住院存在时，住院死亡或首次 ICU 入科不晚于急诊离院后 12 小时记阳性。实现未要求 ICU 必须晚于急诊离院；另排除已知不晚于胸片的目标事件。请对照问题措辞核对这一边界。',
 'ed_return_72h':'居家离院者，从全部同院急诊记录按到达时间排序确定下一次就诊；下一次到达减本次离院大于 0 且不超过 72 小时为阳性。无返诊且早期死亡者不作为阴性；不覆盖外院返诊。',
 'inp_death':'以入院后 24 小时为观察截点，保留截点后仍住院且死亡记录一致者；以本次住院死亡为目标。',
 'inp_icu_after_24h':'同一入院后 24 小时截点，排除截点及以前入 ICU 者；截点后至本次出院前进入 ICU 为阳性。',
 'ed_disposition':'原始 HOME→home；ADMITTED→admitted；TRANSFER→transferred；LEFT WITHOUT BEING SEEN / ELOPED / LEFT AGAINST MEDICAL ADVICE→left。恢复实际处置记录，不判断最优处置。',
 'ed_acuity':'原始分诊 acuity 的 1–5 级直接作为目标。恢复护士记录；胸片可能晚于分诊，不把该条件解释为前瞻分诊。',
}

def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def lines(p):
    with (gzip.open if p.suffix=='.gz' else open)(p, 'rt') as f:
        return [json.loads(l) for l in f if l.strip()]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def rank(value): return hashlib.sha256((SEED+'|'+str(value)).encode()).hexdigest()

def csvout(p, fields, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def xlsx(p, fields, rows, choices=None):
    w=Workbook(); s=w.active; s.title='审核记录'; s.append(fields)
    for r in rows:
        s.append([r.get(k,'') for k in fields])
    s.freeze_panes='D2'; s.auto_filter.ref=s.dimensions
    for c in s[1]: c.font=Font(color='FFFFFF',bold=True); c.fill=PatternFill('solid',fgColor='24465B')
    for col,k in enumerate(fields,1):
        s.column_dimensions[s.cell(1,col).column_letter].width=20 if col<4 else 27
        for row in range(2,s.max_row+1):
            cell=s.cell(row,col); cell.alignment=Alignment(vertical='top',wrap_text=True)
            if k=='材料页面': cell.hyperlink=str(cell.value); cell.font=Font(color='0563C1',underline='single')
        if choices and k in choices:
            d=DataValidation(type='list',formula1='"'+','.join(choices[k])+'"',allow_blank=True)
            d.errorTitle='请选择列表中的值'; d.error='详细原因请填写在备注列。'; d.showErrorMessage=True
            s.add_data_validation(d); d.add(f'{s.cell(1,col).column_letter}2:{s.cell(1,col).column_letter}{s.max_row}')
    w.save(p)
    csvout(p.with_suffix('.csv'),fields,[{k:r.get(k,'') for k in fields} for r in rows])

def prepare():
    assert not OUT.exists(), 'Output already exists; preserve fixed samples and review records.'
    os.umask(0o077); OUT.mkdir(); WORK.mkdir(); PACK.mkdir(); COORD.mkdir()
    reg=json.loads((ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json').read_text())
    assert len(reg)==10021 and len({r['item_id'] for r in reg})==10021
    assembly=json.loads((MM/'assembly_manifest.json').read_text())
    data={}
    for name,key in [('items','item_id'),('gold','item_id'),('private','item_id'),('cases','case_id'),('cases_private','case_id')]:
        p=MM/(name+'.jsonl.gz'); assert sha(p)==assembly['files_sha256'][name], name+' hash mismatch'
        rr=lines(p); data[name]={r[key]:r for r in rr}; assert len(rr)==len(data[name])
    sample=[]; used=set(); counts={}
    for task in NAMES:
        quota={False:10,True:10} if task.startswith('cxr_') else ({'home':3,'admitted':3,'transferred':2,'left':2} if task=='ed_disposition' else {1:2,2:2,3:2,4:2,5:2} if task=='ed_acuity' else {False:5,True:5})
        pool=[r for r in reg if r['task']==task]
        counts[task]=len(pool)
        for label,n in quota.items():
            eligible=sorted([r for r in pool if data['gold'][r['item_id']]['rule_output']['label']==label],key=lambda r:rank(r['item_id']))
            chosen=[]
            for r in eligible:
                if r['cluster_id'] in used: continue
                chosen.append(r); used.add(r['cluster_id'])
                if len(chosen)==n: break
            assert len(chosen)==n, (task,label,'insufficient distinct patients')
            sample.extend(chosen)
    imaging=sorted([r for r in sample if r['task'].startswith('cxr_')],key=lambda r:rank('display|'+r['item_id']))
    clinical=sorted([r for r in sample if not r['task'].startswith('cxr_')],key=lambda r:rank('display|'+r['item_id']))
    for prefix,rows in [('I',imaging),('C',clinical)]:
        for i,r in enumerate(rows,1): r['review_id']=f'{prefix}{i:03d}'
    assert len(imaging)==160 and len(clinical)==60 and len(used)==220
    records=[]
    for r in imaging+clinical:
        i,c=r['item_id'],r['case_id']; p=data['cases_private'][c]
        assert data['gold'][i]['rule_output']['task']==r['task'] and data['gold'][i]['rule_output']['case_id']==c
        assert data['items'][i]['metadata']['cluster_id']==r['cluster_id']
        image=ROOT/'mimic-cxr-images'/p['image']; assert image.is_file()
        records.append({**r,'item':data['items'][i],'gold':data['gold'][i],'private':data['private'][i],'case':data['cases'][c],'case_private':p})
    dump(WORK/'records.json',records)
    templates=[]
    for task in NAMES:
        variants={}
        for r in reg:
            if r['task']!=task: continue
            item=data['items'][r['item_id']]; v={k:item[k] for k in ['question','criteria']}
            variants[json.dumps(v,sort_keys=True)]=v
        templates.append({'task':task,'name':NAMES[task],'variants':list(variants.values()),'definition':DEFS.get(task,'CheXpert 与 NegBio 一致的确定性标签；空白按各自 No Finding 规则处理；排除匹配报告中显式否定或不确定表达冲突的阳性。目标为当前胸片的指定发现，独立图像判断与报告标签分别记录。')})
    dump(WORK/'templates.json',templates)
    repeat=[]
    for t in list(NAMES)[:8]:
        for lab in [False,True]:
            repeat.extend(sorted([r['review_id'] for r in records if r['task']==t and r['gold']['rule_output']['label']==lab],key=lambda x:rank('repeat|'+x))[:2])
    dump(COORD/'抽样协议.json',{'seed':SEED,'population':10021,'population_by_task':counts,'imaging':160,'clinical':60,'distinct_patients':220,'method':'按任务和标签分层，以 SHA256(seed|item_id) 排序；依任务固定顺序排除已选患者；审核显示顺序另行打乱。未读取任何模型输出。','quotas':'影像每项阳性10/阴性10；四个风险任务各5/5；处置home3/admitted3/transferred2/left2；ESI每级2。','optional_second_reader_ids':sorted(repeat),'status':'awaiting_human_review','population_registry_sha256':sha(ROOT/'runs/mm-v3-formal-resume-20261007/selection_registry.json'),'assembly_sha256':sha(MM/'assembly_manifest.json')})
    csvout(COORD/'样本映射_含现有标签.csv',['审核编号','任务','item_id','case_id','患者簇','现有标签'],[{'审核编号':r['review_id'],'任务':r['task'],'item_id':r['item_id'],'case_id':r['case_id'],'患者簇':r['cluster_id'],'现有标签':r['gold']['rule_output']['label']} for r in records])
    print('Fixed sample: 160 imaging + 60 clinical, 220 distinct patients.',flush=True)

def extract():
    records=json.loads((WORK/'records.json').read_text()); clinical=[r for r in records if r['review_id'].startswith('C')]
    subjects={str(r['case_private']['subject_id']) for r in records}
    clinicalsubjects={str(r['case_private']['subject_id']) for r in clinical}
    inpsubjects={str(r['case_private']['subject_id']) for r in clinical if r['task'].startswith('inp_')}
    specs={
      'cxr_metadata':(ROOT/'public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-metadata.csv.gz','subject_id',subjects,None),
      'chexpert':(ROOT/'public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-chexpert.csv.gz','subject_id',subjects,None),
      'negbio':(ROOT/'public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-negbio.csv.gz','subject_id',subjects,None),
      'radiology':(RAW/'mimic-iv-2.2-note/note/radiology.csv.gz','subject_id',subjects,None),
      'radiology_detail':(RAW/'mimic-iv-2.2-note/note/radiology_detail.csv.gz','subject_id',subjects,None),
      'edstays':(RAW/'mimic-iv-2.2-ed/ed/edstays.csv.gz','subject_id',clinicalsubjects,None),
      'triage':(RAW/'mimic-iv-2.2-ed/ed/triage.csv.gz','subject_id',clinicalsubjects,None),
      'ed_diagnosis':(RAW/'mimic-iv-2.2-ed/ed/diagnosis.csv.gz','subject_id',clinicalsubjects,None),
      'admissions':(RAW/'hosp/admissions.csv.gz','subject_id',clinicalsubjects,None),
      'patients':(RAW/'hosp/patients.csv.gz','subject_id',clinicalsubjects,None),
      'icustays':(RAW/'icu/icustays.csv.gz','subject_id',clinicalsubjects,None),
      'transfers':(RAW/'hosp/transfers.csv.gz','subject_id',inpsubjects,None),
      'labs':(RAW/'hosp/labevents.csv.gz','subject_id',inpsubjects,['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','value','valuenum','valueuom','flag']),
      'prescriptions':(RAW/'hosp/prescriptions.csv.gz','subject_id',inpsubjects,['subject_id','hadm_id','starttime','stoptime','drug','drug_type','route']),
    }
    def one(pair):
        name,(path,key,wanted,cols)=pair; before=path.stat()
        with gzip.open(path,'rt') as f: header=next(csv.reader(f))
        cols=cols or header
        reader=pacsv.open_csv(path,read_options=pacsv.ReadOptions(block_size=1<<24),parse_options=pacsv.ParseOptions(newlines_in_values=True),convert_options=pacsv.ConvertOptions(include_columns=cols,column_types={c:pa.string() for c in cols},strings_can_be_null=False))
        parts=[]; keys=pa.array(sorted(wanted),type=pa.string())
        for b in reader:
            selected=b.filter(pc.is_in(b[key],value_set=keys))
            if len(selected): parts.extend(selected.to_pylist())
        after=path.stat(); assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        dump(WORK/(name+'.json'),parts)
        meta={'source':str(path),'source_bytes':before.st_size,'source_mtime_ns':before.st_mtime_ns,'rows':len(parts),'extracted_sha256':sha(WORK/(name+'.json')),'columns':cols}
        print('Extracted '+name+': '+str(len(parts))+' rows',flush=True)
        return name,meta
    with ThreadPoolExecutor(max_workers=3) as pool: metadata=dict(pool.map(one,specs.items()))
    dump(COORD/'源记录提取清单.json',metadata)
    p=RAW/'hosp/d_labitems.csv.gz'
    with gzip.open(p,'rt') as f: dump(WORK/'lab_dictionary.json',list(csv.DictReader(f)))

CSS='body{font:17px/1.65 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 20px;color:#172b39}h1{font-size:28px}h2{font-size:21px;border-bottom:1px solid #ddd;padding-bottom:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:18px;font:14px/1.6 monospace}img{max-width:100%;height:auto}a{color:#096b9b}li{margin:9px 0}.note{background:#eff6fa;padding:14px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}'
def page(p,title,body):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+CSS+'</style><h1>'+html.escape(title)+'</h1>'+body+'</html>')
def pre(x): return '<pre>'+html.escape(x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,indent=2))+'</pre>'
def section(title,x): return '<h2>'+html.escape(title)+'</h2>'+pre(x)
def dt(s): return datetime.fromisoformat(s)
def image_time(md):
    d=md['StudyDate']; t=md['StudyTime']; whole,sep,frac=t.partition('.'); whole=whole.zfill(6)
    base=datetime.strptime(d+whole, '%Y%m%d%H%M%S')-datetime(1970,1,1)
    return Decimal(base.days*86400+base.seconds)+(Decimal('0.'+frac) if sep else Decimal(0))

def note_time(s):
    delta=dt(s)-datetime(1970,1,1)
    return Decimal(delta.days*86400+delta.seconds)+Decimal(delta.microseconds)/Decimal(1000000)

def render():
    records=json.loads((WORK/'records.json').read_text()); raw={p.stem:json.loads(p.read_text()) for p in WORK.glob('*.json') if p.stem not in ['records','templates']}
    notes={x['note_id']:x for x in raw['radiology']}; md={r['dicom_id']:r for r in raw['cxr_metadata']}
    labdict={r['itemid']:r for r in raw['lab_dictionary']}
    folders={k:PACK/n for k,n in [('A','A_影像独立判断_先发'),('B','B_影像报告核对_后发'),('C','C_临床记录核对'),('D','D_任务定义审核'),('E','E_公开题转换核对')]}
    lists=defaultdict(list); rows=defaultdict(list)
    assert not list(PACK.rglob('审核表.xlsx')), 'Review sheets already exist; do not overwrite reviews.'
    for f in folders.values(): f.mkdir(exist_ok=True); (f/'cases').mkdir(exist_ok=True)
    (folders['A']/'images').mkdir(exist_ok=True); (folders['C']/'images').mkdir(exist_ok=True)
    for r in records:
        rid=r['review_id']; p=r['case_private']; item=r['item']; task=r['task']; name=NAMES[task]
        dicom=Path(p['image']).stem; m=md[dicom]; assert int(m['subject_id'])==p['subject_id'] and int(m['study_id'])==p['study_id']
        stamp=image_time(m); match=p['report_match']; note=notes[match['note_id']]
        assert int(note['subject_id'])==p['subject_id'] and dt(note['charttime'])==dt(match['charttime'])
        report=r['case']['report']; label=r['gold']['rule_output']['label']
        labeltext={True:'阳性',False:'阴性'}[label] if isinstance(label,bool) else str(label)
        key='A' if rid.startswith('I') else 'C'
        dest=folders[key]/'images'/(rid+'.jpg'); shutil.copyfile(ROOT/'mimic-cxr-images'/p['image'],dest)
        assert sha(dest)==sha(ROOT/'mimic-cxr-images'/p['image'])
        imagehtml='<p><a href="../images/'+rid+'.jpg" target="_blank">打开原分辨率图像</a></p><img src="../images/'+rid+'.jpg" alt="'+rid+' 胸片">'
        if key=='A':
            body='<p class="note">只判断本题指定发现；不要提前查阅报告、现有标签或其他审核人的答案。请在审核表对应行填写；本页不会保存输入。</p>'+section('实际问题与判断标准',{'question':item['question'],'criteria':item['criteria']})+imagehtml
            page(folders['A']/'cases'/(rid+'.html'),rid+' · '+name,body)
            rows['A'].append({'审核编号':rid,'任务':name,'材料页面':'cases/'+rid+'.html'})
            lists['A'].append((rid,name))
            labrows={k:[x for x in raw[k] if int(x['study_id'])==p['study_id']] for k in ['chexpert','negbio']}
            assert all(len(x)==1 for x in labrows.values())
            body='<p class="note">第一阶段表已交回后再打开。核对报告语义与标签转换；独立影像判断保留原值，分歧另记。</p>'+section('现有标签',labeltext)+section('实际提供给模型的报告',report)+section('来源报告全文',note['text'])+section('检查与报告匹配信息',{'image_metadata':m,'report_match':match,'source_note_id':note['note_id'],'source_charttime':note['charttime']})+section('原始自动标签',labrows)
            page(folders['B']/'cases'/(rid+'.html'),rid+' · '+name,body)
            rows['B'].append({'审核编号':rid,'任务':name,'材料页面':'cases/'+rid+'.html','现有标签':labeltext}); lists['B'].append((rid,name))
        else:
            sid=str(p['subject_id']); locator=r['private']['locator']; hadm=locator.get('hadm_id'); stay=locator.get('stay_id')
            eds=[x for x in raw['edstays'] if x['subject_id']==sid]
            adm=[x for x in raw['admissions'] if x['hadm_id']==str(hadm)]
            linkedstays={x['stay_id'] for x in eds if x['stay_id']==str(stay) or (hadm is not None and x['hadm_id']==str(hadm))}
            nearby=[n for n in raw['radiology'] if n['subject_id']==sid and n['charttime'] and abs(note_time(n['charttime'])-stamp)<=7200]
            noteids={n['note_id'] for n in nearby}
            evidence={'定位信息':{'locator':locator,'case_private':p},'患者记录':[x for x in raw['patients'] if x['subject_id']==sid], '本患者全部同院急诊记录':eds,'关联住院记录':adm,'关联ICU记录':[x for x in raw['icustays'] if x['hadm_id']==str(hadm)],'相关分诊记录':[x for x in raw['triage'] if x['stay_id'] in linkedstays],'相关急诊诊断':[x for x in raw['ed_diagnosis'] if x['stay_id'] in linkedstays],'本次检查元数据':m,'影像前后两小时放射学报告':nearby,'报告检查类型':[x for x in raw['radiology_detail'] if x['note_id'] in noteids]}
            if task.startswith('inp_'):
                assert len(adm)==1
                anchor=dt(adm[0]['admittime']); low=anchor-timedelta(hours=12); high=anchor+timedelta(hours=24)
                evidence['入院前12小时至后24小时原始检验']=[{**x,'检验名称':labdict[x['itemid']]['label'],'标本类型':labdict[x['itemid']]['fluid']} for x in raw['labs'] if x['subject_id']==sid and x['charttime'] and low<=dt(x['charttime'])<=high]
                evidence['入院后24小时原始处方']=[x for x in raw['prescriptions'] if x['hadm_id']==str(hadm) and x['starttime'] and anchor<=dt(x['starttime'])<=high]
                evidence['本次住院转科记录']=[x for x in raw['transfers'] if x['hadm_id']==str(hadm)]
                evidence['观察截点']=high.isoformat()
            dump(folders['C']/'cases'/(rid+'.json'),{'审核编号':rid,'实际题目':{k:item[k] for k in ['question','state','criteria']},'现有答案':r['gold']['answer'],'源记录':evidence})
            body='<p class="note">对照源记录核验连接、时间和标签规则。记录恢复任务无需重新判断最优临床处置。未提供的证据请填“无法核实”。</p>'+section('任务定义',DEFS[task])+section('实际模型输入：问题、临床上下文、答案空间',{k:item[k] for k in ['question','state','criteria']})+section('现有答案',r['gold']['answer'])+imagehtml+section('报告输入条件使用的文本',report)
            for title,value in evidence.items(): body+=section(title,value)
            body+='<p><a href="'+rid+'.json">下载本例结构化材料</a></p>'
            page(folders['C']/'cases'/(rid+'.html'),rid+' · '+name,body)
            rows['C'].append({'审核编号':rid,'任务':name,'材料页面':'cases/'+rid+'.html','现有标签':labeltext}); lists['C'].append((rid,name))
    for i,t in enumerate(json.loads((WORK/'templates.json').read_text()),1):
        rid=f'T{i:02d}'; name=t['name']; body=section('当前任务定义',t['definition'])
        for j,v in enumerate(t['variants'],1): body+=section(f'实际问题和答案空间（版本 {j}）',v)
        page(folders['D']/'cases'/(rid+'.html'),rid+' · '+name,body)
        rows['D'].append({'审核编号':rid,'任务':name,'材料页面':'cases/'+rid+'.html'}); lists['D'].append((rid,name))
    public_check=public_materials(folders['E'],rows,lists)
    result_choices=['一致','不一致','无法核实']
    configs={
      'A':(['审核编号','任务','材料页面','审核人','图像判断','图像可评估性','备注','耗时分钟','完成日期'],{'图像判断':['存在','不存在','无法确定'],'图像可评估性':['可评估','图像质量受限','单张图不足以判断']}),
      'B':(['审核编号','任务','材料页面','现有标签','审核人','报告语义','标签转换判断','报告匹配疑点','问题说明','完成日期'],{'报告语义':['明确存在','明确不存在','不确定','未提及'],'标签转换判断':['符合既定规则','不符合既定规则','无法核实'],'报告匹配疑点':['未见疑点','有疑点','无法核实']}),
      'C':(['审核编号','任务','材料页面','现有标签','审核人','病例连接','时间窗口','结局或等级映射','输入与源记录','问题说明','完成日期'],{k:result_choices for k in ['病例连接','时间窗口','结局或等级映射','输入与源记录']}),
      'D':(['审核编号','任务','材料页面','审核人','问题与定义','答案空间','时间含义','建议修改','完成日期'],{k:['清楚一致','需要修改','无法判断'] for k in ['问题与定义','答案空间','时间含义']}),
      'E':(['审核编号','任务','材料页面','审核人','题意保留','选项与答案映射','答案字段未进入输入','问题说明','完成日期'],{k:result_choices for k in ['题意保留','选项与答案映射','答案字段未进入输入']}),
    }
    for key,folder in folders.items():
        fields,choices=configs[key]; xlsx(folder/'审核表.xlsx',fields,rows[key],choices)
        page(folder/'index.html',folder.name,'<p>先阅读“开始前阅读.md”。在审核表.xlsx 填写；以下页面只展示材料，不自动保存审核意见。</p><ul>'+''.join('<li><a href="cases/'+rid+'.html">'+rid+' · '+html.escape(name)+'</a></li>' for rid,name in lists[key])+'</ul>')
    dump(COORD/'构建检查.json',{'status':'materials_prepared_not_reviewed','counts':{k:len(v) for k,v in rows.items()},'unique_patients':len({r['cluster_id'] for r in records}),'image_files_copied_exactly':220,'public_conversion_replay':public_check,'model_outputs_read':False,'review_fields_prefilled':False})
    print('Rendered all five packets.',flush=True)

def public_materials(folder,rows,lists):
    adapter=ROOT/'runs/public-formal-20261004/code_snapshot/runs/public_benchmark_adapters_20261004.py'
    spec=importlib.util.spec_from_file_location('frozen_review_adapter',adapter); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.ROOT=ROOT; module.PUBLIC=ROOT/'public_benchmarks'
    freeze=json.loads((ROOT/'runs/public-formal-resume-20261007/freeze.json').read_text()); sources={}; checks=[]; chosen=[]
    for dataset,pin in freeze['datasets'].items():
        p=ROOT/'runs/public-formal-20261004/data'/(dataset+'.jsonl'); assert sha(p)==pin['canonical_sha256']
        for rel,h in pin['source_sha256'].items(): assert sha(ROOT/rel)==h
        frozen=lines(p); regenerated,_,_=module.load_dataset(dataset); byid={r['item_id']:r for r in regenerated}
        assert len(frozen)==pin['selected'] and all(r==byid[r['item_id']] for r in frozen), dataset+' replay mismatch'
        checks.append({'dataset':dataset,'n':len(frozen),'exact_replay':True})
        chosen.extend(sorted(frozen,key=lambda r:rank('public|'+r['item_id']))[:5])
    for i,r in enumerate(chosen,1):
        rid=f'P{i:03d}'; source=r['source']; path=ROOT/source['file']
        if str(path) not in sources:
            if path.suffix=='.parquet': sources[str(path)]=pq.read_table(path).to_pylist()
            elif path.suffix=='.jsonl': sources[str(path)]=lines(path)
            else:
                assert path.suffix=='.json'; sources[str(path)]=json.loads(path.read_text())
        src=sources[str(path)]; original=src[source['native_id']] if isinstance(src,dict) else src[source['row_index']]
        body=section('转换后实际题目与选项',{k:r[k] for k in ['question','options']})+section('当前答案映射',{'gold_option':r['gold_option'],'answer_text':r['options'][r['gold_option']]})+section('来源位置',source)+section('原始数据行',original)
        page(folder/'cases'/(rid+'.html'),rid+' · '+r['dataset'],body)
        rows['E'].append({'审核编号':rid,'任务':r['dataset'],'材料页面':'cases/'+rid+'.html'}); lists['E'].append((rid,r['dataset']))
    dump(COORD/'公开题全量转换复现.json',checks)
    return {'n':sum(c['n'] for c in checks),'exact_replay':True,'interpretation':'冻结适配器重放与正式输入完全一致，证明可复现；独立语义正确性仍由抽样人工核查。'}

def finish():
    assert (OUT/'00_分配说明.md').is_file()
    for folder in PACK.iterdir():
        assert folder.is_dir() and (folder/'开始前阅读.md').is_file()
        with zipfile.ZipFile(OUT/(folder.name+'.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file(): z.write(p,folder.name+'/'+str(p.relative_to(folder)))
    files=[p for p in OUT.iterdir() if p.is_file()]+[p for p in COORD.rglob('*') if p.is_file()]
    manifest={str(p.relative_to(OUT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
    dump(OUT/'文件校验.json',manifest)
    dest=OUT.with_suffix('.zip')
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED) as z:
        for p in files+[OUT/'文件校验.json']: z.write(p,'human_review_20261101/'+str(p.relative_to(OUT)))
    with zipfile.ZipFile(dest) as z: assert z.testzip() is None
    dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n')
    print(json.dumps({'archive':str(dest),'bytes':dest.stat().st_size,'sha256':sha(dest)},indent=2))

if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==2 and sys.argv[1] in ['prepare','extract','render','finish']
    {'prepare':prepare,'extract':extract,'render':render,'finish':finish}[sys.argv[1]]()
