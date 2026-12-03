"""Check review materials, not medical correctness or human-review completion."""
from pathlib import Path
import json, os
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from openpyxl import load_workbook
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/human_review_20261101'
PACK=OUT/'任务包'
os.umask(0o077)

class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        for k in ['href','src']:
            if k in a: self.links.append(a[k])

link_count=0
for path in PACK.rglob('*.html'):
    parser=Links(); parser.feed(path.read_text())
    for link in parser.links:
        if urlsplit(link).scheme or link.startswith('#'): continue
        assert (path.parent/unquote(link.split('#')[0])).is_file(), ('broken_link',path,link)
        link_count+=1
expected={'A':160,'B':160,'C':60,'D':14,'E':45}; counts={}; blank=0
for folder in PACK.iterdir():
    k=folder.name[0]; ws=load_workbook(folder/'审核表.xlsx').active
    counts[k]=ws.max_row-1; assert counts[k]==expected[k]
    fields=[c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        for field,cell in zip(fields,row):
            if field not in ['审核编号','任务','材料页面','现有标签']:
                assert cell.value is None,(k,field,cell.value)
                blank+=1
        path=row[fields.index('材料页面')].hyperlink.target
        assert (folder/path).is_file()
    assert len(ws.data_validations.dataValidation)>=2
for path in PACK.rglob('*.jpg'):
    with Image.open(path) as im: im.verify()
records=json.loads((OUT/'_work/records.json').read_text())
assert len(records)==220 and len({r['cluster_id'] for r in records})==220
for path in (PACK/'A_影像独立判断_先发').rglob('*.html'):
    text=path.read_text()
    for token in ['gold_option','report_match','chexpert','negbio','subject_id','Findings:','Impression:','v3mm-']:
        assert token not in text,(path,token)
for task in {r['task'] for r in records if r['review_id'].startswith('I')}:
    assert Counter(r['gold']['rule_output']['label'] for r in records if r['task']==task)==Counter({True:10,False:10})
no_ed=0
for path in (PACK/'C_临床记录核对/cases').glob('*.json'):
    r=json.loads(path.read_text()); ev=r['源记录']; loc=ev['定位信息']['locator']; sid=str(loc['subject_id'])
    assert len(ev['患者记录'])==1 and ev['患者记录'][0]['subject_id']==sid
    assert all(x['subject_id']==sid for x in ev['本患者全部同院急诊记录'])
    if loc.get('hadm_id') is not None:
        assert len(ev['关联住院记录'])==1 and ev['关联住院记录'][0]['subject_id']==sid
    if loc.get('stay_id') is not None:
        assert len([x for x in ev['本患者全部同院急诊记录'] if x['stay_id']==str(loc['stay_id'])])==1
        assert len(ev['相关分诊记录'])==1
    elif not ev['相关分诊记录']:
        # Direct inpatient admissions need not have a linked ED encounter.
        assert not any(k.startswith('ed_') for k in r['实际题目']['state'])
        no_ed+=1
    assert any(n['note_id']==ev['定位信息']['case_private']['report_match']['note_id'] for n in ev['影像前后两小时放射学报告'])
result={'status':'passed_material_integrity_checks','packet_counts':counts,'local_links_checked':link_count,'blank_review_cells':blank,'images_decodable':len(list(PACK.rglob('*.jpg'))),'patients':220,'first_stage_no_labels_or_reports':True,'clinical_source_link_checks':60,'inpatient_without_linked_triage':no_ed,'human_review_completed':False}
(OUT/'协调人材料/交付前检查.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
