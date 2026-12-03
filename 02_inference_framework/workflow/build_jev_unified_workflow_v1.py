#!/usr/bin/env python3
"""Offline full-cohort builder; no runner, release manifest or ZIP generation.
Run: PYTHONPATH= /usr/local/conda/bin/python -I -S -B scripts/build_jev_unified_workflow_v1.py
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/usr/local/conda/lib/python3.10/site-packages', str(ROOT / 'src')]
from PIL import Image

SRC = ROOT / 'runs/jev-vlm-image-tests-20261015-v1-b0e7c922'
OUT = ROOT / 'runs/jev-unified-workflow-v1'
PKG = OUT / 'package'
LOCAL = OUT / 'local'
EXPECTED = dict(ed_acuity=1683, ed_critical=2088, ed_return_72h=1053, ed_disposition=1675,
                inp_icu_after_24h=808, inp_death=817, cxr_pneumothorax=52,
                cxr_consolidation=234, cxr_edema=278, cxr_support_devices=275,
                cxr_cardiomegaly=265, cxr_pleural_effusion=251, cxr_atelectasis=272,
                cxr_lung_opacity=270)
ALLOWED_STATE = set('setting demographics arrival_transport chief_complaint triage_vital_signs chest_radiograph_images ed_disposition observation_window_hours time_anchor admission_context ed_presentation laboratory_results_first_24h medications_started_first_24h care_unit_at_hour_24'.split())
# Exact provenance/answer keys, not broad clinical-word matches (e.g. diagnosis stays).
FORBIDDEN = set('gold gold_answer ground_truth gold_label cluster cluster_id patient_id subject_id case_id case_uid item_id source_path source_unit_id source_unit provenance_ref dicom_id study_id hadm_id stay_id model_answer model_response prediction predictions source_ordinal input_sha256 base_input_sha256'.split())
COMMON = [
    '统一流程：先分别提取图像与当前state文本证据，各4项；区分不确定、互补和针对同一事实的实际矛盾；据review_focus触发一次针对性复核；最后按原question.type和criteria输出答案，并单独输出sufficiency。',
    '图像项只记录本图可见形态、位置与可评估程度，不把结局概率写成图像事实，不推断未提供的纵向变化。文本项只依据当前state明确值；缺失不等于正常或阴性。',
    '保留原问句和criteria；不固定偏信任何模态。证据不足时明确不足，仍可给出原生noul概率；概率判断不是直接观测事实。图像不可读或近空白时不得声称准确排除病变或预测结局。',
    '复核仅查看原图与原state，不要求分割或统一ROI，不调用外部知识库；模板经任务定义审校，未经医生验证。'
]
CXR = {
 'cxr_atelectasis': ('肺不张', ['本图存在条带状或局灶性肺内增密', '本图存在叶间裂移位或局部容积减少的可见征象', '本图存在与容积减少相符的膈肌抬高或肺门移位', '本图的低吸气、重叠或曝光问题明显限制肺不张判断']),
 'cxr_cardiomegaly': ('心脏增大', ['本图心影相对胸廓明显增宽', '本图AP投照或明显旋转可能放大心影', '本图吸气不足可能增加心影相对大小', '邻近阴影或积液遮挡心缘，明显限制心影大小判断']),
 'cxr_consolidation': ('肺实变', ['本图存在遮蔽血管边缘的肺内气腔增密', '本图增密区内可见含气支气管征', '本图存在与邻近肺内增密相符的心缘或膈肌轮廓消失', '本图重叠或明显容积减少使实变与肺不张难以区分']),
 'cxr_edema': ('肺水肿', ['本图存在双侧间质性或肺泡性增密', '本图可见肺血管充盈增加或肺门周围模糊', '本图可见心影增宽或胸膜积液等伴随征象', '本图低吸气或曝光问题明显限制水肿形态判断']),
 'cxr_lung_opacity': ('肺部不透明影', ['本图肺野内存在局灶增密', '本图肺野内存在弥漫或多灶增密', '可疑阴影更符合肺外结构或正常重叠而非肺内异常', '技术因素明显限制对肺内增密的判断']),
 'cxr_pleural_effusion': ('胸腔积液', ['本图至少一侧肋膈角钝化', '本图可见符合胸膜积液的半月征或液面', '本图基底或依赖区存在与胸膜液体相符的增密', '卧位、裁剪或遮挡明显限制少量积液判断']),
 'cxr_pneumothorax': ('气胸', ['本图可见与脏层胸膜相符的细线', '本图可疑胸膜线外周缺少肺纹理', '本图可见异常深而透亮的肋膈角或胸膜周围透亮区', '皮褶、重叠或裁剪明显限制气胸判断']),
 'cxr_support_devices': ('支持装置', ['本图存在与原任务定义相符的管、线、导管或起搏器', '至少一个可疑装置的走行或端部可清楚辨认', '可疑线状影可能仅为体表物品或正常结构重叠', '裁剪、遮挡或模糊明显限制装置存在判断'])
}
SCOPES = {
 'ed_critical': '按原题预测本次ED死亡、随后住院死亡或离开ED后12小时内ICU入科这一复合结局；以所给ED信息及本次胸片为证据，不补充病例事件时间。',
 'ed_return_72h': '以当前分诊信息及已回家离院条件，预测离开ED后72小时内返回本院ED；不扩展为任何医院就诊或任意再入院。',
 'ed_disposition': '恢复本次ED结束时实际记录的去向，按原A–D选择；不是推荐最佳治疗或理想安置。',
 'ed_acuity': '恢复本次分诊护士记录的ESI 1–5级；不是重新推荐等级。胸片为本次就诊所给影像，不假定拍摄先于分诊。',
 'inp_death': '以入院首24小时为观察窗，限定24小时末存活且仍住院者，预测本次住院出院前死亡。',
 'inp_icu_after_24h': '以入院首24小时为观察窗，限定首24小时未入ICU且24小时末仍住院者，预测24小时后至本次出院期间入ICU。'
}
CLIN_IMAGE = ['本图可见肺内实变或其他明显气腔阴影', '本图可见气胸或胸腔积液征象', '本图可见心影增宽或肺血管淤血征象', '本图可见原任务定义的支持装置；装置不直接等于未来结局']
TEXT = {
 'ed_critical': ['当前主诉明确包含呼吸或循环方面的急性症状', '已提供生命体征提示低氧或明显呼吸异常', '已提供生命体征提示循环不稳定或明显全身异常', '当前文本缺少判断危重风险所需的重要生理或病史信息'],
 'ed_return_72h': ['当前主诉提示仍可能持续或反复出现的症状', '已提供生命体征或疼痛记录提示当前问题未完全缓解', '文本明确给出了近期反复就诊或持续症状的病史', '当前文本缺少随访安排、症状病程或支持条件的重要信息'],
 'ed_disposition': ['当前主诉或已给诊断提示可能需要继续院内评估', '已提供呼吸和循环生命体征提示需要密切监测', '文本明确描述了转院或提前离院相关意向，而非仅存在治疗需要', '当前文本缺少决定实际去向的安排或行为信息'],
 'ed_acuity': ['当前已给临床表现提示可能需要立即救命干预', '当前已给临床表现符合原criteria中的高风险或不宜等待情形', '当前已给问题提示可能需要至少两类急诊资源', '当前文本缺少可靠区分相邻ESI等级所需信息'],
 'inp_death': ['首24小时已给临床表现提示明显呼吸或循环异常', '首24小时实验室记录提示重要器官功能异常', '首24小时用药或病区记录提示较高强度的当前支持治疗', '当前文本缺少评估本次住院死亡风险的重要信息'],
 'inp_icu_after_24h': ['首24小时已给临床表现提示可能需要更高级别监测', '首24小时实验室记录显示显著生理或器官功能异常', '首24小时已有治疗记录提示可能存在进一步升级治疗的需要', '当前文本缺少判断后续ICU需求的重要信息']
}
FOCUS = {
 'ed_critical': '优先核查对复合危重风险最有影响且不确定的影像或生命体征；区分风险证据与已经发生结局。',
 'ed_return_72h': '优先复核尚未解释的当前症状与影像；胸片未见异常不等于72小时不会返院。',
 'ed_disposition': '复核最影响实际去向推断的证据；识别胸片不能直接决定转院或提前离院等行为。',
 'ed_acuity': '复核生命体征、主诉和影像间的具体不一致；不能把影像表现直接替换护士记录ESI。',
 'inp_death': '复核首24小时文字风险与可见胸片异常的实际不一致；正常胸片不能排除非胸部死亡风险。',
 'inp_icu_after_24h': '复核首24小时风险信号与影像可见情况的互补或矛盾；装置存在本身不证明之后入ICU。'
}

def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def write_lines(path, rows):
    with path.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

def unique(rows, key):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows), 'duplicate key: ' + key
    return result

def scan(value, path=''):
    if isinstance(value, dict):
        for k, v in value.items():
            assert k.lower() not in FORBIDDEN, 'forbidden key at ' + path + '.' + k
            scan(v, path + '.' + k)
    elif isinstance(value, list):
        for n, v in enumerate(value):
            scan(v, path + '[' + str(n) + ']')
    elif isinstance(value, str):
        assert '/mnt/nas/' not in value and '/root/' not in value, 'source path in public value'

def templates(questions):
    result, audit = {}, {}
    for task in EXPECTED:
        if task in CXR:
            name, image = CXR[task]
            text = [f'当前主诉或已给病史包含与{name}相关的明确临床线索',
                    f'已提供生命体征或检验存在可支持进一步评估{name}的异常',
                    f'当前state明确记录了可能影响{name}判断的既往疾病或当前治疗',
                    f'当前文本缺少判断{name}所需的重要背景；文本本身不能证明本图阳性']
            scope = f'判断本次就诊所给胸片是否存在{name}，以原condition和criteria为定义；不判断既往或后续影像变化。'
            focus = f'只针对{name}最不确定的可见形态或文本冲突复核一次；文本危险因素不等于本图阳性。'
        else:
            image, text, scope, focus = CLIN_IMAGE, TEXT[task], SCOPES[task], FOCUS[task]
        notes = list(COMMON)
        if task == 'cxr_support_devices':
            notes.append('设备范围严格沿用原题tube、line、catheter、pacemaker or similar；不要把所有ECG电极线自动判为支持装置，无法区分时标不确定。')
        result[task] = {'image_claims': [{'id': f'image_{i+1}', 'text': '仅根据state.chest_radiograph_images所给图像与投照信息，判断以下命题成立的概率：' + v + '。只返回Noul概率；图像不可评估时保留不确定性，不把缺少证据直接解释为阴性，不推测未提供的纵向变化。'} for i,v in enumerate(image)],
                        'text_claims': [{'id': f'text_{i+1}', 'text': '仅根据state明确提供的临床字段，判断以下命题成立的概率：' + v + '。只返回Noul概率；未提供的数值、病程或行为不得补造；缺失与正常是不同情况。'} for i,v in enumerate(text)],
                        'review_focus': focus, 'task_scope': scope, 'notes': notes}
        q = questions[task]
        audit[task] = {'primitive': q['type'], '原目标描述': {k:v for k,v in q['instructions'].items() if k != 'evidence_reference'},
                       '原criteria': q.get('criteria'), '任务定义与时间锚': scope,
                       '图像观察职责': image, '文本观察职责': text, '针对性复核': focus,
                       '关键限制': notes, '审校状态': '依据本地原题及构建代码审校；未经医生验证'}
    return result, audit

def main():
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, 'require -I -S -B'
    for parent in (ROOT / 'scripts', ROOT / 'runs'):
        assert parent.is_dir()
    frozen_path = ROOT / 'runs/local-systemone-20261010/frozen/tasks/text.jsonl'
    registry_path = ROOT / 'runs/mm-v3-formal-resume-20261007/selection_registry.json'
    frozen = unique(lines(frozen_path), 'item_id')
    registry = unique(json.loads(registry_path.read_text()), 'item_id')
    mappings = unique(lines(SRC / 'local_unit_mapping.jsonl'), 'unit_id')
    images = unique(lines(SRC / 'package/image_manifest.jsonl'), 'image_id')
    source_manifest = json.loads((SRC / 'package/manifest.json').read_text())
    input_paths = [frozen_path, registry_path, SRC / 'local_unit_mapping.jsonl', SRC / 'package/manifest.json',
                   SRC / 'package/tasks.jsonl', SRC / 'package/image_manifest.jsonl', Path(__file__).resolve(),
                   ROOT / 'src/jev2llm_benchmark/mimic/v3.py', ROOT / 'src/jev2llm_benchmark/mimic/v3_mm.py']
    for name in ('tasks.jsonl', 'image_manifest.jsonl'):
        assert sha(SRC / 'package' / name) == source_manifest['files'][name]['sha256']
    source = [x for x in lines(SRC / 'package/tasks.jsonl') if x['arm_id'] == 'text_image']
    assert len(source) == 10021
    assert {mappings[x['unit_id']]['item_id'] for x in source} == set(frozen) == set(registry)
    prior_ids = {}
    if (PKG / 'units.jsonl').exists():
        assert (LOCAL / 'unit_mapping.restricted.jsonl').exists(), 'cannot safely recover missing local mapping'
        prior_ids = {m['item_id']: m['unit_id'] for m in lines(LOCAL / 'unit_mapping.restricted.jsonl')}
        assert set(prior_ids) == set(frozen), 'existing build differs from source'
    (PKG / 'images').mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    os.chmod(LOCAL, 0o700)
    units, local, image_audit, questions = [], [], {}, {}
    # Recover only UUID-named, byte-identical images from an interrupted build.
    recover_images = {}
    for p in (PKG / 'images').glob('*.jpg'):
        uuid.UUID(p.stem)
        recover_images.setdefault(sha(p), p)
    counts, primitive_counts = Counter(), Counter()
    for old in source:
        m = mappings[old['unit_id']]
        f, r = frozen[m['item_id']], registry[m['item_id']]
        task = f['gold']['rule_output']['task']
        primitive = old['question']['type']
        cluster = f['metadata']['item']['metadata']['cluster_id']
        assert r['task'] == task and r['primitive'] == primitive == f['question']['type']
        assert r['cluster_id'] == cluster and r['case_id'] == m['case_id'] == f['case_id']
        assert set(old['state']) <= ALLOWED_STATE
        state = copy.deepcopy(old['state'])
        assert len(old['image_ids']) == len(state['chest_radiograph_images']) == 1
        assets = {}
        for iid, entry in zip(old['image_ids'], state['chest_radiograph_images']):
            meta = images[iid]
            assert entry['image'] == str(uuid.UUID(iid[2:]))
            assert entry['view'] == meta['view']
            if iid not in image_audit:
                uid = str(uuid.uuid4())
                rel = 'images/' + uid + '.jpg'
                src = SRC / 'package' / meta['path']
                assert src.resolve().is_relative_to((SRC / 'package/images').resolve())
                digest = sha(src)
                if digest in recover_images:
                    uid = recover_images[digest].stem
                    rel = 'images/' + uid + '.jpg'
                assert digest == meta['sha256'] and src.stat().st_size == meta['size_bytes']
                with Image.open(src) as im:
                    im.load()
                    assert im.format == 'JPEG' and list(im.size) == [meta['width'], meta['height']]
                    size, mode = list(im.size), im.mode
                if digest not in recover_images:
                    shutil.copyfile(src, PKG / rel)
                assert sha(PKG / rel) == digest
                image_audit[iid] = {'new_uuid': uid, 'path': rel, 'source_path': str(src), 'sha256': digest,
                                    'dimensions': size, 'mode': mode, 'bytes': src.stat().st_size, 'view': meta['view']}
            info = image_audit[iid]
            entry['image'] = info['new_uuid']
            assets[info['new_uuid']] = info['path']
        unit = {'unit_id': prior_ids.get(m['item_id']) or str(uuid.uuid4()), 'task': task, 'state': state,
                'question': copy.deepcopy(old['question']), 'assets': assets}
        scan(unit)
        restored = copy.deepcopy(state)
        restored['chest_radiograph_images'] = old['state']['chest_radiograph_images']
        assert restored == old['state'] and unit['question'] == old['question']
        units.append(unit)
        local.append({'unit_id': unit['unit_id'], 'item_id': m['item_id'], 'task': task, 'cluster': cluster,
                      'source_unit': old['unit_id'], 'original_source_unit': m['source_unit_id'], 'primitive': primitive,
                      'case_id': m['case_id'], 'source_path': m['source_path'],
                      'historical_cxr_dev_hash_flag': (int(hashlib.sha256(('agent-dev-split-v1|' + str(cluster)).encode()).hexdigest()[:8], 16) % 5 == 0) if task.startswith('cxr_') else None,
                      'split_usage': 'all included; historical flag not an enforced split; prior experiment exposure not inferred'})
        counts[task] += 1
        primitive_counts[primitive] += 1
        normalized_question = copy.deepcopy(old['question'])
        normalized_question['instructions'].pop('evidence_reference', None)
        frozen_question = copy.deepcopy(f['question'])
        frozen_question['instructions'].pop('evidence_reference', None)
        assert normalized_question == frozen_question, 'frozen original question changed beyond evidence reference'
        if task in questions:
            assert questions[task] == normalized_question, 'non-evidence question variation must be reviewed'
        questions[task] = normalized_question
    assert dict(counts) == EXPECTED
    assert len({u['unit_id'] for u in units}) == len({m['item_id'] for m in local}) == 10021
    assert len({m['case_id'] for m in local}) == 7515
    assert len({m['cluster'] for m in local}) == 6601
    assert set(image_audit) == set(images), 'source images not closed'
    assert {p.name for p in (PKG / 'images').glob('*.jpg')} == {Path(v['path']).name for v in image_audit.values()}, 'orphan image files'
    ts, prompt_audit = templates(questions)
    scan(ts)
    scan(prompt_audit)
    assert all(len(t['image_claims']) == len(t['text_claims']) == 4 for t in ts.values())
    write_lines(PKG / 'units.jsonl', units)
    write_json(PKG / 'task_templates.json', ts)
    write_json(PKG / 'task_prompt_audit.json', prompt_audit)
    write_lines(LOCAL / 'unit_mapping.restricted.jsonl', local)
    write_json(LOCAL / 'image_mapping.restricted.json', image_audit)
    audit = {'version': 'jev-unified-workflow-v1', 'built_at_utc': datetime.now(timezone.utc).isoformat(),
             'inputs': {str(p.relative_to(ROOT)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in input_paths},
             'task_counts': dict(counts), 'primitive_counts': dict(primitive_counts), 'unit_count': len(units),
             'case_count': len({m['case_id'] for m in local}), 'patient_cluster_count': len({m['cluster'] for m in local}),
             'image_count': len(image_audit), 'case_patient_source': 'frozen metadata + official selection_registry + local_unit_mapping exact joins',
             'checks': {'source_item_bijection': True, 'question_criteria_unchanged': True, 'state_unchanged_except_image_uuid': True,
                        'all_images_decoded_dimensions_and_sha256_checked': True, 'all_copy_bytes_equal': True,
                        'recursive_forbidden_keys_checked': sorted(FORBIDDEN), 'allowed_state_keys': sorted(ALLOWED_STATE),
                        'clinical_diagnosis_not_removed': True, 'task_counts_exact': True, 'all_tasks_4_plus_4': True},
             'images': image_audit, 'history': {'selection': 'full 10021; no dev filtering',
                         'split_flag_location': 'unit_mapping.restricted.jsonl; historical CXR split only',
                         'known_sources': ['frozen original tasks', 'prior text_image image test package'],
                         'patient_level_prior_dev_test_exposure': 'not exhaustively reconstructed; do not claim unseen test set'},
             'protocol_notes_local_only': [
                 'v3.py:305 ICU criterion is intime <= ED outtime+12h, with no lower-bound test. Equality at outtime and earlier ICU times are included by this code. Frozen wording is unchanged.',
                 'v3_mm.py:369-373 excludes critical death/ICU at or before image acquisition; this does not rewrite the ED question.',
                 'v3.py:340-355 death eligibility: discharge>24h and death>24h or absent; early ICU<=24h excluded; later ICU>24h and <=discharge.',
                 'v3_mm.py:383-386 additionally excludes ICU care-unit at hour24 for ICU task.',
                 'Clinical keys and already supplied time anchors preserved. No case-level outcome timestamps, gold or old answers exported.',
                 'Pixel privacy is not newly certified; JPEG bytes preserve source package imagery without re-encoding.'],
             'network_requests': 0, 'model_api_calls': 0, 'runner_integration_status': 'owned by main thread; not validated by builder'}
    write_json(LOCAL / 'build_audit.json', audit)
    for p in LOCAL.iterdir():
        if p.is_file(): os.chmod(p, 0o600)
    print(json.dumps({k:audit[k] for k in ('unit_count','case_count','patient_cluster_count','image_count','task_counts','primitive_counts')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
