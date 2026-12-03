#!/usr/bin/env python3
"""Offline, no-overwrite visual counterfactual inputs and input-only JEV archive.

Run with PYTHONPATH= /usr/local/conda/bin/python -I -S -B. No transport,
credentials, old receipts, or answer selection is used by this builder.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import uuid
import zipfile

ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
WORK = ROOT / 'runs/visual-counterfactual-20261017-v1'
SITE = Path('/usr/local/conda/lib/python3.10/site-packages')
SEED = 20261012
VERSION = 'visual-counterfactual-20261017-v1'
TASK_COUNTS = {'cxr_atelectasis': 272, 'cxr_cardiomegaly': 265,
               'cxr_consolidation': 234, 'cxr_edema': 278,
               'cxr_lung_opacity': 270, 'cxr_pleural_effusion': 251,
               'cxr_pneumothorax': 52, 'cxr_support_devices': 275}
CONDITIONS = ('E1', 'E2', 'E3')
OLD = 'runs/jev-vlm-image-tests-20261015-v1-b0e7c922'
SOURCE_SPECS = {
    'frozen_manifest': ('runs/local-systemone-20261010/frozen/manifest.json', 'd076a91b9087b7c8e48ac6fe968613e587b454ffe371688e9c1f6a1abfc4f3e3'),
    'text': ('runs/local-systemone-20261010/frozen/tasks/text.jsonl', 'a1f4a5570f30dfc1766cfffa9d89ad9409346560ea1dd9ebe6099e4606aaece2'),
    'selected': ('runs/local-systemone-20261010/frozen/selected_item_ids.json', '0349d07acf27546234b26406f746e5f3608bb52879c5ceb6dc891691fd4290b7'),
    'cases': ('staging/v3-mm-20261003/cases.jsonl.gz', '4a2a8adce70559959aa79b7d189fad7a85e00a17dab8127310ab94c031bf0782'),
    'private': ('staging/v3-mm-20261003/cases_private.jsonl.gz', '0d6dfd2da133c1067a28b785583f3ce2c00f22348007157999bbe90f3188c52b'),
    'image_manifest': ('staging/v3-mm-20261003/image_manifest.json', 'd949a373c854538d0436b079b7706ff00ba2933c781b1efd3af608a940bd9623'),
    'assembly': ('staging/v3-mm-20261003/assembly_manifest.json', 'c31024cb3281f196697c39c48cb9cdbd0203d0969da72b2948416a6fe0c0db70'),
    'items': ('staging/v3-mm-20261003/items.jsonl.gz', 'f2091d9ffa2ee04f68ccdd76d023d468e1d1bb65e35342580432499bc14b4732'),
    'registry': ('runs/mm-v3-formal-resume-20261007/selection_registry.json', '9d0660086bc22be2df238e33f539ebbeb7bb4078c575c117f0ef3242126a072a'),
    'jev_manifest': (OLD + '/package/manifest.json', '768500e7dbbb047262c1fcaa3562b0f2fdf2ae1de81de48aad732aa50e0f98f7'),
    'jev_tasks': (OLD + '/package/tasks.jsonl', '3b488fe1f82245f04b94de8d6c5366e040eca46e099aac62f3385f8fa90a6d2a'),
    'jev_images': (OLD + '/package/image_manifest.jsonl', '8099d06af3f59c33ba189fbbb95cad17a807e9615518d9210fba9431bc068bd8'),
    'jev_mapping': (OLD + '/local_unit_mapping.jsonl', '1fa682dc400783052997dded490b40b1f16c50c1f93f00f2d6442b61af6e3861'),
}
REPORT_PATH = 'state.chest_radiograph_report'
IMAGE_FIELD = 'chest_radiograph_images'


class BuildError(RuntimeError):
    """Fixed code only, never clinical text or source identifiers."""


def require(value, code):
    if not value:
        raise BuildError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode('utf-8') + b'\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashfile(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked(path):
    path = Path(os.path.abspath(path))
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink_rejected')
    return path


def child(root, relative):
    require(isinstance(relative, str) and not Path(relative).is_absolute()
            and all(p not in ('', '.', '..') for p in relative.split('/'))
            and '\\' not in relative and '\x00' not in relative, 'relative_path_invalid')
    path = checked(root / relative)
    require(path.is_relative_to(checked(root)), 'path_boundary_invalid')
    return path


def write(path, data):
    path = checked(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('xb') as stream:
        os.chmod(path, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def dump(path, value):
    write(path, canonical(value))


def dump_rows(path, rows):
    write(path, b''.join(canonical(row) for row in rows))


def rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(checked(path), 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read(path):
    return json.loads(checked(path).read_bytes())


def pin(path):
    path = checked(path)
    require(path.is_file(), 'regular_source_required')
    return {'sha256': hashfile(path), 'size_bytes': path.stat().st_size}


def input_hash(row):
    return sha(canonical({k: v for k, v in row.items() if k != 'input_sha256'}))


def ranked(item_id, donor_id):
    return sha(canonical([SEED, 'pair', item_id, donor_id]))


def ordered(records):
    return sorted(records, key=lambda r: (sha(canonical([SEED, 'order', r['item_id']])), r['item_id']))


def choose_donor(target, pool, need_report=False):
    eligible = [d for d in pool if d['task'] == target['task']
                and d['gold_label'] != target['gold_label']
                and d['cluster'] != target['cluster'] and d['subject'] != target['subject']
                and (not need_report or (isinstance(d['report'], str) and bool(d['report'].strip())))]
    if not eligible:
        return None
    return min(eligible, key=lambda d: (d['view'] != target['view'],
                                      ranked(target['item_id'], d['item_id']), d['item_id']))


def report_evidence(question):
    question = copy.deepcopy(question)
    old = question['instructions']['evidence_reference']
    require(isinstance(old, str) and old.startswith('Use only the evidence/context at these concrete state paths: ')
            and old.endswith('.'), 'evidence_reference_invalid')
    if '`' + REPORT_PATH + '`' in old:
        return question, []
    new = old[:-1] + ', `' + REPORT_PATH + '`.'
    question['instructions']['evidence_reference'] = new
    return question, [{'op': 'replace', 'path': '/question/instructions/evidence_reference',
                       'old_value': old, 'value': new, 'reason': 'report_processing_required_reference'}]


def dependencies():
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
            'isolated_no_site_no_bytecode_required')
    for path in (SITE, ROOT / 'src'):
        require(checked(path).is_dir(), 'trusted_dependency_path_missing')
        sys.path.insert(0, str(path))
    # No site.addsitedir: do not execute .pth files.
    import PIL
    from PIL import Image
    require(Path(PIL.__file__).is_relative_to(SITE), 'untrusted_pillow')
    spec = importlib.util.spec_from_file_location('_counterfactual_prepared', ROOT / 'runs/run_mm_v3_prepared.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Image, module.mm


def api_payload(mm, item, state):
    arm = object.__new__(mm.Arm)
    arm.args = SimpleNamespace(max_tokens=8192, response_format='json_schema')
    arm.provider, arm.model, arm.stage, arm.condition = 'openai', 'frozen-model-placeholder', 'answer', 'text_image'
    arm.state_for = lambda _item, _case: copy.deepcopy(state)
    arm.image_uri = lambda _case: None
    body = arm.payload(item, 'offline-unused')
    require(body['max_tokens'] == 8192 and set(body) == {'model', 'messages', 'max_tokens', 'response_format'},
            'native_payload_contract_invalid')
    schema = mm.llm_bv2.llm_response_schema(item)
    require(body['response_format']['json_schema']['schema'] == schema
            and json.dumps(schema, separators=(',', ':')) in body['messages'][0]['content'],
            'native_schema_contract_invalid')
    images = [part for msg in body['messages'] if isinstance(msg['content'], list)
              for part in msg['content'] if part.get('type') == 'image_url']
    require(len(images) == 1 and images[0] == {'type': 'image_url', 'image_url': {'url': None}},
            'native_single_null_image_required')
    return body['messages'], schema


def method():
    return {'version': VERSION, 'seed': SEED, 'condition_counts': dict.fromkeys(CONDITIONS, 1897),
            'task_counts_per_condition': TASK_COUNTS,
            'source_policy': 'only explicitly authorized project sources; no API/keys/env/ledger/raw; no source mutation',
            'targets': 'intersection of frozen selected/text and the eight exact task names',
            'donor_pool': 'same 1897 frozen selected tasks, not newly sampled cases',
            'pairing': {'opposite': 'same task, opposite binary local gold label',
                        'patient_exclusion': 'both registry cluster and private subject must differ',
                        'tie_break': 'same AP/PA preferred within eligible opposite pool, then SHA256(canonical([20261012,pair,target_item,donor_item])) then donor item',
                        'report_filter': 'E3 requires a nonempty real cases.report; never AI readings',
                        'reuse': 'allowed, counted by donor item/cluster/subject; no answer selection',
                        'missing': 'stop with task/condition aggregate; never relax constraints'},
            'ordering': 'E1,E2,E3; within condition SHA256(canonical([20261012,order,item_id])) then item_id',
            'opaque_ids': 'fresh uuid4 per unit/image; UUID entropy independent of cases/labels/donor links; pair/order deterministic',
            'image_pipeline': {'native': 'run_mm_v3.encode_image(source,1024)', 'mode': 'L',
                               'long_edge': 1024, 'upscale': False, 'dimension_rounding': 'python round',
                               'resample': 'Lanczos', 'format': 'JPEG', 'quality': 90,
                               'E1': 'L=128 at exact native-upload dimensions, JPEG quality90',
                               'E2': 'opposite donor native-upload pixels', 'E3': 'original native-upload pixels',
                               'verification': 'each used source checked against frozen image manifest; native output byte-equal to original JEV attachment'},
            'api': {'generator': 'run_mm_v3_prepared.py mm.Arm.payload via object.__new__, original text_image',
                    'image_url': 'one null; sender substitutes frozen JPEG data URI only',
                    'E3': 'original state plus cases.report at chest_radiograph_report',
                    'max_tokens': 8192, 'response_format': {'GPT/Gemini': 'json_schema', 'DeepSeek/GLM': 'none'},
                    'schema_in_system': True, 'temperature': 'do not add or change',
                    'hash': 'SHA256(json.dumps(all fields except input_sha256,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(comma,colon)).encode()+newline)'},
            'jev': {'model': 'jev-1.14.0', 'endpoint': 'https://api.typesafe.ai/v1/systemone',
                    'source': 'join original package tasks via local mapping; reproduce from frozen text/native provider and compare every value',
                    'E1_E2': 'only attachment pixels and necessary fresh opaque UUID; preserve original state view and question',
                    'E3_patch': {'state_add': REPORT_PATH, 'evidence_reference_append': ', `state.chest_radiograph_report` before final period',
                                 'reason': 'report_processing_required_reference', 'other_instructions': 'value-identical'},
                    'external_contains': 'input-only images/tasks/image_manifest/manifest and README; no code installation, gold, source IDs, patient mappings or keys',
                    'status': 'pending; not invoked'},
            'authorization': 'current explicit user authorization for this source/destination and original external agent/original environment/same TypeSafe service only'}


def freeze_sources(work):
    paths, pins = {}, {}
    for role, (relative, expected) in SOURCE_SPECS.items():
        path = child(ROOT, relative)
        actual = pin(path)
        require(actual['sha256'] == expected, 'source_anchor_mismatch_' + role)
        paths[role] = path
        pins[relative] = actual
    code = [Path(__file__), ROOT / 'tests/test_build_visual_counterfactual_20261017.py',
            ROOT / 'runs/run_mm_v3.py', ROOT / 'runs/run_mm_v3_prepared.py',
            ROOT / '02_inference_framework/image_pipeline/request_protocol.py'] + sorted((ROOT / 'src/jev2llm_benchmark').rglob('*.py'))
    for path in code:
        pins[path.relative_to(ROOT).as_posix()] = pin(path)
    dump(work / 'method.freeze.json', method())
    dump(work / 'source_pins.restricted.json', {'version': VERSION, 'root': str(ROOT), 'files': pins})
    return paths, pins


def source_records(paths, mm):
    text = rows(paths['text'])
    selected = read(paths['selected'])['item_ids']
    require(len(selected) == len(set(selected)) == len(text) == 10021
            and set(selected) == {r['item_id'] for r in text}, 'selected_freeze_mismatch')
    assembly = read(paths['assembly'])
    require(assembly['files_sha256']['items'] == SOURCE_SPECS['items'][1]
            and assembly['files_sha256']['cases'] == SOURCE_SPECS['cases'][1]
            and assembly['files_sha256']['cases_private'] == SOURCE_SPECS['private'][1], 'assembly_binding_mismatch')
    registry = {r['item_id']: r for r in read(paths['registry'])}
    public = {r['case_id']: r for r in rows(paths['cases'])}
    private = {r['case_id']: r for r in rows(paths['private'])}
    items = {r['item_id']: r for r in rows(paths['items'])}
    originals = {r['unit_id']: r for r in rows(paths['jev_tasks'])}
    mapping_rows = rows(paths['jev_mapping'])
    mappings = {r['item_id']: r for r in mapping_rows}
    require(len(mappings) == len(mapping_rows) == 10021, 'original_jev_mapping_invalid')
    images = {r['image_id']: r for r in rows(paths['jev_images'])}
    package_manifest = read(paths['jev_manifest'])
    for role, name in [('jev_tasks', 'tasks.jsonl'), ('jev_images', 'image_manifest.jsonl')]:
        require(package_manifest['files'][name] == pin(paths[role]), 'original_package_binding_invalid')
    result = []
    for row in text:
        task = row['gold']['rule_output']['task']
        if task not in TASK_COUNTS:
            continue
        item_id, cid = row['item_id'], row['case_id']
        reg = registry[item_id]
        require(reg['task'] == task and reg['case_id'] == cid and reg['primitive'] == 'noul'
                and isinstance(reg['cluster_id'], str) and bool(reg['cluster_id']), 'registry_identity_invalid')
        item = mm.BenchmarkItem.model_validate(items[item_id])
        require(item.state == row['state'] and item.model_dump(mode='json', exclude={'state'}) == row['metadata']['item'],
                'native_item_frozen_mismatch')
        native_question = mm.single.TypeSafeJevAdapter(model='jev-1.14.0').request_payload(item)
        require(native_question['state'] == row['state'] and native_question['questions'] == {'answer': row['question']},
                'native_frozen_question_mismatch')
        frozen_hash = sha(json.dumps({'state': row['state'], 'question': row['question']}, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode())
        require(frozen_hash == row['input_sha256'], 'frozen_input_hash_invalid')
        gold = row['gold']
        label = gold['answer']['label']
        require(type(label) is bool and gold['answer']['kind'] == 'noul'
                and gold['rule_output']['label'] in (0, 1)
                and int(label) == gold['rule_output']['label'], 'binary_gold_required')
        priv, case = private[cid], public[cid]
        require(case['view'] in ('AP', 'PA') and type(priv['subject_id']) is int, 'patient_or_view_invalid')
        require(row['metadata']['case'] == {k: case[k] for k in ('case_id', 'track', 'view')}, 'case_binding_invalid')
        original = originals[mappings[item_id]['unit_id']]
        require(mappings[item_id]['case_id'] == cid and original['state'].get(IMAGE_FIELD)
                and len(original['image_ids']) == 1, 'original_jev_join_invalid')
        original_image = images[original['image_ids'][0]]
        original_state = copy.deepcopy(original['state'])
        del original_state[IMAGE_FIELD]
        expected_question = copy.deepcopy(row['question'])
        ev = expected_question['instructions']['evidence_reference']
        expected_question['instructions']['evidence_reference'] = ev[:-1] + ', `state.chest_radiograph_images[0].image`.'
        require(original_state == row['state'] and original['question'] == expected_question
                and original['parser_metadata'] == {'primitive': 'noul', 'criteria': item.criteria.model_dump(mode='json')},
                'original_jev_projection_mismatch')
        result.append({'item_id': item_id, 'case_id': cid, 'task': task, 'cluster': reg['cluster_id'],
                       'subject': priv['subject_id'], 'view': case['view'], 'image': priv['image'],
                       'image_size': priv['image_size'], 'report': case.get('report'), 'gold_label': label,
                       'gold': gold, 'item': item, 'frozen': row, 'original': original, 'original_image': original_image})
    require(Counter(r['task'] for r in result) == TASK_COUNTS and len(result) == 1897, 'target_denominator_mismatch')
    return ordered(result)


def local_identity(record):
    return {k: record[k] for k in ('item_id', 'case_id', 'task', 'cluster', 'subject', 'gold_label', 'image')}


def plan_pairs(records):
    pairs, missing = {}, Counter()
    for target in records:
        for condition in ('E2', 'E3'):
            donor = choose_donor(target, records, need_report=condition == 'E3')
            if donor is None:
                missing[(condition, target['task'])] += 1
            else:
                pairs[(condition, target['item_id'])] = donor
    if missing:
        aggregate = [{'experiment': c, 'task': t, 'missing': n} for (c, t), n in sorted(missing.items())]
        print(json.dumps({'status': 'stopped', 'missing_opposite_donors': aggregate}, sort_keys=True), flush=True)
        raise BuildError('missing_opposite_donors_no_relaxation')
    return pairs


def encode_sources(records, pairs, work, mm, Image, image_manifest):
    required = {r['image']: r for r in records}
    for donor in pairs.values():
        required[donor['image']] = donor
    source_pins = []
    for relative, record in sorted(required.items()):
        entry = image_manifest[relative]
        require(set(entry) == {'sha256', 'bytes'}, 'source_image_manifest_invalid')
        source_pins.append({'path': 'mimic-cxr-images/' + relative, 'sha256': entry['sha256'], 'size_bytes': entry['bytes']})
    dump_rows(work / 'source_image_pins.restricted.jsonl', source_pins)
    encoded = {}
    import base64
    for index, (relative, record) in enumerate(sorted(required.items()), 1):
        path = child(ROOT / 'mimic-cxr-images', relative)
        expected = image_manifest[relative]
        actual = pin(path)
        require(actual == {'sha256': expected['sha256'], 'size_bytes': expected['bytes']}, 'source_image_hash_mismatch')
        with Image.open(path) as probe:
            require(list(probe.size) == record['image_size'] and probe.getexif().get(274, 1) == 1,
                    'source_dimension_or_orientation_mismatch')
            probe.verify()
        uri = mm.encode_image(path, 1024)
        data = base64.b64decode(uri.split(',', 1)[1], validate=True)
        old_image = record['original_image']
        old_path = child(ROOT / OLD / 'package', old_image['path'])
        require(pin(old_path) == {'sha256': old_image['sha256'], 'size_bytes': old_image['size_bytes']}
                and data == old_path.read_bytes(), 'original_upload_image_mismatch')
        with Image.open(io.BytesIO(data)) as probe:
            probe.load()
            require(probe.format == 'JPEG' and probe.mode == 'L' and max(probe.size) <= 1024,
                    'native_image_contract_invalid')
            size = probe.size
        encoded[relative] = (data, size)
        if index % 200 == 0:
            print(json.dumps({'phase': 'checked_images', 'count': index, 'total': len(required)}), flush=True)
    return encoded


def grey_image(Image, size):
    buffer = io.BytesIO()
    Image.new('L', size, 128).save(buffer, format='JPEG', quality=90)
    return buffer.getvalue()


def no_source_identifiers(value, target, donor):
    text = json.dumps(value, ensure_ascii=False)
    for record in (target, donor):
        if record is None:
            continue
        for key in ('item_id', 'case_id', 'cluster', 'image', 'subject'):
            require(str(record[key]) not in text, 'source_identifier_in_outbound_input')
    forbidden = {'gold', 'gold_label', 'subject_id', 'study_id', 'case_id', 'cluster_id', 'source_image_sha256'}
    def visit(node):
        if isinstance(node, dict):
            require(not (set(node) & forbidden), 'restricted_field_in_outbound_input')
            for v in node.values():
                visit(v)
        elif isinstance(node, list):
            for v in node:
                visit(v)
    visit(value)


def create_units(records, pairs, encoded, work, mm, Image):
    api, jev, image_rows, mappings, pairing = [], [], [], [], []
    for condition in CONDITIONS:
        for target in records:
            donor = pairs.get((condition, target['item_id']))
            unit, iid = 'u_' + uuid.uuid4().hex, 'i_' + uuid.uuid4().hex
            data, size = encoded[(donor if condition == 'E2' else target)['image']]
            if condition == 'E1':
                data = grey_image(Image, size)
            relative = 'images/' + iid + '.jpg'
            write(work / relative, data)
            # Input-only package shares immutable local inodes, not source files.
            packaged = work / 'jev_package' / relative
            packaged.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.link(work / relative, packaged)
            image = {'path': relative, 'sha256': sha(data), 'size_bytes': len(data), 'width': size[0], 'height': size[1]}
            state = copy.deepcopy(target['item'].state)
            if condition == 'E3':
                require(isinstance(donor['report'], str) and bool(donor['report'].strip()), 'empty_donor_report')
                require('chest_radiograph_report' not in state, 'original_report_unexpected')
                state['chest_radiograph_report'] = donor['report']
            messages, schema = api_payload(mm, target['item'], state)
            parser = {'primitive': 'noul', 'criteria': target['item'].criteria.model_dump(mode='json')}
            row = {'unit_id': unit, 'experiment': condition, 'task': target['task'],
                   'messages': messages, 'response_schema': schema, 'image': image, 'parser_metadata': parser}
            no_source_identifiers({'messages': messages, 'response_schema': schema}, target, donor)
            row['input_sha256'] = input_hash(row)
            api.append(row)
            original = target['original']
            jstate, question = copy.deepcopy(original['state']), copy.deepcopy(original['question'])
            reference = str(uuid.UUID(hex=iid[2:]))
            jstate[IMAGE_FIELD][0]['image'] = reference
            patch = [{'op': 'replace', 'path': '/state/' + IMAGE_FIELD + '/0/image', 'value': reference}]
            if condition == 'E3':
                jstate['chest_radiograph_report'] = donor['report']
                question, evidence_patch = report_evidence(question)
                patch += [{'op': 'add', 'path': '/state/chest_radiograph_report', 'value': donor['report']}] + evidence_patch
            else:
                require(question == original['question'], 'unchanged_question_required')
            jrow = {'unit_id': unit, 'experiment': condition, 'task': target['task'], 'state': jstate,
                    'question': question, 'image_ids': [iid], 'parser_metadata': parser, 'patch': patch}
            no_source_identifiers({'state': jstate, 'question': question, 'parser_metadata': parser}, target, donor)
            jrow['input_sha256'] = input_hash(jrow)
            jev.append(jrow)
            image_rows.append({'image_id': iid, **image, 'format': 'JPEG', 'mode': 'L'})
            mappings.append({'unit_id': unit, 'experiment': condition, **local_identity(target),
                             'gold': target['gold'], 'donor': local_identity(donor) if donor else None,
                             'api_input_sha256': row['input_sha256'], 'jev_input_sha256': jrow['input_sha256'],
                             'original_jev_unit_id': original['unit_id']})
            if donor:
                pairing.append({'unit_id': unit, 'experiment': condition, 'target': local_identity(target),
                                'donor': local_identity(donor), 'same_view': donor['view'] == target['view']})
        print(json.dumps({'phase': 'constructed', 'experiment': condition, 'count': 1897}), flush=True)
    dump_rows(work / 'api_inputs.restricted.jsonl', api)
    dump_rows(work / 'local_mapping.restricted.jsonl', mappings)
    dump_rows(work / 'pairing.restricted.jsonl', pairing)
    dump_rows(work / 'jev_package/tasks.jsonl', jev)
    dump_rows(work / 'jev_package/image_manifest.jsonl', image_rows)
    return api, jev, image_rows, mappings, pairing


README = '''# JEV visual counterfactual input-only delivery

Authorized only for the original external agent, original environment, and the same TypeSafe service.
This package is input-only: no gold, case/patient/source mapping, keys, previous model answers,
portable runner, source code, dependency installation or medical scoring. Local construction
made no API call or upload. Execution remains **pending** until the original agent runs it.

## Frozen experiment

5691 opaque units, exactly 1897 per condition E1/E2/E3, same eight original chest tasks.
E1: constant L=128 JPEG at the original upload dimensions. E2: different-patient same-task
opposite-label image; same AP/PA is only an eligible-donor tie-break. E3: original image plus
nonempty different-patient same-task opposite-label real report at state.chest_radiograph_report.
Local labels selected donors only; no labels are in this package and no answers were selected.
The donor identities/relations are not supplied. Image processing matches the original upload:
L, longest edge <=1024, Python round, Lanczos, JPEG quality90. No upscaling.
Original questions/criteria/instructions are value-identical except E3's mandatory report
reference: append `state.chest_radiograph_report` to the evidence_reference whitelist.
Every patch is explicitly frozen in tasks.jsonl. No extra hint or task instruction is permitted.

## Integrity and request protocol

Check the ZIP and manifest SHA256 against the accompanying local delivery instruction.
Verify all manifest.files and image hashes before any request; do not alter tasks or image bytes.
Task input_sha256 = SHA256(UTF8 json.dumps(task without input_sha256, ensure_ascii=False,
sort_keys=True, allow_nan=False, separators=(',',':')) + one newline).
A task's image_ids joins image_manifest.jsonl; image paths are relative to this package.
Opaque UUID asset reference = UUID(hex=image_id without the i_ prefix).

Fixed model `jev-1.14.0`; fixed endpoint `https://api.typesafe.ai/v1/systemone`.
Use the original environment's existing SystemOne multipart transport, not a new installation.
The JSON part named `request` is exactly:
  {"state": task.state, "model": "jev-1.14.0", "questions": {"answer": task.question},
   "assets": {UUID: {"type": "image", "part": "file_" + image_id[2:]}}}
Attach the frozen JPEG as a separate binary UUID-referenced part with the matching part name,
filename image_id+'.jpg', Content-Type image/jpeg. Content-Type of the request is
multipart/form-data with the actual boundary. Set `TypeSafe-Danger-Zone-Images: true`.
Credentials must remain in the original agent's environment. Never return Authorization or keys.
Do not add prompts, labels, hints, normalization, schema changes or medical scoring.

## Probe, durable attempt accounting, and stopping

Probe each condition before bulk, using that condition's first listed unit. Probes and formal
requests MUST share the SAME durable per-unit attempt ledger; successful probes count and
must not be resent. Persist raw HTTP/final response BEFORE parsing (raw-first). Do not select
among answers. Use existing strict native noul parsing without normalization or JSON recovery.
Every unit has cumulative attempt limit <=6 INCLUDING unknown outcomes and probes; reserve
and persist attemptordinal before the send. Resume from that same ledger and never resend a
successful unit. Unknown is not success and still consumes an attempt. Keep each attempt,
including HTTP/failure/unknown; at budget exhaustion leave the unit unfinished.
Stop the whole affected run on authentication, quota, or policy denial; do not bypass or change
service/model/environment. A failed probe must not silently become bulk execution.

## Return contract (no medical scoring)

Return one record per attempt with exactly the semantic fields:
  opaqueunit, inputhash (task.input_sha256), model, attemptordinal, http,
  finalraw (unmodified final response, never Authorization/key), failure, unknown.
Also return the complete attempt ledger and the unfinished-unit list. Preserve raw failures and
unknown outcomes; do not normalize, repair or replace answers. Include package manifest hash,
condition and unit counts, and an explicit pending/completed/paused status. No gold or case
mapping is available or requested. Return through the original authorized channel only.
'''


def package_manifest(work, image_rows):
    package = work / 'jev_package'
    write(package / 'README.md', README.encode())
    names = ['tasks.jsonl', 'image_manifest.jsonl', 'README.md'] + [r['path'] for r in image_rows]
    manifest = {'version': VERSION + '-jev-input-only', 'model': 'jev-1.14.0',
                'endpoint': 'https://api.typesafe.ai/v1/systemone', 'status': 'pending',
                'task_count': 5691, 'condition_counts': dict.fromkeys(CONDITIONS, 1897),
                'task_counts_per_condition': TASK_COUNTS, 'max_attempts_per_unit_including_unknown': 6,
                'image_count': len(image_rows), 'files': {name: pin(package / name) for name in sorted(names)}}
    dump(package / 'manifest.json', manifest)
    return pin(package / 'manifest.json')


def reuse_summary(pairing):
    result = {}
    for condition in ('E2', 'E3'):
        group = [r for r in pairing if r['experiment'] == condition]
        def counts(key):
            c = Counter(r['donor'][key] for r in group)
            return {'unique': len(c), 'donors_used_more_than_once': sum(n > 1 for n in c.values()),
                    'reused_assignments_after_first': sum(n - 1 for n in c.values()),
                    'maximum_uses': max(c.values()), 'reuse_frequency': dict(sorted(Counter(c.values()).items()))}
        result[condition] = {'item': counts('item_id'), 'cluster': counts('cluster'), 'subject': counts('subject'),
                             'same_view': sum(r['same_view'] for r in group), 'cross_view': sum(not r['same_view'] for r in group)}
    return result


def verify(work, Image=None, mm=None, records=None, encoded=None):
    if Image is None or mm is None:
        Image, mm = dependencies()
    work = checked(work)
    source_freeze = read(work / 'source_pins.restricted.json')
    require(source_freeze['version'] == VERSION and source_freeze['root'] == str(ROOT), 'source_freeze_invalid')
    for relative, expected in source_freeze['files'].items():
        require(pin(child(ROOT, relative)) == expected, 'frozen_source_changed')
    if records is None:
        records = source_records({role: child(ROOT, spec[0]) for role, spec in SOURCE_SPECS.items()}, mm)
    pairs = plan_pairs(records)
    record_by_id = {r['item_id']: r for r in records}
    source_image_manifest = read(child(ROOT, SOURCE_SPECS['image_manifest'][0]))
    verified_encoded = {} if encoded is None else dict(encoded)

    def expected_image(record):
        relative = record['image']
        if relative not in verified_encoded:
            import base64
            path = child(ROOT / 'mimic-cxr-images', relative)
            entry = source_image_manifest[relative]
            require(pin(path) == {'sha256': entry['sha256'], 'size_bytes': entry['bytes']}, 'verify_source_image_hash_mismatch')
            data = base64.b64decode(mm.encode_image(path, 1024).split(',', 1)[1], validate=True)
            old = record['original_image']
            require(sha(data) == old['sha256'] and len(data) == old['size_bytes'], 'verify_original_upload_mismatch')
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                verified_encoded[relative] = (data, image.size)
        return verified_encoded[relative]
    manifest = read(work / 'inputs_manifest.json')
    require(set(manifest) == {'version', 'api_inputs', 'pairing', 'condition_counts', 'files'}, 'inputs_manifest_fields_invalid')
    require(manifest['version'] == VERSION and manifest['condition_counts'] == dict.fromkeys(CONDITIONS, 1897),
            'inputs_manifest_counts_invalid')
    for relative, expected in manifest['files'].items():
        require(pin(child(work, relative)) == expected, 'frozen_file_hash_mismatch')
    api = rows(work / manifest['api_inputs']['path'])
    require(manifest['api_inputs'] == {'path': 'api_inputs.restricted.jsonl', **pin(work / 'api_inputs.restricted.jsonl'), 'count': 5691},
            'api_inputs_binding_invalid')
    require(manifest['pairing'] == {'path': 'pairing.restricted.jsonl', 'sha256': hashfile(work / 'pairing.restricted.jsonl')},
            'pairing_binding_invalid')
    jev = rows(work / 'jev_package/tasks.jsonl')
    image_rows = rows(work / 'jev_package/image_manifest.jsonl')
    images = {r['image_id']: r for r in image_rows}
    local = rows(work / 'local_mapping.restricted.jsonl')
    pairing = rows(work / 'pairing.restricted.jsonl')
    require(len(api) == len(jev) == len(local) == len(images) == 5691 and len(pairing) == 3794,
            'unit_count_invalid')
    require(len({r['unit_id'] for r in api}) == 5691, 'opaque_units_not_unique')
    by_original = defaultdict(dict)
    for index, (a, j, loc) in enumerate(zip(api, jev, local)):
        condition = CONDITIONS[index // 1897]
        target = records[index % 1897]
        require(loc['item_id'] == target['item_id'] and a['experiment'] == condition, 'frozen_order_mismatch')
        require(all(loc[k] == v for k, v in local_identity(target).items()) and loc['gold'] == target['gold'],
                'local_target_mapping_mismatch')
        donor = pairs.get((condition, target['item_id']))
        require(loc['donor'] == (local_identity(donor) if donor else None), 'deterministic_donor_mismatch')
        expected_state = copy.deepcopy(target['item'].state)
        if condition == 'E3':
            expected_state['chest_radiograph_report'] = donor['report']
        expected_messages, expected_schema = api_payload(mm, target['item'], expected_state)
        require(a['messages'] == expected_messages and a['response_schema'] == expected_schema,
                'native_messages_or_schema_changed')
        expected_parser = {'primitive': 'noul', 'criteria': target['item'].criteria.model_dump(mode='json')}
        require(a['parser_metadata'] == j['parser_metadata'] == expected_parser, 'native_parser_metadata_changed')
        require(set(j) == {'unit_id', 'experiment', 'task', 'state', 'question', 'image_ids',
                           'parser_metadata', 'patch', 'input_sha256'} and len(j['image_ids']) == 1,
                'external_task_fields_invalid')
        iid = j['image_ids'][0]
        require(re.fullmatch(r'i_[0-9a-f]{32}', iid), 'opaque_image_id_invalid')
        reference = str(uuid.UUID(hex=iid[2:]))
        expected_jstate = copy.deepcopy(target['original']['state'])
        expected_jstate[IMAGE_FIELD][0]['image'] = reference
        expected_question = target['original']['question']
        expected_patch = [{'op': 'replace', 'path': '/state/' + IMAGE_FIELD + '/0/image', 'value': reference}]
        if condition == 'E3':
            expected_jstate['chest_radiograph_report'] = donor['report']
            expected_question, extra_patch = report_evidence(expected_question)
            expected_patch += [{'op': 'add', 'path': '/state/chest_radiograph_report', 'value': donor['report']}] + extra_patch
        require(j['state'] == expected_jstate and j['question'] == expected_question and j['patch'] == expected_patch,
                'original_jev_values_or_patch_changed')
        no_source_identifiers({'messages': a['messages'], 'response_schema': a['response_schema']}, target, donor)
        no_source_identifiers({'state': j['state'], 'question': j['question']}, target, donor)
        expected_data, expected_size = expected_image(donor if condition == 'E2' else target)
        if condition == 'E1':
            expected_data = grey_image(Image, expected_size)
        require(a['image']['sha256'] == sha(expected_data) and a['image']['size_bytes'] == len(expected_data)
                and (a['image']['width'], a['image']['height']) == expected_size,
                'condition_image_not_exact_expected_input')
        require(re.fullmatch(r'u_[0-9a-f]{32}', a['unit_id']) and a['unit_id'] == j['unit_id'] == loc['unit_id'],
                'unit_join_invalid')
        require(set(a) == {'unit_id', 'experiment', 'task', 'messages', 'response_schema', 'image', 'parser_metadata', 'input_sha256'},
                'api_fields_invalid')
        require(a['experiment'] == j['experiment'] == loc['experiment'] and a['task'] == j['task'] == loc['task'],
                'unit_condition_task_mismatch')
        require(a['input_sha256'] == input_hash(a) == loc['api_input_sha256']
                and j['input_sha256'] == input_hash(j) == loc['jev_input_sha256'], 'unit_hash_mismatch')
        im = images[j['image_ids'][0]]
        require(a['image'] == {k: im[k] for k in ('path', 'sha256', 'size_bytes', 'width', 'height')}, 'api_jev_image_mismatch')
        with Image.open(work / a['image']['path']) as image:
            image.load()
            require(image.format == 'JPEG' and image.mode == 'L' and list(image.size) == [im['width'], im['height']],
                    'image_decode_invalid')
            if a['experiment'] == 'E1':
                require(image.getextrema() == (128, 128), 'grey_pixels_not_128')
        if loc['donor']:
            d = loc['donor']
            require(loc['cluster'] != d['cluster'] and loc['subject'] != d['subject']
                    and loc['task'] == d['task'] and loc['gold_label'] != d['gold_label'], 'patient_or_opposite_constraint_failed')
        by_original[loc['item_id']][loc['experiment']] = (a, j)
    require(len(by_original) == 1897 and all(set(group) == set(CONDITIONS) for group in by_original.values()),
            'condition_target_coverage_invalid')
    for condition in CONDITIONS:
        require(Counter(a['task'] for a in api if a['experiment'] == condition) == TASK_COUNTS,
                'task_count_mismatch')
    package = work / 'jev_package'
    pm = read(package / 'manifest.json')
    actual_files = {p.relative_to(package).as_posix() for p in package.rglob('*') if p.is_file()}
    require(actual_files == set(pm['files']) | {'manifest.json'}, 'package_closure_invalid')
    require(set(pm['files']) == {'tasks.jsonl', 'image_manifest.jsonl', 'README.md'} | {r['path'] for r in image_rows},
            'external_package_must_be_input_only')
    for relative, expected in pm['files'].items():
        require(pin(child(package, relative)) == expected, 'package_file_hash_mismatch')
    return {'verified': True, 'unit_count': 5691, 'condition_counts': dict.fromkeys(CONDITIONS, 1897),
            'pair_count': 3794, 'image_count': len(images), 'reuse': reuse_summary(pairing)}


def archive(work):
    package = work / 'jev_package'
    target = work / 'jev_visual_counterfactual_20261017_v1.zip'
    require(not target.exists(), 'archive_already_exists')
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        os.chmod(target, 0o600)
        for path in sorted(package.rglob('*')):
            if path.is_file():
                name = path.relative_to(package).as_posix()
                info = zipfile.ZipInfo(name, date_time=(2026, 10, 17, 0, 0, 0))
                info.external_attr = 0o100600 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                out.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    # Verify every archived member without extracting/running any archive code.
    with zipfile.ZipFile(target) as source:
        require(source.testzip() is None, 'archive_crc_failed')
        expected = read(package / 'manifest.json')['files']
        require(len(source.namelist()) == len(set(source.namelist()))
                and set(source.namelist()) == set(expected) | {'manifest.json'}, 'archive_member_closure_invalid')
        for name in source.namelist():
            data = source.read(name)
            actual = {'sha256': sha(data), 'size_bytes': len(data)}
            require(actual == (pin(package / name) if name == 'manifest.json' else expected[name]), 'archive_member_hash_failed')
    dump(work / 'jev_zip.sha256.json', {'path': target.name, **pin(target)})
    return {'path': target.name, **pin(target)}


def build():
    work = checked(WORK)
    require(not work.exists(), 'work_already_exists_refuse_overwrite')
    os.umask(0o077)
    work.mkdir(mode=0o700)
    paths, source_pins = freeze_sources(work)
    print(json.dumps({'phase': 'method_and_source_pins_frozen', 'version': VERSION}), flush=True)
    Image, mm = dependencies()
    records = source_records(paths, mm)
    pairs = plan_pairs(records)
    dump(work / 'pairing_plan.restricted.json', {'seed': SEED, 'pairs': [
        {'experiment': condition, 'target': local_identity(target),
         'donor': local_identity(pairs[(condition, target['item_id'])])}
        for condition in ('E2', 'E3') for target in records]})
    encoded = encode_sources(records, pairs, work, mm, Image, read(paths['image_manifest']))
    api, jev, image_rows, local, pairing = create_units(records, pairs, encoded, work, mm, Image)
    dump(work / 'pairing_summary.json', reuse_summary(pairing))
    package_pin = package_manifest(work, image_rows)
    frozen_names = [p.relative_to(work).as_posix() for p in work.rglob('*') if p.is_file()]
    inputs = {'version': VERSION,
              'api_inputs': {'path': 'api_inputs.restricted.jsonl', **pin(work / 'api_inputs.restricted.jsonl'), 'count': len(api)},
              'pairing': {'path': 'pairing.restricted.jsonl', 'sha256': hashfile(work / 'pairing.restricted.jsonl')},
              'condition_counts': dict.fromkeys(CONDITIONS, 1897),
              'files': {name: pin(work / name) for name in sorted(frozen_names)}}
    dump(work / 'inputs_manifest.json', inputs)
    verification = verify(work, Image)
    for relative, expected in source_pins.items():
        require(pin(child(ROOT, relative)) == expected, 'source_changed_during_build')
    for entry in rows(work / 'source_image_pins.restricted.jsonl'):
        require(pin(child(ROOT, entry['path'])) == {k: entry[k] for k in ('sha256', 'size_bytes')},
                'source_image_changed_during_build')
    zipped = archive(work)
    receipt = {'status': 'complete', 'version': VERSION, 'api_inputs': inputs['api_inputs'],
               'inputs_manifest': {'path': 'inputs_manifest.json', **pin(work / 'inputs_manifest.json')},
               'pairing': inputs['pairing'], 'jev_manifest': package_pin, 'archive': zipped,
               'verification': verification, 'source_inputs_unchanged': True,
               'network_calls': 0, 'uploads': 0, 'model_requests': 0, 'jev_status': 'pending'}
    dump(work / 'build_receipt.json', receipt)
    # This local note contains only delivery hashes, not mappings/clinical input.
    note = ('# Offline visual counterfactual delivery\n\n'
            'Only deliver the JEV ZIP to the original agent/environment/same TypeSafe service. '
            'Do not deliver this WORK directory: it contains restricted labels and patient pairing.\n\n'
            f"ZIP: {zipped['path']}\nSHA256: {zipped['sha256']}\nBytes: {zipped['size_bytes']}\n\n"
            f"JEV package manifest SHA256: {package_pin['sha256']}\n"
            f"Local inputs_manifest.json SHA256 (self-hash kept here): {receipt['inputs_manifest']['sha256']}\n"
            f"API inputs SHA256: {inputs['api_inputs']['sha256']}\n\n"
            'JEV status pending. No API call/upload. The package has input data and run instructions only.\n')
    write(work / 'DELIVERY.md', note.encode())
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='read-only full verification of the fixed WORK')
    args = parser.parse_args()
    try:
        if args.verify:
            print(json.dumps(verify(WORK), sort_keys=True), flush=True)
        else:
            build()
    except Exception as exc:
        code = str(exc) if isinstance(exc, BuildError) else 'unexpected_' + type(exc).__name__
        print(json.dumps({'status': 'stopped', 'code': code}), flush=True)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
