"""Narrow offline positive-support audit; never infer a replacement negative label."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
from collections import Counter
from . import benchmark_quality_audit as audit

RULE = 'pmc.local.screen.family_present.noul'
PATTERN = r'\bno\s+significant\s+past\s+medical\s+or\s+family\s+history\b'
REASON = 'positive_explicit_family_support_not_established'
PIN = 'edc1d50a3fce001471cd5ddfd20be255a91d4983727b55428c872a636eb5853d'
EVIDENCE_PIN = 'f0909c14c26806322a40f78618827d493032942b6233a9e846117654749f881f'

class FamilyAuditError(ValueError):
    pass

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()

def detect(bundle):
    """Pure predicate and local span validation; returns no text or negative label."""
    item, gold, private = (bundle[k] for k in ('item','gold','private'))
    if private.get('rule_id') != RULE or gold.get('answer',{}).get('label') is not True:
        return None
    if private.get('source_family') != 'pmc_patients' or item.get('metadata',{}).get('source_family') != 'pmc_patients':
        raise FamilyAuditError('unsupported_source')
    if (gold.get('rule_id') != RULE or item.get('primitive') != 'noul'
            or item.get('task_type') != 'screening_risk' or gold['answer'].get('kind') != 'noul'):
        raise FamilyAuditError('rule_contract_mismatch')
    passage = item.get('state',{}).get('passage')
    if not isinstance(passage,str):
        raise FamilyAuditError('missing_public_passage')
    if re.search(PATTERN, passage.casefold()) is None:
        return None
    digest = sha(passage.encode())
    output = private.get('rule_output',{})
    span = item['state'].get('evidence_span',{})
    locator = private.get('locator',{})
    start,end=locator.get('source_start'),locator.get('source_end')
    if (item.get('item_id') != gold.get('item_id') or item.get('item_id') != private.get('item_id')
            or type(start) is not int or type(end) is not int or start < 0 or end-start != len(passage)
            or span != {'start':0,'end':len(passage)}
            or output.get('evidence_sha256') != digest or output.get('assertion_positive') is not True
            or output.get('local_trigger_rule_id') != 'screen.family_present'
            or output.get('source_start') != start or output.get('source_end') != end
            or private.get('source_fact_hashes') != [digest]
            or gold.get('evidence') != [{'field':'passage','start':0,'end':len(passage),'quote_sha256':digest}]):
        raise FamilyAuditError('span_or_pair_binding_mismatch')
    return {'reason':REASON,'scope':'exact_rule_positive_noul_only','negative_label_inferred':False}

def scan(bundle_path, output_path, *, manifest_sha256, evidence_path, evidence_sha256):
    if manifest_sha256 != PIN or evidence_sha256 != EVIDENCE_PIN:
        raise FamilyAuditError('unauthorized_input_pin')
    rows,kind,files = audit._load(Path(bundle_path), manifest_sha256)
    raw = Path(evidence_path).read_bytes()
    if sha(raw) != evidence_sha256:
        raise FamilyAuditError('evidence_pin_mismatch')
    evidence = {}
    for line in raw.split(b'\n'):
        if not line.strip(): continue
        e=json.loads(line)
        if e['item_id'] in evidence: raise FamilyAuditError('duplicate_evidence_identity')
        evidence[e['item_id']]=e
    hits=[]; eligible=0
    for row in rows:
        bundle=dict(zip(('item','gold','private'),[x.model_dump(mode='json') for x in row.triple()]))
        eligible += bundle['private'].get('rule_id')==RULE and bundle['gold'].get('answer',{}).get('label') is True
        flag=detect(bundle)
        if flag is None: continue
        item,gold,private=row.triple()
        e=evidence.get(item.item_id,{})
        report=e.get('source_report');start=private.locator['source_start'];end=private.locator['source_end']
        if (not isinstance(report,str) or e.get('status')!='source_bound'
                or e.get('reason')!='verified_original_pmc_report'
                or e.get('private_sha256')!=sha(row.lines[2])
                or sha(report.encode())!=private.content_sha256
                or e.get('content_sha256')!=private.content_sha256
                or report[start:end]!=item.state['passage']
                or (e.get('source_record_id'),e.get('source_cluster_id'),e.get('public_cluster_id'))!=row.keys()):
            raise FamilyAuditError('full_source_binding_mismatch')
        hits.append({'item_id':item.item_id,'item_sha256':sha(item.item_id.encode()),
            'source_keys':list(row.keys()),'content_sha256':private.content_sha256,
            'exact_line_sha256':[sha(x) for x in row.lines],
            'triplet_sha256':sha(canonical([sha(x) for x in row.lines])),
            'cell':list(row.cell()),'rule_id':RULE,**flag})
    for name,pin in files.items():
        if sha((Path(bundle_path)/name).read_bytes())!=pin: raise FamilyAuditError('input_changed')
    if sha(Path(evidence_path).read_bytes())!=evidence_sha256: raise FamilyAuditError('input_changed')
    out=Path(output_path);out.mkdir(mode=0o700,exist_ok=False)
    def write(name,data):
        fd=os.open(out/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(data)
    inventory=b''.join(canonical(h)+b'\n' for h in hits)
    write('inventory.jsonl',inventory)
    counts=Counter(tuple(h['cell']) for h in hits)
    summary={'version':'family-negation-audit-v1','population':len(rows),'eligible_positive_noul':eligible,
      'flagged':len(hits),'cells':[{'organ':k[0],'task_type':k[1],'count':v} for k,v in sorted(counts.items())],
      'manifest_sha256':manifest_sha256,'input_files':files,'evidence_sha256':evidence_sha256,
      'pattern':PATTERN,'rule_id':RULE,'reason':REASON,'code_sha256':sha(Path(__file__).read_bytes()),
      'inventory_sha256':sha(inventory),'negative_label_inferred':False,'quality_exclusion_artifact_created':False,
      'clinical_interpretation':'positive_explicit_support_not_established_not_proof_of_absent_family_history'}
    write('summary.json',canonical(summary)+b'\n')
    return summary
