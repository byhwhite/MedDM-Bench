#!/usr/bin/env python3
import hashlib
import json
import math
from pathlib import Path
import zipfile
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'runs/jev-unified-workflow-v1/package'
ARCHIVE = ROOT / 'tmp/jev_unified_workflow_full_results_v1.zip'
OUT = ROOT / 'runs/jev-unified-workflow-results-v1/process'
MANIFEST = '52c319cc0ce3f51af1614ab9e7f66ccff95c5e4ffd39d6414f01a333057b8851'


def summary(values):
    return {'n':len(values), 'mean':sum(values)/len(values) if values else None,
            'below_half':sum(v<.5 for v in values), 'at_least_half':sum(v>=.5 for v in values),
            'at_least_point_nine':sum(v>=.9 for v in values),
            'minimum':min(values) if values else None, 'maximum':max(values) if values else None}


def main():
    assert not OUT.exists(), 'output_exists'
    manifest_bytes=(PACKAGE/'manifest.json').read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest()==MANIFEST
    units=[json.loads(l) for l in (PACKAGE/'units.jsonl').read_text().splitlines()]
    task={u['unit_id']:u['task'] for u in units}
    groups=defaultdict(lambda:defaultdict(list)); seen=set(); payload_hash=hashlib.sha256()
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.read('input_manifest.json')==manifest_bytes
        with z.open('WORK/results.jsonl') as stream:
            for line in stream:
                payload_hash.update(line)
                row=json.loads(line)
                key=(row['unit_id'],row['arm'])
                assert key not in seen
                seen.add(key)
                if row['arm']!='workflow':continue
                audit=row['steps']['audit']
                values={'needs_review':audit['needs_review']['noul'],
                        'evidence_conflict':audit['evidence_conflict']['noul'],
                        'evidence_sufficient':row['evidence_sufficient']}
                assert all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in values.values())
                for group in [task[row['unit_id']],'all_tasks_descriptive_only']:
                    for name,value in values.items():groups[group][name].append(value)
                    groups[group]['review_executed'].append(float('review' in row['steps']))
                    groups[group]['review_without_conflict'].append(float('review' in row['steps'] and values['evidence_conflict']<.5))
    assert len(seen)==30063 and len(groups['all_tasks_descriptive_only']['needs_review'])==10021
    output={group:{name:summary(v) for name,v in signals.items()} for group,signals in groups.items()}
    OUT.mkdir(parents=True,mode=0o700)
    result={'status':'completed_descriptive_only','new_api_calls':0,'input_manifest_sha256':MANIFEST,
            'results_member_sha256':payload_hash.hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'interpretation':'Model control probabilities, not independent evidence correctness; performance assessed separately.',
            'groups':output}
    (OUT/'process_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(output['all_tasks_descriptive_only']))


if __name__=='__main__':
    main()
