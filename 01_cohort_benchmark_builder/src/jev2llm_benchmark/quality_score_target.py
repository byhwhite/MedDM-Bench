"""Offline structural risk audit, not an answer adjudicator or exclusion writer.

Only legacy local PMC Score rows using the exact shared maker question/criteria
and passage+span-only public state qualify. Private rule names never supply a
missing public proposition. A risk flag does NOT assert every gold label wrong.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from . import benchmark_quality_audit as audit
from . import research_diagnostic_assembly as assembly

PIN = 'edc1d50a3fce001471cd5ddfd20be255a91d4983727b55428c872a636eb5853d'
REASON = 'missing_public_score_target'
DEPENDENCIES = ('quality_score_target.py', 'pmc/local_facts.py', 'benchmark_quality_audit.py', 'research_diagnostic_assembly.py', 'research_discriminative.py', 'schemas.py')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()


def _enum(value):
    return getattr(value, 'value', value)


def classify(row):
    """Exact structural predicate; never derives a target from private metadata."""
    item, gold, private = row.triple()
    rule = private.rule_id
    if not (isinstance(rule, str) and rule.startswith('pmc.local.') and rule.endswith('.score')):
        return 'not_legacy_local_score'
    if (_enum(item.primitive) != 'score' or gold.answer.kind != 'score'
            or _enum(private.source_family) != 'pmc_patients'
            or _enum(item.metadata.source_family) != 'pmc_patients'):
        raise ValueError('legacy_score_contract_tampered')
    raise NotImplementedError("PMC-Patients source is excluded from the public MIMIC-only MedDM-Bench release.")


def summarize(rows):
    cells = {c: Counter() for c in assembly.Policy().cells}
    kept = {c: Counter() for c in cells}
    rules, values, statuses = Counter(), Counter(), Counter()
    inventory = []
    future_before = future_after = 0
    for row in rows:
        cell = row.cell()
        if cell not in cells:
            raise ValueError('unsupported_cell')
        kind = row.gold.answer.kind
        cells[cell][kind] += 1
        future = assembly._future(row)
        future_before += future
        status = classify(row)
        statuses[status] += 1
        if status != REASON:
            kept[cell][kind] += 1
            future_after += future
            continue
        if future:
            raise ValueError('protected_future_structural_conflict')
        rules[row.private.rule_id] += 1
        values[str(row.gold.answer.value)] += 1
        inventory.append({'item_id': row.item.item_id, 'item_sha256': sha(row.item.item_id.encode()),
            'organ': cell[0], 'task_type': cell[1], 'rule_id': row.private.rule_id,
            'value': row.gold.answer.value, 'reason': REASON, 'decision': 'risk_only_not_hold',
            'source_key': row.keys()[0], 'source_cluster_id': row.keys()[1], 'public_cluster_id': row.keys()[2],
            'content_sha256': row.private.content_sha256,
            'row_sha256': [sha(line) for line in row.lines],
            'triplet_sha256': sha(canonical([sha(line) for line in row.lines]))})
    impact = []
    for cell in sorted(cells):
        before, after = sum(cells[cell].values()), sum(kept[cell].values())
        impact.append({'organ': cell[0], 'task_type': cell[1], 'before': before,
            'flagged': before-after, 'remaining_if_all_flagged_held': after,
            'remaining_primitives': dict(sorted(kept[cell].items())),
            'minimum_cell_deficit': max(0, assembly.Policy().minimum-after),
            'multi_deficit': max(0, assembly.Policy().multi_minimum-kept[cell]['multiselect'])})
    return {'version': 'quality-score-target-v1', 'n': len(rows), 'flagged': len(inventory),
        'classification_counts': dict(sorted(statuses.items())), 'rule_counts': dict(sorted(rules.items())),
        'value_counts': dict(sorted(values.items())), 'cells': impact,
        'future_before': future_before, 'future_after_hypothetical_hold': future_after,
        'remaining_if_all_flagged_held': len(rows)-len(inventory),
        'cell_deficit_count': sum(c['minimum_cell_deficit'] > 0 for c in impact),
        'cell_deficit_sum': sum(c['minimum_cell_deficit'] for c in impact),
        'shared_score_maker_omits_task_proposition': True,
        'labels_adjudicated': False, 'actual_holds_created': False,
        'full_solver_performed': False,
        'limitations': ['Exact shared template/state structural risk only; not a claim that all labels are wrong.',
            'Private rule metadata cannot invent an explicit public target.',
            'Hypothetical removal does not select replacements or prove solver infeasibility.',
            'Rows with any additional public state field or different question/criteria are spared, not certified.']}, inventory


def run(bundle, output, manifest_sha256=PIN):
    if manifest_sha256 != PIN:
        raise ValueError('unauthorized_preliminary_pin')
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output.exists() or output == bundle or bundle in output.parents:
        raise ValueError('unsafe_output')
    root = Path(__file__).parent
    pins = {n: sha((root/n).read_bytes()) for n in DEPENDENCIES}
    output.mkdir(mode=0o700)
    previous = tempfile.tempdir
    try:
        tempfile.tempdir = str(output)
        rows, kind, bindings = audit._load(bundle, manifest_sha256)
    finally:
        tempfile.tempdir = previous
    report, inventory = summarize(rows)
    for name, pin in bindings.items():
        if sha(audit._read(bundle/name)) != pin:
            raise ValueError('input_changed')
    if any(sha((root/n).read_bytes()) != pin for n, pin in pins.items()):
        raise ValueError('code_changed')
    raw = b''.join(canonical(r)+b'\n' for r in inventory)
    report.update(manifest_sha256=manifest_sha256, input_file_sha256=bindings,
                  code_sha256=pins, inventory_sha256=sha(raw))
    audit._write_private(output/'inventory.jsonl', raw)
    audit._write_private(output/'aggregate.json', canonical(report)+b'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True); p.add_argument('--output', required=True)
    p.add_argument('--manifest-sha256', default=PIN)
    args=p.parse_args()
    try:
        r=run(args.bundle,args.output,args.manifest_sha256)
        print(json.dumps({k:r[k] for k in ('n','flagged','remaining_if_all_flagged_held','cell_deficit_count','cell_deficit_sum','future_after_hypothetical_hold')}))
    except Exception as e:
        print(json.dumps({'error':'score_target_audit_failed','exception_type':type(e).__name__}))
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
