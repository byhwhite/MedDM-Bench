"""Deterministic quality-review sampling, independent of model predictions.

Consumes metadata-only candidates from a frozen eligible corpus. Cell samples
are seed-random within strata balanced over source, primitive and answer class.
Risk top-up is separate, unique, and explicitly not a population error estimate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from typing import Iterable

REQUIRED = frozenset({'item_id', 'organ', 'task_type', 'source_family', 'primitive',
                      'answer_class', 'risk_codes'})


def _rank(seed, *values):
    return hashlib.sha256(json.dumps([seed, *values], ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


def select_review_sample(candidates: Iterable[dict], *, cells: list[tuple[str, str]],
                         seed: str, corpus_sha256: str, per_cell: int = 3,
                         risk_extra: int = 100) -> dict:
    """Return restricted ID selection plus aggregate coverage; never patient text.

    answer_class must be a semantic/typed class, NOT a Choice display letter.
    Risk codes come from offline checks, never from a model's correctness score.
    Input schema rejects predictions or other unrecognized metadata.
    """
    if (not isinstance(seed, str) or not seed or type(per_cell) is not int or per_cell < 1
            or type(risk_extra) is not int or risk_extra < 0
            or not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(c not in '0123456789abcdef' for c in corpus_sha256)):
        raise ValueError('invalid_sampling_configuration')
    if not cells or len(cells) != len(set(cells)):
        raise ValueError('invalid_cells')
    groups = defaultdict(list)
    rows = {}
    for row in candidates:
        if not isinstance(row, dict) or set(row) != REQUIRED:
            raise ValueError('invalid_candidate_metadata')
        if any(not isinstance(row[k], str) or not row[k] for k in REQUIRED - {'risk_codes'}):
            raise ValueError('invalid_candidate_metadata')
        risks = row['risk_codes']
        if (not isinstance(risks, list) or any(not isinstance(x, str) or not x for x in risks)
                or len(set(risks)) != len(risks)):
            raise ValueError('invalid_risk_codes')
        cell = row['organ'], row['task_type']
        if cell not in cells or row['item_id'] in rows:
            raise ValueError('invalid_candidate_identity_or_cell')
        rows[row['item_id']] = row
        groups[cell].append(row)
    selected, coverage = [], []
    for cell in sorted(cells):
        pool = groups[cell]
        strata = defaultdict(list)
        for r in pool:
            strata[(r['source_family'], r['primitive'], r['answer_class'])].append(r)
        queues = {k: sorted(v, key=lambda r: _rank(seed, 'cell_item', r['item_id']))
                  for k, v in strata.items()}
        order = sorted(queues, key=lambda k: _rank(seed, 'cell_stratum', cell, k))
        chosen = []
        while len(chosen) < per_cell:
            changed = False
            for k in order:
                if queues[k] and len(chosen) < per_cell:
                    chosen.append(queues[k].pop(0)['item_id'])
                    changed = True
            if not changed:
                break
        selected.extend({'item_id': x, 'sample_part': 'cell_stratified'} for x in chosen)
        coverage.append({'organ': cell[0], 'task_type': cell[1], 'available': len(pool),
                         'selected': len(chosen), 'shortfall': max(0, per_cell-len(chosen)),
                         'available_strata': len(strata)})
    used = {r['item_id'] for r in selected}
    risk_pool = [r for r in rows.values() if r['item_id'] not in used and r['risk_codes']]
    risk_seen = Counter()
    # Spread risk coverage before seeded tie-breaking; no model-score input.
    extras = []
    while risk_pool and len(extras) < risk_extra:
        row = min(risk_pool, key=lambda r: (
            min(risk_seen[x] for x in r['risk_codes']),
            -len(r['risk_codes']), _rank(seed, 'risk_item', r['item_id'])))
        risk_pool.remove(row)
        extras.append({'item_id': row['item_id'], 'sample_part': 'risk_topup'})
        risk_seen.update(row['risk_codes'])
    selected += extras
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    metadata_digest = hashlib.sha256(json.dumps(
        [rows[k] for k in sorted(rows)], sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    return {'version': 'quality-sampling-v1', 'seed': seed, 'corpus_sha256': corpus_sha256,
            'metadata_sha256': metadata_digest, 'selected_sha256': digest,
            'selected': selected, 'count': len(selected), 'cells': coverage,
            'risk_topup_count': len(extras), 'risk_topup_shortfall': risk_extra-len(extras),
            'risk_coverage': dict(sorted(risk_seen.items())),
            'uses_model_predictions': False,
            'population_error_estimate_valid': False,
            'limitations': ['Only selected strata are represented; three samples do not cover every stratum.',
                'Risk-enriched stratified review is not a population or per-cell error-rate estimate.',
                'Semantic metadata and risk flags must be independently validated; sampling does not validate them.']}
