"""Offline, restricted research derivative of the pinned expanded cohort.

Only a source-independent, evidence-scoped family-history polarity contradiction
is excluded. Neither the sealed parent nor existing release loaders are modified.
"""

from __future__ import annotations

from collections import Counter
import argparse
import gzip
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

from . import _json_compat as orjson

from . import research_candidate as base
from .research_expanded import _prospective
from .schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord

_MARKER = "research-polarity-quarantine-restricted-v1"
_PARENT_MANIFEST_SHA256 = "219c33467ad761942f9e5472a0ceff3028ea09046da8a6d4f2d88e6ce7b90a30"
_PARENT_OUTPUT_SHA256 = {
    "items": "cbe1accdc2dc5585e8e2592085ebb5f17f82fb817659033a51cf8cf41d913629",
    "gold": "2ba1a086bfebb42a065557c611f363668e18c2c22832d2a7d8c565ef6b2950c0",
    "private": "c5a8db8bef5be2b187c0a06296c577ab3b0e4f1af0ccb2011112d2075c6f9c9b",
}
_PARENT_COUNT = 11269
_POLICY = "pmc.local.explicit_assertion.v2.6"
_RULES = frozenset(f"pmc.local.screen.family_present.{primitive}" for primitive in ("choice", "noul", "score"))
# Entirely within the *gold evidence span*; intentionally no generic 'no family
# history', trailing 'history denied', unrelated risk or source-wide regex.
_NEGATED_FAMILY = re.compile(
    r"\b(?:denied\s+(?:(?:any|a|the|known|relevant|significant|strong)\s+){0,2}"
    r"|negative\s+|no\s+known\s+)family\s+history\b", re.I,
)


def _read_parent(parent: Path, expected_manifest_sha256: str, expected_count: int) -> tuple[dict[str, str], list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]]:
    base._directory(parent)
    hashes = {}
    for role, name in (("manifest", base._MANIFEST), *base._NAMES.items()):
        base._file(parent / name)
        hashes[role] = base._sha(parent / name)
    if hashes["manifest"] != expected_manifest_sha256:
        base._fail("manifest_mismatch")
    manifest = orjson.loads((parent / base._MANIFEST).read_bytes())
    if (not isinstance(manifest, dict) or manifest.get("research_expanded_version") != "research-expanded-144-cell-restricted-v1"
            or manifest.get("schema_version") != "1.0.0" or manifest.get("research_only") is not True
            or manifest.get("release_policy") != "restricted" or manifest.get("release_ready") is not False
            or manifest.get("parent", {}).get("binding_sha256") != base._ORIGINAL_BINDING
            or manifest.get("coverage", {}).get("selected_count") != expected_count
            or manifest.get("coverage", {}).get("cell_count") != len(base._CELLS)
            or not isinstance(manifest.get("selected_item_ids_sha256"), str)
            or not base._HEX.fullmatch(manifest["selected_item_ids_sha256"])):
        base._fail("manifest_mismatch")
    for role, name in base._NAMES.items():
        entry = manifest.get("outputs", {}).get(role)
        if not isinstance(entry, dict) or entry.get("filename") != name or entry.get("sha256") != hashes[role]:
            base._fail("output_hash_mismatch")
    if expected_manifest_sha256 == _PARENT_MANIFEST_SHA256 and any(
        hashes[role] != digest for role, digest in _PARENT_OUTPUT_SHA256.items()
    ):
        base._fail("output_hash_mismatch")
    result = []
    ids: set[str] = set()
    refs: set[str] = set()
    with (gzip.open(parent / base._NAMES["items"], "rb") as items,
          gzip.open(parent / base._NAMES["gold"], "rb") as gold,
          gzip.open(parent / base._NAMES["private"], "rb") as private):
        for lines in zip_longest(items, gold, private):
            if any(line is None or not line.strip() for line in lines):
                base._fail("triplet_mismatch")
            item = BenchmarkItem.model_validate(orjson.loads(lines[0]))
            answer = GoldRecord.model_validate(orjson.loads(lines[1]))
            provenance = PrivateProvenanceRecord.model_validate(orjson.loads(lines[2]))
            if (item.item_id in ids or item.metadata.provenance_ref in refs
                    or item.item_id != answer.item_id or item.item_id != provenance.item_id
                    or item.metadata.provenance_ref != provenance.provenance_ref
                    or item.metadata.source_family != provenance.source_family
                    or item.metadata.gold_grade != answer.grade
                    or item.primitive.value != answer.answer.kind
                    or (answer.policy_id, answer.rule_id, answer.rule_version, answer.rule_output) !=
                    (provenance.policy_id, provenance.rule_id, provenance.rule_version, provenance.rule_output)):
                base._fail("triplet_mismatch")
            ids.add(item.item_id)
            refs.add(item.metadata.provenance_ref)
            result.append((item, answer, provenance))
    if len(ids) != expected_count or base._ids_digest(ids) != manifest["selected_item_ids_sha256"]:
        base._fail("population_mismatch")
    _unchanged(parent, hashes)
    return hashes, result


def _unchanged(parent: Path, hashes: dict[str, str]) -> None:
    if any(base._sha(parent / name) != hashes[role] for role, name in
           (("manifest", base._MANIFEST), *base._NAMES.items())):
        base._fail("input_changed")


def _contradiction(item: BenchmarkItem, gold: GoldRecord, private: PrivateProvenanceRecord) -> bool:
    if (item.metadata.source_family.value != "pmc_patients" or private.source_family.value != "pmc_patients"
            or item.task_type.value != "screening_risk" or gold.policy_id != _POLICY
            or gold.rule_version != "pmc-local-facts-2.6.0" or gold.rule_id not in _RULES
            or gold.rule_id != f"pmc.local.screen.family_present.{item.primitive.value}"
            or gold.rule_output.get("normalized_label") != "family_history_present"
            or gold.rule_output.get("assertion_positive") is not True):
        return False
    if item.primitive.value == "choice":
        positive = gold.answer.kind == "choice" and gold.answer.option_id == "family_history_present"
    elif item.primitive.value == "noul":
        positive = gold.answer.kind == "noul" and gold.answer.label is True and gold.answer.probability == 1.0
    else:
        positive = gold.answer.kind == "score" and gold.answer.value == 2.0
    if not positive:
        return False
    passage = item.state.get("passage")
    item_span = item.state.get("evidence_span")
    if (not isinstance(passage, str) or not isinstance(item_span, dict)
            or len(gold.evidence) != 1):
        return False
    evidence = gold.evidence[0]
    if (evidence.field != "passage" or type(evidence.start) is not int or type(evidence.end) is not int
            or evidence.end > len(passage) or evidence.start != item_span.get("start")
            or evidence.end != item_span.get("end")):
        return False
    excerpt = passage[evidence.start:evidence.end]
    excerpt_sha = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
    if (evidence.quote_sha256 != excerpt_sha or gold.rule_output.get("evidence_sha256") != excerpt_sha
            or gold.rule_output.get("evidence_start") != evidence.start
            or gold.rule_output.get("evidence_end") != evidence.end):
        return False
    # Explicitly named other people and competing affirmative status are not
    # unambiguous patient-level contradictions in a multi-clause evidence span.
    if re.search(r"\b(?:relative|mother|father|parent|sibling|sister|brother|daughter|son|spouse)\b", excerpt, re.I):
        return False
    if re.search(r"\b(?:positive|strong|notable)\s+family\s+history\b|\bfamily\s+history\s+(?:was\s+)?positive\b", excerpt, re.I):
        return False
    return bool(_NEGATED_FAMILY.search(excerpt))


def _coverage(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]) -> dict[str, Any]:
    cells: Counter[tuple[str, str]] = Counter()
    clusters: set[tuple[str, str]] = set()
    records: set[str] = set()
    public: set[str] = set()
    ids: set[str] = set()
    prospective = 0
    for item, gold, private in rows:
        cell = (item.organ.value, item.task_type.value)
        cells[cell] += 1
        clusters.add((private.source_family.value, private.source_cluster_id))
        records.add(private.source_record_id)
        public.add(item.metadata.cluster_id)
        ids.add(item.item_id)
        prospective += _prospective(item, gold, private)
    total = len(rows)
    if (total != len(ids) or total != len(clusters) or total != len(records) or total != len(public)
            or len(cells) != len(base._CELLS) or any(not 10 <= cells[cell] <= 150 for cell in base._CELLS)
            or 10 * prospective < total):
        base._fail("coverage_failed")
    return {"selected_count": total, "cell_count": len(cells),
            "prospective_mimic_in_hospital_death_noul_count": prospective,
            "unique_source_clusters": len(clusters), "unique_source_records": len(records),
            "unique_public_clusters": len(public),
            "cells": [{"organ": organ, "task_type": task, "count": cells[(organ, task)]}
                      for organ, task in base._CELLS]}


def build_research_polarity_derivative(parent_dir: str | Path, output_dir: str | Path, *,
                                       expected_manifest_sha256: str = _PARENT_MANIFEST_SHA256,
                                       expected_count: int = _PARENT_COUNT) -> dict[str, int | str]:
    """Claim a new sibling exclusively; report only aggregate, non-sensitive counts."""
    parent, output = Path(parent_dir).absolute(), Path(output_dir).absolute()
    try:
        if (parent.parent != output.parent or parent == output or parent.parent.name != "staging"
                or not base._NAME.fullmatch(output.name) or not output.name.startswith("research-polarity-")
                or output.exists() or output.is_symlink()):
            base._fail("unsafe_output")
        base._directory(parent.parent)
        hashes, rows = _read_parent(parent, expected_manifest_sha256, expected_count)
        kept = [row for row in rows if not _contradiction(*row)]
        quarantined = len(rows) - len(kept)
        coverage = _coverage(kept)
        _unchanged(parent, hashes)
        stage = Path(tempfile.mkdtemp(prefix=".research-polarity-", dir=output.parent))
        try:
            os.chmod(stage, 0o700)
            produced = {}
            for role, position in (("items", 0), ("gold", 1), ("private", 2)):
                path = stage / base._NAMES[role]
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as archive:
                        for row in kept:
                            archive.write(orjson.dumps(row[position].model_dump(mode="json"), option=orjson.OPT_SORT_KEYS) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                produced[role] = {"filename": path.name, "sha256": base._sha(path)}
            manifest = {"schema_version": "1.0.0", "research_polarity_derivative_version": _MARKER,
                        "research_only": True, "release_policy": "restricted", "release_ready": False,
                        "parent": {"candidate": parent.name, **{role + "_sha256": digest for role, digest in hashes.items()}},
                        "quarantine_policy": "gold-scoped exact family_present rule and positive answer, verified evidence span and limited explicit preceding negative family history only; no broad or LLM flags",
                        "quarantine_counts": {"family_history_polarity": quarantined, "individual_source_checked": 0},
                        "selected_item_ids_sha256": base._ids_digest({item.item_id for item, _, _ in kept}),
                        "coverage": coverage, "outputs": produced}
            base._write(stage / base._MANIFEST, orjson.dumps(manifest, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n")
            _unchanged(parent, hashes)
            output.mkdir(mode=0o700)
            try:
                for name in (*base._NAMES.values(), base._MANIFEST):
                    os.rename(stage / name, output / name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {"parent_count": len(rows), "selected_count": len(kept),
                    "quarantined_count": quarantined, "cell_count": coverage["cell_count"],
                    "prospective_count": coverage["prospective_mimic_in_hospital_death_noul_count"],
                    "manifest_sha256": base._sha(output / base._MANIFEST)}
        finally:
            shutil.rmtree(stage)
    except base.ResearchFailure:
        raise
    except Exception:
        base._fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline restricted family-polarity research derivative")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build_research_polarity_derivative(args.parent, args.output), sort_keys=True))
        return 0
    except base.ResearchFailure as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
