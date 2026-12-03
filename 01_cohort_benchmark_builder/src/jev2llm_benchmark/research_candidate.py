"""Offline, sealed-source 144-cell research subset. Not a release or review candidate.

The only public-facing return value is aggregate metadata. The triplet remains in a
new owner-only staging sibling; no transport, credentials, or official loader is used.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from typing import Any

from . import _json_compat as orjson

from .schemas import BenchmarkItem, GoldRecord, OrganSystem, PrivateProvenanceRecord, TaskType

_NAMES = {"items": "items.jsonl.gz", "gold": "gold.jsonl.gz", "private": "private_provenance.jsonl.gz"}
_MANIFEST = "assembly_manifest.json"
_SEALED_MANIFEST_SHA256 = "78a8a801015fa88c65c0ca99d1b508c4aafc95be500c4f5257aaeea0c61f3445"
_ORIGINAL_BINDING = "a2efd2a40f63d82c8c651371717360f4a0ba7d42b3da974f521cbd1a33bf6c1c"
# Old original-assembly pending case at ordinal 525; ordinal 9 is already screened out.
# Never persist its ID, nor derive exclusion from positions in the screened assembly.
_OLD_PENDING_ITEM_SHA256 = "20564517be2b57c6d4cb6d92b9ceb2d3e909f973627a34dc11810803e96d3159"
_CELLS = tuple((organ.value, task.value) for organ in OrganSystem for task in TaskType)
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_MARKER = "research-144-cell-restricted-v1"


class ResearchFailure(ValueError):
    """Constant, non-sensitive failure code."""


def _fail(code: str) -> None:
    raise ResearchFailure(code)


def _directory(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        _fail("unsafe_path")


def _file(path: Path) -> None:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            info.st_mode & 0o077 or info.st_nlink != 1):
        _fail("unsafe_path")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
            _fail("unsafe_path")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()


def _ids_digest(ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _label(answer: GoldRecord) -> str | None:
    if answer.answer.kind == "choice":
        return "choice:" + answer.answer.option_id
    if answer.answer.kind == "noul":
        return None if answer.answer.label is None else "noul:" + str(answer.answer.label)
    return "score:" + repr(answer.answer.value)


def _read_sealed(parent: Path, *, expected_manifest_sha256: str = _SEALED_MANIFEST_SHA256,
                 expected_count: int = 13273) -> tuple[dict[str, str], list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]]:
    """Check every sealed byte and triplet independently; overrides are for synthetic tests."""
    _directory(parent)
    hashes = {}
    for role, name in (("manifest", _MANIFEST), *_NAMES.items()):
        entry = parent / name
        _file(entry)
        hashes[role] = _sha(entry)
    if hashes["manifest"] != expected_manifest_sha256:
        _fail("manifest_mismatch")
    manifest = orjson.loads((parent / _MANIFEST).read_bytes())
    if (not isinstance(manifest, dict) or manifest.get("review_candidate_version") != "2-derived-restricted-screened" or
            manifest.get("schema_version") != "1.0.0" or manifest.get("release_policy") != "restricted" or
            manifest.get("release_ready") is not False or
            not isinstance(manifest.get("parent"), dict) or
            manifest["parent"].get("binding_sha256") != _ORIGINAL_BINDING or
            not isinstance(manifest.get("ledger"), dict) or
            manifest["ledger"].get("binding_sha256") != _ORIGINAL_BINDING or
            manifest["ledger"].get("policy") != "obvious-error-triage-v2" or
            manifest.get("counts", {}).get("retained") != expected_count or
            manifest.get("counts", {}).get("exclusion_reasons", {}).get("quarantine") != 4):
        _fail("manifest_mismatch")
    for role, name in _NAMES.items():
        entry = manifest.get("outputs", {}).get(role)
        if (not isinstance(entry, dict) or entry.get("filename") != name or
                entry.get("sha256") != hashes[role]):
            _fail("output_hash_mismatch")
    if (not isinstance(manifest.get("selected_item_ids_sha256"), str) or
            not _HEX.fullmatch(manifest["selected_item_ids_sha256"]) or
            any(not isinstance(manifest["parent"].get(key), str) or
                not _HEX.fullmatch(manifest["parent"][key]) for key in
                ("manifest_sha256", "items_sha256", "gold_sha256", "private_sha256"))):
        _fail("manifest_mismatch")
    result = []
    ids: set[str] = set()
    refs: set[str] = set()
    with (gzip.open(parent / _NAMES["items"], "rb") as items,
          gzip.open(parent / _NAMES["gold"], "rb") as gold,
          gzip.open(parent / _NAMES["private"], "rb") as private):
        for lines in zip_longest(items, gold, private):
            if any(line is None or not line.strip() for line in lines):
                _fail("triplet_mismatch")
            item = BenchmarkItem.model_validate(orjson.loads(lines[0]))
            answer = GoldRecord.model_validate(orjson.loads(lines[1]))
            provenance = PrivateProvenanceRecord.model_validate(orjson.loads(lines[2]))
            meta = item.metadata
            source = meta.source_family.value
            if (item.item_id in ids or meta.provenance_ref in refs or
                    item.item_id != answer.item_id or item.item_id != provenance.item_id or
                    meta.provenance_ref != provenance.provenance_ref or
                    meta.source_family != provenance.source_family or
                    meta.gold_grade != answer.grade or
                    item.primitive.value != answer.answer.kind or
                    not answer.policy_id or not answer.rule_id or not answer.rule_version or
                    (answer.policy_id, answer.rule_id, answer.rule_version, answer.rule_output) !=
                    (provenance.policy_id, provenance.rule_id, provenance.rule_version, provenance.rule_output) or
                    source not in ("mimic", "pmc_patients") or
                    (source == "mimic" and (meta.generation_method != "mimic_deterministic_v4_3" or
                      answer.rule_version != "mimic-gold-policy-4.3.0" or
                      (answer.policy_id, answer.rule_id) not in _MIMIC_POLICIES)) or
                    (source == "pmc_patients" and (meta.generation_method != "pmc_local_fact_rules_v2_6" or
                      answer.rule_version != "pmc-local-facts-2.6.0" or
                      answer.policy_id != "pmc.local.explicit_assertion.v2.6" or
                      not answer.rule_id.startswith("pmc.local."))) or
                    (answer.answer.kind == "choice" and
                     not {answer.answer.option_id, *answer.answer.acceptable_option_ids} <=
                     {option.id for option in item.criteria.options}) or
                    (answer.answer.kind == "score" and
                     not item.criteria.levels[0].value <= answer.answer.value <= item.criteria.levels[-1].value)):
                _fail("triplet_mismatch")
            ids.add(item.item_id)
            refs.add(meta.provenance_ref)
            result.append((item, answer, provenance))
    if len(ids) != expected_count or _ids_digest(ids) != manifest["selected_item_ids_sha256"]:
        _fail("population_mismatch")
    if any(_sha(parent / name) != hashes[role] for role, name in (("manifest", _MANIFEST), *_NAMES.items())):
        _fail("input_changed")
    return hashes, result


_MIMIC_POLICIES = frozenset({
    ("diagnosis.high_risk_family", "mimic.diagnosis.icd_review"),
    ("diagnosis.pancreatic_family", "mimic.diagnosis.icd_review"),
    ("investigation.lab_test_family", "mimic.lab_family.visible_window_strict_count"),
    ("medication.strict_family", "mimic.medication_family.visible_window_strict_dictionary"),
    ("procedure.presence", "mimic.procedure.date_only_interior_positive"),
    ("outcome.in_hospital_death", "mimic.outcome.in_hospital_death"),
    ("outcome.icu_transfer", "mimic.outcome.icu_transfer_review"),
    ("outcome.non_home_disposition", "mimic.outcome.non_home_review"),
    ("follow_up.complete_readmission", "mimic.readmission.observed_positive_only"),
})


def _select(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]],
            seed: str, per_cell: int = 10) -> tuple[list[int], dict[str, Any]]:
    """Global, three-key independent selection; no answer labels are synthesized."""
    pools: dict[tuple[str, str], list[int]] = defaultdict(list)
    eligible_labels: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    eligible_primitives: dict[tuple[str, str], set[str]] = defaultdict(set)
    excluded = 0
    for index, (item, gold, private) in enumerate(rows):
        if hashlib.sha256(item.item_id.encode()).hexdigest() == _OLD_PENDING_ITEM_SHA256:
            excluded += 1
            continue
        cell = (item.organ.value, item.task_type.value)
        pools[cell].append(index)
        eligible_primitives[cell].add(item.primitive.value)
        label = _label(gold)
        if label is not None:
            eligible_labels[(*cell, item.primitive.value)].add(label)
    if len(pools) != len(_CELLS) or any(len(pools[cell]) < per_cell for cell in _CELLS):
        _fail("insufficient_independent_cohort")
    used_clusters: set[tuple[str, str]] = set()
    used_records: set[str] = set()
    used_public: set[str] = set()
    selected: list[int] = []
    coverage: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    # Most constrained cells first; ranks depend only on sealed manifest hashes.
    for cell in sorted(_CELLS, key=lambda c: (len({(rows[i][2].source_family.value, rows[i][2].source_cluster_id) for i in pools[c]}), c)):
        primitive_counts: Counter[str] = Counter()
        label_counts: Counter[tuple[str, str]] = Counter()
        source_cell: Counter[str] = Counter()
        for _ in range(per_cell):
            choices = []
            for index in pools[cell]:
                item, gold, private = rows[index]
                cluster = (private.source_family.value, private.source_cluster_id)
                if cluster in used_clusters or private.source_record_id in used_records or item.metadata.cluster_id in used_public:
                    continue
                label = _label(gold)
                tie = hashlib.sha256((seed + ":" + item.item_id).encode()).hexdigest()
                choices.append((primitive_counts[item.primitive.value],
                                label_counts[(item.primitive.value, label)] if label is not None else per_cell,
                                source_cell[private.source_family.value], tie, index))
            if not choices:
                _fail("insufficient_independent_cohort")
            index = min(choices)[-1]
            item, gold, private = rows[index]
            used_clusters.add((private.source_family.value, private.source_cluster_id))
            used_records.add(private.source_record_id)
            used_public.add(item.metadata.cluster_id)
            selected.append(index)
            primitive_counts[item.primitive.value] += 1
            source_cell[private.source_family.value] += 1
            source_counts[private.source_family.value] += 1
            label = _label(gold)
            if label is not None:
                label_counts[(item.primitive.value, label)] += 1
        primitive_target = min(per_cell, len(eligible_primitives[cell]))
        # A minimum two classes per chosen primitive, only where the source offers them.
        label_deficit = sum(max(0, min(2, len(eligible_labels[(*cell, primitive)])) -
                                len({label for (kind, label), n in label_counts.items() if kind == primitive and n}))
                            for primitive in primitive_counts)
        coverage.append({"organ": cell[0], "task_type": cell[1], "count": per_cell,
                         "primitive_counts": dict(sorted(primitive_counts.items())),
                         "primitive_diversity_deficit": max(0, primitive_target - len(primitive_counts)),
                         "within_primitive_class_diversity_deficit": label_deficit,
                         "source_counts": dict(sorted(source_cell.items()))})
    if (len(selected) != len(_CELLS) * per_cell or len(used_clusters) != len(selected) or
            len(used_records) != len(selected) or len(used_public) != len(selected)):
        _fail("insufficient_independent_cohort")
    return sorted(selected), {"cells": sorted(coverage, key=lambda row: (row["organ"], row["task_type"])),
                              "selected_count": len(selected), "source_counts": dict(sorted(source_counts.items())),
                              "excluded_old_pending_count": excluded,
                              "unique_source_clusters": len(used_clusters), "unique_source_records": len(used_records),
                              "unique_public_clusters": len(used_public),
                              "primitive_diversity_deficit_cells": sum(bool(c["primitive_diversity_deficit"]) for c in coverage),
                              "class_diversity_deficit_cells": sum(bool(c["within_primitive_class_diversity_deficit"]) for c in coverage)}


def _write(path: Path, content: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def build_research_candidate(parent_dir: str | Path, output_dir: str | Path, *,
                             expected_manifest_sha256: str = _SEALED_MANIFEST_SHA256,
                             expected_count: int = 13273) -> dict[str, Any]:
    """Write a NEW restricted staging sibling after complete offline verification."""
    parent, output = Path(parent_dir).absolute(), Path(output_dir).absolute()
    try:
        if (parent.parent != output.parent or parent == output or parent.parent.name != "staging" or
                not _NAME.fullmatch(output.name) or output.name.startswith(".") or
                output.exists() or output.is_symlink()):
            _fail("unsafe_output")
        _directory(parent.parent)
        hashes, rows = _read_sealed(parent, expected_manifest_sha256=expected_manifest_sha256,
                                    expected_count=expected_count)
        seed = hashlib.sha256(orjson.dumps([hashes[role] for role in ("manifest", "items", "gold", "private")])).hexdigest()
        indices, coverage = _select(rows, seed, 10)
        selected = [rows[index] for index in indices]
        chosen_ids = {item.item_id for item, _, _ in selected}
        if len(chosen_ids) != len(selected):
            _fail("insufficient_independent_cohort")
        if any(_sha(parent / name) != hashes[role] for role, name in (("manifest", _MANIFEST), *_NAMES.items())):
            _fail("input_changed")
        stage = Path(tempfile.mkdtemp(prefix=".research-", dir=output.parent))
        try:
            os.chmod(stage, 0o700)
            produced = {}
            for role, position in (("items", 0), ("gold", 1), ("private", 2)):
                path = stage / _NAMES[role]
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as zipped:
                        for row in selected:
                            zipped.write(orjson.dumps(row[position].model_dump(mode="json"), option=orjson.OPT_SORT_KEYS) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                produced[role] = {"filename": path.name, "sha256": _sha(path)}
            manifest = {"schema_version": "1.0.0", "research_candidate_version": _MARKER,
                        "release_policy": "restricted", "release_ready": False,
                        "research_only": True, "parent": {"candidate": parent.name, **{role + "_sha256": digest for role, digest in hashes.items()},
                                                           "binding_sha256": _ORIGINAL_BINDING},
                        "selection_seed_sha256": seed, "selected_item_ids_sha256": _ids_digest(chosen_ids),
                        "selection_policy": "10 per organ/task; global independent source cluster, source record and public cluster; prefer observed primitive and answer-class variety, no clinical balance claim",
                        "coverage": coverage, "outputs": produced}
            _write(stage / _MANIFEST, orjson.dumps(manifest, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n")
            if any(_sha(parent / name) != hashes[role] for role, name in (("manifest", _MANIFEST), *_NAMES.items())):
                _fail("input_changed")
            # mkdir claims the destination exclusively; never rename over an existing path.
            output.mkdir(mode=0o700)
            try:
                for name in (*_NAMES.values(), _MANIFEST):
                    os.rename(stage / name, output / name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {"selected_count": coverage["selected_count"], "cell_count": len(_CELLS),
                    "source_counts": coverage["source_counts"],
                    "primitive_diversity_deficit_cells": coverage["primitive_diversity_deficit_cells"],
                    "class_diversity_deficit_cells": coverage["class_diversity_deficit_cells"]}
        finally:
            shutil.rmtree(stage)
    except ResearchFailure:
        raise
    except Exception:
        _fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline sealed-screened 144-cell research subset (never a release)")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build_research_candidate(args.parent, args.output), sort_keys=True))
        return 0
    except ResearchFailure as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
