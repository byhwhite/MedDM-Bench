"""Derive a restricted blind-scoring candidate without positive-only MIMIC readmissions.

This is a local file transform: it does not query a model, rebalance labels, or
modify the parent candidate. Keep excluded records only in the sealed parent.
"""

from __future__ import annotations

import argparse
import gzip
import re
import stat
import tempfile
from .. import _json_compat as orjson
import hashlib
import json
import os
import shutil
from collections import Counter
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

from ..assembly import resolve_source_bundle
from ..io import iter_models, sha256_file, write_jsonl_atomic
from ..schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord, SourceFamily, TaskType
from ..review.batch import _candidate
from ..review.safe_sample import _ledger_rows, _ORIGINAL_BINDING

_ROLES = ("items", "gold", "private")
_PARENT_MANIFEST = "assembly_manifest.json"


@contextmanager
def _restricted_umask() -> Iterator[None]:
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def _restricted_parent(parent: Path, output: Path) -> None:
    if parent.is_symlink() or output.is_symlink() or parent.parent.is_symlink():
        raise ValueError("derived.symlink_path")
    if output.parent != parent.parent or output == parent:
        raise ValueError("derived.output_must_be_new_sibling")
    if parent.parent.name != "staging":
        raise ValueError("derived.parent_must_be_staging")
    if parent.stat().st_mode & 0o077 or parent.parent.stat().st_mode & 0o077:
        raise ValueError("derived.unrestricted_directory")
    if output.exists():
        raise FileExistsError("derived.output_exists")


def derive_blind_candidate(parent_dir: str | Path, output_dir: str | Path) -> dict[str, object]:
    """Copy paired streams except MIMIC observed-positive readmissions.

    Require restricted source files and a sibling output under staging. An
    unexpected follow-up rule or negative MIMIC label fails closed rather than
    silently asserting that a different capture regime is safe to exclude.
    """
    parent = Path(parent_dir).absolute()
    output = Path(output_dir).absolute()
    _restricted_parent(parent, output)
    source = resolve_source_bundle(parent)
    source_paths = (source.items, source.gold, source.private)
    manifest_path = parent / _PARENT_MANIFEST
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("derived.missing_parent_manifest")
    if any(path.is_symlink() or path.stat().st_mode & 0o077 for path in (*source_paths, manifest_path)):
        raise ValueError("derived.unrestricted_or_symlink_source")
    parent_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if parent_manifest.get("release_policy") != "restricted" or parent_manifest.get("review_candidate_version") != "2":
        raise ValueError("derived.requires_restricted_v2_candidate")
    parent_hashes = {role: sha256_file(path) for role, path in zip(_ROLES, source_paths)}
    parent_manifest_hash = sha256_file(manifest_path)

    staging = output.with_name(output.name + f".staging.{os.getpid()}")
    if staging.exists():
        raise FileExistsError("derived.temporary_output_exists")
    staging.mkdir(mode=0o700)
    os.chmod(staging, 0o700)
    kept: dict[str, list[object]] = {role: [] for role in _ROLES}
    selected_ids: set[str] = set()
    excluded_ids: set[str] = set()
    excluded_horizons: Counter[str] = Counter()
    read = 0
    try:
        streams = (
            iter_models(source.items, BenchmarkItem),
            iter_models(source.gold, GoldRecord),
            iter_models(source.private, PrivateProvenanceRecord),
        )
        for triple in zip_longest(*streams):
            if any(record is None for record in triple):
                raise ValueError("derived.triplet_count_mismatch")
            item, gold, private = triple
            if item.item_id != gold.item_id or item.item_id != private.item_id:
                raise ValueError("derived.triplet_id_mismatch")
            if item.metadata.provenance_ref != private.provenance_ref or item.metadata.source_family != private.source_family:
                raise ValueError("derived.triplet_provenance_mismatch")
            if item.item_id in selected_ids or item.item_id in excluded_ids:
                raise ValueError("derived.duplicate_item_id")
            read += 1
            if item.metadata.source_family == SourceFamily.MIMIC and item.task_type == TaskType.FOLLOW_UP_RECURRENCE:
                if (gold.rule_id != "mimic.readmission.observed_positive_only"
                        or private.rule_id != gold.rule_id
                        or gold.answer.kind != "noul" or gold.answer.label is not True
                        or private.censoring.get("status") != "observed_positive"):
                    raise ValueError("derived.unexpected_mimic_followup_rule")
                excluded_ids.add(item.item_id)
                excluded_horizons[str(item.state.get("prediction_horizon_days", "unknown"))] += 1
            else:
                selected_ids.add(item.item_id)
                for role, record in zip(_ROLES, triple):
                    kept[role].append(record)
        if not excluded_ids:
            raise ValueError("derived.no_positive_only_mimic_readmissions")
        if parent_manifest.get("selection", {}).get("selected") != read:
            raise ValueError("derived.parent_count_mismatch")
        all_ids_hash = hashlib.sha256("\n".join(sorted(selected_ids | excluded_ids)).encode()).hexdigest()
        if parent_manifest.get("selected_item_ids_sha256") != all_ids_hash:
            raise ValueError("derived.parent_ids_hash_mismatch")

        paths = {"items": staging / "items.jsonl.gz", "gold": staging / "gold.jsonl.gz", "private": staging / "private_provenance.jsonl.gz"}
        with _restricted_umask():
            for role in _ROLES:
                write_jsonl_atomic(paths[role], kept[role])
        for path in paths.values():
            os.chmod(path, 0o600)
        output_hashes = {role: sha256_file(path) for role, path in paths.items()}
        manifest: dict[str, object] = {
            "schema_version": "1.0.0",
            "release_policy": "restricted",
            "review_candidate_version": "2-derived-excludes-positive-only-mimic-readmission",
            "blind_scoring": "eligible_only_after_independent_review_of_remaining_items",
            "parent": {
                "candidate": parent.name,
                "manifest_sha256": parent_manifest_hash,
                "items_sha256": parent_hashes["items"],
                "gold_sha256": parent_hashes["gold"],
                "private_sha256": parent_hashes["private"],
                "selected_item_ids_sha256": parent_manifest["selected_item_ids_sha256"],
            },
            "policy": "exclude_all_mimic_follow_up_recurrence_with_observed_positive_only_rule; no negative readmission capture claimed",
            "counts": {"parent": read, "retained": len(selected_ids), "excluded_mimic_readmission": len(excluded_ids), "excluded_by_horizon_days": dict(sorted(excluded_horizons.items()))},
            "excluded_item_ids_sha256": hashlib.sha256("\n".join(sorted(excluded_ids)).encode()).hexdigest(),
            "selected_item_ids_sha256": hashlib.sha256("\n".join(sorted(selected_ids)).encode()).hexdigest(),
            "outputs": {role: {"filename": paths[role].name, "sha256": output_hashes[role]} for role in _ROLES},
        }
        derived_manifest = staging / "assembly_manifest.json"
        with _restricted_umask():
            derived_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(derived_manifest, 0o600)
        if output.exists():
            raise FileExistsError("derived.output_exists")
        os.rename(staging, output)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise



# The original, fully validated assembly triplet; never infer this from a caller's
# manifest alone. The bound ledger is the current obvious-error-screen policy.
_PARENT_BINDING = "a2efd2a40f63d82c8c651371717360f4a0ba7d42b3da974f521cbd1a33bf6c1c"
_PARENT_SIZE = 16391
_EXPECTED = {"mimic_readmission": 960, "mimic_procedure_date_only": 1043,
             "pmc_negated_diagnosis": 1086, "input_unsafe": 58, "quarantine": 4}
_QUARANTINE = frozenset({9, 6776, 10205, 11593})
_PMC_RULES = {"pmc.local.diagnosis.negated.choice",
              "pmc.local.diagnosis.negated.noul",
              "pmc.local.diagnosis.negated.score"}
_EXPECTED_PMC_VARIANTS = {"pmc.local.diagnosis.negated.choice": 492,
                          "pmc.local.diagnosis.negated.noul": 381,
                          "pmc.local.diagnosis.negated.score": 213}
_EXPECTED_OVERLAPS = {"input_unsafe_with_readmission": 10,
                      "input_unsafe_with_procedure": 21,
                      "input_unsafe_with_pmc": 0,
                      "quarantine_with_readmission": 0,
                      "quarantine_with_procedure": 1,
                      "quarantine_with_pmc": 1,
                      "quarantine_with_input_unsafe": 0}
_EXPECTED_UNION = 3118


def _digest_ids(ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _write_exclusive(path: Path, records: list[object], *, compressed: bool = True) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        if compressed:
            with gzip.GzipFile(fileobj=stream, mode="wb") as compressed_stream:
                for record in records:
                    compressed_stream.write(orjson.dumps(record.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE))
        else:
            stream.write(orjson.dumps(records, option=orjson.OPT_SORT_KEYS))
        stream.flush()
        os.fsync(stream.fileno())


def _restricted_assembly(parent: Path, output: Path, ledger_dir: Path, *,
                         expected_binding: str = _PARENT_BINDING,
                         expected_size: int = _PARENT_SIZE,
                         expected_counts: dict[str, int] | None = None,
                         expected_variants: dict[str, int] | None = None,
                         expected_overlaps: dict[str, int] | None = None,
                         expected_union: int = _EXPECTED_UNION,
                         quarantine: frozenset[int] = _QUARANTINE) -> dict[str, object]:
    """Offline transform; expected-* overrides are only for synthetic tests."""
    counts_expected = _EXPECTED if expected_counts is None else expected_counts
    variants_expected = _EXPECTED_PMC_VARIANTS if expected_variants is None else expected_variants
    overlaps_expected = _EXPECTED_OVERLAPS if expected_overlaps is None else expected_overlaps
    _restricted_parent(parent, output)
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", output.name)
            or output.name.startswith(".")):
        raise ValueError("derived.invalid_output_name")
    if expected_binding != _ORIGINAL_BINDING and expected_counts is None:
        raise ValueError("derived.parent_binding_mismatch")
    manifest_hash, binding, records, _ = _candidate(parent / _PARENT_MANIFEST)
    if binding != expected_binding or len(records) != expected_size:
        raise ValueError("derived.parent_binding_mismatch")
    statuses = _ledger_rows(ledger_dir, binding, records)
    if set(statuses) != set(range(1, expected_size + 1)):
        raise ValueError("derived.ledger_incomplete")
    if len(quarantine) != counts_expected["quarantine"] or not quarantine <= set(statuses):
        raise ValueError("derived.quarantine_mismatch")
    source = resolve_source_bundle(parent)
    sources = (source.items, source.gold, source.private)
    original_hashes = {role: sha256_file(path) for role, path in zip(_ROLES, sources)}
    retained: dict[str, list[object]] = {role: [] for role in _ROLES}
    retained_ids: set[str] = set()
    all_ids: set[str] = set()
    reason_counts: Counter[str] = Counter()
    variants: Counter[str] = Counter()
    overlaps: Counter[str] = Counter()
    excluded = 0
    streams = (iter_models(source.items, BenchmarkItem), iter_models(source.gold, GoldRecord),
               iter_models(source.private, PrivateProvenanceRecord))
    for ordinal, triple in enumerate(zip_longest(*streams), 1):
        if ordinal > expected_size or any(value is None for value in triple):
            raise ValueError("derived.triplet_count_mismatch")
        item, gold, private = triple
        if (item.item_id != records[ordinal - 1][1]["item_id"] or
            gold.item_id != item.item_id or private.item_id != item.item_id or
            gold.rule_id != private.rule_id or
            gold.policy_id != private.policy_id or gold.rule_version != private.rule_version):
            raise ValueError("derived.triplet_mismatch")
        if item.item_id in all_ids:
            raise ValueError("derived.duplicate_id")
        all_ids.add(item.item_id)
        rule = gold.rule_id
        reasons: set[str] = set()
        if item.metadata.source_family == SourceFamily.MIMIC and item.task_type == TaskType.FOLLOW_UP_RECURRENCE:
            if (rule != "mimic.readmission.observed_positive_only" or
                gold.answer.kind != "noul" or gold.answer.label is not True or
                private.censoring.get("status") != "observed_positive"):
                raise ValueError("derived.unexpected_readmission")
            reasons.add("mimic_readmission")
        elif rule.startswith("mimic.readmission."):
            raise ValueError("derived.unexpected_readmission")
        if rule.startswith("mimic.procedure.date_only_interior_positive"):
            if (rule != "mimic.procedure.date_only_interior_positive" or
                item.metadata.source_family != SourceFamily.MIMIC or
                item.task_type != TaskType.TREATMENT_PROCEDURE):
                raise ValueError("derived.unexpected_procedure_rule")
            reasons.add("mimic_procedure_date_only")
        if rule.startswith("pmc.local.diagnosis.negated"):
            if (rule not in _PMC_RULES or
                item.metadata.source_family != SourceFamily.PMC or
                item.task_type != TaskType.DIAGNOSIS or rule.rsplit(".", 1)[-1] != item.primitive.value):
                raise ValueError("derived.unexpected_pmc_rule")
            reasons.add("pmc_negated_diagnosis")
            variants[rule] += 1
        if statuses[ordinal] == ("failed", "input_unsafe"):
            reasons.add("input_unsafe")
        if ordinal in quarantine:
            reasons.add("quarantine")
        reason_counts.update(reasons)
        for rule_reason in ("mimic_readmission", "mimic_procedure_date_only", "pmc_negated_diagnosis"):
            if rule_reason in reasons and "input_unsafe" in reasons:
                overlaps["input_unsafe_with_" + {"mimic_readmission": "readmission", "mimic_procedure_date_only": "procedure", "pmc_negated_diagnosis": "pmc"}[rule_reason]] += 1
            if rule_reason in reasons and "quarantine" in reasons:
                overlaps["quarantine_with_" + {"mimic_readmission": "readmission", "mimic_procedure_date_only": "procedure", "pmc_negated_diagnosis": "pmc"}[rule_reason]] += 1
        if "quarantine" in reasons and "input_unsafe" in reasons:
            overlaps["quarantine_with_input_unsafe"] += 1
        if reasons:
            excluded += 1
        else:
            retained_ids.add(item.item_id)
            for role, record in zip(_ROLES, triple):
                retained[role].append(record)
    if (len(all_ids) != expected_size or reason_counts != Counter(counts_expected) or
        dict(variants) != variants_expected or
        {key: overlaps[key] for key in overlaps_expected} != overlaps_expected or
        excluded != expected_union or len(retained_ids) != expected_size - expected_union):
        raise ValueError("derived.population_mismatch")
    if (manifest_hash != sha256_file(parent / _PARENT_MANIFEST) or
        any(sha256_file(path) != original_hashes[role] for role, path in zip(_ROLES, sources))):
        raise ValueError("derived.parent_changed")
    # Create nothing until all policy and ledger checks pass. The staging directory
    # is exclusive and private; output is never replaced by a concurrent invocation.
    with _restricted_umask():
        stage = Path(tempfile.mkdtemp(prefix=".derived-", dir=output.parent))
    try:
        paths = {"items": stage / "items.jsonl.gz", "gold": stage / "gold.jsonl.gz",
                 "private": stage / "private_provenance.jsonl.gz"}
        for role in _ROLES:
            _write_exclusive(paths[role], retained[role])
        manifest: dict[str, object] = {
            "schema_version": "1.0.0", "release_policy": "restricted",
            "review_candidate_version": "2-derived-restricted-screened",
            "release_ready": False,
            "review_status": "restricted_candidate_only; rule cohorts are review scope, not proven errors; human review and quotas unverified",
            "parent": {"candidate": parent.name, "binding_sha256": binding,
                       "manifest_sha256": manifest_hash,
                       **{role + "_sha256": original_hashes[role] for role in _ROLES}},
            "ledger": {"binding_sha256": binding, "policy": "obvious-error-triage-v2",
                       "verification": "every ordinal and HMAC item_hash verified against original candidate; failed/input_unsafe excluded"},
            "counts": {"parent": expected_size, "retained": len(retained_ids),
                       "excluded_union": excluded, "exclusion_reasons": dict(sorted(reason_counts.items())),
                       "pmc_rule_variants": dict(sorted(variants.items())),
                       "overlaps": {key: overlaps[key] for key in sorted(overlaps_expected)}},
            "selected_item_ids_sha256": _digest_ids(retained_ids),
            "outputs": {role: {"filename": paths[role].name, "sha256": sha256_file(paths[role])} for role in _ROLES},
        }
        manifest_file = stage / _PARENT_MANIFEST
        fd = os.open(manifest_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Do not rename over an existing (even empty) directory. Claim the final
        # name exclusively, then move files inside; on failure remove only our own.
        output.mkdir(mode=0o700)
        try:
            for path in (*paths.values(), manifest_file):
                os.rename(path, output / path.name)
        except Exception:
            shutil.rmtree(output)
            raise
        return manifest
    finally:
        shutil.rmtree(stage)


def derive_restricted_candidate(parent_dir: str | Path, ledger_dir: str | Path,
                                output_dir: str | Path) -> dict[str, object]:
    """Safely screen the original 16,391-item restricted assembly offline."""
    return _restricted_assembly(Path(parent_dir).absolute(), Path(output_dir).absolute(),
                                Path(ledger_dir).absolute())

def main() -> None:
    parser = argparse.ArgumentParser(description="Offline restricted derived assembly from the bound original candidate and verified ledger")
    parser.add_argument("parent", type=Path, help="original restricted v2 staging assembly")
    parser.add_argument("ledger", type=Path, help="existing bound obvious-error-screen ledger directory")
    parser.add_argument("output", type=Path, help="new sibling path under restricted staging")
    arguments = parser.parse_args()
    manifest = derive_restricted_candidate(arguments.parent, arguments.ledger, arguments.output)
    print(json.dumps({"counts": manifest["counts"], "selected_item_ids_sha256": manifest["selected_item_ids_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
