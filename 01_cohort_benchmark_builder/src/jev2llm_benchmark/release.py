"""Release validation, privacy-safe build audits, and immutable packaging."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .config import BuildConfig
from .dedup import NEAR_DUPLICATE_SCOPE, ScopedShingleIndex, _shingles, fingerprint
from .io import iter_jsonl, sha256_file, write_jsonl_atomic
from .quota import quota_plan
from .safety import safe_code, safe_validation_errors
from .schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord
from .taxonomy import Taxonomy
from .validation import LATEST_V2_CONTRACTS, POLICY_VERSIONS, validate_gold_pair, validate_item, validate_policy_triplet


def _issue(
    code: str,
    _message: str | None = None,
    *,
    severity: str = "error",
    item_id: str | None = None,
    line_number: int | None = None,
    loc: Iterable[str | int] = (),
    error_type: str | None = None,
) -> dict[str, Any]:
    """Create release-safe metadata; legacy message/IDs are intentionally discarded."""

    location = list(loc)[:20]
    if line_number is not None:
        location = ["line", line_number, *location]
    value: dict[str, Any] = {"severity": severity, "code": safe_code(code)}
    if location:
        value["loc"] = location
    if error_type:
        value["type"] = safe_code(error_type, default="validation_error")
    return value


def _schema_issues(code: str, exc: ValidationError, *, line_number: int) -> list[dict[str, Any]]:
    errors = safe_validation_errors(exc)
    return [
        _issue(code, line_number=line_number, loc=error["loc"], error_type=error["type"])
        for error in errors
    ] or [_issue(code, line_number=line_number, error_type="validation_error")]


def _distribution(counter: Counter[str], *, total: int) -> dict[str, Any]:
    return {
        "counts": dict(sorted(counter.items())),
        "ratios": {key: (count / total if total else 0.0) for key, count in sorted(counter.items())},
    }


def _near_duplicate_scope(item: BenchmarkItem) -> tuple[str, str, str]:
    return item.organ.value, item.task_type.value, item.primitive.value


def _read_license_manifest(path: str | Path, *, required_sources: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    issues: list[dict[str, Any]] = []
    if payload.get("release_default") != "restricted":
        issues.append(_issue("license.release_default", "license manifest release_default must be restricted"))
    sources = payload.get("sources")
    if not isinstance(sources, dict):
        return payload, [*issues, _issue("license.sources", "license manifest sources must be an object")]
    for source in sorted(required_sources):
        entry = sources.get(source)
        if not isinstance(entry, dict):
            issues.append(_issue("license.source_missing", f"missing license manifest entry for {source}"))
            continue
        license_path = entry.get("license_file")
        expected_sha256 = entry.get("license_sha256")
        if not isinstance(license_path, str) or not isinstance(expected_sha256, str):
            issues.append(_issue("license.entry", f"{source} license_file and license_sha256 are required"))
            continue
        resolved = Path(license_path)
        if not resolved.is_absolute():
            resolved = (manifest_path.parent.parent / resolved).resolve()
        if not resolved.is_file():
            issues.append(_issue("license.file_missing", f"license file not found for {source}: {resolved}"))
        elif sha256_file(resolved) != expected_sha256:
            issues.append(_issue("license.hash", f"license hash mismatch for {source}"))
        if source == "mimic" and entry.get("access") != "restricted":
            issues.append(_issue("license.mimic_access", "MIMIC must be marked restricted"))
        if source == "pmc_patients" and entry.get("license") != "CC BY-NC-SA 4.0":
            issues.append(_issue("license.pmc", "PMC-Patients must be marked CC BY-NC-SA 4.0"))
    return payload, issues


def validate_release(
    item_path: str | Path,
    *,
    gold_path: str | Path,
    private_path: str | Path,
    taxonomy: Taxonomy,
    config: BuildConfig,
    license_manifest_path: str | Path,
    expected_total: int | None = None,
    near_duplicate_threshold: float = 0.9,
) -> dict[str, Any]:
    """Run the complete release gate without publishing any data."""

    issues: list[dict[str, Any]] = []
    items: dict[str, BenchmarkItem] = {}
    item_order: list[BenchmarkItem] = []
    exact_seen: dict[str, str] = {}
    near_index = ScopedShingleIndex(threshold=near_duplicate_threshold)
    duplicate_stats = {
        "duplicate_item_ids": 0,
        "exact_content_duplicates": 0,
        "near_content_duplicates": 0,
        "exact_scope": "global_public_content",
        "near_scope": NEAR_DUPLICATE_SCOPE,
        "candidate_index": "rarest_shingles_bounded_postings",
        "max_shingle_posting": near_index.max_posting,
        "max_rare_shingles": near_index.max_rare_shingles,
    }

    for line_number, raw in enumerate(iter_jsonl(item_path), 1):
        try:
            item = BenchmarkItem.model_validate(raw)
        except ValidationError as exc:
            issues.extend(_schema_issues("schema.item", exc, line_number=line_number))
            continue
        if item.item_id in items:
            duplicate_stats["duplicate_item_ids"] += 1
            issues.append(_issue("duplicate.item_id", "duplicate item_id", item_id=item.item_id, line_number=line_number))
            continue
        items[item.item_id] = item
        item_order.append(item)
        for validation_issue in validate_item(item, taxonomy):
            issues.append(validation_issue.model_dump(mode="json", exclude_none=True))
        text = json.dumps({"question": item.question, "state": item.state, "criteria": item.criteria.model_dump(mode="json")}, sort_keys=True)
        exact = fingerprint(text)
        if exact in exact_seen:
            duplicate_stats["exact_content_duplicates"] += 1
            issues.append(_issue("duplicate.exact_content", "exact duplicate public content", item_id=item.item_id))
        else:
            exact_seen[exact] = item.item_id
            shingles = _shingles(text)
            scope = _near_duplicate_scope(item)
            match = near_index.find(scope, shingles)
            if match is not None:
                prior_id, similarity = match
                duplicate_stats["near_content_duplicates"] += 1
                issues.append(
                    _issue(
                        "duplicate.near_content",
                        f"near-duplicate public content with {prior_id} (similarity={similarity:.3f})",
                        item_id=item.item_id,
                    )
                )
            near_index.add(scope, item.item_id, shingles)

    gold: dict[str, GoldRecord] = {}
    duplicate_gold_ids = 0
    for line_number, raw in enumerate(iter_jsonl(gold_path), 1):
        try:
            record = GoldRecord.model_validate(raw)
        except ValidationError as exc:
            issues.extend(_schema_issues("schema.gold", exc, line_number=line_number))
            continue
        if record.item_id in gold:
            duplicate_gold_ids += 1
            issues.append(_issue("duplicate.gold_id", "duplicate gold item_id", item_id=record.item_id, line_number=line_number))
            continue
        gold[record.item_id] = record
        item = items.get(record.item_id)
        if item is None:
            issues.append(_issue("gold.orphan", "gold has no public item", item_id=record.item_id))
        else:
            for validation_issue in validate_gold_pair(item, record):
                issues.append(validation_issue.model_dump(mode="json", exclude_none=True))
    for missing in sorted(set(items) - set(gold)):
        issues.append(_issue("gold.missing", "public item has no gold", item_id=missing))

    private: dict[str, PrivateProvenanceRecord] = {}
    provenance_refs: dict[str, str] = {}
    duplicate_private_ids = 0
    for line_number, raw in enumerate(iter_jsonl(private_path), 1):
        try:
            record = PrivateProvenanceRecord.model_validate(raw)
        except ValidationError as exc:
            issues.extend(_schema_issues("schema.private", exc, line_number=line_number))
            continue
        if record.item_id in private:
            duplicate_private_ids += 1
            issues.append(_issue("duplicate.private_id", "duplicate private item_id", item_id=record.item_id, line_number=line_number))
            continue
        if record.provenance_ref in provenance_refs:
            issues.append(_issue("duplicate.provenance_ref", "duplicate private provenance_ref", item_id=record.item_id))
        private[record.item_id] = record
        provenance_refs[record.provenance_ref] = record.item_id
        item = items.get(record.item_id)
        if item is None:
            issues.append(_issue("private.orphan", "private provenance has no public item", item_id=record.item_id))
        else:
            if record.provenance_ref != item.metadata.provenance_ref:
                issues.append(_issue("private.provenance_ref", loc=("provenance_ref",)))
            if record.source_family != item.metadata.source_family:
                issues.append(_issue("private.source_family", loc=("source_family",)))
            gold_record = gold.get(record.item_id)
            if gold_record is not None:
                issues.extend(issue.model_dump(mode="json", exclude_none=True) for issue in validate_policy_triplet(item, gold_record, record))
    for missing in sorted(set(items) - set(private)):
        issues.append(_issue("private.missing", "public item has no private provenance", item_id=missing))

    plan = quota_plan(taxonomy, config.quota_config())
    cell_counts = Counter((item.organ.value, item.task_type.value) for item in item_order)
    cell_rows: list[dict[str, Any]] = []
    shortage_total = 0
    for cell in taxonomy.cells():
        key = cell.key
        target = plan[key]
        count = cell_counts[key]
        shortage = max(0, target - count)
        shortage_total += shortage
        if shortage:
            issues.append(_issue("quota.shortage", f"{key[0]}/{key[1]} is short by {shortage} (count={count}, target={target})"))
        if count > target:
            issues.append(_issue("quota.cell_excess", f"{key[0]}/{key[1]} count {count} exceeds target {target}"))
        cell_rows.append({"organ": key[0], "task_type": key[1], "target": target, "count": count, "shortage": shortage})
    if len(cell_rows) != 144:
        issues.append(_issue("quota.cells", f"expected 144 taxonomy cells, found {len(cell_rows)}"))
    if any(target > 300 for target in plan.values()):
        issues.append(_issue("quota.priority_limit", "priority target exceeds 300"))
    configured_total = sum(plan.values())
    required_total = configured_total if expected_total is None else expected_total
    if len(item_order) != required_total:
        issues.append(_issue("count.total", f"expected {required_total} items, found {len(item_order)}"))

    cluster_counts = Counter(item.metadata.cluster_id for item in item_order)
    over_cluster = {key: count for key, count in cluster_counts.items() if count > config.max_per_cluster}
    for cluster_id, count in sorted(over_cluster.items()):
        issues.append(_issue("cluster.concentration", f"cluster contributes {count}, limit is {config.max_per_cluster}", item_id=cluster_id))

    source_counts = Counter(item.metadata.source_family.value for item in item_order)
    primitive_counts = Counter(item.primitive.value for item in item_order)
    grade_counts = Counter(item.metadata.gold_grade.value for item in item_order)
    difficulty_counts = Counter(item.metadata.difficulty.value for item in item_order)
    required_sources = {source for source in source_counts if source in {"mimic", "pmc_patients"}}
    license_manifest, license_issues = _read_license_manifest(license_manifest_path, required_sources=required_sources)
    issues.extend(license_issues)

    checks = {
        "total_count": len(item_order) == required_total,
        "taxonomy_144_cells": len(cell_rows) == 144,
        "targets_and_shortages": shortage_total == 0 and all(row["count"] <= row["target"] for row in cell_rows),
        "priority_at_most_300": all(target <= 300 for target in plan.values()),
        "schemas": not any(issue["code"].startswith("schema.") for issue in issues),
        "gold_pairing": not any(issue["code"].startswith("gold.") for issue in issues),
        "private_pairing": not any(issue["code"].startswith("private.") for issue in issues),
        "privacy": not any(issue["code"].startswith("privacy.") for issue in issues),
        "leakage": not any(issue["code"].startswith("leakage.") for issue in issues),
        "duplicates": not any(issue["code"].startswith("duplicate.") for issue in issues),
        "cluster_concentration": not over_cluster,
        "license_manifests": not license_issues,
    }
    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "valid": not any(issue["severity"] == "error" for issue in issues),
        "release_policy": "restricted",
        "counts": {
            "expected_total": required_total,
            "configured_target_total": configured_total,
            "items": len(item_order),
            "gold": len(gold),
            "private": len(private),
            "shortage_total": shortage_total,
            "duplicate_gold_ids": duplicate_gold_ids,
            "duplicate_private_ids": duplicate_private_ids,
        },
        "checks": checks,
        "cells": cell_rows,
        "duplicates": duplicate_stats,
        "cluster_concentration": {
            "limit": config.max_per_cluster,
            "clusters": len(cluster_counts),
            "maximum": max(cluster_counts.values(), default=0),
            "over_limit_count": len(over_cluster),
            "histogram": dict(sorted(Counter(cluster_counts.values()).items())),
        },
        "distributions": {
            "source_family": _distribution(source_counts, total=len(item_order)),
            "primitive": _distribution(primitive_counts, total=len(item_order)),
            "gold_grade": _distribution(grade_counts, total=len(item_order)),
            "difficulty": _distribution(difficulty_counts, total=len(item_order)),
        },
        "license_manifest": {
            "sha256": sha256_file(license_manifest_path),
            "release_default": license_manifest.get("release_default"),
            "sources": sorted(required_sources),
        },
        "issues": issues,
    }
    return report


def build_audit_report(
    *,
    items_path: str | Path | None = None,
    review_paths: Iterable[str | Path] = (),
    rejected_paths: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Summarize build dispositions without retaining record text or identifiers."""

    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    input_files: list[dict[str, Any]] = []

    if items_path is not None:
        path = Path(items_path)
        accepted = sum(1 for _ in iter_jsonl(path))
        status_counts["accepted"] += accepted
        input_files.append({"role": "accepted", "sha256": sha256_file(path), "records": accepted})

    def consume(path_value: str | Path, default_status: str) -> None:
        path = Path(path_value)
        records = 0
        for raw in iter_jsonl(path):
            records += 1
            status = str(raw.get("status", default_status)) if isinstance(raw, dict) else default_status
            if status == "review_only":
                status = "review"
            if status not in {"accepted", "review", "rejected"}:
                status = default_status
            status_counts[status] += 1
            reasons: list[str] = []
            if isinstance(raw, dict):
                raw_reasons = raw.get("reasons")
                if isinstance(raw_reasons, list):
                    reasons.extend(safe_code(reason, default="reason.unspecified") for reason in raw_reasons)
                elif isinstance(raw.get("reason"), str):
                    reasons.append(safe_code(raw["reason"], default="reason.unspecified"))
                raw_codes = raw.get("codes")
                if isinstance(raw_codes, list):
                    reasons.extend(safe_code(code, default="reason.unspecified") for code in raw_codes)
            if not reasons:
                reasons.append("reason.unspecified")
            reason_counts.update(reasons)
        input_files.append({"role": default_status, "sha256": sha256_file(path), "records": records})

    for path in review_paths:
        consume(path, "review")
    for path in rejected_paths:
        consume(path, "rejected")
    return {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "privacy": {"contains_record_text": False, "contains_record_ids": False},
        "totals": {
            "accepted": status_counts["accepted"],
            "review": status_counts["review"],
            "rejected": status_counts["rejected"],
            "all": sum(status_counts.values()),
        },
        "reasons": dict(sorted(reason_counts.items())),
        "inputs": input_files,
    }


def audit_markdown(report: Mapping[str, Any]) -> str:
    totals = report["totals"]
    lines = [
        "# Build audit",
        "",
        "This aggregate report intentionally contains no benchmark text or record identifiers.",
        "",
        "## Disposition totals",
        "",
        "| disposition | count |",
        "|---|---:|",
        f"| accepted | {totals['accepted']} |",
        f"| review | {totals['review']} |",
        f"| rejected | {totals['rejected']} |",
        f"| all | {totals['all']} |",
        "",
        "## Reasons",
        "",
        "| reason | count |",
        "|---|---:|",
    ]
    reasons = report.get("reasons", {})
    if reasons:
        lines.extend(f"| `{reason}` | {count} |" for reason, count in reasons.items())
    else:
        lines.append("| none recorded | 0 |")
    lines.extend(["", "## Input artifacts", "", "Only artifact role, record count, and SHA-256 are recorded.", ""])
    return "\n".join(lines)


def write_audit_reports(json_path: str | Path, markdown_path: str | Path, report: Mapping[str, Any]) -> None:
    json_destination = Path(json_path)
    markdown_destination = Path(markdown_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    markdown_destination.parent.mkdir(parents=True, exist_ok=True)
    json_destination.write_text(json.dumps(dict(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_destination.write_text(audit_markdown(report), encoding="utf-8")


def _write_shards(
    directory: Path,
    records: Iterable[Any],
    *,
    prefix: str,
    records_per_shard: int,
    file_mode: int,
) -> list[dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=False, mode=0o700 if file_mode == 0o600 else 0o755)
    os.chmod(directory, 0o700 if file_mode == 0o600 else 0o755)
    iterator = iter(records)
    manifests: list[dict[str, Any]] = []
    index = 0
    while True:
        batch: list[Any] = []
        for _ in range(records_per_shard):
            try:
                batch.append(next(iterator))
            except StopIteration:
                break
        if not batch:
            break
        path = directory / f"{prefix}-{index:05d}.jsonl.gz"
        write_jsonl_atomic(path, batch)
        os.chmod(path, file_mode)
        manifests.append({"path": path.name, "records": len(batch), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
        index += 1
    return manifests


_V2_METHODS = frozenset(contract[0] for contract in LATEST_V2_CONTRACTS.values())
_V2_OUTPUTS = {"items": "items.jsonl.gz", "gold": "gold.jsonl.gz", "private": "private_provenance.jsonl.gz"}


def _check_blind_release(
    *, item_path: str | Path, gold_path: str | Path, private_path: str | Path,
    staging_dir: str | Path | None, attestation_path: str | Path | None,
    item_ids: list[str],
) -> dict[str, Any] | None:
    """Recompute the blind review from restricted source and signed decision files.

    Hashes and reviewer IDs prove consistency, NOT human identity or authorization.
    Operators must independently control reviewer access and provenance with restricted
    filesystem permissions; an attacker able to author all inputs can forge a review.
    """
    from .review import blind

    try:
        stage = Path(staging_dir) if staging_dir is not None else None
        # Recognize an assembly marker even when callers supply the three paths
        # directly instead of --staging. Only an explicit staging argument can
        # authorize a v2 review; discovering it here is strictly for rejection.
        paths = (Path(item_path), Path(gold_path), Path(private_path))
        parent = paths[0].parent
        candidate = (parent / "assembly_manifest.json" if
                     all(path.parent.resolve() == parent.resolve() for path in paths) else None)
        manifest_path = stage / "assembly_manifest.json" if stage is not None else candidate
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path and manifest_path.is_file() else None
        methods = {raw.get("metadata", {}).get("generation_method") for raw in iter_jsonl(item_path)
                   if isinstance(raw, dict) and isinstance(raw.get("metadata"), dict)
                   and isinstance(raw["metadata"].get("generation_method"), str)}
        review_methods = {method for method in POLICY_VERSIONS if method.startswith("pmc_local_fact_rules_")} | {
            "mimic_deterministic_v4_1", "mimic_deterministic_v4_2", "mimic_deterministic_v4_3"
        }
        review_versions = {POLICY_VERSIONS[method][0] for method in review_methods}
        review_policies = {policy for method in review_methods if (policy := POLICY_VERSIONS[method][1])}
        v2_rules = any(isinstance(raw, dict) and (
            raw.get("rule_version") in review_versions or raw.get("policy_id") in review_policies
        ) for raw in iter_jsonl(gold_path))
        needs_review = bool(methods & review_methods) or v2_rules or (isinstance(manifest, dict) and manifest.get("review_candidate_version") == "2")
        if not needs_review:
            if attestation_path is not None:
                raise ValueError("release.review_invalid")
            return None
        if stage is None or attestation_path is None or not isinstance(manifest, dict):
            raise ValueError("release.review_required")
        selection = manifest.get("selection")
        if (stage.is_symlink() or not isinstance(selection, dict) or
            manifest.get("review_candidate_version") != "2" or
            manifest.get("release_policy") != "restricted" or
            manifest.get("schema_version") != "1.0.0" or
            manifest.get("outputs", {}).get("items") != _V2_OUTPUTS["items"] or
            manifest.get("outputs", {}).get("gold") != _V2_OUTPUTS["gold"] or
            manifest.get("outputs", {}).get("private") != _V2_OUTPUTS["private"] or
            any(Path(path).resolve() != (stage / name).resolve() or Path(path).is_symlink()
                for path, name in zip((item_path, gold_path, private_path), _V2_OUTPUTS.values())) or
            not methods or any(method not in _V2_METHODS for method in methods) or
            type(selection.get("selected")) is not int or
            selection["selected"] != len(item_ids) or
            selection.get("shortage_total") != 0 or selection.get("shortage_cells") != 0 or
            selection.get("errors", 0) != 0 or
            manifest.get("selected_item_ids_sha256") != hashlib.sha256("\n".join(sorted(item_ids)).encode()).hexdigest()):
            raise ValueError("release.review_invalid")
        # _bundle validates that the staged triplets and generation policies are v2.
        hashes, mix, rows = blind._bundle(stage)
        if (hashes.get("manifest") != sha256_file(stage / "assembly_manifest.json") or
            any(hashes.get(role) != sha256_file(path) for role, path in
                zip(_V2_OUTPUTS, (item_path, gold_path, private_path)))):
            raise ValueError("release.review_invalid")
        review_path = Path(attestation_path)
        review_dir = review_path.parent
        if review_path.name != "attestation.json" or review_path.is_symlink():
            raise ValueError("release.review_invalid")
        dir_info = review_dir.lstat()
        import stat
        if (not stat.S_ISDIR(dir_info.st_mode) or review_dir.is_symlink() or
            dir_info.st_uid != os.getuid() or dir_info.st_mode & 0o077):
            raise ValueError("release.review_invalid")
        attestation = json.loads(blind._private_input(review_path))
        m = json.loads(blind._private_input(review_dir / "review_manifest.json"))
        if (type(m.get("minimum_per_cell")) is not int or m["minimum_per_cell"] < 10 or
            m.get("schema") != "blind-review-v2" or m.get("status") != "pending" or
            m.get("decision_status") != "pending" or m.get("bundle_sha256") != hashes or
            m.get("seed_sha256") != blind._hash(blind._json(hashes))):
            raise ValueError("release.review_invalid")
        chosen, cells = blind._selection(rows, m["seed_sha256"], m["minimum_per_cell"], mix)
        packet, source, gold = blind._materials(chosen)
        materials = dict(zip(("packet", "source", "gold"), map(blind._hash, (packet, source, gold)), strict=True))
        if (len(cells) != 144 or len(chosen) < 1440 or len({row[0].item_id for row in chosen}) != len(chosen) or
            any(type(c.get("selected")) is not int or c["selected"] < 10 or c.get("shortage") != 0 for c in cells) or
            m.get("selected") != len(chosen) or m.get("cells") != cells or
            m.get("source_totals") != blind._source_totals(cells) or m.get("materials_sha256") != materials or
            any(blind._private_input(review_dir / name) != data for name, data in
                (("reviewer_packets.json", packet), ("source_access.json", source), ("sealed_gold.json", gold)))):
            raise ValueError("release.review_invalid")
        samples = json.loads(packet)
        if len({s["sample"] for s in samples}) != len(samples):
            raise ValueError("release.review_invalid")
        # Locate the actual signed decisions by their content hash, not by trusting
        # attestation counts, names or IDs. Decision files must reside in the private vault.
        decision_hashes = attestation.get("decision_sha256", {})
        if not isinstance(decision_hashes, dict) or set(decision_hashes) != {"A", "B"}:
            raise ValueError("release.review_invalid")
        def decision_file(digest: Any) -> Path:
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("release.review_invalid")
            matches = [p for p in review_dir.iterdir() if p.name not in
                       {"review_manifest.json", "attestation.json", "reviewer_packets.json", "source_access.json", "sealed_gold.json"}
                       and p.is_file() and not p.is_symlink() and blind._hash(blind._private_input(p)) == digest]
            if len(matches) != 1:
                raise ValueError("release.review_invalid")
            return matches[0]
        a_path, b_path = (decision_file(decision_hashes[role]) for role in ("A", "B"))
        a_id, a, a_hash = blind._decisions(a_path, "A", materials["packet"], samples)
        b_id, b, b_hash = blind._decisions(b_path, "B", materials["packet"], samples)
        if a_id == b_id or a_path == b_path:
            raise ValueError("release.review_invalid")
        disagreements = [s["sample"] for s in samples if
                         (a[s["sample"]]["verdict"], a[s["sample"]]["answer"]) !=
                         (b[s["sample"]]["verdict"], b[s["sample"]]["answer"])]
        final = {s["sample"]: a[s["sample"]] for s in samples if s["sample"] not in disagreements}
        adj_hash = None
        if disagreements:
            adj_path = decision_file(attestation.get("adjudication_sha256"))
            adj_id, adj, adj_hash = blind._decisions(adj_path, "adjudicator", materials["packet"],
                                                      [s for s in samples if s["sample"] in disagreements])
            if adj_id in (a_id, b_id) or adj_path in (a_path, b_path):
                raise ValueError("release.review_invalid")
            final.update(adj)
        gold_map = {v["sample"]: v["gold"]["answer"] for v in json.loads(gold)}
        unsupported = 0
        mismatches = 0
        for sample in samples:
            entry = final[sample["sample"]]
            unsupported += entry["verdict"] != "supported"
            target = gold_map[sample["sample"]]
            expected = target["option_id"] if target["kind"] == "choice" else target.get("label") if target["kind"] == "noul" else target["value"]
            mismatches += entry["answer"] != expected
        expected_attestation = {
            "status": "passed" if not unsupported and not mismatches else "failed", "selected": len(chosen),
            "minimum_per_cell": m["minimum_per_cell"], "cells": cells,
            "source_totals": blind._source_totals(cells),
            "agreement": len(samples) - len(disagreements), "disagreements": len(disagreements),
            "unsupported_or_uncertain": unsupported, "gold_mismatches": mismatches,
            "bundle_sha256": hashes, "materials_sha256": materials,
            "reviewer_ids": {"A": a_id, "B": b_id}, "decision_sha256": {"A": a_hash, "B": b_hash},
            "adjudication_sha256": adj_hash,
            "review_manifest_sha256": blind._hash(blind._private_input(review_dir / "review_manifest.json")),
        }
        if attestation != expected_attestation or expected_attestation["status"] != "passed":
            raise ValueError("release.review_invalid")
        return {"sha256": sha256_file(review_path), "bundle_sha256": hashes,
                "review_manifest_sha256": expected_attestation["review_manifest_sha256"]}
    except ValueError as exc:
        if str(exc) == "release.review_required":
            raise
        raise ValueError("release.review_invalid") from None
    except Exception:
        raise ValueError("release.review_invalid") from None


def package_release(
    output_dir: str | Path,
    *,
    item_path: str | Path,
    gold_path: str | Path,
    private_path: str | Path,
    taxonomy: Taxonomy,
    config: BuildConfig,
    license_manifest_path: str | Path,
    expected_total: int | None = None,
    near_duplicate_threshold: float = 0.9,
    records_per_shard: int = 5000,
    release_manifest: Mapping[str, Any] | None = None,
    staging_dir: str | Path | None = None,
    attestation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate completely, then write immutable restricted release shards."""

    if records_per_shard <= 0:
        raise ValueError("records_per_shard must be positive")
    # This is a library-level gate, deliberately before validation or any output
    # directory creation, and covers mixed v1/v2 streams as well as marked staging.
    item_ids = [str(record.get("item_id")) for record in iter_jsonl(item_path) if isinstance(record, dict)]
    blind_attestation = _check_blind_release(
        item_path=item_path, gold_path=gold_path, private_path=private_path,
        staging_dir=staging_dir, attestation_path=attestation_path, item_ids=item_ids,
    )
    validation = validate_release(
        item_path,
        gold_path=gold_path,
        private_path=private_path,
        taxonomy=taxonomy,
        config=config,
        license_manifest_path=license_manifest_path,
        expected_total=expected_total,
        near_duplicate_threshold=near_duplicate_threshold,
    )
    if not validation["valid"]:
        raise ValueError("release.validation_failed")
    gold_ids = [str(record.get("item_id")) for record in iter_jsonl(gold_path) if isinstance(record, dict)]
    private_ids = [str(record.get("item_id")) for record in iter_jsonl(private_path) if isinstance(record, dict)]
    for role, ids in (("items", item_ids), ("gold", gold_ids), ("private", private_ids)):
        if any(value == "None" for value in ids):
            raise ValueError(f"{role} contains a record without item_id")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{role} contains duplicate item_id values")
    if set(item_ids) != set(gold_ids) or set(item_ids) != set(private_ids):
        raise ValueError("refusing to package non-paired items/gold/private item IDs")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"refusing to replace existing release directory: {destination}")
    staging = destination.with_name(destination.name + f".staging.{os.getpid()}")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True, mode=0o700)
    os.chmod(staging, 0o700)
    try:
        items = _write_shards(staging / "items", iter_jsonl(item_path), prefix="items", records_per_shard=records_per_shard, file_mode=0o644)
        gold = _write_shards(staging / "gold", iter_jsonl(gold_path), prefix="gold", records_per_shard=records_per_shard, file_mode=0o600)
        private = _write_shards(staging / "private", iter_jsonl(private_path), prefix="private", records_per_shard=records_per_shard, file_mode=0o600)
        licenses_dir = staging / "LICENSES"
        licenses_dir.mkdir(mode=0o700)
        license_manifest_source = Path(license_manifest_path).resolve()
        license_payload = json.loads(license_manifest_source.read_text(encoding="utf-8"))
        license_files = [license_manifest_source]
        data_usage = license_manifest_source.parent / "DATA_USAGE.md"
        if not data_usage.is_file():
            raise ValueError("license.data_usage_missing")
        license_files.append(data_usage)
        for entry in license_payload.get("sources", {}).values():
            if isinstance(entry, dict) and isinstance(entry.get("license_file"), str):
                source = Path(entry["license_file"])
                if not source.is_absolute():
                    source = (license_manifest_source.parent.parent / source).resolve()
                license_files.append(source)
        license_artifacts: list[dict[str, Any]] = []
        for source in license_files:
            if not source.is_file():
                raise ValueError("license.file_missing")
            destination_path = licenses_dir / source.name
            shutil.copyfile(source, destination_path)
            os.chmod(destination_path, 0o600)
            license_artifacts.append({"path": f"LICENSES/{source.name}", "sha256": sha256_file(destination_path)})
        validation_attestation = {
            "validator": "validate_release",
            "valid": True,
            "input_sha256": {
                "items": sha256_file(item_path),
                "gold": sha256_file(gold_path),
                "private": sha256_file(private_path),
                "config": hashlib.sha256(json.dumps(config.model_dump(mode="json"), sort_keys=True, default=str).encode("utf-8")).hexdigest(),
                "license_manifest": sha256_file(license_manifest_path),
            },
        }
        manifest = {
            "schema_version": "1.0.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "release_policy": "restricted",
            "layout": {"items": "items/", "gold": "gold/", "private": "private/", "licenses": "LICENSES/"},
            "shards": {"items": items, "gold": gold, "private": private},
            "licenses": license_artifacts,
            "validation_attestation": validation_attestation,
            **({"run_manifest": dict(release_manifest)} if release_manifest is not None else {}),
            **({"blind_review_attestation": blind_attestation} if blind_attestation is not None else {}),
        }
        manifest_path = staging / "release_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o600)
        if destination.exists():
            raise FileExistsError(f"refusing to replace existing release directory: {destination}")
        os.replace(staging, destination)
        os.chmod(destination, 0o700)
        for public_path in destination.joinpath("items").glob("*.jsonl.gz"):
            os.chmod(public_path, 0o600)
        os.chmod(destination / "items", 0o700)
        return {"output": str(destination.resolve()), "release_policy": "restricted", "shards": manifest["shards"]}
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
