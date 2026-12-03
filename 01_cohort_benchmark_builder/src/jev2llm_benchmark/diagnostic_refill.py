"""Exact-subset cache-only diagnostic source refill; no APIs or implicit quotas.

Observed counts are genuine caller-supplied cumulative observations, not fabricated
completion for omitted cells. Their private immutable snapshots provide provenance,
not independent certification of acceptance. Main owns scheduling and fresh demand.
Keep requested cells paused while snapshotting: separate SQLite backups are each
transactionally consistent, not one global transaction across all live ledgers.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from . import research_diagnostic_sources as source

KEY_FIELDS = ("organ", "task_type", "primitive")


def _fail(code):
    raise source.DiagnosticSourcesError("diagnostic_refill." + code)


def _key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def _read_snapshot_input(path):
    path = source.old._path(path)
    binding = source.old._binding(path)
    value = json.loads(path.read_bytes())
    source.old._unchanged([binding])
    return path, value, binding


def _counts_index(rows, *, pending=False):
    if not isinstance(rows, list) or not rows:
        _fail("invalid_observations")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            _fail("invalid_observations")
        required = set(KEY_FIELDS) | ({"pending", "unattempted"} if pending else {"attempted", "accepted"})
        optional = set() if pending else {"pending", "unattempted"}
        if not required <= set(row) or set(row) - required - optional:
            _fail("invalid_observation_fields")
        source._quotas([{**{k: row[k] for k in KEY_FIELDS}, "count": 1}])
        key = _key(row)
        if key in result:
            _fail("duplicate_observation")
        for k in set(row) - set(KEY_FIELDS):
            if type(row[k]) is not int or row[k] < 0:
                _fail("invalid_observation_count")
        if not pending and row["accepted"] > row["attempted"]:
            _fail("invalid_accepted_count")
        if ("pending" in row) != ("unattempted" in row):
            _fail("incomplete_pending_counts")
        result[key] = dict(row)
    return result


def _validate_request(quotas, observations, pending_rows, allow_nonexhausted):
    targets = source._quotas(quotas)
    if type(allow_nonexhausted) is not bool:
        _fail("invalid_pending_override")
    observed = _counts_index(observations)
    pending = _counts_index(pending_rows, pending=True) if pending_rows is not None else {}
    goals = {_key(row): row["count"] for row in source.default_quotas(1)}
    requested = []
    for target in targets:
        key = _key(target)
        if key not in observed:
            _fail("missing_requested_observation")
        row = dict(observed[key])
        supplied = pending.get(key)
        if pending_rows is not None and supplied is None:
            _fail("missing_requested_pending_counts")
        if supplied is not None:
            if "pending" in row and any(row[k] != supplied[k] for k in ("pending", "unattempted")):
                _fail("conflicting_pending_counts")
            row.update({k: supplied[k] for k in ("pending", "unattempted")})
        if "pending" not in row:
            _fail("explicit_pending_counts_required")
        if row["accepted"] >= goals[key]:
            _fail("requested_target_already_met")
        if (row["pending"] or row["unattempted"]) and not allow_nonexhausted:
            _fail("requested_target_not_exhausted")
        requested.append({**row, "accepted_goal": goals[key],
                          "accepted_deficit": goals[key] - row["accepted"],
                          "requested_fresh_count": target["count"]})
    return targets, requested


@source._guard
def refill_exact_targets(
    parent: str | Path,
    output: str | Path,
    quotas: list[dict[str, Any]],
    *,
    observed_counts_path: str | Path,
    pending_summary_path: str | Path | None = None,
    root: str | Path | None = None,
    seed: str = source.MARKER,
    allow_nonexhausted: bool = False,
    expected_parent_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Reserve exactly the requested fresh counts, for exactly the requested cells.

    quotas: [{organ, task_type, primitive, count}], integer count >= 1.
    observations: JSON list of {organ, task_type, primitive, attempted, accepted,
        pending, unattempted}. Pending/unattempted may instead be supplied in a
        separate JSON list keyed by the same three target fields. Every requested
        target must have explicit counts; omitted targets never create demand.
    attempted includes completed generation/screening outcomes, accepted is its
        accepted subset; pending counts in-flight/incomplete outcomes and
        unattempted counts available previously reserved cards. Main supplies
        truthful counts at its frozen scheduling boundary, including earlier waves.
    allow_nonexhausted explicitly acknowledges pending/unattempted cards; counts
        are never silently subtracted from or added to caller-specified demand.

    Verify the full sealed cache via the frozen loader; never read raw PMC or hash
    mutable SQLite files. Live ledgers are captured using consistent SQLite backup.
    """
    if not isinstance(seed, str) or not 1 <= len(seed) <= 200:
        _fail("invalid_seed")
    parent = source.old._path(parent)
    root = source.old._path(root) if root is not None else parent.parent.parent
    obs_path, observations, obs_binding = _read_snapshot_input(observed_counts_path)
    pending_input = _read_snapshot_input(pending_summary_path) if pending_summary_path is not None else None
    targets, requested = _validate_request(quotas, observations,
        pending_input[1] if pending_input else None, allow_nonexhausted)
    if source.old._path(output).exists():
        _fail("unsafe_or_existing_output")
    parent_before = source.old._binding(parent / "manifest.json")
    if expected_parent_manifest_sha256 is not None and parent_before["sha256"] != expected_parent_manifest_sha256:
        _fail("parent_manifest_pin")
    # This includes the full cache hash. No bypass and no second loader call.
    manifest, parent_cards = source.load_diagnostic_sources(parent)
    source.old._unchanged([parent_before])
    parent_outputs = [{**manifest["outputs"][role], "path": str(parent / name)}
                      for role, name in (("cards", "source_cards.jsonl"), ("coverage", "coverage.json"),
                                         ("reserved", "reserved_identities.jsonl"))]
    parent_reserved = list(source.old._rows(parent / "reserved_identities.jsonl"))
    source.old._unchanged(parent_outputs)
    output = source._new_output(output, root)
    input_bindings = [source._copy(obs_path, output / "snapshots" / "observed_counts.json")]
    if input_bindings[0]["sha256"] != obs_binding["sha256"]:
        _fail("observations_changed")
    if pending_input:
        binding = source._copy(pending_input[0], output / "snapshots" / "pending_summary.json")
        if binding["sha256"] != pending_input[2]["sha256"]:
            _fail("observations_changed")
        input_bindings.append(binding)
    request = {"schema_version": "1.0.0", "operation": "explicit_target_subset_cache_refill",
               "quotas": targets, "requested_observations": requested,
               "allow_nonexhausted": allow_nonexhausted,
               "demand_policy": "caller_supplied_exact_fresh_counts_no_implicit_targets",
               "observation_policy": "caller_attested_real_counts_not_inferred_or_independently_certified",
               "ledger_snapshot_policy": "per_database_consistent_backup_not_global_transaction"}
    source.old._write(output / "snapshots" / "refill_request.json", request)
    input_bindings.append(source.old._binding(output / "snapshots" / "refill_request.json"))
    inventory = source._snapshot_history(root, output)
    union = {k: set(inventory[k]) | set(manifest["blocked_inventory"][k]) for k in source.KEYS}
    # Explicit parent protection also works when parent is outside discovery root.
    # Reserve every initial card, not merely attempted/successful source identities.
    for card in parent_cards:
        source._absorb(card, union)
    for row in parent_reserved:
        source._absorb(row, union)
    inventory.update(source.old._seal_union(union), explicit_parent_card_count=len(parent_cards),
                     explicit_parent_connected_reservations=True)
    parent_bindings = [source._copy(parent / name, output / "snapshots" / "parent" / name)
                       for name in ("manifest.json", "coverage.json", "source_cards.jsonl", "reserved_identities.jsonl")]
    source.old._unchanged([parent_before, *parent_outputs])
    for b in parent_bindings:
        expected = parent_before if Path(b["origin_path"]).name == "manifest.json" else next(
            p for p in parent_outputs if p["path"] == b["origin_path"])
        if b["sha256"] != expected["sha256"]:
            _fail("parent_changed")
    code = source._snapshot_code(output)
    parent_info = {"path": str(parent), "manifest_sha256": parent_before["sha256"],
                   "bindings": parent_bindings + input_bindings, "raw_reread": False,
                   "operation": "explicit_target_subset_cache_refill"}
    # Keep all rows: filtering before _finish could lose retroactive exclusions or
    # transitive record/title/content collisions. Full cache is not a first-N pool.
    rows = list(source.old._rows(Path(manifest["cache"]["path"])))
    if len(rows) != manifest["cache"]["count"]:
        _fail("cache_record_count")
    # _finish re-verifies the cache and immutable snapshots before publishing.
    return source._finish(output, rows, targets, seed, inventory, manifest["source"],
        manifest["baseline"], code, Counter(raw_records=0, cached_records=len(rows)),
        manifest["cache"], parent_info)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Exact-subset offline cache refill; no APIs or implicit demand")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quotas-json", type=Path, required=True)
    parser.add_argument("--observed-counts-json", type=Path, required=True)
    parser.add_argument("--pending-summary-json", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--seed", default=source.MARKER)
    parser.add_argument("--allow-nonexhausted", action="store_true")
    parser.add_argument("--expected-parent-manifest-sha256")
    args = parser.parse_args(argv)
    try:
        _, quotas, binding = _read_snapshot_input(args.quotas_json)
        source.old._unchanged([binding])
        coverage = refill_exact_targets(args.parent, args.output, quotas,
            observed_counts_path=args.observed_counts_json,
            pending_summary_path=args.pending_summary_json, root=args.root, seed=args.seed,
            allow_nonexhausted=args.allow_nonexhausted,
            expected_parent_manifest_sha256=args.expected_parent_manifest_sha256)
        print(json.dumps({k: coverage[k] for k in ("requested_source_cards", "selected_source_cards",
            "missing_source_cards", "complete_requested_coverage")}, sort_keys=True))
        return 0
    except source.DiagnosticSourcesError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    except Exception:
        print(json.dumps({"error": "diagnostic_refill.invalid_or_unsafe_input"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
