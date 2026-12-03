"""Offline, hash-bound quality-risk inventory; never a clinical/release validator.

Recognizes the sealed surplus baseline, diagnostic generation v1/v2 pools and
restricted diagnostic assembly outputs. No producer replay, network or database
access. Only aggregates/hashes and a separate ID-only risk inventory are emitted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unicodedata

from . import research_diagnostic_assembly as da


class AuditFailure(ValueError):
    """A fixed, content-free failure code."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return _sha(_canonical(value))


def _normal(value):
    # Conservative normalization retains punctuation/numbers and list order.
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normal(v) for v in value]
    return value


def _json(raw):
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise AuditFailure("duplicate_json_key")
            result[key] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=pairs)
        if not isinstance(value, dict):
            raise AuditFailure("invalid_manifest")
        return value
    except (ValueError, UnicodeError) as exc:
        raise AuditFailure("invalid_manifest") from None


def _name(value):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or Path(value).name != value or "\\" in value):
        raise AuditFailure("unsafe_binding")
    return value


def _pin(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise AuditFailure("invalid_sha256")
    return value


def _read(path):
    # Reject symlink files, directories and special files, including at open time.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise AuditFailure("not_regular_file")
        return stream.read()


def _bindings(manifest, manifest_name, pin):
    """Return recognized role names and EVERY declared local file binding."""
    if manifest.get("marker") in da.PRODUCER_CONTRACTS:
        if manifest_name != "manifest.json":
            raise AuditFailure("unsupported_manifest")
        names = dict(da.POOL_NAMES)
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != set(names.values()) - {manifest_name}:
            raise AuditFailure("unsupported_bindings")
        bindings = {_name(k): _pin(v) for k, v in files.items()}
        kind = "pool"
    else:
        baseline = manifest.get("research_surplus_assembly_version") == da.sa.MARKER
        final = manifest.get("research_diagnostic_assembly_version") == da.MARKER
        if (not (baseline or final) or manifest_name != "assembly_manifest.json"
                or manifest.get("research_only") is not True
                or manifest.get("release_ready") is not False
                or manifest.get("release_policy") != "restricted"):
            raise AuditFailure("unsupported_manifest")
        if baseline and pin != da.PARENT_SHA256:
            raise AuditFailure("baseline_pin_not_authorized")
        outputs = manifest.get("outputs")
        if not isinstance(outputs, dict) or not {"items", "gold", "private"} <= set(outputs):
            raise AuditFailure("unsupported_bindings")
        names, bindings = {"manifest": manifest_name}, {}
        for role, binding in outputs.items():
            if not isinstance(binding, dict):
                raise AuditFailure("unsupported_bindings")
            filename = _name(binding.get("filename"))
            if filename == manifest_name or filename in bindings or role == "manifest":
                raise AuditFailure("duplicate_binding")
            names[role] = filename
            bindings[filename] = _pin(binding.get("sha256"))
        kind = "baseline" if baseline else "final"
    return kind, names, bindings


def _load(bundle, pin):
    _pin(pin)
    if bundle.is_symlink() or not bundle.is_dir():
        raise AuditFailure("invalid_bundle")
    candidates = [name for name in ("assembly_manifest.json", "manifest.json")
                  if (bundle / name).exists() or (bundle / name).is_symlink()]
    if len(candidates) != 1:
        raise AuditFailure("ambiguous_or_missing_manifest")
    manifest_name = candidates[0]
    raw = _read(bundle / manifest_name)
    if _sha(raw) != pin:
        raise AuditFailure("manifest_hash_mismatch")
    manifest = _json(raw)
    kind, names, bindings = _bindings(manifest, manifest_name, pin)
    # Parse exactly the verified bytes in a private snapshot, not a second unbound
    # source read. Recheck originals before publication as a mutation tripwire.
    with tempfile.TemporaryDirectory(prefix="benchmark-quality-audit-") as temporary:
        snapshot = Path(temporary)
        _write_private(snapshot / manifest_name, raw)
        for filename, expected in bindings.items():
            data = _read(bundle / filename)
            if _sha(data) != expected:
                raise AuditFailure("binding_hash_mismatch")
            _write_private(snapshot / filename, data)
        if kind == "baseline":
            rows, _, _ = da._parent(snapshot, da.PARENT_SHA256, da.Policy())
        else:
            rows = da._rows(snapshot, names)
        for role in ("items", "gold", "private"):
            binding = manifest.get("outputs", {}).get(role, {})
            if "count" in binding and (type(binding["count"]) is not int or binding["count"] != len(rows)):
                raise AuditFailure("declared_count_mismatch")
        if kind == "pool" and (type(manifest.get("count")) is not int or manifest["count"] != len(rows)):
            raise AuditFailure("declared_count_mismatch")
    return rows, kind, {manifest_name: pin, **bindings}


def _write_private(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)


def summarize(rows):
    """Pure aggregate computation over typed, aligned triplets (synthetic-testable)."""
    policy = da.Policy()
    cells = {cell: Counter() for cell in policy.cells}
    primitive, layers = Counter(), Counter()
    groups, templates, duplicates = defaultdict(list), defaultdict(list), defaultdict(list)
    risks = defaultdict(set)
    future_count = diagnostic_count = linked_diagnostic_count = 0
    for row in rows:
        item, gold, private = row.triple()
        kind, cell = gold.answer.kind, row.cell()
        if cell not in cells:
            raise AuditFailure("unsupported_cell")
        cells[cell][kind] += 1
        primitive[kind] += 1
        future = da._future(row)  # narrow typed metadata contract, not inferred text
        linked = da._diagnostic(row)
        future_count += future
        diagnostic_count += cell[1] == "diagnosis"
        linked_diagnostic_count += linked
        layer = "typed_future" if future else "report_linked_diagnostic" if linked else "other_or_unclassified"
        layers[layer] += 1
        criteria = item.criteria.model_dump(mode="json")
        contract = [gold.policy_id, gold.rule_id, gold.rule_version] if kind != "multiselect" else [private.policy_id, private.rule_id, private.rule_version]
        # Exact normalized criteria + producer contract is deliberately conservative:
        # different semantics are never pooled solely because answer values match.
        if kind in ("noul", "score"):
            group = [cell, kind, layer, _digest([contract, _normal(criteria)])]
        elif kind == "choice":
            group = [cell, kind, layer, _digest(contract)]
        else:
            group = [cell, kind, len(criteria["options"]), len(gold.answer.correct_option_ids)]
        groups[_canonical(group).decode()].append(row)
        templates[_digest(_normal(item.question))].append(item.item_id)
        full = [_normal(item.question), _normal(item.state), _normal(criteria)]
        duplicates[_digest(full)].append(item.item_id)
    summaries = []
    for key, members in sorted(groups.items()):
        group = json.loads(key)
        kind = group[1]
        counts, positions = Counter(), Counter()
        for row in members:
            answer = row.gold.answer
            if kind == "choice":
                label = next(o.label for o in row.item.criteria.options if o.id == answer.option_id)
                token = _digest(_normal(label))
            elif kind == "noul":
                token = _digest([answer.label, answer.probability])
            elif kind == "score":
                token = _digest(answer.value)
            else:
                subset = tuple(i + 1 for i, option in enumerate(row.item.criteria.options)
                               if option.id in answer.correct_option_ids)
                positions.update(subset)
                token = _digest(subset)
            counts[token] += 1
        n = len(members)
        largest = max(counts.values())
        entry = {"group": group, "n": n, "outcome_hash_counts": dict(sorted(counts.items())),
                 "largest_fraction": largest / n, "distinct_outcomes": len(counts)}
        if kind == "noul":
            entry["boolean_counts"] = {"positive": sum(r.gold.answer.label is True for r in members),
                                       "negative": sum(r.gold.answer.label is False for r in members),
                                       "missing": sum(r.gold.answer.label is None for r in members)}
            largest = max(entry["boolean_counts"].values())
            entry["boolean_largest_fraction"] = largest / n
        if kind == "multiselect":
            entry["correct_position_counts"] = {str(i): positions[i] for i in range(1, group[2] + 1)}
            entry["correct_count"] = group[3]
            entry["option_count"] = group[2]
        # Exact rule strata can encode polarity in the producer itself. A majority
        # is descriptive, not evidence that a comparable designed family is skewed.
        if kind in ("noul", "score", "choice"):
            entry["comparability"] = "comparability_unknown"
            entry["stratification"] = "producer_rule_stratified"
        natural_future = kind == "noul" and group[2] == "typed_future"
        entry["designed_balance_exempt"] = natural_future
        concentrated = n >= 10 and largest / n >= 0.8
        if natural_future:
            entry["natural_future_label_skew"] = concentrated
        elif concentrated:
            code = kind + "_concentration_risk"
            for row in members:
                risks[row.item.item_id].add(code)
        summaries.append(entry)
    for ids in duplicates.values():
        if len(ids) > 1:
            for item_id in ids:
                risks[item_id].add("normalized_full_content_duplicate_risk")
    coverage = []
    for cell, counts in sorted(cells.items()):
        n = sum(counts.values())
        upper = policy.diagnostic_maximum if cell[1] == "diagnosis" else policy.maximum
        coverage.append({"cell": list(cell), "n": n, "primitives": dict(sorted(counts.items())),
                         "within_freeze_range": policy.minimum <= n <= upper,
                         "multi_minimum_met": counts["multiselect"] >= policy.multi_minimum})
    n = len(rows)
    report = {"audit_version": "benchmark-quality-audit-v1", "n": n,
              "primitives": dict(sorted(primitive.items())), "cells": coverage,
              "layers": dict(sorted(layers.items())), "future_count": future_count,
              "diagnosis_count": diagnostic_count,
              "report_linked_diagnostic_count": linked_diagnostic_count,
              "future_fraction": future_count / n if n else None,
              "report_linked_diagnostic_fraction": linked_diagnostic_count / n if n else None,
              "freeze_checks_scope": "descriptive_only_not_full_validation",
              "freeze_checks": {"expected_cells": 144, "observed_cells": sum(bool(c) for c in cells.values()),
                                "future_1174": future_count == policy.prospective_count,
                                "future_at_least_10_percent": n > 0 and 10 * future_count >= n,
                                "n_at_most_11740": n <= policy.total_cap,
                                "report_linked_diagnostic_strictly_over_30_percent": 10 * linked_diagnostic_count > 3 * n},
              "groups": summaries,
              "question_template_hash_counts": {h: len(v) for h, v in sorted(templates.items())},
              "full_content_duplicate_hash_counts": {h: len(v) for h, v in sorted(duplicates.items()) if len(v) > 1},
              "risk_counts": dict(sorted(Counter(code for codes in risks.values() for code in codes).items())),
              "caveats": ["Risks are not confirmed defects or release approval; no clinical verification or producer replay.",
                          "All freeze checks are descriptive, never full assembly validation or eligibility/selection decisions; D counts only metadata-marked report-linked diagnostic items, not all diagnosis task labels.",
                          "Producer-rule-stratified comparability is unknown: polarity-specific rules can create tautological concentration; majority shares alone are not defects.",
                          "Typed natural future Noul groups are exempt from designed-balance concentration risks; natural_future_label_skew is a separate descriptive observation, not a defect.",
                          "Future uses the existing narrow typed MIMIC mortality helper; other future semantics may be unclassified.",
                          "Layers are metadata-derived, not independently validated clinical timing.",
                          "Noul/Score compare only cell, layer, normalized criteria and producer contract; groups can be sparse and equivalent contracts can fragment.",
                          "Choice concentration hashes only primary selected normalized option labels, not acceptable alternatives; semantic synonyms are not merged.",
                          "Multi grouping is cell x option count x correct count, not semantic equivalence; positions are one-based.",
                          "Question template hashes normalize literal question strings only, not variable extraction; template repetition is NOT a defect.",
                          "Full content hashes include question, state and complete criteria/options in original order; source identity is not content dedupe.",
                          "Normalization uses NFKC, casefold and whitespace collapse; both missed duplicates and collisions are possible.",
                          "Concentration flag: group n >= 10 and largest outcome share >= 0.8; Noul uses boolean label shares.",
                          "Hashes are unsalted and may be dictionary-guessed; all artifacts remain restricted."]}
    inventory = [{"item_id": item_id, "risks": sorted(codes)} for item_id, codes in sorted(risks.items())]
    return report, inventory


def audit(*, bundle, manifest_sha256, output):
    bundle, output = Path(bundle).absolute(), Path(output).absolute()
    if output.exists() or output.is_symlink() or bundle.resolve() in output.resolve().parents:
        raise AuditFailure("output_must_be_new_and_outside_bundle")
    try:
        rows, kind, bindings = _load(bundle, manifest_sha256)
        report, inventory = summarize(rows)
        report.update(bundle_kind=kind, manifest_sha256=manifest_sha256,
                      verified_file_count=len(bindings), binding_scope="all declared local files; no ancestor or producer replay")
        for filename, expected in bindings.items():
            if _sha(_read(bundle / filename)) != expected:
                raise AuditFailure("input_changed")
        output.mkdir(mode=0o700)
        os.chmod(output, 0o700)
        _write_private(output / "aggregate.json", _canonical(report) + b"\n")
        _write_private(output / "risk_inventory.jsonl", b"".join(_canonical(r) + b"\n" for r in inventory))
        return report
    except AuditFailure:
        raise
    except Exception:
        # Pydantic and triplet exceptions may contain source text. Never surface it.
        raise AuditFailure("audit_failed") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        audit(bundle=args.bundle, manifest_sha256=args.manifest_sha256, output=args.output)
    except AuditFailure as exc:
        print("audit_error: " + str(exc))
        return 2
    print("audit_complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
