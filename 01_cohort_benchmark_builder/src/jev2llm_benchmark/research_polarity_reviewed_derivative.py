"""Offline v2 restricted derivative: pinned expanded parent plus owner-verified decisions.

The decision JSON is private input, never emitted; only aggregate counts and its
SHA-256 are recorded. This module does not generate or infer review ordinals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any
import gzip

from . import _json_compat as orjson

from . import research_candidate as base
from . import research_polarity_derivative as prior

_MARKER = "research-polarity-reviewed-restricted-v2"
_PREFIX = "research-polarity-reviewed-"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            base._fail("invalid_decisions")
        result[key] = value
    return result


def _keys(value: Any, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


def _decisions(path: Path, hashes: dict[str, str], rows: list[tuple[Any, Any, Any]],
               narrow: set[int]) -> tuple[set[int], str]:
    base._file(path)
    digest = base._sha(path)
    # Reject unknown fields, including raw source text, identifiers and PHI.
    document = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    if not _keys(document, {"version", "parent", "verified_ordinals", "decisions"}) or document["version"] != _MARKER:
        base._fail("invalid_decisions")
    parent = document["parent"]
    if not _keys(parent, {"manifest_sha256", "items_sha256", "gold_sha256", "private_sha256"}) or any(
        parent[role + "_sha256"] != hashes[role] for role in ("manifest", "items", "gold", "private")
    ):
        base._fail("decision_parent_mismatch")
    declared, entries = document["verified_ordinals"], document["decisions"]
    if not isinstance(declared, list) or not declared or not isinstance(entries, list) or not entries:
        base._fail("invalid_decisions")
    if any(type(i) is not int or not 1 <= i <= len(rows) for i in declared) or len(set(declared)) != len(declared):
        base._fail("invalid_decisions")
    if set(declared) & narrow:
        base._fail("ordinal_overlap")
    seen: set[int] = set()
    for entry in entries:
        if not _keys(entry, {"ordinal", "item_quote_sha256", "gold_quote_sha256", "rule_id", "exact_label"}):
            base._fail("invalid_decisions")
        ordinal = entry["ordinal"]
        if type(ordinal) is not int or ordinal not in declared or ordinal in seen:
            base._fail("invalid_decisions")
        seen.add(ordinal)
        item, gold, _ = rows[ordinal - 1]
        span = item.state.get("evidence_span")
        passage = item.state.get("passage")
        if not isinstance(span, dict) or not isinstance(passage, str) or len(gold.evidence) != 1:
            base._fail("decision_evidence_mismatch")
        evidence = gold.evidence[0]
        start, end = span.get("start"), span.get("end")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(passage)
                or evidence.field != "passage" or (evidence.start, evidence.end) != (start, end)):
            base._fail("decision_evidence_mismatch")
        quote_hash = hashlib.sha256(passage[start:end].encode("utf-8")).hexdigest()
        label = base._label(gold)
        if (not isinstance(label, str) or not isinstance(gold.rule_id, str)
                or not isinstance(entry["item_quote_sha256"], str)
                or not isinstance(entry["gold_quote_sha256"], str)
                or entry["item_quote_sha256"] != quote_hash
                or entry["gold_quote_sha256"] != quote_hash
                or evidence.quote_sha256 != quote_hash
                or entry["rule_id"] != gold.rule_id or entry["exact_label"] != label):
            base._fail("decision_evidence_mismatch")
    if seen != set(declared):
        base._fail("missing_decisions")
    if base._sha(path) != digest:
        base._fail("input_changed")
    return seen, digest


def build_research_polarity_reviewed_derivative(
    parent_dir: str | Path, output_dir: str | Path, decisions_json: str | Path, *,
    expected_manifest_sha256: str = prior._PARENT_MANIFEST_SHA256,
    expected_count: int = prior._PARENT_COUNT, expected_narrow_count: int = 92,
) -> dict[str, int | str]:
    """Require private owner-only JSON; never create an output until all checks pass.

    expected_* overrides are for synthetic tests only; the CLI always uses pinned defaults.
    Ordinals are ONE-BASED positions in the original expanded triplet, not the
    11177-row derivative. The caller alone supplies the verified ordinal list.
    """
    parent, output, decisions_path = (Path(p).absolute() for p in (parent_dir, output_dir, decisions_json))
    try:
        if (parent.parent != output.parent or parent == output or parent.parent.name != "staging"
                or not base._NAME.fullmatch(output.name) or not output.name.startswith(_PREFIX)
                or output.exists() or output.is_symlink() or decisions_path == output):
            base._fail("unsafe_output")
        base._directory(parent.parent)
        hashes, rows = prior._read_parent(parent, expected_manifest_sha256, expected_count)
        # Validate uniqueness on the entire original triplet, including excluded rows.
        prior._coverage(rows)
        narrow = {i for i, row in enumerate(rows, 1) if prior._contradiction(*row)}
        if len(narrow) != expected_narrow_count:
            base._fail("narrow_count_mismatch")
        individual, decision_sha = _decisions(decisions_path, hashes, rows, narrow)
        kept = [row for i, row in enumerate(rows, 1) if i not in narrow and i not in individual]
        coverage = prior._coverage(kept)
        prior._unchanged(parent, hashes)
        if base._sha(decisions_path) != decision_sha:
            base._fail("input_changed")
        stage = Path(tempfile.mkdtemp(prefix=".research-polarity-reviewed-", dir=output.parent))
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
            manifest = {
                "schema_version": "1.0.0", "research_polarity_reviewed_derivative_version": _MARKER,
                "research_only": True, "release_policy": "restricted", "release_ready": False,
                "parent": {"candidate": parent.name, **{role + "_sha256": digest for role, digest in hashes.items()}},
                "decision_manifest_sha256": decision_sha,
                "quarantine_counts": {"family_history_polarity": len(narrow), "individual_source_checked": len(individual)},
                "selected_item_ids_sha256": base._ids_digest({item.item_id for item, _, _ in kept}),
                "coverage": coverage, "outputs": produced,
            }
            base._write(stage / base._MANIFEST, orjson.dumps(manifest, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n")
            prior._unchanged(parent, hashes)
            if base._sha(decisions_path) != decision_sha:
                base._fail("input_changed")
            # Exclusive claim: a prior derivative, original, or concurrent writer is never replaced.
            output.mkdir(mode=0o700)
            try:
                for name in (*base._NAMES.values(), base._MANIFEST):
                    os.rename(stage / name, output / name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {"parent_count": len(rows), "selected_count": len(kept),
                    "narrow_quarantined_count": len(narrow), "individual_quarantined_count": len(individual),
                    "cell_count": coverage["cell_count"],
                    "prospective_count": coverage["prospective_mimic_in_hospital_death_noul_count"],
                    "manifest_sha256": base._sha(output / base._MANIFEST)}
        finally:
            shutil.rmtree(stage)
    except base.ResearchFailure:
        raise
    except Exception:
        base._fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline restricted v2 polarity and individually verified derivative")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-json", type=Path, required=True, help="owner-only 0600 JSON with original-expanded 1-based ordinals")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build_research_polarity_reviewed_derivative(args.parent, args.output, args.decisions_json), sort_keys=True))
        return 0
    except base.ResearchFailure as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
