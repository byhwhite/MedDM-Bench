"""Offline v2 blind, source-aware dual-human review. Never assigns or changes gold."""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import stat
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .. import _json_compat as orjson

from ..schemas import BenchmarkItem, GoldRecord, OrganSystem, PrivateProvenanceRecord, TaskType
from ..validation import LATEST_V2_CONTRACTS

_CELLS = tuple((a.value, b.value) for a in OrganSystem for b in TaskType)
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NAMES = {"items": "items.jsonl.gz", "gold": "gold.jsonl.gz", "private": "private_provenance.jsonl.gz"}
# The only MIMIC v4.3 template policy/rule pairs (mimic/templates.py).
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


class BlindReviewError(Exception):
    """Public-safe constant failure code; never include restricted records in errors."""


def _fail(code: str) -> None:
    raise BlindReviewError(code)


def _json(value: Any) -> bytes:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        _fail("unsafe_input")
    return path.read_bytes()


def _private_dir(path: Path) -> None:
    if path.is_symlink():
        _fail("unsafe_output")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        _fail("unsafe_output")


def _private_input(path: Path) -> bytes:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
            _fail("unsafe_input")
        return _read(path)
    except OSError:
        _fail("unsafe_input")


def _write(path: Path, content: bytes) -> str:
    """Exclusive, private and durable. Never replace decisions or packets."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        _fail("unsafe_output")
    return _hash(content)


def _bundle(directory: Path) -> tuple[dict[str, str], dict[str, float], list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]]:
    """Only a NEW v2 assembly candidate, never a v1 release or legacy bundle."""
    try:
        if directory.is_symlink() or not directory.is_dir():
            _fail("unsafe_input")
        manifest = _read(directory / "assembly_manifest.json")
        m = orjson.loads(manifest)
        inputs = m["inputs"]
        source_mix = m["quota_config"]["source_mix"]
        if (not isinstance(source_mix, dict) or set(source_mix) != {"mimic", "pmc_patients"} or
            any(type(value) not in (int, float) or value < 0 or value > 1 for value in source_mix.values()) or
            abs(sum(source_mix.values()) - 1) > 1e-9):
            _fail("invalid_bundle")
        if (m.get("review_candidate_version") != "2" or
            m.get("release_policy") != "restricted" or m.get("schema_version") != "1.0.0" or
            not isinstance(inputs, list) or not inputs or
            not all(isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"]
                    for row in inputs) or
            m["outputs"]["items"] != _NAMES["items"] or
            m["outputs"]["gold"] != _NAMES["gold"] or
            m["outputs"]["private"] != _NAMES["private"]):
            _fail("not_v2_candidate")
        raw: dict[str, list[Any]] = {}
        hashes = {"manifest": _hash(manifest)}
        for kind, name in _NAMES.items():
            content = _read(directory / name)
            hashes[kind] = _hash(content)
            with gzip.open(directory / name, "rb") as handle:
                lines = handle.readlines()
            if not lines or any(not line.strip() for line in lines):
                _fail("invalid_bundle")
            model = {"items": BenchmarkItem, "gold": GoldRecord, "private": PrivateProvenanceRecord}[kind]
            raw[kind] = [model.model_validate(orjson.loads(line)) for line in lines]
        ids = [item.item_id for item in raw["items"]]
        if len(ids) != len(set(ids)):
            _fail("invalid_bundle")
        gold = {record.item_id: record for record in raw["gold"]}
        private = {record.item_id: record for record in raw["private"]}
        if (len(gold) != len(ids) or len(private) != len(ids) or
            len(raw["gold"]) != len(ids) or len(raw["private"]) != len(ids) or
            {r.item_id for r in raw["gold"]} != set(ids) or
            {r.item_id for r in raw["private"]} != set(ids)):
            _fail("invalid_bundle")
        rows = []
        for item in raw["items"]:
            g, p = gold[item.item_id], private[item.item_id]
            expected_contract = LATEST_V2_CONTRACTS.get(item.metadata.source_family.value)
            if (expected_contract is None or
                item.metadata.generation_method != expected_contract[0] or
                g.rule_version != expected_contract[1] or
                (item.metadata.source_family.value == "mimic" and
                 (g.policy_id, g.rule_id) not in _MIMIC_POLICIES) or
                (item.metadata.source_family.value == "pmc_patients" and
                 (g.policy_id != expected_contract[2] or
                  not isinstance(g.rule_id, str) or not g.rule_id.startswith("pmc.local."))) or
                g.answer.kind != item.primitive.value or p.provenance_ref != item.metadata.provenance_ref or
                p.source_family != item.metadata.source_family or p.policy_id != g.policy_id or
                p.rule_id != g.rule_id or p.rule_version != g.rule_version or p.rule_output != g.rule_output or
                item.metadata.source_family.value not in ("mimic", "pmc_patients")):
                _fail("invalid_bundle")
            rows.append((item, g, p))
        return hashes, source_mix, rows
    except BlindReviewError:
        raise
    except Exception:
        _fail("invalid_bundle")


def _selection(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]], seed: str,
               minimum: int, source_mix: dict[str, float]) -> tuple[list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]], list[dict[str, Any]]]:
    """Prefer configured quotas, then fill gaps from other available clusters globally."""
    grouped: dict[tuple[str, str], list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]] = defaultdict(list)
    for row in rows:
        grouped[(row[0].organ.value, row[0].task_type.value)].append(row)
    chosen = []
    used: set[tuple[str, str]] = set()
    used_public_clusters: set[str] = set()
    counts: list[dict[str, Any]] = []
    for organ, task in _CELLS:
        pool = grouped[(organ, task)]
        # Count currently eligible source clusters, before enforcing the target mix.
        capacity = Counter()
        for item, _, p in pool:
            if (item.metadata.source_family.value, p.source_cluster_id) not in used and item.metadata.cluster_id not in used_public_clusters:
                capacity[item.metadata.source_family.value, p.source_cluster_id] += 1
        source_counts = Counter(source for source, _ in capacity)
        total_clusters = sum(source_counts.values())
        quotas = {source: int(minimum * source_mix[source]) for source in sorted(source_mix)}
        remainder = minimum - sum(quotas.values())
        priority = sorted(source_mix, key=lambda s: (-(minimum * source_mix[s] % 1), s))
        for source in priority[:remainder]:
            quotas[source] += 1
        if sum(quotas.values()) != minimum:
            _fail("quota_invalid")
        selected: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]] = []
        balance: Counter[tuple[str, str]] = Counter()
        source_selected: Counter[str] = Counter()

        def choose(source: str) -> bool:
            eligible = [row for row in pool if row[0].metadata.source_family.value == source and
                        (source, row[2].source_cluster_id) not in used and
                        row[0].metadata.cluster_id not in used_public_clusters]
            if not eligible:
                return False
            # Prefer underrepresented primitives/difficulties within source;
            # seed-bound hash breaks ties without relying on input ordering.
            row = min(eligible, key=lambda r: (
                balance[(source, r[0].primitive.value)], balance[(source, r[0].metadata.difficulty.value)],
                _hash(_json([seed, organ, task, r[0].item_id]))))
            used.add((source, row[2].source_cluster_id))
            used_public_clusters.add(row[0].metadata.cluster_id)
            selected.append(row)
            source_selected[source] += 1
            balance[(source, row[0].primitive.value)] += 1
            balance[(source, row[0].metadata.difficulty.value)] += 1
            return True

        # Reserve each source's configured target before any fallback, even if
        # another source has more candidate clusters in this cell.
        for source in sorted(quotas):
            while source_selected[source] < quotas[source] and choose(source):
                pass
        # When one source cannot fill its target, use remaining independent
        # clusters from another source; never lower the per-cell sample minimum.
        while len(selected) < minimum:
            candidates = [source for source in sorted(quotas)
                          if any(row[0].metadata.source_family.value == source and
                                 (source, row[2].source_cluster_id) not in used and
                                 row[0].metadata.cluster_id not in used_public_clusters for row in pool)]
            if not candidates:
                break
            source = min(candidates, key=lambda s: (source_selected[s] - quotas[s], s))
            if not choose(source):
                _fail("quota_invalid")
        chosen.extend(selected)
        counts.append({"organ": organ, "task_type": task, "available_clusters": total_clusters,
                       "selected": len(selected), "source_quotas": dict(quotas),
                       "source_selected": {source: source_selected[source] for source in sorted(quotas)},
                       "fallback_counts": {source: max(0, source_selected[source] - quotas[source])
                                           for source in sorted(quotas)},
                       "shortage": minimum - len(selected)})
    return chosen, counts


def _source_totals(cells: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Aggregate target, observed, and replacement selections across all cells."""
    sources = sorted(cells[0]["source_quotas"]) if cells else []
    return {field: {source: sum(cell[field].get(source, 0) for cell in cells)
                    for source in sources}
            for field in ("source_quotas", "source_selected", "fallback_counts")}


def _visible_state(value: Any) -> Any:
    """Preserve actual clinical evidence, not embedded source/provenance locators."""
    if isinstance(value, dict):
        return {key: _visible_state(child) for key, child in value.items()
                if not re.search(r"(?:^|_)(?:source|subject|hadm|stay|patient|note|record|cluster|provenance)(?:_|$)", key.lower())
                and not re.search(r"(?:^|_)(?:identifier|locator|path)(?:_|$)", key.lower())}
    if isinstance(value, list):
        return [_visible_state(child) for child in value]
    return value


def _materials(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]]) -> tuple[bytes, bytes, bytes]:
    packets, sources, gold = [], [], []
    for index, (item, g, p) in enumerate(rows, 1):
        ref = f"sample-{index:05d}"
        packets.append({"sample": ref, "source_family": item.metadata.source_family.value,
                        "organ": item.organ.value, "task_type": item.task_type.value,
                        "primitive": item.primitive.value, "question": item.question,
                        "state": _visible_state(item.state), "criteria": item.criteria.model_dump(mode="json")})
        sources.append({"sample": ref, "source_family": p.source_family.value,
                        "source_record_id": p.source_record_id, "source_cluster_id": p.source_cluster_id,
                        "source_path": p.source_path, "locator": p.locator,
                        "content_sha256": p.content_sha256, "observation_window": p.observation_window})
        gold.append({"sample": ref, "gold": g.model_dump(mode="json"), "item_id": item.item_id})
    return tuple(_json(v) for v in (packets, sources, gold))  # type: ignore[return-value]


def prepare_review(bundle: str | Path, output: str | Path, *, minimum: int = 10) -> dict[str, Any]:
    """Issue blind packets and separate source-access and sealed gold vaults; no human decisions."""
    if type(minimum) is not int or minimum < 10:
        _fail("quota_invalid")
    out = Path(output)
    candidate = Path(bundle)
    if out.resolve() == candidate.resolve() or candidate.resolve() in out.resolve().parents or out.resolve() in candidate.resolve().parents:
        _fail("unsafe_output")
    hashes, source_mix, rows = _bundle(candidate)
    seed = _hash(_json(hashes))
    selected, cells = _selection(rows, seed, minimum, source_mix)
    _private_dir(out)
    if any(out.iterdir()):
        _fail("unsafe_output")
    packet, source, gold = _materials(selected)
    totals = _source_totals(cells)
    digests = {"packet": _write(out / "reviewer_packets.json", packet),
               "source": _write(out / "source_access.json", source),
               "gold": _write(out / "sealed_gold.json", gold)}
    status = "pending" if all(c["shortage"] == 0 for c in cells) else "insufficient_samples"
    manifest = {"schema": "blind-review-v2", "bundle_sha256": hashes, "seed_sha256": seed,
                "minimum_per_cell": minimum, "selected": len(selected), "cells": cells,
                "source_totals": totals, "materials_sha256": digests,
                "status": status, "decision_status": "pending"}
    _write(out / "review_manifest.json", _json(manifest))
    return {"status": status, "decision_status": "pending", "selected": len(selected),
            "cells": cells, "source_totals": totals,
            "bundle_sha256": hashes, "materials_sha256": digests}


def _decisions(path: Path, role: str, packet_hash: str, samples: list[dict[str, Any]]) -> tuple[str, dict[str, dict[str, Any]], str]:
    data = _private_input(path)
    try:
        document = orjson.loads(data)
        if set(document) != {"role", "reviewer_id", "packet_sha256", "decisions"} or document["role"] != role or document["packet_sha256"] != packet_hash:
            _fail("decision_invalid")
        reviewer = document["reviewer_id"]
        if not isinstance(reviewer, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{3,100}", reviewer):
            _fail("decision_invalid")
        decisions = document["decisions"]
        if not isinstance(decisions, list) or len(decisions) != len(samples):
            _fail("decision_pending")
        result = {}
        sample_lookup = {s["sample"]: s for s in samples}
        for row in decisions:
            if not isinstance(row, dict) or set(row) != {"sample", "verdict", "answer", "source_checked", "evidence", "rationale", "signed_at"}:
                _fail("decision_invalid")
            sample = row["sample"]
            if not isinstance(sample, str) or sample in result or sample not in sample_lookup:
                _fail("decision_invalid")
            if (row["verdict"] not in ("supported", "unsupported", "uncertain") or row["source_checked"] is not True or
                not isinstance(row["evidence"], str) or not row["evidence"].strip() or len(row["evidence"]) > 2000 or
                not isinstance(row["rationale"], str) or not row["rationale"].strip() or len(row["rationale"]) > 2000 or
                not isinstance(row["signed_at"], str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", row["signed_at"])):
                _fail("decision_invalid")
            item = sample_lookup[sample]
            answer = row["answer"]
            if item["primitive"] == "choice":
                valid = isinstance(answer, str) and answer in {v["id"] for v in item["criteria"]["options"]}
            elif item["primitive"] == "noul":
                valid = type(answer) is bool
            else:
                valid = type(answer) in (int, float) and answer in {v["value"] for v in item["criteria"]["levels"]}
            if not valid and not (row["verdict"] != "supported" and answer is None):
                _fail("decision_invalid")
            if row["verdict"] == "supported" and not valid:
                _fail("decision_invalid")
            result[sample] = row
        return reviewer, result, _hash(data)
    except BlindReviewError:
        raise
    except Exception:
        _fail("decision_invalid")


def attest_review(bundle: str | Path, output: str | Path, reviewer_a: str | Path,
                  reviewer_b: str | Path, adjudication: str | Path | None = None) -> dict[str, Any]:
    """Check independently signed decisions against immutable packet and candidate hashes."""
    try:
        out = Path(output)
        info = out.lstat()
        if not stat.S_ISDIR(info.st_mode) or out.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            _fail("unsafe_output")
        # An existing attestation freezes this run; changed decision files must not
        # silently turn an earlier result into a different result.
        if (out / "attestation.json").exists():
            _fail("attestation_exists")
        m = orjson.loads(_private_input(out / "review_manifest.json"))
        hashes, source_mix, rows = _bundle(Path(bundle))
        if m["schema"] != "blind-review-v2" or hashes != m["bundle_sha256"] or m["seed_sha256"] != _hash(_json(hashes)):
            _fail("bundle_mismatch")
        if type(m["minimum_per_cell"]) is not int or m["minimum_per_cell"] < 10:
            _fail("bundle_mismatch")
        chosen, cells = _selection(rows, m["seed_sha256"], m["minimum_per_cell"], source_mix)
        packet, source, gold = _materials(chosen)
        expected = dict(zip(("packet", "source", "gold"), map(_hash, (packet, source, gold)), strict=True))
        totals = _source_totals(cells)
        if (cells != m["cells"] or m["selected"] != len(chosen) or
            totals != m["source_totals"] or expected != m["materials_sha256"]):
            _fail("bundle_mismatch")
        for filename, content in (("reviewer_packets.json", packet), ("source_access.json", source), ("sealed_gold.json", gold)):
            if _private_input(out / filename) != content:
                _fail("bundle_mismatch")
        samples = orjson.loads(packet)
        if m["status"] != "pending" or any(c["shortage"] for c in cells):
            return {"status": "insufficient_samples", "selected": len(chosen),
                    "cells": cells, "source_totals": totals}
        if not Path(reviewer_a).exists() or not Path(reviewer_b).exists():
            return {"status": "pending", "selected": len(chosen),
                    "cells": cells, "source_totals": totals}
        a_id, a, a_hash = _decisions(Path(reviewer_a), "A", expected["packet"], samples)
        b_id, b, b_hash = _decisions(Path(reviewer_b), "B", expected["packet"], samples)
        if a_id == b_id or Path(reviewer_a).resolve() == Path(reviewer_b).resolve():
            _fail("decision_invalid")
        disagreements = [s["sample"] for s in samples if (a[s["sample"]]["verdict"], a[s["sample"]]["answer"]) !=
                         (b[s["sample"]]["verdict"], b[s["sample"]]["answer"])]
        final = {s["sample"]: a[s["sample"]] for s in samples if s["sample"] not in disagreements}
        adj_hash = None
        if disagreements:
            if adjudication is None or not Path(adjudication).exists():
                return {"status": "pending_adjudication", "selected": len(chosen),
                        "source_totals": totals, "disagreements": len(disagreements),
                        "decision_sha256": {"A": a_hash, "B": b_hash}}
            adjudicator, decisions, adj_hash = _decisions(Path(adjudication), "adjudicator", expected["packet"],
                                                         [s for s in samples if s["sample"] in disagreements])
            if adjudicator in (a_id, b_id) or Path(adjudication).resolve() in (Path(reviewer_a).resolve(), Path(reviewer_b).resolve()):
                _fail("decision_invalid")
            final.update(decisions)
        gold_map = {v["sample"]: v["gold"]["answer"] for v in orjson.loads(gold)}
        unsupported = 0
        gold_mismatches = 0
        for sample in samples:
            entry = final[sample["sample"]]
            unsupported += entry["verdict"] != "supported"
            target = gold_map[sample["sample"]]
            expected_answer = target["option_id"] if target["kind"] == "choice" else target.get("label") if target["kind"] == "noul" else target["value"]
            gold_mismatches += entry["answer"] != expected_answer
        verdict = "passed" if not unsupported and not gold_mismatches else "failed"
        result = {"status": verdict, "selected": len(chosen), "minimum_per_cell": m["minimum_per_cell"],
                  "cells": cells, "source_totals": totals, "agreement": len(samples) - len(disagreements), "disagreements": len(disagreements),
                  "unsupported_or_uncertain": unsupported, "gold_mismatches": gold_mismatches,
                  "bundle_sha256": hashes, "materials_sha256": expected,
                  "reviewer_ids": {"A": a_id, "B": b_id}, "decision_sha256": {"A": a_hash, "B": b_hash},
                  "adjudication_sha256": adj_hash, "review_manifest_sha256": _hash(_private_input(out / "review_manifest.json"))}
        # Never overwrite an existing attestation; signed decisions are input, not generated.
        _write(out / "attestation.json", _json(result))
        return result
    except BlindReviewError:
        raise
    except Exception:
        _fail("review_invalid")
