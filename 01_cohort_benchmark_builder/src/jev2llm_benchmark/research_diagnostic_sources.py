"""G3 research-only offline diagnostic/multiselect retrieval, never clinical labels.

The frozen parser and canonical identity are reused without changing production
pins. Build scans the raw corpus once; refill uses the sealed full-source cache.
All historical inputs (including source cards and ledger reservations) are copied
into private immutable snapshots. No API client is imported or invoked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping

from . import research_surplus_sources as old

MARKER = "research-diagnostic-multiselect-sources-v1"
BASELINE_SHA256 = "b88dd4daddb7305b7ae5cc4198e2bf8ac193c372d0a3c7312fd367e1bfb77bf4"
BASELINE_COUNT = 10768
RAW_SHA256 = old.RAW_SHA256
RAW_RECORDS = 250294
RAW_BYTES = 837264372
MAX_SUMMARY_CHARS = 6000
PRIMITIVES = ("choice", "noul", "multiselect")
ORGANS = tuple(o.value for o in old.OrganSystem)
TASKS = tuple(t.value for t in old.TaskType)
FOCUSES = {"diagnosis": "report_linked_diagnosis", **{t: "documented_" + t for t in TASKS if t != "diagnosis"}}
KEYS = old._UNION_KEYS
IDENTITIES = (("source_key", "records"), ("source_cluster_id", "source_clusters"),
              ("public_cluster_id", "public_clusters"), ("content_sha256", "content_hashes"))
# Explicit known donor directories, plus discovery for future source-card stores.
KNOWN_RESERVOIRS = tuple("research-surplus-source-reservoir-v1" + suffix for suffix in (
    "-20260926", "-20260926-stable", "-balance-20260926", "-wave2-20260926", "-wave3-20260926"))
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n\n+")
_WORKUP = re.compile(r"\b(?:present\w*|complain\w*|pain|mass|lesion\w*|biopsy|histolog\w*|patholog\w*|scan|imaging|mri|ct|ultrasound|reveal\w*|show\w*|demonstrat\w*|suspect\w*|evaluat\w*|investigat\w*|diagnos\w*|resect\w*|examin\w*)\b", re.I)
_INCIDENTAL = re.compile(r"\b(?:past (?:medical )?history|history of|comorbid\w*|long[- ]standing|previously diagnosed|well[- ]controlled)\b", re.I)
_NORMAL = re.compile(r"\b(?:normal|unremarkable|intact|no abnormalities|within normal|negative for)\b", re.I)
_FACT = re.compile(r"\b(?:show\w*|reveal\w*|demonstrat\w*|measur\w*|found|noted|observed|received|underwent|administered|prescribed|confirmed|reported|developed|improved|resolved|discharged|died|follow[ -]?up|\d+(?:\.\d+)?)\b", re.I)
_ORGAN_RE = {o: re.compile("|".join(p.pattern for p in (*old.ORGAN_PATTERNS[o], *old._TARGET_PATTERNS[o])), re.I) for o in ORGANS}


class DiagnosticSourcesError(ValueError):
    """Redacted constant failure codes only."""


def _fail(code):
    raise DiagnosticSourcesError("diagnostic_sources." + code)


def _guard(function):
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except DiagnosticSourcesError:
            raise
        except old.SourceReservoirError as exc:
            _fail(str(exc).split(".")[-1])
        except Exception:
            _fail("invalid_or_unsafe_input")
    return wrapped


def _private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    old._owner(path, True)


def _copy(source, destination):
    """Exclusive byte copy; bind immutable copy, not the subsequently live origin."""
    before = old._binding(source)
    _private_dir(destination.parent)
    with source.open("rb") as src, old.diagnosis._new_file(destination) as dst:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    bound = old._binding(destination)
    if bound["sha256"] != before["sha256"] or bound["bytes"] != before["bytes"]:
        _fail("snapshot_changed")
    old._unchanged([before])
    return {**bound, "origin_path": str(source)}


def _discovered(root, exclude=()):
    """Bounded benchmark areas only; never scan the raw-data tree."""
    exclude = set(exclude)
    found = set(old._metadata_files(root))
    for name in KNOWN_RESERVOIRS:
        p = root / "staging" / name / "source_cards.jsonl"
        if p.exists():
            found.add(("cards", p))
    for area in ("staging", "private", "runs"):
        parent = root / area
        if not parent.exists():
            continue
        # Snapshots/cache are not live donors; their parent manifest carries lineage.
        for pattern, role in (("source_cards.jsonl*", "cards"), ("reserved_identities.jsonl", "reserved"),
                              ("*.sqlite3", "ledger")):
            for p in parent.rglob(pattern):
                if "snapshots" in p.relative_to(parent).parts or any(e == p or e in p.parents for e in exclude):
                    continue
                old._path(p)
                found.add((role, p))
                for name in ("manifest.json", "coverage.json", "assembly_manifest.json", "run_manifest.json"):
                    if (p.parent / name).exists():
                        found.add(("manifest", p.parent / name))
    return sorted(((role, p) for role, p in found if not any(e == p or e in p.parents for e in exclude)), key=lambda v: (str(v[1]), v[0]))


def _absorb(value, union):
    """Read source identities recursively, including failed/pending/reserved rows."""
    if isinstance(value, list):
        for child in value:
            _absorb(child, union)
    elif isinstance(value, dict):
        mapping = {"source_key": "records", "source_record_id": "records", "source_cluster_id": "source_clusters",
                   "public_cluster_id": "public_clusters", "content_sha256": "content_hashes", "summary_sha256": "content_hashes"}
        for field, dest in mapping.items():
            v = value.get(field)
            pattern = old._HEX if dest == "content_hashes" else old._PUBLIC_ID if dest == "public_clusters" else old._CANONICAL_ID
            if isinstance(v, str) and pattern.fullmatch(v):
                union[dest].add(v)
                if dest == "source_clusters":
                    union["public_clusters"].add("pmc-cluster-" + v[7:47])
        title = value.get("article_title_sha256")
        if isinstance(title, str) and old._HEX.fullmatch(title):
            cluster = old._sha(title)
            union["source_clusters"].add("sha256:" + cluster)
            union["public_clusters"].add("pmc-cluster-" + cluster[:40])
        for key in KEYS:
            if isinstance(value.get(key), list) and all(isinstance(v, str) for v in value[key]):
                union[key].update(value[key])
        for field, child in value.items():
            if field.endswith("_json") and isinstance(child, str):
                try:
                    _absorb(json.loads(child), union)
                except (ValueError, TypeError):
                    _fail("invalid_ledger_json")
            elif isinstance(child, (dict, list)):
                _absorb(child, union)


def _snapshot_history(root, output):
    history = output / "snapshots" / "history"
    _private_dir(history)
    discovered = _discovered(root, (output,))
    bindings, ledger_counts = [], {}
    # One copy for files which play multiple roles.
    copied = {}
    for role, source in discovered:
        if source in copied:
            continue
        target = history / source.relative_to(root)
        if role == "ledger":
            old._owner(source)
            _private_dir(target.parent)
            # Reserve the destination exclusively before SQLite backup opens it.
            with old.diagnosis._new_file(target):
                pass
            with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
                src.backup(dst)
            binding = {**old._binding(target), "origin_path": str(source), "snapshot_method": "sqlite_consistent_backup"}
        else:
            binding = _copy(source, target)
        copied[source] = target
        bindings.append({**binding, "role": role})
    inventory = old.blocked_inventory(history)
    union = {key: set(inventory[key]) for key in KEYS}
    for role, source in discovered:
        target = copied[source]
        if role in ("cards", "reserved"):
            for row in old._rows(target):
                _absorb(row, union)
        elif role == "ledger":
            count = 0
            with sqlite3.connect(target.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
                db.row_factory = sqlite3.Row
                tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                for table in tables:
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", table):
                        _fail("invalid_ledger_table")
                    # Whole rows retain all state, even attempts with no successful receipt.
                    for row in db.execute('SELECT * FROM "' + table + '"'):
                        _absorb(dict(row), union)
                        count += 1
            ledger_counts[str(source.relative_to(root))] = count
    if _discovered(root, (output,)) != discovered:
        _fail("historical_inventory_changed")
    inventory.update(old._seal_union(union), bindings=bindings,
                     metadata_file_count=len(bindings), ledger_snapshot_rows=ledger_counts,
                     binding_policy="immutable_private_copies_not_live_databases",
                     source_card_files=sum(role == "cards" for role, _ in discovered))
    return inventory


def _snapshot_code(output):
    base = Path(__file__).parent
    bindings = []
    # Freeze the actual loaded dependency closure, not unrelated modules which
    # other research stages may legitimately edit while this long scan runs.
    import sys
    paths = {Path(__file__)}
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if name.startswith("jev2llm_benchmark") and filename and str(filename).endswith(".py"):
            source = Path(filename)
            if source.is_relative_to(base):
                paths.add(source)
    for source in sorted(paths):
        bindings.append(_copy(source, output / "snapshots" / "code" / source.relative_to(base)))
    return bindings


def default_quotas(multiplier=2):
    if type(multiplier) is not int or multiplier < 1:
        _fail("invalid_multiplier")
    rows = []
    for organ in ORGANS:
        for primitive, n in (("choice", 125), ("noul", 90), ("multiselect", 10)):
            rows.append(dict(organ=organ, task_type="diagnosis", primitive=primitive, count=n * multiplier))
        for task in TASKS:
            if task != "diagnosis":
                rows.append(dict(organ=organ, task_type=task, primitive="multiselect", count=10 * multiplier))
    return _quotas(rows)


def _quotas(rows):
    if not isinstance(rows, list) or not rows:
        _fail("empty_quotas")
    seen = set()
    result = []
    for row in rows:
        if (set(row) != {"organ", "task_type", "primitive", "count"} or row["organ"] not in ORGANS
                or row["task_type"] not in TASKS or row["primitive"] not in PRIMITIVES
                or (row["task_type"] != "diagnosis" and row["primitive"] != "multiselect")
                or type(row["count"]) is not int or row["count"] < 1):
            _fail("invalid_quota")
        key = tuple(row[k] for k in ("organ", "task_type", "primitive"))
        if key in seen:
            _fail("duplicate_quota")
        seen.add(key)
        result.append(dict(row))
    return sorted(result, key=lambda r: (r["organ"], r["task_type"], r["primitive"]))


def ranking_features(text):
    """High-recall centrality ranking only: no diagnosis grammar or proof gate.

    Disease/workup clauses outrank incidental normal findings and old comorbidity.
    Two documented-looking sentences are a retrieval hint, NOT independent facts.
    """
    sentences = [s for s in _SENTENCES.split(text) if s.strip()]
    organs = [o for o in ORGANS if _ORGAN_RE[o].search(text)]
    scores, task_scores = {}, {}
    fact_units = sum(bool(_FACT.search(s)) for s in set(sentences))
    for organ in organs:
        score = 0
        local_tasks = Counter()
        for ordinal, sentence in enumerate(sentences):
            matches = list(_ORGAN_RE[organ].finditer(sentence))
            if not matches:
                continue
            # Local windows avoid penalizing a target for a different organ's normal finding.
            for match in matches:
                context = sentence[max(0, match.start() - 65):min(len(sentence), match.end() + 100)]
                incidental = bool(_INCIDENTAL.search(context))
                normal = bool(_NORMAL.search(context))
                disease = bool(old._TARGET_PATTERNS[organ][0].search(context))
                workup = bool(_WORKUP.search(context))
                score += max(-4, 2 + 7 * disease + 4 * workup + 2 * (ordinal < 2) - 9 * incidental - 10 * normal)
            for task in old.matched_labels(sentence, old.TASK_PATTERNS):
                local_tasks[task] += 1
        scores[organ] = score
        task_scores[organ] = dict(local_tasks)
    return {"organs": organs, "centrality": scores, "local_tasks": task_scores,
            "fact_units_hint": fact_units, "tasks": list(old.matched_labels(text, old.TASK_PATTERNS))}


def _record(candidate):
    rid, cid, pid = old.diagnosis.source_identity(candidate)
    row = dict(source_key=rid, source_cluster_id=cid, public_cluster_id=pid,
               content_sha256=candidate.content_sha256, source_index=candidate.source_index,
               summary=candidate.text, locator={"article_title_sha256": candidate.article_title_sha256,
                   "normalization": "pmc.parser.parse_pmc_candidate", "summary_scope": "complete_patient_summary"})
    row.update(ranking_features(candidate.text))
    return row


def _groups(rows):
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for field, _ in IDENTITIES:
            key = (field, row[field])
            if key in seen:
                a, b = root(i), root(seen[key])
                parents[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    return [root(i) for i in range(len(rows))]


def _assign(rows, targets, seed):
    groups = _groups(rows)
    ranks = [old._sha(seed + "\0" + r["source_key"] + "\0" + r["source_cluster_id"] + "\0" + r["content_sha256"]) for r in rows]
    by_organ = defaultdict(list)
    for i, row in enumerate(rows):
        for organ in row["organs"]:
            by_organ[organ].append(i)
    edges, best, availability = [], [], []
    for target in targets:
        o, t = target["organ"], target["task_type"]
        def rank(i):
            r = rows[i]
            # Task richness only breaks close centrality bands; not clinical truth.
            return (-r["centrality"][o] // 5,
                    -int(target["primitive"] == "multiselect" and r["fact_units_hint"] >= 2),
                    -min(5, r["local_tasks"][o].get(t, 0)), -int(t in r["tasks"]), ranks[i])
        choices = sorted(by_organ[o], key=rank)
        selected = {}
        for i in choices:
            selected.setdefault(groups[i], i)
        best.append(selected)
        edges.append(list(selected))
        availability.append({"eligible_unique_groups": len(selected)})
    demand = Counter()
    for t in targets:
        demand[t["organ"]] += t["count"]
    order = sorted(range(len(targets)), key=lambda j: (
        availability[j]["eligible_unique_groups"] / demand[targets[j]["organ"]],
        targets[j]["task_type"] == "diagnosis", -targets[j]["count"], j))
    owner, selected, cursors = {}, defaultdict(set), Counter()
    def place(start):
        while cursors[start] < len(edges[start]):
            group = edges[start][cursors[start]]
            cursors[start] += 1
            if group not in owner:
                owner[group] = start
                selected[start].add(group)
                return True
        queue, previous = deque([start]), {start: None}
        while queue:
            current = queue.popleft()
            for group in edges[current]:
                occupied = owner.get(group)
                if occupied is None:
                    while True:
                        owner[group] = current
                        selected[current].add(group)
                        link = previous[current]
                        if link is None:
                            return True
                        selected[current].remove(link[1])
                        current, group = link
                if occupied != current and occupied not in previous:
                    previous[occupied] = (current, group)
                    queue.append(occupied)
        return False
    for j in order:
        for _ in range(targets[j]["count"]):
            if not place(j):
                break
    assignments = []
    for j, target in enumerate(targets):
        chosen = [rows[best[j][g]] for g in sorted(selected[j], key=lambda g: ranks[best[j][g]])]
        assignments.extend((j, r) for r in chosen)
        availability[j].update(selected=len(chosen), missing=target["count"] - len(chosen),
            centrality_positive=sum(r["centrality"][target["organ"]] > 0 for r in chosen),
            two_fact_units_hint=sum(r["fact_units_hint"] >= 2 for r in chosen))
    reserved = {key: set() for key in KEYS}
    for i, row in enumerate(rows):
        if groups[i] in owner:
            for field, key in IDENTITIES:
                reserved[key].add(row[field])
    return assignments, availability, old._seal_union(reserved), len(set(groups))


def source_card_id(card):
    return hashlib.sha256(old._canonical({k: card[k] for k in (
        "schema_version", "source_version", "source_key", "organ", "task_type", "primitive", "preference")})).hexdigest()


def outbound_source_card(card):
    result = {k: card[k] for k in ("summary", "organ", "task_type", "primitive")}
    result["focus"] = card["preference"]["focus"]
    if (result["organ"] not in ORGANS or result["task_type"] not in TASKS or result["primitive"] not in PRIMITIVES
            or result["focus"] != FOCUSES[result["task_type"]]
            or not isinstance(result["summary"], str) or not 1 <= len(result["summary"]) <= MAX_SUMMARY_CHARS
            or len(old._canonical(result)) > 32768 or old.scan_record(result)):
        _fail("unsafe_outbound_card")
    return result


def _new_output(output, root):
    output = old._path(output)
    if output.exists() or output.parent != root / "staging" or not output.name.startswith(MARKER):
        _fail("unsafe_or_existing_output")
    old._owner(output.parent, True)
    output.mkdir(mode=0o700)
    old._owner(output, True)
    return output


def _baseline_snapshot(baseline, output, pin, count):
    counts, _ = old._baseline(baseline, pin, count)
    m = json.loads((baseline / "assembly_manifest.json").read_bytes())
    names = {"assembly_manifest.json"} | {v["filename"] for v in m["outputs"].values()}
    if any(Path(n).name != n for n in names):
        _fail("baseline_filename")
    bindings = [_copy(baseline / name, output / "snapshots" / "baseline" / name) for name in sorted(names)]
    old._baseline(output / "snapshots" / "baseline", pin, count)
    return {"path": str(baseline), "snapshot_path": str(output / "snapshots" / "baseline"),
            "manifest_sha256": pin, "count": sum(counts.values()), "bindings": bindings}


def _jsonl(path, rows):
    with old.diagnosis._new_file(path) as stream:
        for row in rows:
            stream.write(old._canonical(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _finish(output, rows, targets, seed, inventory, source, baseline, code, counts, cache, parent=None):
    blocked = {key: set(inventory[key]) for key in KEYS}
    # New history or a later raw record can reveal an earlier content duplicate.
    for row in rows:
        if any(row[field] in blocked[key] for field, key in IDENTITIES[:3]):
            blocked["content_hashes"].add(row["content_sha256"])
    fresh = [r for r in rows if old._fresh(r, blocked)]
    counts["late_historical_content_blocked"] = len(rows) - len(fresh)
    inventory.update(old._seal_union(blocked), raw_scan_enriched_full_summary_hashes=True)
    assignments, available, reserved, group_count = _assign(fresh, targets, seed)
    counts.update(fresh_eligible_records=len(fresh), fresh_unique_groups=group_count, selected_source_cards=len(assignments))
    def cards():
        for j, row in assignments:
            target = targets[j]
            card = {k: row[k] for k in ("source_key", "source_cluster_id", "public_cluster_id", "content_sha256", "source_index", "summary", "locator")}
            card.update(schema_version="1.0.0", source_version=MARKER,
                        organ=target["organ"], task_type=target["task_type"], primitive=target["primitive"],
                        preference={"focus": FOCUSES[target["task_type"]], "not_a_label": True})
            card["card_id"] = source_card_id(card)
            outbound_source_card(card)
            yield card
    _jsonl(output / "source_cards.jsonl", cards())
    _jsonl(output / "reserved_identities.jsonl", [reserved])
    coverage = {"marker": MARKER, "research_only": True, "research_tier": "G3", "release_ready": False,
        "baseline_count": baseline["count"], "counts": dict(counts),
        "requested_source_cards": sum(t["count"] for t in targets), "selected_source_cards": len(assignments),
        "missing_source_cards": sum(a["missing"] for a in available),
        "complete_requested_coverage": all(a["missing"] == 0 for a in available),
        "targets": [{**t, **a} for t, a in zip(targets, available)],
        "accepted_targets": {"diagnosis": 3600, "other_multiselect": 1280, "total": 4880,
            "per_organ_diagnosis": {"choice": 125, "noul": 90, "multiselect": 10}},
        "downstream_policy": {"diagnostic_fraction_strictly_greater_than": 0.30,
            "multiselect_minimum_each_of_144_cells": 10, "diagnosis_cell_cap": 300,
            "other_cell_minimum": 50, "other_cell_cap": 150, "future_keep_all": 1174,
            "future_fraction_minimum": 0.10, "maximum_total_with_1174_future": 11740,
            "requires_selection_not_append_to_baseline": True},
        "limitations": ["Retrieval rankings are not clinical proof, gold labels, or accepted question counts.",
            "Multiselect generation must independently verify at least two documented facts; lexical sentence hints do not certify this.",
            "No APIs, MIMIC generation, downstream generation, screening or benchmark assembly were run.",
            "Full parser-cleaned summaries are never truncated; pattern privacy checks are not de-identification certification."]}
    old._write(output / "coverage.json", coverage)
    bindings = inventory["bindings"] + baseline["bindings"] + code + [cache]
    if parent:
        bindings += parent["bindings"]
    old._unchanged(bindings)
    outputs = {role: {"filename": filename, **{k: v for k, v in old._binding(output / filename).items() if k != "path"}}
               for role, filename in (("cards", "source_cards.jsonl"), ("coverage", "coverage.json"), ("reserved", "reserved_identities.jsonl"))}
    outputs["cards"]["count"] = len(assignments)
    manifest = dict(schema_version="1.0.0", marker=MARKER, source_version=MARKER, research_only=True,
        research_tier="G3", release_ready=False, release_policy="restricted", outputs=outputs,
        source=source, baseline=baseline, blocked_inventory=inventory, code_bindings=code, cache=cache,
        quotas=targets, selection_seed_sha256=old._sha(seed),
        selection="central_target_disease_workup_rank_then_seeded_global_capacitated_matching",
        maximum_summary_chars=MAX_SUMMARY_CHARS, public_fields=["summary", "organ", "task_type", "primitive", "focus"],
        summary_scope="complete_parser_normalized_patient_summary_never_truncated",
        files_mode="0600", directory_mode="0700", parent=parent)
    old._write(output / "manifest.json", manifest)
    return coverage


@_guard
def build_source_reservoir(raw, baseline, output, quotas=None, multiplier=2, seed=MARKER, *, root=None,
                           expected_raw_sha256=RAW_SHA256, expected_records=RAW_RECORDS,
                           expected_raw_bytes=RAW_BYTES, expected_baseline_sha256=BASELINE_SHA256,
                           expected_baseline_count=BASELINE_COUNT):
    raw, baseline = old._path(raw), old._path(baseline)
    root = old._path(root) if root is not None else baseline.parent.parent
    targets = default_quotas(multiplier) if quotas is None else _quotas(quotas)
    # Validate before claiming output. Generic helper gets the NEW legitimate pin.
    old._baseline(baseline, expected_baseline_sha256, expected_baseline_count)
    output = _new_output(output, root)
    baseline_info = _baseline_snapshot(baseline, output, expected_baseline_sha256, expected_baseline_count)
    inventory = _snapshot_history(root, output)
    code = _snapshot_code(output)
    blocked = {k: set(inventory[k]) for k in KEYS}
    counts, rows = Counter(), []
    raw_before = old._stamp(raw)
    if raw_before[2] != expected_raw_bytes:
        _fail("raw_bytes_pin")
    # This reusable cache captures all fresh parsed <=6000 records, not a prefix
    # or only the selected cards. It is unpublished until the full stream hash seals.
    with raw.open("rb") as stream, old.diagnosis._new_file(output / "fresh_records.jsonl") as cache_stream:
        reader = old.diagnosis._HashingText(stream)
        for index, record in enumerate(old.diagnosis._stream_array(reader)):
            counts["raw_records"] += 1
            try:
                candidate = old.parse_pmc_candidate(record, source_index=index, require_organ_match=False)
            except ValueError:
                counts["parser_privacy_failed"] += 1
                continue
            if candidate is None:
                counts["no_summary"] += 1
                continue
            counts["parsed_summaries"] += 1
            rid, cid, pid = old.diagnosis.source_identity(candidate)
            if rid in blocked["records"] or cid in blocked["source_clusters"] or pid in blocked["public_clusters"]:
                blocked["content_hashes"].add(candidate.content_sha256)
                counts["historical_identity_blocked"] += 1
                continue
            if candidate.content_sha256 in blocked["content_hashes"]:
                counts["historical_content_blocked"] += 1
                continue
            if len(candidate.text) > MAX_SUMMARY_CHARS:
                counts["full_summary_over_6000_skipped"] += 1
                continue
            row = _record(candidate)
            rows.append(row)
            cache_stream.write(old._canonical(row) + b"\n")
        cache_stream.flush()
        os.fsync(cache_stream.fileno())
        source_hash, raw_bytes = reader.digest.hexdigest(), reader.bytes
    if old._stamp(raw) != raw_before:
        _fail("raw_changed_during_scan")
    if counts["raw_records"] != expected_records or raw_bytes != expected_raw_bytes:
        _fail("incomplete_raw_scan")
    if source_hash != expected_raw_sha256:
        _fail("raw_sha256_pin")
    # Verify that the running helper implementations still match the frozen bytes.
    for binding in code:
        if old._file_sha(Path(binding["origin_path"])) != binding["sha256"]:
            _fail("code_changed_during_scan")
    inventory.update(old._seal_union(blocked))
    cache = {**old._binding(output / "fresh_records.jsonl"), "count": len(rows),
             "scope": "full_scan_fresh_parsed_records_before_final_retroactive_exclusion", "raw_reread_required": False}
    source = dict(path=str(raw), sha256=source_hash, records=expected_records, bytes=raw_bytes,
                  hash_status="computed_over_all_raw_bytes_in_same_single_stream_pass", preexisting_pin=True)
    return _finish(output, rows, targets, seed, inventory, source, baseline_info, code, counts, cache)


@_guard
def load_source_reservoir(path):
    """Validate frozen snapshots and cache; never hash live ledgers or reread raw."""
    path = old._path(path)
    old._owner(path, True)
    old._owner(path / "manifest.json")
    manifest = json.loads((path / "manifest.json").read_bytes())
    if any(manifest.get(k) != v for k, v in dict(marker=MARKER, source_version=MARKER,
            schema_version="1.0.0", research_only=True, release_ready=False, release_policy="restricted").items()):
        _fail("invalid_manifest")
    for role, filename in (("cards", "source_cards.jsonl"), ("coverage", "coverage.json"), ("reserved", "reserved_identities.jsonl")):
        b = manifest["outputs"][role]
        if b["filename"] != filename:
            _fail("output_filename")
        old._unchanged([{**b, "path": str(path / filename)}])
    inventory = manifest["blocked_inventory"]
    if any(inventory.get(k) != v for k, v in old._seal_union(inventory).items()):
        _fail("invalid_blocked_union")
    old._unchanged(inventory["bindings"] + manifest["baseline"]["bindings"] + manifest["code_bindings"] + [manifest["cache"]])
    if manifest.get("parent"):
        old._unchanged(manifest["parent"]["bindings"])
    blocked = {k: set(inventory[k]) for k in KEYS}
    reserved_rows = list(old._rows(path / "reserved_identities.jsonl"))
    if len(reserved_rows) != 1:
        _fail("invalid_reservations")
    reserved = reserved_rows[0]
    if any(reserved.get(k) != v for k, v in old._seal_union(reserved).items()):
        _fail("invalid_reservations")
    reserve_sets = {k: set(reserved[k]) for k in KEYS}
    cards, seen, actual = list(old._rows(path / "source_cards.jsonl")), defaultdict(set), Counter()
    for card in cards:
        if (card["source_version"] != MARKER or card["schema_version"] != "1.0.0"
                or card["card_id"] != source_card_id(card) or not old._HEX.fullmatch(card["card_id"])
                or card["preference"] != {"focus": FOCUSES[card["task_type"]], "not_a_label": True}
                or not old._fresh(card, blocked) or old._sha(card["summary"]) != card["content_sha256"]
                or old.normalize_paragraphs(card["summary"])[0] != card["summary"]
                or not old._CANONICAL_ID.fullmatch(card["source_key"])
                or type(card["source_index"]) is not int or not 0 <= card["source_index"] < manifest["source"]["records"]):
            _fail("invalid_source_card")
        title = card["locator"].get("article_title_sha256")
        if title is not None and (not isinstance(title, str) or not old._HEX.fullmatch(title)):
            _fail("invalid_title_hash")
        cluster = old._sha(title or card["content_sha256"])
        if card["source_cluster_id"] != "sha256:" + cluster or card["public_cluster_id"] != "pmc-cluster-" + cluster[:40]:
            _fail("cluster_binding")
        for field, key in IDENTITIES:
            if card[field] in seen[field] or card[field] not in reserve_sets[key]:
                _fail("duplicate_or_unreserved_source")
            seen[field].add(card[field])
        outbound_source_card(card)
        actual[tuple(card[k] for k in ("organ", "task_type", "primitive"))] += 1
    coverage = json.loads((path / "coverage.json").read_bytes())
    targets = _quotas(manifest["quotas"])
    if len(cards) != manifest["outputs"]["cards"]["count"] or len(cards) != coverage["selected_source_cards"]:
        _fail("source_card_count")
    if [{k: row[k] for k in ("organ", "task_type", "primitive", "count")} for row in coverage["targets"]] != targets:
        _fail("coverage_targets")
    for row in coverage["targets"]:
        key = tuple(row[k] for k in ("organ", "task_type", "primitive"))
        if actual.pop(key, 0) != row["selected"] or row["selected"] + row["missing"] != row["count"] or row["missing"] < 0:
            _fail("coverage_binding")
    if actual or sum(r["missing"] for r in coverage["targets"]) != coverage["missing_source_cards"]:
        _fail("coverage_binding")
    return manifest, cards


load = load_source_reservoir
load_diagnostic_sources = load_source_reservoir


def adaptive_quotas(yields):
    """Additional source demand from cumulative accepted/attempted question counts.

    Unattempted/reserved cards are excluded, never silently reused. Zero measured
    yield conservatively requests 20x remaining demand; shortages remain explicit.
    """
    goals = default_quotas(1)
    observed = {}
    for row in yields:
        if set(row) != {"organ", "task_type", "primitive", "attempted", "accepted"}:
            _fail("invalid_yield")
        key = tuple(row[k] for k in ("organ", "task_type", "primitive"))
        a, n = row["accepted"], row["attempted"]
        if key in observed or type(a) is not int or type(n) is not int or not 0 <= a <= n:
            _fail("invalid_yield")
        observed[key] = (a, n)
    result = []
    for goal in goals:
        key = tuple(goal[k] for k in ("organ", "task_type", "primitive"))
        accepted, attempted = observed.pop(key, (0, 0))
        remaining = max(0, goal["count"] - accepted)
        if remaining:
            rate = max(0.05, accepted / attempted) if attempted else 0.5
            result.append({**goal, "count": math.ceil(remaining / rate)})
    if observed:
        _fail("invalid_yield_target")
    return _quotas(result) if result else []


@_guard
def refill_source_reservoir(parent, output, yields_path, *, root=None, seed=MARKER):
    parent = old._path(parent)
    manifest, _ = load(parent)
    root = old._path(root) if root is not None else parent.parent.parent
    yields_path = old._path(yields_path)
    old._owner(yields_path)
    yields = json.loads(yields_path.read_bytes())
    targets = adaptive_quotas(yields)
    if not targets:
        _fail("accepted_targets_already_met")
    output = _new_output(output, root)
    yield_binding = _copy(yields_path, output / "snapshots" / "yield.json")
    inventory = _snapshot_history(root, output)
    union = {k: set(inventory[k]) | set(manifest["blocked_inventory"][k]) for k in KEYS}
    inventory.update(old._seal_union(union))
    code = _snapshot_code(output)
    parent_bindings = [_copy(parent / name, output / "snapshots" / "parent" / name)
                       for name in ("manifest.json", "coverage.json", "source_cards.jsonl", "reserved_identities.jsonl")]
    parent_info = {"path": str(parent), "bindings": parent_bindings + [yield_binding], "raw_reread": False}
    rows = list(old._rows(Path(manifest["cache"]["path"])))
    return _finish(output, rows, targets, seed, inventory, manifest["source"], manifest["baseline"],
                   code, Counter(raw_records=0, cached_records=len(rows)), manifest["cache"], parent_info)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline G3 research diagnostic/multiselect source retrieval; no APIs")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--refill-parent", type=Path)
    parser.add_argument("--yields-json", type=Path)
    parser.add_argument("--seed", default=MARKER)
    args = parser.parse_args(argv)
    try:
        if args.refill_parent:
            coverage = refill_source_reservoir(args.refill_parent, args.output, args.yields_json, root=args.root, seed=args.seed)
        else:
            coverage = build_source_reservoir(args.raw, args.baseline, args.output, root=args.root, seed=args.seed)
        print(json.dumps({k: coverage[k] for k in ("counts", "requested_source_cards", "selected_source_cards", "missing_source_cards", "complete_requested_coverage")}, sort_keys=True))
        return 0
    except DiagnosticSourcesError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    except Exception:
        print(json.dumps({"error": "diagnostic_sources.unexpected_failure"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
