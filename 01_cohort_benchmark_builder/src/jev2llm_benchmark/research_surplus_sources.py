"""Offline raw-unused PMC source retrieval, NOT gold generation or clinical judgment.

build_source_reservoir(raw, baseline, output, quotasdict=None, multiplier=4, seed=...)
uses the existing PmcCandidate parser/identity. Explicit quotas are source counts,
keyed by (organ, task_type, primitive, desired_semantic), or {"targets": [rows]}.
They are not multiplied again. Default quotas include 4x each minimum-50 deficit
and 704 minority-repair sources. A preference is never a correctness label.

Private manifest.json binds source_cards.jsonl, coverage.json, baseline, code,
and the complete historical exclusion union. No API/network client is imported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping

from .privacy import scan_record
from .schemas import OrganSystem, Primitive, TaskType

_PMC_EXCLUDED_MSG = "PMC-Patients source is excluded from the public MIMIC-only MedDM-Bench release."
ORGAN_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {o.value: () for o in OrganSystem}
TASK_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {}


def _pmc_excluded(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(_PMC_EXCLUDED_MSG)


diagnosis: Any = None
PmcCandidate = Any
matched_labels = _pmc_excluded
normalize_paragraphs = _pmc_excluded
parse_pmc_candidate = _pmc_excluded

MARKER = "research-surplus-source-reservoir-v1"
BASELINE_SHA256 = "66158bf13e0fdaf3a058a0c20198e8513ae880e1932d307a68406cc8bcf34904"
RAW_SHA256 = "7bf27ed02dbadd5501f9c89b1d31d8c07d3559cd9b30c6f0b1a84734125ed593"
RAW_RECORDS = 250294
MAX_SUMMARY_CHARS = 6000
CELLS = tuple((o.value, t.value) for o in OrganSystem for t in TaskType)
SEMANTICS = {
    "concrete_four_diagnosis_choice": "Four distinct concrete diagnoses; determine the supported disease from the complete summary, not yes/no confirmation.",
    "explicit_diagnosis_exclusion": "Prefer explicit diagnosis exclusion material; absence of mention is not exclusion.",
    "recurrence_positive": "Prefer documented recurrence or relapse; a recurrence word, negation, or follow-up alone is not positive evidence.",
    "treatment_not_performed": "Prefer explicit non-performance, withholding or declined treatment; determine actual treatment status in full context.",
    "medication_not_administered": "Prefer explicitly withheld, discontinued or not administered medication; do not infer non-administration from absent mention.",
    "documented_risk_factor": "Prefer documented risk-factor or screening material; determine its meaning in full context.",
    "documented_complication": "Prefer documented complication material; determine presence or absence in full context.",
    "full_context_judgment": "Use the complete summary; retrieval does not supply a gold answer.",
}
_NEGATIVE = re.compile(r"\b(?:no|not|never|without|negative|excluded|ruled out|withheld|withdrawn|discontinued|declined|refused|contraindicat\w*)\b", re.I)
_RECURRENCE = re.compile(r"\b(?:recurr\w*|relaps\w*|readmi\w*|progression|residual disease)\b", re.I)
_HEX = re.compile(r"[0-9a-f]{64}")
_CANONICAL_ID = re.compile(r"sha256:[0-9a-f]{64}")
_PUBLIC_ID = re.compile(r"pmc-cluster-[0-9a-f]{40}")
_TARGET_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {o.value: () for o in OrganSystem}
_UNION_KEYS = ("records", "source_clusters", "public_clusters", "content_hashes")


class SourceReservoirError(ValueError):
    """Constant failure codes only; never echo a source or a credential."""


def _fail(code: str) -> None:
    raise SourceReservoirError("source_reservoir." + code)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _path(value: str | Path) -> Path:
    path = Path(os.path.abspath(value))
    if any(p.is_symlink() for p in (path, *path.parents)):
        _fail("symlink_path")
    return path


def _owner(path: Path, directory: bool = False) -> None:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or stat.S_IMODE(info.st_mode) != (0o700 if directory else 0o600) or info.st_uid != os.getuid():
        _fail("unsafe_private_path")


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _binding(path: Path) -> dict[str, Any]:
    path = _path(path)
    _owner(path)
    before = _stamp(path)
    digest = _file_sha(path)
    if before != _stamp(path):
        _fail("metadata_changed")
    return {"path": str(path), "sha256": digest, "bytes": before[2]}


def _unchanged(bindings: list[dict[str, Any]]) -> None:
    for binding in bindings:
        path = _path(binding["path"])
        _owner(path)
        if path.stat().st_size != binding["bytes"] or _file_sha(path) != binding["sha256"]:
            _fail("input_binding_changed")


def _rows(path: Path):
    with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    _fail("invalid_metadata_row")
                yield row


def _write(path: Path, value: Any) -> None:
    with diagnosis._new_file(path) as stream:
        stream.write(_canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _metadata_files(root: Path) -> list[tuple[str, Path]]:
    """Bounded known layout enumeration, never a recursive raw-data sweep."""
    found: set[tuple[str, Path]] = set()
    for area in ("staging", "private"):
        parent = root / area
        if not parent.exists():
            continue
        for directory in sorted(parent.iterdir()):
            if not directory.is_dir() or directory.is_symlink():
                continue
            # Pure MIMIC bundles cannot supply a historical PMC source identity.
            if directory.name.startswith(("mimic-", "smoke-mimic")):
                continue
            private = [directory / ("private_provenance.jsonl" + ext) for ext in ("", ".gz")]
            sources = [directory / "source_bindings.jsonl"]
            if not any(p.exists() for p in (*private, *sources)):
                continue
            for role, names in (("private", private), ("sources", sources),
                                ("items", [directory / ("items.jsonl" + ext) for ext in ("", ".gz")]),
                                ("manifest", [directory / n for n in ("manifest.json", "assembly_manifest.json", "run_manifest.json")])):
                found.update((role, p) for p in names if p.exists())
    releases = root / "releases"
    if releases.exists():
        for directory in sorted(releases.iterdir()):
            if not directory.is_dir() or directory.is_symlink():
                continue
            for role, subdir, pattern in (("private", "private", "private-*.jsonl*"),
                                          ("items", "items", "items-*.jsonl*")):
                found.update((role, p) for p in (directory / subdir).glob(pattern) if p.is_file())
            manifest = directory / "release_manifest.json"
            if manifest.exists():
                found.add(("manifest", manifest))
    return sorted(found, key=lambda value: str(value[1]))


def blocked_inventory(root: str | Path) -> dict[str, Any]:
    """All prior PMC use, including discarded/pending cohorts, not 'bad cases'.

    Count actual canonical identities dynamically. Legacy incompatible identities
    are also covered by provenance content hashes, normalized item passages, title
    hashes when present, and every initial diagnosis source-binding summary hash.
    """
    root = _path(root)
    union: dict[str, set[str]] = {key: set() for key in _UNION_KEYS}
    bindings = []
    legacy = 0
    files = _metadata_files(root)
    for role, path in files:
        bindings.append({**_binding(path), "role": role})
        if role == "manifest":
            continue
        for row in _rows(path):
            if role == "items":
                if row.get("metadata", {}).get("source_family") != "pmc_patients":
                    continue
                public = row.get("metadata", {}).get("cluster_id", "")
                if isinstance(public, str) and _PUBLIC_ID.fullmatch(public):
                    union["public_clusters"].add(public)
                state = row.get("state", {})
                for key in ("passage", "summary", "patient_summary", "text"):
                    text = state.get(key)
                    if isinstance(text, str) and text:
                        union["content_hashes"].add(_sha(normalize_paragraphs(text)[0]))
                continue
            if role == "private" and row.get("source_family") != "pmc_patients":
                continue
            for field, dest, pattern in (("source_record_id", "records", _CANONICAL_ID),
                                          ("source_cluster_id", "source_clusters", _CANONICAL_ID),
                                          ("public_cluster_id", "public_clusters", _PUBLIC_ID)):
                value = row.get(field, "")
                if isinstance(value, str) and pattern.fullmatch(value):
                    union[dest].add(value)
                elif value:
                    legacy += 1
            title = row.get("article_title_sha256", row.get("locator", {}).get("article_title_sha256"))
            if isinstance(title, str) and _HEX.fullmatch(title):
                cluster = _sha(title)
                union["source_clusters"].add("sha256:" + cluster)
                union["public_clusters"].add("pmc-cluster-" + cluster[:40])
            for field in ("content_sha256", "summary_sha256"):
                value = row.get(field)
                if isinstance(value, str) and _HEX.fullmatch(value):
                    union["content_hashes"].add(value)
            cid = row.get("source_cluster_id", "")
            if isinstance(cid, str) and _CANONICAL_ID.fullmatch(cid):
                union["public_clusters"].add("pmc-cluster-" + cid[7:47])
    return {**_seal_union(union), "bindings": bindings,
            "metadata_file_count": len(files), "legacy_noncanonical_key_occurrences": legacy,
            "interpretation": "Previously used sources, including discarded or pending cohorts; not a judgment that prior cases are bad."}


def _seal_union(union: Mapping[str, Any]) -> dict[str, Any]:
    values = {key: sorted(union[key]) for key in _UNION_KEYS}
    return {**values, "record_count": len(values["records"]),
            "source_cluster_count": len(values["source_clusters"]),
            "public_cluster_count": len(values["public_clusters"]),
            "content_hash_count": len(values["content_hashes"]),
            "union_sha256": hashlib.sha256(_canonical(values)).hexdigest()}


def _baseline(path: Path, pin: str, expected_count: int) -> tuple[Counter, list[dict[str, Any]]]:
    _owner(path, True)
    manifest_path = path / "assembly_manifest.json"
    binding = _binding(manifest_path)
    if binding["sha256"] != pin:
        _fail("baseline_manifest_pin")
    manifest = json.loads(manifest_path.read_bytes())
    bindings = [binding]
    item_path = None
    for role in ("items", "gold", "private", "coverage"):
        entry = manifest.get("outputs", {}).get(role)
        if not isinstance(entry, dict):
            _fail("baseline_outputs")
        allowed = {"items": {"items.jsonl", "items.jsonl.gz"}, "gold": {"gold.jsonl", "gold.jsonl.gz"},
                   "private": {"private_provenance.jsonl", "private_provenance.jsonl.gz"}, "coverage": {"coverage.json"}}
        if entry.get("filename") not in allowed[role]:
            _fail("baseline_filename")
        source = path / entry["filename"]
        bound = _binding(source)
        if bound["sha256"] != entry.get("sha256"):
            _fail("baseline_output_pin")
        bindings.append(bound)
        if role == "items":
            item_path = source
    counts: Counter = Counter()
    ids = set()
    for row in _rows(item_path):
        cell = row["organ"], row["task_type"]
        if cell not in CELLS or row["item_id"] in ids:
            _fail("baseline_population")
        ids.add(row["item_id"])
        counts[cell] += 1
    claimed = {(r["organ"], r["task_type"]): r["count"] for r in manifest.get("coverage", {}).get("cells", [])}
    if (len(ids) != expected_count or manifest.get("coverage", {}).get("selected_count") != expected_count
            or any(counts[c] != claimed.get(c, 0) for c in CELLS) or any(n > 150 for n in counts.values())):
        _fail("baseline_population")
    return counts, bindings


def default_quotas(counts: Mapping[tuple[str, str], int], multiplier: int = 4) -> list[dict[str, Any]]:
    """Source retrieval quotas; the downstream benchmark min/max remains 50/150."""
    if type(multiplier) is not int or multiplier < 1:
        _fail("invalid_multiplier")
    targets = []

    def add(o: str, t: str, p: str, semantic: str, n: int, purpose: str) -> None:
        if n:
            targets.append({"organ": o, "task_type": t, "primitive": p,
                            "desired_semantic": semantic, "count": n, "purpose": purpose})

    for organ, task in CELLS:
        n = multiplier * max(0, 50 - counts.get((organ, task), 0))
        smaller = n // (10 if task == "diagnosis" else 4)
        for primitive, number in (("choice", n - 2 * smaller), ("noul", smaller), ("score", smaller)):
            semantic = ("concrete_four_diagnosis_choice" if primitive == "choice" else "explicit_diagnosis_exclusion") if task == "diagnosis" else {
                "follow_up_recurrence": "recurrence_positive", "treatment_procedure": "treatment_not_performed",
                "screening_risk": "documented_risk_factor", "adverse_event_complication": "documented_complication",
            }.get(task, "full_context_judgment")
            add(organ, task, primitive, semantic, number, "deficit")
    for organ in OrganSystem:
        for primitive in ("noul", "score"):
            add(organ.value, "medication", primitive, "medication_not_administered", 10, "repair")
            add(organ.value, "treatment_procedure", primitive, "treatment_not_performed",
                36 if organ.value == "pancreatic" else 4, "repair")
        for primitive in Primitive:
            add(organ.value, "follow_up_recurrence", primitive.value, "recurrence_positive", 4, "repair")
    return targets


def _quotas(value: Mapping | None, counts: Counter, multiplier: int) -> list[dict[str, Any]]:
    if value is None:
        rows = default_quotas(counts, multiplier)
    elif "targets" in value:
        rows = [dict(row) for row in value["targets"]]
    else:
        rows = []
        for key, number in value.items():
            if not isinstance(key, tuple) or len(key) != 4:
                _fail("invalid_quota_key")
            rows.append(dict(zip(("organ", "task_type", "primitive", "desired_semantic"), key), count=number, purpose="custom"))
    seen = set()
    for row in rows:
        row.setdefault("purpose", "custom")
        if (set(row) != {"organ", "task_type", "primitive", "desired_semantic", "count", "purpose"}
                or (row["organ"], row["task_type"]) not in CELLS or row["primitive"] not in {p.value for p in Primitive}
                or row["desired_semantic"] not in SEMANTICS or row["purpose"] not in {"deficit", "repair", "custom"}
                or type(row["count"]) is not int or row["count"] < 1):
            _fail("invalid_quota")
        key = tuple(row[k] for k in ("organ", "task_type", "primitive", "desired_semantic", "purpose"))
        if key in seen:
            _fail("duplicate_quota")
        seen.add(key)
    if not rows:
        _fail("empty_quotas")
    return sorted(rows, key=lambda r: (r["organ"], r["task_type"], r["primitive"], r["desired_semantic"], r["purpose"]))


def _semantic_match(row: dict[str, Any], target: dict[str, Any]) -> bool:
    semantic = target["desired_semantic"]
    if semantic == "recurrence_positive":
        return row["recurrence_word"]
    if semantic in {"explicit_diagnosis_exclusion", "treatment_not_performed", "medication_not_administered"}:
        return row["negative_word"]
    return target["task_type"] in row["tasks"]


def _record(candidate: PmcCandidate) -> dict[str, Any]:
    rid, cid, pid = diagnosis.source_identity(candidate)
    organs = sorted(set(matched_labels(candidate.text, ORGAN_PATTERNS)) |
                    set(matched_labels(candidate.text, _TARGET_PATTERNS)))
    return {"source_key": rid, "source_cluster_id": cid, "public_cluster_id": pid,
            "content_sha256": candidate.content_sha256, "summary": candidate.text,
            "source_index": candidate.source_index,
            "locator": {"article_title_sha256": candidate.article_title_sha256,
                        "normalization": "pmc.parser.parse_pmc_candidate",
                        "summary_scope": "complete_patient_summary"},
            "organs": organs, "tasks": matched_labels(candidate.text, TASK_PATTERNS),
            "negative_word": bool(_NEGATIVE.search(candidate.text)),
            "recurrence_word": bool(_RECURRENCE.search(candidate.text))}


def _fresh(row: dict[str, Any], blocked: Mapping[str, set[str]]) -> bool:
    return all(row[field] not in blocked[key] for field, key in (
        ("source_key", "records"), ("source_cluster_id", "source_clusters"),
        ("public_cluster_id", "public_clusters"), ("content_sha256", "content_hashes")))


def _assign(rows: list[dict[str, Any]], targets: list[dict[str, Any]], seed: str):
    """Seeded maximum-cardinality capacitated matching, one connected source group.

    Unions record/title/content collisions before allocation. Scarcest organs and
    high-capacity targets go first; lexical scores rank, never forbid, an edge.
    Augmenting paths repair greedy conflicts without inventing unavailable rows.
    """
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    keys = {}
    for i, row in enumerate(rows):
        for field in ("source_key", "source_cluster_id", "public_cluster_id", "content_sha256"):
            key = field, row[field]
            if key in keys:
                a, b = root(i), root(keys[key])
                if a != b:
                    parents[max(a, b)] = min(a, b)
            else:
                keys[key] = i
    groups = [root(i) for i in range(len(rows))]
    ranks = [_sha(seed + "\0" + row["source_key"] + "\0" + row["source_cluster_id"] + "\0" + row["content_sha256"]) for row in rows]
    by_organ = defaultdict(list)
    for i, row in enumerate(rows):
        for organ in row["organs"]:
            by_organ[organ].append(i)
    edges = []
    best_records = []
    availability = []
    for target in targets:
        choices = sorted(by_organ[target["organ"]], key=lambda i: (
            -int(target["task_type"] in rows[i]["tasks"]) - 2 * int(_semantic_match(rows[i], target)), ranks[i]))
        best = {}
        for i in choices:
            best.setdefault(groups[i], i)
        best_records.append(best)
        edges.append(list(best))
        availability.append({"eligible_unique_groups": len(best),
                             "lexical_task_groups": len({groups[i] for i in choices if target["task_type"] in rows[i]["tasks"]}),
                             "lexical_semantic_groups": len({groups[i] for i in choices if _semantic_match(rows[i], target)})})
    demand = Counter()
    for t in targets:
        demand[t["organ"]] += t["count"]
    task_priority = {name: i for i, name in enumerate(("medication", "follow_up_recurrence", "treatment_procedure", "screening_risk", "adverse_event_complication", "diagnosis"))}
    order = sorted(range(len(targets)), key=lambda j: (
        availability[j]["eligible_unique_groups"] / demand[targets[j]["organ"]],
        -targets[j]["count"], task_priority.get(targets[j]["task_type"], 99), j))
    owner: dict[int, int] = {}
    selected: dict[int, set[int]] = defaultdict(set)
    cursors = Counter()

    def place(start: int) -> bool:
        # A free edge wins before any displacement, retaining lexical preferences.
        while cursors[start] < len(edges[start]):
            group = edges[start][cursors[start]]
            cursors[start] += 1
            if group not in owner:
                owner[group] = start
                selected[start].add(group)
                return True
        queue = deque([start])
        previous = {start: None}
        while queue:
            current = queue.popleft()
            for group in edges[current]:
                old = owner.get(group)
                if old is None:
                    while True:
                        owner[group] = current
                        selected[current].add(group)
                        link = previous[current]
                        if link is None:
                            return True
                        selected[current].remove(link[1])
                        current, group = link
                if old != current and old not in previous:
                    previous[old] = (current, group)
                    queue.append(old)
        return False

    for j in order:
        for _ in range(targets[j]["count"]):
            if not place(j):
                break
    assignments = []
    for j, target in enumerate(targets):
        for group in sorted(selected[j], key=lambda g: ranks[best_records[j][g]]):
            assignments.append((j, rows[best_records[j][group]]))
        availability[j].update(selected=len(selected[j]), missing=max(0, target["count"] - len(selected[j])))
    return assignments, availability, len(set(groups))


def source_card_id(card: Mapping[str, Any]) -> str:
    """Stable private SHA64 of schema, canonical source key and assignment focus."""
    identity = {key: card[key] for key in (
        "schema_version", "source_key", "organ", "task_type", "primitive", "preference")}
    return hashlib.sha256(_canonical(identity)).hexdigest()


def outbound_source_card(card: Mapping[str, Any]) -> dict[str, Any]:
    """Allowlist only full context and requested focus; not even card_id leaves."""
    result = {key: card[key] for key in ("organ", "task_type", "primitive", "summary")}
    result["desired_semantic"] = card["preference"]["desired_semantic"]
    if (not isinstance(result["summary"], str) or not 1 <= len(result["summary"]) <= MAX_SUMMARY_CHARS
            or scan_record(result)):
        _fail("unsafe_outbound_card")
    return result


def build_source_reservoir(raw: str | Path, baseline: str | Path, output: str | Path,
                           quotasdict: Mapping | None = None, multiplier: int = 4,
                           seed: str = "research-surplus-sources-v1", *,
                           root: str | Path | None = None,
                           expected_raw_sha256: str = RAW_SHA256, expected_records: int = RAW_RECORDS,
                           expected_baseline_sha256: str = BASELINE_SHA256,
                           expected_baseline_count: int = 10035) -> dict[str, Any]:
    """Stream raw bytes once, seal new 0700/0600 outputs, return counts only.

    Explicit pin/count overrides are for synthetic fixtures. Incomplete retrieval
    is sealed with missing coverage reported honestly, not an artificial failure.
    No benchmark/gold rows are created, old bundles never change, no API is called.
    """
    try:
        return _build(raw, baseline, output, quotasdict, multiplier, seed, root,
                      expected_raw_sha256, expected_records, expected_baseline_sha256, expected_baseline_count)
    except SourceReservoirError:
        raise
    except Exception:
        _fail("invalid_or_unsafe_input")


def _build(raw, baseline, output, quotasdict, multiplier, seed, root_dir,
           expected_raw_sha256, expected_records, expected_baseline_sha256, expected_baseline_count):
    raw, baseline, output = _path(raw), _path(baseline), _path(output)
    root_dir = _path(root_dir) if root_dir is not None else baseline.parent.parent
    if (type(multiplier) is not int or multiplier < 1 or not isinstance(seed, str) or not 1 <= len(seed) <= 200
            or not _HEX.fullmatch(expected_raw_sha256) or not _HEX.fullmatch(expected_baseline_sha256)):
        _fail("invalid_arguments")
    if output.parent != root_dir / "staging" or output.exists() or not output.name.startswith("research-surplus-"):
        _fail("unsafe_or_existing_output")
    _owner(output.parent, True)
    baseline_counts, baseline_bindings = _baseline(baseline, expected_baseline_sha256, expected_baseline_count)
    targets = _quotas(quotasdict, baseline_counts, multiplier)
    inventory = blocked_inventory(root_dir)
    blocked = {key: set(inventory[key]) for key in _UNION_KEYS}
    metadata_before = _metadata_files(root_dir)
    code_paths = [Path(__file__), Path(diagnosis.__file__), Path(__file__).parent / "privacy.py",
                  Path(__file__).parent / "pmc" / "parser.py", Path(__file__).parent / "pmc" / "matching.py"]
    code_bindings = [{"path": str(p), "sha256": _file_sha(p)} for p in code_paths]
    counts = Counter()
    rows = []
    raw_before = _stamp(raw)
    with raw.open("rb") as stream:
        reader = diagnosis._HashingText(stream)
        for index, record in enumerate(diagnosis._stream_array(reader)):
            counts["raw_records"] += 1
            try:
                candidate = parse_pmc_candidate(record, source_index=index, require_organ_match=False)
            except ValueError:
                counts["parser_privacy_failed"] += 1
                continue
            if candidate is None:
                counts["no_summary"] += 1
                continue
            counts["parsed_summaries"] += 1
            rid, cid, pid = diagnosis.source_identity(candidate)
            if (rid in blocked["records"] or cid in blocked["source_clusters"] or pid in blocked["public_clusters"]):
                # Includes the INITIAL scan's full-summary hashes, not just its
                # reviewed subset. Extend with full summaries of all old sources.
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
            if not row["organs"]:
                counts["no_lexical_organ"] += 1
                continue
            rows.append(row)
        source_hash = reader.digest.hexdigest()
        raw_bytes = reader.bytes
    if raw_before != _stamp(raw):
        _fail("raw_changed_during_scan")
    if raw_bytes != raw_before[2] or counts["raw_records"] != expected_records:
        _fail("incomplete_raw_scan")
    if source_hash != expected_raw_sha256:
        _fail("raw_sha256_pin")
    # Retroactive exclusion matters when a fresh-looking duplicate preceded an
    # old record whose full summary was only encountered later in this ONE scan.
    fresh = [row for row in rows if _fresh(row, blocked)]
    counts["late_historical_content_blocked"] = len(rows) - len(fresh)
    counts["fresh_eligible_records"] = len(fresh)
    rows = fresh
    assignments, availability, groups = _assign(rows, targets, seed)
    counts["fresh_unique_groups"] = groups
    counts["selected_source_cards"] = len(assignments)
    sealed = _seal_union(blocked)
    inventory.update(sealed)
    inventory["raw_scan_enriched_full_summary_hashes"] = True
    deficits = [{"organ": o, "task_type": t, "baseline_count": baseline_counts[(o, t)],
                 "minimum": 50, "maximum": 150, "deficit": max(0, 50 - baseline_counts[(o, t)])} for o, t in CELLS]
    by_task = Counter()
    for row in deficits:
        by_task[row["task_type"]] += row["deficit"]
    details = [{**target, **available} for target, available in zip(targets, availability)]
    coverage = {"marker": MARKER, "research_only": True, "release_ready": False,
                "counts": dict(sorted(counts.items())), "baseline_count": sum(baseline_counts.values()),
                "deficit_total": sum(by_task.values()), "deficit_cell_count": sum(row["deficit"] > 0 for row in deficits),
                "deficits_by_task": dict(sorted(by_task.items())), "baseline_cells": deficits,
                "requested_source_cards": sum(row["count"] for row in targets),
                "selected_source_cards": len(assignments), "missing_source_cards": sum(row["missing"] for row in availability),
                "complete_requested_coverage": all(row["missing"] == 0 for row in availability),
                "targets": details, "availability_unit": "Unique connected record/title/content groups per target; overlapping, not additive.",
                "limitations": ["Source retrieval preferences, not gold labels, clinical claims or independent-patient guarantees.",
                    "Full-summary GPT judgment and screening are still required; no API was called.",
                    "A lexical negation/recurrence hint never determines polarity, temporal scope or subject attribution.",
                    "Global dedup is conservative over transitive record/title/content collisions.",
                    "The 50/150 limits govern later benchmark assembly, not oversampled source quotas.",
                    "Existing parser privacy rules are used; automated pattern checks do not certify de-identification."]}
    _unchanged(baseline_bindings + inventory["bindings"])
    if _metadata_files(root_dir) != metadata_before:
        _fail("historical_inventory_changed")
    if any(_file_sha(Path(b["path"])) != b["sha256"] for b in code_bindings):
        _fail("code_changed_during_scan")
    # Claim only the NEW output; a failed raw pin never leaves publishable cards.
    output.mkdir(mode=0o700)
    _owner(output, True)
    with diagnosis._new_file(output / "source_cards.jsonl") as stream:
        for j, row in assignments:
            target = targets[j]
            card = {key: row[key] for key in ("source_key", "source_cluster_id", "public_cluster_id", "content_sha256", "summary", "source_index", "locator")}
            card.update(schema_version="1.0.0", source_version=MARKER,
                        organ=target["organ"], task_type=target["task_type"], primitive=target["primitive"],
                        preference={"purpose": target["purpose"], "desired_semantic": target["desired_semantic"],
                            "lexical_task_match": target["task_type"] in row["tasks"],
                            "lexical_semantic_match": _semantic_match(row, target),
                            "lexically_suggested_hint": SEMANTICS[target["desired_semantic"]], "not_a_label": True})
            card["card_id"] = source_card_id(card)
            outbound_source_card(card)
            stream.write(_canonical(card) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    _write(output / "coverage.json", coverage)
    manifest = {"schema_version": "1.0.0", "marker": MARKER, "source_version": MARKER,
                "research_only": True, "release_ready": False, "release_policy": "restricted",
                "outputs": {"cards": {"filename": "source_cards.jsonl", "sha256": _file_sha(output / "source_cards.jsonl"), "count": len(assignments)},
                            "coverage": {"filename": "coverage.json", "sha256": _file_sha(output / "coverage.json")}},
                "source": {"path": str(raw), "sha256": source_hash, "records": counts["raw_records"], "bytes": raw_bytes,
                           "hash_status": "computed_over_all_raw_bytes_in_same_single_stream_pass", "preexisting_pin": True},
                "baseline": {"path": str(baseline), "manifest_sha256": expected_baseline_sha256,
                             "count": sum(baseline_counts.values()), "bindings": baseline_bindings},
                "blocked_inventory": inventory, "code_bindings": code_bindings, "quotas": targets,
                "selection_seed_sha256": _sha(seed), "selection": "seeded_lexical_preference_then_global_capacitated_matching",
                "files_mode": "0600", "directory_mode": "0700", "maximum_summary_chars": MAX_SUMMARY_CHARS,
                "summary_scope": "complete_parser_normalized_patient_summary_never_truncated"}
    _write(output / "manifest.json", manifest)
    return coverage


def load_source_reservoir(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read-only pin/owner/binding/dedup validation; NEVER reread the raw file."""
    return _load_source_reservoir(path)


def _load_source_reservoir(path: str | Path, *, ordinal_bootstrap: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        path = _path(path)
        _owner(path, True)
        _owner(path / "manifest.json")
        manifest = json.loads((path / "manifest.json").read_bytes())
        if (manifest.get("marker") != MARKER or manifest.get("source_version") != MARKER
                or manifest.get("schema_version") != "1.0.0" or manifest.get("research_only") is not True
                or manifest.get("release_ready") is not False or manifest.get("release_policy") != "restricted"):
            _fail("invalid_manifest")
        for role, filename in (("cards", "source_cards.jsonl"), ("coverage", "coverage.json")):
            entry = manifest["outputs"][role]
            _owner(path / filename)
            if entry["filename"] != filename or _file_sha(path / filename) != entry["sha256"]:
                _fail("output_binding")
        inventory = manifest["blocked_inventory"]
        if any(inventory[key] != sorted(set(inventory[key])) for key in _UNION_KEYS):
            _fail("invalid_blocked_union")
        if any(inventory.get(k) != v for k, v in _seal_union(inventory).items()):
            _fail("invalid_blocked_union")
        _unchanged(inventory["bindings"] + manifest["baseline"]["bindings"])
        _unchanged(manifest.get("parent_reservoir", {}).get("bindings", []))
        for binding in manifest["code_bindings"]:
            bound_path = _path(binding["path"])
            # Only the pinned ordinal->stable migration may accept an older
            # version of THIS module. Parser/privacy/history still match exactly.
            if ordinal_bootstrap and bound_path == Path(__file__).absolute():
                continue
            if _file_sha(bound_path) != binding["sha256"]:
                _fail("code_binding")
        blocked = {key: set(inventory[key]) for key in _UNION_KEYS}
        seen = {key: set() for key in ("card_id", "source_key", "source_cluster_id", "public_cluster_id", "content_sha256")}
        cards = list(_rows(path / "source_cards.jsonl"))
        actual = Counter()
        for ordinal, card in enumerate(cards, 1):
            valid_id = (card.get("card_id") == f"card-{ordinal:06d}" if ordinal_bootstrap
                        else card.get("card_id") == source_card_id(card))
            if (not valid_id or card.get("source_version") != MARKER or card.get("schema_version") != "1.0.0"
                    or card["preference"].get("not_a_label") is not True or not _fresh(card, blocked)
                    or _sha(card["summary"]) != card["content_sha256"]
                    or normalize_paragraphs(card["summary"])[0] != card["summary"]
                    or not _CANONICAL_ID.fullmatch(card["source_key"])
                    or type(card["source_index"]) is not int or not 0 <= card["source_index"] < manifest["source"]["records"]):
                _fail("invalid_source_card")
            title = card["locator"].get("article_title_sha256")
            if title is not None and (not isinstance(title, str) or not _HEX.fullmatch(title)):
                _fail("invalid_title_hash")
            cluster = _sha(title or card["content_sha256"])
            if card["source_cluster_id"] != "sha256:" + cluster or card["public_cluster_id"] != "pmc-cluster-" + cluster[:40]:
                _fail("cluster_binding")
            for key, values in seen.items():
                if card[key] in values:
                    _fail("duplicate_source_card")
                values.add(card[key])
            outbound_source_card(card)
            actual[tuple(card[k] for k in ("organ", "task_type", "primitive")) +
                   (card["preference"]["desired_semantic"], card["preference"]["purpose"])] += 1
        coverage = json.loads((path / "coverage.json").read_bytes())
        if len(cards) != manifest["outputs"]["cards"]["count"] or len(cards) != coverage["selected_source_cards"]:
            _fail("source_card_count")
        target_keys = set()
        for row in coverage["targets"]:
            key = tuple(row[k] for k in ("organ", "task_type", "primitive", "desired_semantic", "purpose"))
            target_keys.add(key)
            if actual[key] != row["selected"] or row["missing"] != row["count"] - actual[key] or actual[key] > row["count"]:
                _fail("coverage_binding")
        if set(actual) - target_keys:
            _fail("unexpected_target")
        return manifest, cards
    except SourceReservoirError:
        raise
    except Exception:
        _fail("invalid_or_unsafe_pool")


def reseal_source_card_ids(parent: str | Path, output: str | Path, *,
                           expected_parent_manifest_sha256: str) -> dict[str, Any]:
    """Migrate a completed pinned ordinal bootstrap; NEVER open raw or resample.

    Only card_id changes. The original bundle is immutable; parent file SHA
    bindings retain its exact source-scan/code lineage in the new manifest.
    """
    try:
        parent, output = _path(parent), _path(output)
        if (output.parent != parent.parent or output.exists() or parent == output
                or not output.name.startswith("research-surplus-")
                or not _HEX.fullmatch(expected_parent_manifest_sha256)):
            _fail("unsafe_or_existing_output")
        _owner(parent.parent, True)
        names = ("manifest.json", "source_cards.jsonl", "coverage.json")
        bindings = [_binding(parent / name) for name in names]
        if bindings[0]["sha256"] != expected_parent_manifest_sha256:
            _fail("parent_manifest_pin")
        manifest, cards = _load_source_reservoir(parent, ordinal_bootstrap=True)
        coverage_bytes = (parent / "coverage.json").read_bytes()
        coverage = json.loads(coverage_bytes)
        for card in cards:
            card["card_id"] = source_card_id(card)
        _unchanged(bindings)
        output.mkdir(mode=0o700)
        _owner(output, True)
        with diagnosis._new_file(output / "source_cards.jsonl") as stream:
            for card in cards:
                stream.write(_canonical(card) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        with diagnosis._new_file(output / "coverage.json") as stream:
            stream.write(coverage_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        manifest["outputs"]["cards"]["sha256"] = _file_sha(output / "source_cards.jsonl")
        manifest["parent_reservoir"] = {
            "path": str(parent), "manifest_sha256": expected_parent_manifest_sha256,
            "bindings": bindings, "code_bindings": manifest["code_bindings"],
            "operation": "only_replace_ordinal_card_id_with_stable_schema_source_assignment_sha256",
            "raw_reread": False,
        }
        manifest["code_bindings"] = [
            {"path": binding["path"], "sha256": _file_sha(Path(binding["path"]))}
            for binding in manifest["code_bindings"]]
        manifest["card_id_contract"] = "sha256(canonical(schema_version,source_key,organ,task_type,primitive,preference))"
        _unchanged(bindings)
        _write(output / "manifest.json", manifest)
        load_source_reservoir(output)
        return {"marker": MARKER, "manifest_sha256": _file_sha(output / "manifest.json"),
                "cards_sha256": manifest["outputs"]["cards"]["sha256"],
                "selected_source_cards": len(cards), "missing_source_cards": coverage["missing_source_cards"],
                "raw_reread": False}
    except SourceReservoirError:
        raise
    except Exception:
        _fail("invalid_or_unsafe_reseal")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline private raw-unused PMC source reservoir; no API calls")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--quotas-json", type=Path)
    parser.add_argument("--seed", default="research-surplus-sources-v1")
    parser.add_argument("--multiplier", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        quotas = None
        if args.quotas_json is not None:
            _owner(_path(args.quotas_json))
            quotas = json.loads(args.quotas_json.read_bytes())
        coverage = build_source_reservoir(args.raw, args.baseline, args.output, quotas,
                                          args.multiplier, args.seed, root=args.root)
        print(json.dumps({k: coverage[k] for k in ("counts", "deficit_total", "deficit_cell_count", "deficits_by_task",
              "requested_source_cards", "selected_source_cards", "missing_source_cards", "complete_requested_coverage")}, sort_keys=True))
        return 0
    except SourceReservoirError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    except Exception:
        print(json.dumps({"error": "source_reservoir.unexpected_failure"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
