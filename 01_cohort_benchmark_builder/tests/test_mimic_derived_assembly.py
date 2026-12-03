"""Synthetic, restricted fixture coverage for derived blind candidate assembly."""

import hashlib
import json
import os
import stat
import sqlite3
import hmac

from jev2llm_benchmark.review.batch import _candidate, BatchFailure
from jev2llm_benchmark.review import safe_sample
from jev2llm_benchmark.mimic import derived_assembly as derived
from pathlib import Path

import pytest

from jev2llm_benchmark.io import iter_jsonl, sha256_file, write_jsonl_atomic
from jev2llm_benchmark.mimic.derived_assembly import derive_blind_candidate
from test_assembly import _record_set


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    staging = tmp_path / "staging"
    staging.mkdir(mode=0o700)
    parent = staging / "candidate-v2"
    parent.mkdir(mode=0o700)
    rows = [
        _record_set("pmc-keep-0001", source="pmc_patients"),
        _record_set("mimic-remove-0002", primitive="noul", generation_method="mimic_deterministic_v4_3"),
        _record_set("mimic-keep-0003", primitive="noul", generation_method="mimic_deterministic_v4_3"),
    ]
    rows[1][0]["task_type"] = "follow_up_recurrence"
    rows[1][0]["state"] = {"prediction_horizon_days": 30}
    rows[1][0]["metadata"]["tags"] = ["post_discharge", "observed_positive"]
    rows[1][1]["rule_id"] = "mimic.readmission.observed_positive_only"
    rows[1][2]["rule_id"] = "mimic.readmission.observed_positive_only"
    rows[1][2]["censoring"] = {"status": "observed_positive"}
    with _umask():
        for filename, part in (("items.jsonl.gz", 0), ("gold.jsonl.gz", 1), ("private_provenance.jsonl.gz", 2)):
            write_jsonl_atomic(parent / filename, (row[part] for row in rows))
        ids = sorted(row[0]["item_id"] for row in rows)
        (parent / "assembly_manifest.json").write_text(json.dumps({
            "release_policy": "restricted", "review_candidate_version": "2",
            "selection": {"selected": len(rows)},
            "selected_item_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        }))
    return parent, staging / "blind-derived"


class _umask:
    def __enter__(self):
        self.old = os.umask(0o077)

    def __exit__(self, *_):
        os.umask(self.old)


def test_derived_excludes_only_mimic_readmission_and_tracks_parent(tmp_path: Path):
    parent, output = _fixture(tmp_path)
    filenames = ("items.jsonl.gz", "gold.jsonl.gz", "private_provenance.jsonl.gz", "assembly_manifest.json")
    before = {name: sha256_file(parent / name) for name in filenames}
    result = derive_blind_candidate(parent, output)
    assert result["counts"] == {"parent": 3, "retained": 2, "excluded_mimic_readmission": 1, "excluded_by_horizon_days": {"30": 1}}
    assert result["parent"]["manifest_sha256"] == before["assembly_manifest.json"]
    assert result["parent"]["items_sha256"] == before["items.jsonl.gz"]
    assert {name: sha256_file(parent / name) for name in filenames} == before
    ids = []
    for role in ("items", "gold", "private_provenance"):
        rows = list(iter_jsonl(output / f"{role}.jsonl.gz"))
        ids.append([row["item_id"] for row in rows])
        assert "mimic-remove-0002" not in ids[-1]
    assert ids[0] == ids[1] == ids[2] == ["pmc-keep-0001", "mimic-keep-0003"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in output.iterdir())
    assert result["selected_item_ids_sha256"] == hashlib.sha256("\n".join(sorted(ids[0])).encode()).hexdigest()
    with pytest.raises(FileExistsError):
        derive_blind_candidate(parent, output)


@pytest.mark.parametrize("mutate", ["mismatch", "negative", "world_readable", "manifest_mismatch"])
def test_derived_fails_closed_and_leaves_no_output(tmp_path: Path, mutate: str):
    parent, output = _fixture(tmp_path)
    if mutate == "world_readable":
        os.chmod(parent / "items.jsonl.gz", 0o644)
    elif mutate == "manifest_mismatch":
        manifest = json.loads((parent / "assembly_manifest.json").read_text())
        manifest["selected_item_ids_sha256"] = "0" * 64
        (parent / "assembly_manifest.json").write_text(json.dumps(manifest))
    else:
        rows = list(iter_jsonl(parent / "gold.jsonl.gz"))
        if mutate == "mismatch":
            rows[1]["item_id"] = "other-mismatched-id"
        else:
            rows[1]["answer"]["label"] = False
        with _umask():
            write_jsonl_atomic(parent / "gold.jsonl.gz", rows)
    with pytest.raises(ValueError):
        derive_blind_candidate(parent, output)
    assert not output.exists()
    assert not list(parent.parent.glob("blind-derived.staging.*"))


def _restricted_fixture(tmp_path: Path, monkeypatch):
    parent, output = _fixture(tmp_path)
    rows = list(iter_jsonl(parent / "items.jsonl.gz"))
    gold = list(iter_jsonl(parent / "gold.jsonl.gz"))
    private = list(iter_jsonl(parent / "private_provenance.jsonl.gz"))
    # Test three exact PMC suffixes and a MIMIC procedure rule without any
    # real private content. The parent fixture already includes readmission.
    for kind, primitive in enumerate(("choice", "noul", "score"), 1):
        item, answer, provenance = _record_set(f"pmc-negated-{kind}", source="pmc_patients", primitive=primitive)
        item["task_type"] = "diagnosis"
        rule = f"pmc.local.diagnosis.negated.{primitive}"
        answer["rule_id"] = provenance["rule_id"] = rule
        rows.append(item); gold.append(answer); private.append(provenance)
    item, answer, provenance = _record_set("mimic-procedure-1")
    rule = "mimic.procedure.date_only_interior_positive"
    answer["rule_id"] = provenance["rule_id"] = rule
    rows.append(item); gold.append(answer); private.append(provenance)
    from jev2llm_benchmark.review.blind import LATEST_V2_CONTRACTS
    for i, (value, answer, provenance) in enumerate(zip(rows, gold, private)):
        source = value["metadata"]["source_family"]
        generation, version, policy = LATEST_V2_CONTRACTS[source]
        value["metadata"]["generation_method"] = generation
        answer["rule_version"] = provenance["rule_version"] = version
        if source == "pmc_patients":
            answer["policy_id"] = provenance["policy_id"] = policy
        elif i == 1:
            answer["policy_id"] = provenance["policy_id"] = "follow_up.complete_readmission"
        else:
            answer["policy_id"] = provenance["policy_id"] = "procedure.presence"
            if i == 2:
                answer["rule_id"] = provenance["rule_id"] = "mimic.diagnosis.icd_review"
                answer["policy_id"] = provenance["policy_id"] = "diagnosis.high_risk_family"
        value["metadata"]["gold_grade"] = answer["grade"]
    with _umask():
        for filename, values in (("items", rows), ("gold", gold), ("private_provenance", private)):
            write_jsonl_atomic(parent / f"{filename}.jsonl.gz", values)
        manifest = json.loads((parent / "assembly_manifest.json").read_text())
        manifest.update({"schema_version": "1.0.0", "outputs": {"items": "items.jsonl.gz", "gold": "gold.jsonl.gz",
                         "private": "private_provenance.jsonl.gz"}, "selection": {"selected": len(rows)},
                         "selected_item_ids_sha256": hashlib.sha256("\n".join(sorted(row["item_id"] for row in rows)).encode()).hexdigest(),
                         "quota_config": {"source_mix": {"mimic": 0.6, "pmc_patients": 0.4}}, "inputs": [{"name": "synthetic"}]})
        (parent / "assembly_manifest.json").write_text(json.dumps(manifest))
    binding = _candidate(parent / "assembly_manifest.json")[1]
    monkeypatch.setattr(derived, "_ORIGINAL_BINDING", binding)
    ledger = tmp_path / "ledger"
    ledger.mkdir(mode=0o700)
    secret = b"a" * 32
    with sqlite3.connect(ledger / "decisions.sqlite3") as conn:
        conn.execute("CREATE TABLE meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany("INSERT INTO meta VALUES (?, ?)", (("manifest", binding), ("source", "candidate"),
                         ("triage_policy", "obvious-error-triage-v2"), ("secret", secret.hex())))
        conn.execute("CREATE TABLE decisions (ordinal INTEGER UNIQUE, item_hash TEXT UNIQUE, status TEXT, reason TEXT)")
        for ordinal, value in enumerate(rows, 1):
            status, reason = (("failed", "input_unsafe") if ordinal == 2 else ("validated", "ok"))
            key = hmac.new(secret, value["item_id"].encode(), hashlib.sha256).hexdigest()
            conn.execute("INSERT INTO decisions VALUES (?,?,?,?)", (ordinal, key, status, reason))
    os.chmod(ledger / "decisions.sqlite3", 0o600)
    expected = {"mimic_readmission": 1, "mimic_procedure_date_only": 1,
                "pmc_negated_diagnosis": 3, "input_unsafe": 1, "quarantine": 1}
    overlaps = dict.fromkeys(derived._EXPECTED_OVERLAPS, 0)
    overlaps["input_unsafe_with_readmission"] = 1
    return parent, ledger, output, binding, expected, overlaps


def _run_restricted(parent, ledger, output, binding, expected, overlaps, **kwargs):
    return derived._restricted_assembly(parent, output, ledger, expected_binding=binding,
                                       expected_size=7, expected_counts=expected,
                                       expected_variants=dict.fromkeys(derived._PMC_RULES, 1),
                                       expected_overlaps=overlaps, expected_union=6,
                                       quarantine=frozenset({1}), **kwargs)


def test_restricted_union_metadata_and_permissions(tmp_path, monkeypatch):
    parent, ledger, output, binding, expected, overlaps = _restricted_fixture(tmp_path, monkeypatch)
    before = {p.name: sha256_file(p) for p in parent.iterdir()}
    manifest = _run_restricted(parent, ledger, output, binding, expected, overlaps)
    assert manifest["counts"]["excluded_union"] == 6
    assert manifest["counts"]["retained"] == 1
    assert manifest["counts"]["overlaps"]["input_unsafe_with_readmission"] == 1
    assert manifest["release_ready"] is False
    assert "unverified" in manifest["review_status"]
    assert {p.name: sha256_file(p) for p in parent.iterdir()} == before
    assert [r["item_id"] for r in iter_jsonl(output / "items.jsonl.gz")] == ["mimic-keep-0003"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in output.iterdir())
    assert "opaque-reference" not in json.dumps(manifest)


@pytest.mark.parametrize("corruption", ["hash", "status", "missing", "binding", "rule_variant", "counts"])
def test_restricted_fails_closed(tmp_path, monkeypatch, corruption):
    parent, ledger, output, binding, expected, overlaps = _restricted_fixture(tmp_path, monkeypatch)
    if corruption in {"hash", "status", "missing"}:
        with sqlite3.connect(ledger / "decisions.sqlite3") as conn:
            if corruption == "hash":
                conn.execute("UPDATE decisions SET item_hash=? WHERE ordinal=2", ("0" * 64,))
            elif corruption == "status":
                conn.execute("UPDATE decisions SET status='impossible' WHERE ordinal=2")
            else:
                conn.execute("DELETE FROM decisions WHERE ordinal=2")
    elif corruption == "rule_variant":
        gold = list(iter_jsonl(parent / "gold.jsonl.gz"))
        gold[3]["rule_id"] = "pmc.local.diagnosis.negated.unexpected"
        with _umask():
            write_jsonl_atomic(parent / "gold.jsonl.gz", gold)
    with pytest.raises((ValueError, safe_sample.SampleFailure, BatchFailure)):
        _run_restricted(parent, ledger, output,
                        "0" * 64 if corruption == "binding" else binding,
                        {**expected, "quarantine": 2} if corruption == "counts" else expected,
                        overlaps)
    assert not output.exists()
