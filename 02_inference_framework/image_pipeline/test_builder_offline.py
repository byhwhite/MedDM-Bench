#!/usr/bin/env python3
"""仅合成源，在每项测试独立新临时目录运行；不读取真实图像/凭据，不联网。"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import csv
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid
import zipfile

from PIL import Image

from build_bundle import (ROOT, SOURCE_SPECS, SyntheticFixture, build_bundle,
                          fingerprint)
from common import PortableError, hashfile, jsonbytes, read_json, read_jsonl, sha
from request_protocol import base_input_sha256, validate_package

HERE = Path(__file__).resolve().parent


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def _json(path, value):
    _write(path, jsonbytes(value) + b"\n")


def _csv_bytes(rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def make_fixture(root):
    """8 tasks / 7 cases / 6 source images; 3 primitives × 2 views + legal reuse."""
    (root / "runs").mkdir()
    data = root / "fixture-sources"
    image_root = root / "fixture-images"
    cases, private, images, inventory, metadata = [], [], {}, [], []
    locators = []
    for ordinal in range(6):
        subject, study = 10000000 + ordinal, 50000000 + ordinal
        relative = f"files/p10/p{subject}/s{study}/{uuid.uuid4()}.jpg"
        target = image_root / relative
        # Clearly synthetic gradient pixels, generated locally without any source image.
        pixels = bytes((x + y + ordinal * 7) % 256 for y in range(300) for x in range(400))
        image = Image.frombytes("L", (400, 300), pixels)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        _write(target, buffer.getvalue())
        digest, size = hashfile(target), target.stat().st_size
        view = "AP" if ordinal in {0, 2, 4} else "PA"
        images[relative] = {"sha256": digest, "bytes": size}
        inventory.append({"path": relative, "bytes": size, "sha256": digest, "width": 400, "height": 300,
                          "mode": "L", "decode_ok": "True", "source_dimensions_match": "True", "error": ""})
        metadata.append({"dicom_id": Path(relative).stem, "subject_id": subject, "study_id": study,
                         "ViewPosition": view, "Rows": 300, "Columns": 400})
        locators.append((relative, subject, study, view))
    for ordinal in range(7):
        relative, subject, study, view = locators[ordinal if ordinal < 6 else 0]
        cid = f"synthetic_case_{ordinal}"
        cases.append({"case_id": cid, "track": "synthetic", "view": view, "report": ""})
        private.append({"case_id": cid, "image": relative, "image_size": [400, 300], "study_id": study,
                        "subject_id": subject, "encounter": f"synthetic_encounter_{ordinal}", "report_match": {}})
    typed = {
        "choice": {"kind": "choice", "instructions": "Select a synthetic option.",
                   "options": [{"id": "B", "label": "Synthetic B", "description": None},
                               {"id": "A", "label": "Synthetic A", "description": None}]},
        "noul": {"kind": "noul", "instructions": "Evaluate synthetic condition.", "condition": "Synthetic condition holds",
                 "yes_means": "Synthetic yes", "no_means": "Synthetic no"},
        "score": {"kind": "score", "instructions": "Choose synthetic ESI level.",
                  "levels": [{"value": n, "label": f"ESI {n}", "description": f"Synthetic level {n}"} for n in range(1, 6)]},
    }
    primitives = ("score", "noul", "choice", "score", "noul", "choice", "choice", "noul")
    rows = []
    for ordinal, primitive in enumerate(primitives):
        case_index = ordinal if ordinal < 7 else 0
        case = cases[case_index]
        item = f"synthetic_item_{ordinal}"
        criteria = typed[primitive]
        if primitive == "choice":
            wire = {o["id"]: {"label": o["label"], "description": o["description"] or o["label"]} for o in criteria["options"]}
        elif primitive == "noul":
            wire = {"true": {"answer": "yes", "condition": criteria["condition"], "definition": criteria["yes_means"]},
                    "false": {"answer": "no", "condition_not_satisfied": criteria["condition"], "definition": criteria["no_means"]}}
        else:
            wire = criteria["levels"]
        question = {"type": primitive,
                    "instructions": {"question": "A synthetic fixture question.", "task_instructions": criteria["instructions"],
                                     "evidence_reference": "Use only the evidence/context at these concrete state paths: `state.synthetic_context`."},
                    "criteria": wire}
        state = {"synthetic_context": "Non-clinical synthetic fixture."}
        rows.append({"unit_id": "text:" + item, "condition": "text", "item_id": item, "case_id": case["case_id"],
                     "state": state, "question": question, "gold": {"synthetic_gold_marker": "DO_NOT_EXPORT"},
                     "metadata": {"dataset": "v3-mm", "item": {"item_id": item, "primitive": primitive, "criteria": criteria},
                                  "case": {k: case[k] for k in ("case_id", "track", "view")}},
                     "input_sha256": base_input_sha256(state, question)})
    paths = {role: data / relative.split("/")[-1] for role, (relative, _) in SOURCE_SPECS.items()}
    # Two manifest.json names would collide; explicit distinct fixture role filenames.
    paths = {role: data / (role + (".jsonl.gz" if role in {"cases", "private"} else ".csv.gz" if role == "metadata" else ".csv" if role == "inventory" else ".jsonl" if role == "text" else ".json")) for role in SOURCE_SPECS}
    _write(paths["text"], b"".join(jsonbytes(row) + b"\n" for row in rows))
    _json(paths["selected"], {"item_ids": [row["item_id"] for row in reversed(rows)]})
    for role, values in (("cases", cases), ("private", private)):
        _write(paths[role], gzip.compress(b"".join(jsonbytes(row) + b"\n" for row in values), mtime=0))
    _json(paths["image_manifest"], images)
    _json(paths["assembly"], {"files_sha256": {"cases": hashfile(paths["cases"]), "cases_private": hashfile(paths["private"])}})
    _write(paths["inventory"], _csv_bytes(inventory, list(inventory[0])))
    _write(paths["metadata"], gzip.compress(_csv_bytes(metadata, list(metadata[0])), mtime=0))
    _json(paths["upstream_readme"], {"synthetic": True})
    _json(paths["existing_spotchecks"], [])
    condition = {"path": str(paths["text"]), "count": len(rows), "case_count": len(cases),
                 "ordered_item_ids_sha256": sha(json.dumps([row["item_id"] for row in rows], ensure_ascii=False, separators=(",", ":")).encode())}
    _json(paths["source_manifest"], {"version": "local-systemone-freeze-v1", "status": "complete", "question_key": "answer",
          "conditions": {"text": condition}, "outputs": [{**fingerprint(paths[role]), "relative_path": relative}
                                                        for role, relative in (("text", "tasks/text.jsonl"), ("selected", "selected_item_ids.json"))]})
    fixture = SyntheticFixture(sources={role: {"path": path, "sha256": hashfile(path)} for role, path in paths.items()},
                               expected_counts={"task_count": 8, "case_count": 7, "image_count": 6},
                               expected_primitives=dict(Counter(primitives)), native_src=ROOT / "src", image_root=image_root)
    return fixture, paths


def repin(fixture, role, path):
    sources = {k: dict(v) for k, v in fixture.sources.items()}
    sources[role]["sha256"] = hashfile(path)
    return replace(fixture, sources=sources)


class BuilderOfflineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="jev-image-builder-test-")
        self.root = Path(self.temporary.name)
        self.fixture, self.paths = make_fixture(self.root)
        self.out = self.root / "runs" / "new-build"

    def tearDown(self):
        self.temporary.cleanup()

    def build(self, archive=None):
        return build_bundle(self.out, archive, root=self.root, fixture=self.fixture)

    def test_build_zip_extract_closure_and_no_identifiers_or_gold(self):
        archive = self.root / "local-only_synthetic-technical.zip"
        receipt = self.build(archive)
        self.assertEqual(receipt["status"], "technical_complete_release_blocked")
        self.assertFalse(receipt["formal_delivery_created"])
        self.assertTrue(receipt["archive"]["local_only"])
        package = self.out / "package"
        pkg = validate_package(package, receipt["manifest_sha256"], allow_fixture=True)
        self.assertEqual(len(pkg.tasks), 8)
        self.assertEqual(len(read_json(package / "smokelist.json")), 6)
        self.assertEqual(Counter(len(row["case_uids"]) for row in pkg.images.values()), {1: 5, 2: 1})
        mappings = read_jsonl(self.out / "local_unit_mapping.jsonl")
        self.assertEqual([r["source_ordinal"] for r in mappings], list(range(8)))
        exported = (package / "tasks.jsonl").read_bytes()
        for marker in (b"synthetic_item_", b"synthetic_case_", b"synthetic_encounter_", b"DO_NOT_EXPORT", b'"gold"', b'"subject_id"', b'"study_id"'):
            self.assertNotIn(marker, exported)
        with zipfile.ZipFile(archive) as zipped:
            self.assertEqual(len(zipped.namelist()), len(pkg.manifest["files"]) + 1)
            self.assertFalse(any("local_" in name for name in zipped.namelist()))
        from verify_delivery import verify_bundle
        result = verify_bundle(archive, self.root / "new-extract", hashfile(archive), receipt["manifest_sha256"], allow_fixture=True)
        self.assertEqual(result["release"]["status"], "blocked")
        extracted = validate_package(self.root / "new-extract" / "package", receipt["manifest_sha256"], allow_fixture=True)
        self.assertEqual(len(extracted.tasks), 8)

    def test_refuses_overwrite(self):
        self.build()
        pin = hashfile(self.out / "package" / "manifest.json")
        with self.assertRaisesRegex(PortableError, "output_already_exists"):
            self.build()
        self.assertEqual(hashfile(self.out / "package" / "manifest.json"), pin)

    def test_source_anchor_mismatch_keeps_blocked_receipt(self):
        with self.paths["cases"].open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(PortableError, "source_anchor_mismatch"):
            self.build()
        self.assertEqual(read_json(self.out / "build_failure.json")["status"], "blocked")
        self.assertTrue(read_jsonl(self.out / "package" / "exclusions.jsonl"))
        self.assertFalse((self.out / "package" / "manifest.json").exists())

    def test_metadata_view_conflict_is_not_repaired(self):
        raw = gzip.decompress(self.paths["metadata"].read_bytes()).decode()
        self.paths["metadata"].write_bytes(gzip.compress(raw.replace(",AP,", ",PA,", 1).encode(), mtime=0))
        self.fixture = repin(self.fixture, "metadata", self.paths["metadata"])
        with self.assertRaisesRegex(PortableError, "metadata_source_mismatch"):
            self.build()
        self.assertFalse((self.out / "package" / "manifest.json").exists())

    def test_inventory_sha_conflict_is_not_repaired(self):
        raw = self.paths["inventory"].read_text()
        first = raw.splitlines()[1].split(",")[2]
        self.paths["inventory"].write_text(raw.replace(first, "0" * 64, 1))
        self.fixture = repin(self.fixture, "inventory", self.paths["inventory"])
        with self.assertRaisesRegex(PortableError, "inventory_source_mismatch"):
            self.build()

    def test_missing_source_preserves_opaque_affected_denominator(self):
        next(self.fixture.image_root.rglob("*.jpg")).unlink()
        archive = self.root / "local-only_incomplete.zip"
        with self.assertRaisesRegex(PortableError, "source_image_exclusions_block_complete_reproduction"):
            self.build(archive)
        exclusions = read_jsonl(self.out / "package" / "exclusions.jsonl")
        self.assertEqual(len(exclusions), 1)
        self.assertTrue(all(unit.startswith("u_") for unit in exclusions[0]["unit_ids"]))
        self.assertTrue(all(case.startswith("c_") for case in exclusions[0]["case_uids"]))
        self.assertFalse(archive.exists())
        self.assertFalse((self.out / "package" / "manifest.json").exists())

    def test_fixture_cannot_claim_official_archive_name(self):
        with self.assertRaisesRegex(PortableError, "archive_boundary_invalid"):
            self.build(self.root / "jev_vlm_image_tests_20261015_v1.zip")
        self.assertFalse(self.out.exists())

    def test_cli_has_no_fixture_or_denominator_escape(self):
        process = subprocess.run([sys.executable, "-I", "-S", "-B", str(HERE / "bootstrap.py"),
                                  "build_bundle", "--fixture", "synthetic", "--out", str(self.out)],
                                 cwd=self.root, env={"PYTHONPATH": ""}, capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("unrecognized arguments", process.stderr)
        self.assertFalse(self.out.exists())

    def test_bootstrap_does_not_import_data_cwd_or_pth(self):
        trap = self.root / "json.py"
        trap.write_text("raise RuntimeError('untrusted-data-cwd-loaded')\n")
        process = subprocess.run([sys.executable, "-I", "-S", "-B", str(HERE / "bootstrap.py"), "preflight"],
                                 cwd=self.root, env={"PYTHONPATH": str(self.root)}, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        result = json.loads(process.stdout)
        self.assertTrue(result["dependency_origins_within_explicit_trusted_site"])
        self.assertTrue(result["atomic_exclusive_publish_and_replace_tested"])
        self.assertFalse(result["pth_executed_by_entrypoint"])
        self.assertEqual(result["network_calls"], 0)
        self.assertFalse(list(self.root.rglob("__pycache__")))


if __name__ == "__main__":
    unittest.main()
