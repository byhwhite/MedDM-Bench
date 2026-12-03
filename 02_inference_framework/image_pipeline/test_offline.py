#!/usr/bin/env python3
"""必要的图像/请求离线测试，只使用合成像素和合成文本，不联网。"""
from __future__ import annotations

import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from PIL import Image

from common import PortableError, decode_json, jsonbytes, native_modules, parse_body, sha
from image_pipeline import inspect_image, jpeg_sof, process_image
from request_protocol import (MODEL, base_input_sha256, freeze_request, payload_for, project_task,
                              validate_payload)
from verify_delivery import archive_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class ImageProtocolTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="jev-image-protocol-test-")
        self.root = Path(self.directory.name)
        self.source = self.root / "source.jpg"
        self.destination = self.root / "images" / ("i_" + "1" * 32 + ".jpg")
        Image.new("L", (1200, 900), 128).save(self.source, format="JPEG", quality=97)
        row = process_image(self.source, self.destination)
        self.image = {"image_id": "i_" + "1" * 32, "path": "images/" + self.destination.name,
                      **row, "view": "AP", "case_uids": ["c_" + "2" * 32]}
        self.metadata = {"primitive": "choice", "criteria": {"kind": "choice", "instructions": "Choose one.",
                            "options": [{"id": "A", "label": "First", "description": None},
                                        {"id": "B", "label": "Second", "description": None}]}}
        self.base = {"state": {"clinical": "Synthetic clinical evidence."},
                     "question": {"type": "choice", "instructions": {"question": "Synthetic question?",
                        "task_instructions": "Choose one.",
                        "evidence_reference": "Use only the evidence/context at these concrete state paths: `state.clinical`."},
                         "criteria": {"A": "First", "B": "Second"}}}
        self.base["input_sha256"] = base_input_sha256(self.base["state"], self.base["question"])
        self.task = project_task(self.base, "u_" + "3" * 32, self.image["case_uids"][0], self.image, self.metadata)
        self.pkg = SimpleNamespace(root=self.root, images={self.image["image_id"]: self.image})

    def tearDown(self):
        self.directory.cleanup()

    def test_original_encoder_bytes_identical(self):
        with Image.open(self.source) as image:
            image = image.convert("L")
            scale = 1024 / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=90)
        self.assertEqual(buffer.getvalue(), self.destination.read_bytes())

    def test_minimal_patch_preserves_source(self):
        self.assertEqual(self.task["base_input_sha256"], self.base["input_sha256"])
        self.assertEqual(list(self.task["question"]["criteria"]), ["A", "B"])
        self.assertNotIn("chest_radiograph_images", self.base["state"])
        self.assertNotEqual(self.task["input_sha256"], self.base["input_sha256"])

    def test_multipart_actual_file_and_deterministic_hash(self):
        frozen = freeze_request(self.task, self.pkg)
        self.assertEqual(frozen, freeze_request(self.task, self.pkg))
        self.assertEqual(frozen["body_sha256"], sha(frozen["body"]))
        self.assertIn(self.destination.read_bytes(), frozen["body"])
        self.assertLess(frozen["body"].index(b'name="request"'), frozen["body"].index(b'name="file_'))
        self.assertFalse(frozen["size_estimates"]["server_reencoding_proven"])

    def test_asset_missing_rejected(self):
        payload = payload_for(self.task)
        payload["assets"] = {}
        with self.assertRaises(PortableError):
            validate_payload(payload, self.task, self.pkg.images)

    def test_asset_unknown_top_level_rejected(self):
        payload = payload_for(self.task)
        payload["unused"] = "not allowed"
        with self.assertRaises(PortableError):
            validate_payload(payload, self.task, self.pkg.images)

    def test_wrong_case_ownership_rejected(self):
        task = copy.deepcopy(self.task)
        task["case_uid"] = "c_" + "9" * 32
        with self.assertRaises(PortableError):
            freeze_request(task, self.pkg)

    def test_wire_image_tamper_rejected(self):
        with self.destination.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(PortableError):
            freeze_request(self.task, self.pkg)

    def test_256_square_area_rejected(self):
        path = self.root / "too-small.jpg"
        Image.new("L", (256, 256)).save(path)
        with self.assertRaises(PortableError):
            inspect_image(path)

    def test_exif_rotation_baked_into_pixels(self):
        source = self.root / "oriented.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (800, 400)).save(source, exif=exif)
        result = process_image(source, self.root / "upright.jpg")
        self.assertEqual((result["width"], result["height"]), (400, 800))
        self.assertEqual(result["processing"]["exif_orientation"], 6)
        with Image.open(self.root / "upright.jpg") as image:
            self.assertFalse(image.getexif())

    def test_progressive_normalized_to_baseline(self):
        source = self.root / "progressive.jpg"
        Image.new("L", (800, 600)).save(source, progressive=True)
        process_image(source, self.root / "baseline.jpg")
        self.assertEqual(jpeg_sof((self.root / "baseline.jpg").read_bytes())["marker"], 0xC0)

    def test_corrupt_source_rejected(self):
        path = self.root / "broken.jpg"
        path.write_bytes(b"not-a-jpeg")
        with self.assertRaises(Exception):
            process_image(path, self.root / "should-not-exist.jpg")
        self.assertFalse((self.root / "should-not-exist.jpg").exists())

    def test_strict_json_duplicate_nonfinite_rejected(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'):
            with self.assertRaises(PortableError):
                decode_json(raw)

    def test_response_model_mismatch_stops_without_alias(self):
        native = native_modules(ROOT / "src")
        result = parse_body(self.task, jsonbytes({"model": "jev-1.13.0", "answers": {}}), native)
        self.assertFalse(result["valid"])
        self.assertTrue(result["stop"])
        self.assertEqual(result["error"], "response_model_mismatch")

    def test_zip_path_and_symlink_rejected(self):
        for name, mode in (("../escape", 0o100600), ("package/link", 0o120777)):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                info = zipfile.ZipInfo(name)
                info.external_attr = mode << 16
                archive.writestr(info, b"synthetic")
            with zipfile.ZipFile(io.BytesIO(data.getvalue())) as archive:
                with self.assertRaises(PortableError):
                    archive_inventory(archive)


if __name__ == "__main__":
    unittest.main()
