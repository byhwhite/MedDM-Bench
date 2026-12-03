#!/usr/bin/env python3
"""固定 System One 图像协议、逐题最小投影、完整包离线校验。"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

from common import (HEX64, NATIVE_FILES, PortableError, checked_path, decode_json, disk_files,
                    finite_json, hashfile, jsonbytes, native_modules, parser_item, read_json,
                    read_jsonl, require, safe_child, sha)
from image_pipeline import inspect_image

FORMAT = "jev-vlm-image-tests-20261015-v1"
MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
IMAGE_FIELD = "chest_radiograph_images"
IMAGE_PATH = "state.chest_radiograph_images[0].image"
TASK_FIELDS = frozenset({"unit_id", "arm_id", "case_uid", "image_ids", "state", "question",
                         "base_input_sha256", "patch", "input_sha256", "parser_metadata"})
IMAGE_FIELDS = frozenset({"image_id", "path", "sha256", "size_bytes", "format", "mode", "width",
                          "height", "view", "case_uids", "processing"})
CODE_FILES = frozenset({"bootstrap.py", "common.py", "image_pipeline.py", "request_protocol.py",
                         "portable_runner.py", "verify_delivery.py"})
DATA_FILES = frozenset({"tasks.jsonl", "image_manifest.jsonl", "exclusions.jsonl", "smokelist.json",
                         "README_ZH.md", "requirements.txt"})
BASE_FILES = CODE_FILES | DATA_FILES | {"src/jev2llm_benchmark/" + name for name in NATIVE_FILES}
FORMAL_COUNTS = {"task_count": 10021, "case_count": 7515, "image_count": 7379}
FORMAL_PRIMITIVES = {"score": 1683, "noul": 6663, "choice": 1675}
SELECTED_SHA256 = "0349d07acf27546234b26406f746e5f3608bb52879c5ceb6dc891691fd4290b7"
MIB = 1024 * 1024
BODY_LIMIT = 32 * MIB
SAFETY_LIMIT = 24 * MIB


def valid_id(value, prefix):
    return isinstance(value, str) and re.fullmatch(prefix + r"_[0-9a-f]{32}", value) is not None


def base_input_sha256(state, question):
    finite_json(state)
    finite_json(question)
    return sha(json.dumps({"state": state, "question": question}, ensure_ascii=False,
                          separators=(",", ":"), sort_keys=False, allow_nan=False).encode("utf-8"))


def asset_uuid(image_id):
    require(valid_id(image_id, "i"), "image_id_invalid")
    return str(uuid.UUID(hex=image_id[2:]))


def _image_state(image):
    return [{"view": image["view"], "image": asset_uuid(image["image_id"])}]


def expanded_evidence_reference(original):
    require(isinstance(original, str) and original.startswith("Use only the evidence/context at these concrete state paths: ")
            and original.endswith(".") and IMAGE_FIELD not in original, "base_evidence_reference_invalid")
    return original[:-1] + ", `" + IMAGE_PATH + "`."


def input_hash(task, images):
    payload = payload_for(task)
    return sha(jsonbytes({"state": task["state"], "question": task["question"], "assets": payload["assets"],
                          "images": [{"image_id": iid, "sha256": images[iid]["sha256"]} for iid in task["image_ids"]]}))


def project_task(base_row, unit_id, case_uid, image_row, parser_metadata):
    require(valid_id(unit_id, "u") and valid_id(case_uid, "c"), "opaque_task_identity_invalid")
    require(isinstance(base_row["state"], dict) and IMAGE_FIELD not in base_row["state"], "base_state_invalid")
    state, question = copy.deepcopy(base_row["state"]), copy.deepcopy(base_row["question"])
    original = question["instructions"]["evidence_reference"]
    updated = expanded_evidence_reference(original)
    state[IMAGE_FIELD] = _image_state(image_row)
    question["instructions"]["evidence_reference"] = updated
    task = {"unit_id": unit_id, "arm_id": "text_image", "case_uid": case_uid,
            "image_ids": [image_row["image_id"]], "state": state, "question": question,
            "base_input_sha256": base_input_sha256(base_row["state"], base_row["question"]),
            "patch": [{"op": "add", "path": "/state/" + IMAGE_FIELD, "value": state[IMAGE_FIELD]},
                      {"op": "replace", "path": "/question/instructions/evidence_reference",
                       "old_value": original, "value": updated}],
            "input_sha256": None, "parser_metadata": copy.deepcopy(parser_metadata)}
    require(base_row.get("input_sha256", task["base_input_sha256"]) == task["base_input_sha256"], "base_input_hash_mismatch")
    task["input_sha256"] = input_hash(task, {image_row["image_id"]: image_row})
    return task


def payload_for(task):
    return {"state": task["state"], "model": MODEL, "questions": {"answer": task["question"]},
            "assets": {asset_uuid(iid): {"type": "image", "part": "file_" + iid[2:]} for iid in task["image_ids"]}}


def _occurrences(value, target):
    if isinstance(value, str):
        return value.count(target)
    if isinstance(value, dict):
        return sum(_occurrences(k, target) + _occurrences(v, target) for k, v in value.items())
    if isinstance(value, list):
        return sum(_occurrences(v, target) for v in value)
    return 0


def validate_payload(payload, task, images):
    require(isinstance(payload, dict) and set(payload) == {"state", "model", "questions", "assets"}, "image_payload_fields_invalid")
    require(payload["model"] == MODEL and payload["questions"] == {"answer": task["question"]}, "fixed_request_identity_invalid")
    require(payload["state"] == task["state"] and isinstance(payload["state"], dict), "request_state_invalid")
    require(len(task["image_ids"]) == 1 and len(set(task["image_ids"])) == 1, "single_selected_image_required")
    require(payload == payload_for(task), "assets_mapping_invalid")
    refs = payload["assets"]
    require(len(set(asset["part"] for asset in refs.values())) == len(refs), "asset_part_shared")
    for iid in task["image_ids"]:
        require(iid in images and task["case_uid"] in images[iid]["case_uids"], "image_ownership_invalid")
        reference = asset_uuid(iid)
        require(len(reference.encode()) <= 1024 and _occurrences(payload["state"], reference) == 1
                and _occurrences(payload["questions"], reference) == 0, "image_reference_occurrence_invalid")
        require(payload["state"][IMAGE_FIELD] == _image_state(images[iid]), "image_reference_or_view_invalid")
    require(sum(len(k.encode()) for k in refs) <= 65_536, "asset_reference_bytes_exceeded")
    require(IMAGE_PATH in task["question"]["instructions"]["evidence_reference"], "image_not_permitted_in_evidence")
    finite_json(payload)


def _package_root(package):
    return checked_path(package.root if hasattr(package, "root") else package)


def freeze_request(task, package):
    root = _package_root(package)
    images = package.images if hasattr(package, "images") else {r["image_id"]: r for r in read_jsonl(root / "image_manifest.jsonl")}
    payload = payload_for(task)
    validate_payload(payload, task, images)
    require(input_hash(task, images) == task["input_sha256"], "task_input_hash_mismatch")
    boundary = "jev_image_" + sha((task["unit_id"] + task["input_sha256"]).encode())[:48]
    json_data = jsonbytes(payload)
    parts = [b"--" + boundary.encode() + b"\r\nContent-Disposition: form-data; name=\"request\"\r\n"
             b"Content-Type: application/json\r\n\r\n" + json_data + b"\r\n"]
    image_hashes = {}
    conservative_images = 0
    for iid in task["image_ids"]:
        image = images[iid]
        data = safe_child(root, image["path"]).read_bytes()
        require(len(data) == image["size_bytes"] and sha(data) == image["sha256"], "wire_image_hash_mismatch")
        require(boundary.encode() not in data, "multipart_boundary_collision")
        part = payload["assets"][asset_uuid(iid)]["part"]
        require(re.fullmatch(r"file_[0-9a-f]{32}", part), "multipart_part_name_invalid")
        header = ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + part
                  + "\"; filename=\"" + iid + ".jpg\"\r\nContent-Type: image/jpeg\r\n\r\n").encode()
        parts.append(header + data + b"\r\n")
        image_hashes[iid] = image["sha256"]
        # 原始 RGB 像素 + 64KiB overhead，再按 base64 展开上界估计；不是未知服务编码的证明。
        conservative_images += image["width"] * image["height"] * 3 + 65_536
    parts.append(b"--" + boundary.encode() + b"--\r\n")
    body = b"".join(parts)
    conservative_expanded = len(json_data) + 4 * ((conservative_images + 2) // 3) + 65_536
    require(len(body) <= SAFETY_LIMIT and conservative_images <= SAFETY_LIMIT
            and conservative_expanded <= SAFETY_LIMIT, "request_safety_margin_exceeded")
    return {"json": payload, "body": body, "content_type": "multipart/form-data; boundary=" + boundary,
            "body_sha256": sha(body), "body_bytes": len(body), "image_hashes": image_hashes,
            "boundary": boundary, "size_estimates": {"multipart_bytes": len(body),
                "processed_images_conservative_bytes": conservative_images,
                "expanded_conservative_bytes": conservative_expanded,
                "local_safety_limit_bytes": SAFETY_LIMIT, "official_each_layer_limit_bytes": BODY_LIMIT,
                "server_reencoding_proven": False}}


def _verify_task(task, images, native):
    require(isinstance(task, dict) and set(task) == TASK_FIELDS, "task_fields_invalid")
    require(valid_id(task["unit_id"], "u") and valid_id(task["case_uid"], "c")
            and task["arm_id"] == "text_image", "task_identity_invalid")
    require(isinstance(task["image_ids"], list) and len(task["image_ids"]) == 1 and task["image_ids"][0] in images, "task_images_invalid")
    validate_payload(payload_for(task), task, images)
    require(HEX64.fullmatch(task["base_input_sha256"]) and HEX64.fullmatch(task["input_sha256"]), "task_hash_invalid")
    require(input_hash(task, images) == task["input_sha256"], "task_input_hash_mismatch")
    patch = task["patch"]
    require(isinstance(patch, list) and len(patch) == 2, "task_patch_invalid")
    original = patch[1].get("old_value")
    expected = [{"op": "add", "path": "/state/" + IMAGE_FIELD, "value": task["state"][IMAGE_FIELD]},
                {"op": "replace", "path": "/question/instructions/evidence_reference", "old_value": original,
                 "value": expanded_evidence_reference(original)}]
    require(patch == expected and task["question"]["instructions"]["evidence_reference"] == expected[1]["value"], "task_patch_invalid")
    state, question = copy.deepcopy(task["state"]), copy.deepcopy(task["question"])
    del state[IMAGE_FIELD]
    question["instructions"]["evidence_reference"] = original
    require(base_input_sha256(state, question) == task["base_input_sha256"], "base_projection_hash_mismatch")
    return parser_item(task["parser_metadata"], payload_for(task), native)


def smoke_units(pkg):
    result, groups = [], set()
    for unit, task in pkg.tasks.items():
        group = (task["arm_id"], task["parser_metadata"]["primitive"],
                 tuple(pkg.images[iid]["view"] for iid in task["image_ids"]))
        if group not in groups:
            groups.add(group)
            result.append(unit)
    return result


def validate_package(package, expected_manifest_sha256=None, *, allow_fixture=False, require_release=False):
    root = checked_path(package)
    digest = hashfile(root / "manifest.json")
    if expected_manifest_sha256 is not None:
        require(isinstance(expected_manifest_sha256, str) and HEX64.fullmatch(expected_manifest_sha256)
                and digest == expected_manifest_sha256, "manifest_trust_anchor_mismatch")
    manifest = read_json(root / "manifest.json")
    required = {"format", "profile", "model", "endpoint", "task_count", "case_count", "image_count", "arms",
                "primitive_counts", "max_posts", "source_binding", "release", "files"}
    require(isinstance(manifest, dict) and required <= set(manifest) and manifest["format"] == FORMAT,
            "manifest_contract_invalid")
    require(manifest["model"] == MODEL and manifest["endpoint"] == ENDPOINT, "manifest_model_endpoint_invalid")
    profile = manifest["profile"]
    require(profile == "formal" or allow_fixture and profile == "synthetic", "formal_profile_required")
    for key in FORMAL_COUNTS:
        require(type(manifest[key]) is int and manifest[key] > 0, "manifest_count_invalid")
    require(type(manifest["max_posts"]) is int and manifest["max_posts"] == manifest["task_count"], "single_post_budget_invalid")
    if profile == "formal":
        require(all(manifest[key] == value for key, value in FORMAL_COUNTS.items()), "formal_denominator_mismatch")
        require(manifest["primitive_counts"] == FORMAL_PRIMITIVES, "formal_primitive_mismatch")
        require(manifest["source_binding"].get("selected_sha256") == SELECTED_SHA256, "formal_selected_anchor_mismatch")
    release = manifest["release"]
    require(isinstance(release, dict) and release.get("status") in {"blocked", "approved"} and "basis" in release, "release_gate_invalid")
    if require_release:
        require(release["status"] == "approved", "privacy_release_blocked")
    files = manifest["files"]
    require(isinstance(files, dict) and BASE_FILES <= set(files), "manifest_file_closure_invalid")
    image_files = set(files) - BASE_FILES
    require(all(re.fullmatch(r"images/i_[0-9a-f]{32}\.jpg", name) for name in image_files), "package_unexpected_file")
    require(disk_files(root) == set(files) | {"manifest.json"}, "package_file_closure_mismatch")
    for relative, expected in files.items():
        require(isinstance(expected, dict) and set(expected) == {"sha256", "size_bytes"}
                and isinstance(expected["sha256"], str) and HEX64.fullmatch(expected["sha256"])
                and type(expected["size_bytes"]) is int and expected["size_bytes"] >= 0, "manifest_file_pin_invalid")
        path = safe_child(root, relative)
        require(path.stat().st_size == expected["size_bytes"] and hashfile(path) == expected["sha256"], "package_file_hash_mismatch")
    images = {}
    for image in read_jsonl(root / "image_manifest.jsonl"):
        require(isinstance(image, dict) and set(image) == IMAGE_FIELDS and valid_id(image["image_id"], "i"), "image_manifest_fields_invalid")
        iid = image["image_id"]
        require(iid not in images and image["path"] == "images/" + iid + ".jpg", "image_path_or_identity_invalid")
        require(image["view"] in {"AP", "PA"} and isinstance(image["case_uids"], list)
                and 1 <= len(image["case_uids"]) <= 2 and len(set(image["case_uids"])) == len(image["case_uids"])
                and all(valid_id(cid, "c") for cid in image["case_uids"]), "image_case_ownership_invalid")
        actual = inspect_image(safe_child(root, image["path"]))
        require(all(image[k] == v for k, v in actual.items()), "image_manifest_content_mismatch")
        require(image["format"] == "JPEG" and image["mode"] == "L", "formal_derived_encoding_invalid")
        processing = image["processing"]
        require(isinstance(processing, dict) and isinstance(processing.get("source_sha256"), str)
                and HEX64.fullmatch(processing["source_sha256"]) and isinstance(processing.get("operations"), list)
                and processing.get("exif_orientation") in range(1, 9), "image_processing_provenance_missing")
        images[iid] = image
    require(len(images) == manifest["image_count"] and {im["path"] for im in images.values()} == image_files, "image_count_or_closure_mismatch")
    native = native_modules(root / "src")
    tasks, items, case_images = {}, {}, {}
    used = {iid: set() for iid in images}
    primitives = Counter()
    for task in read_jsonl(root / "tasks.jsonl"):
        require(task.get("unit_id") not in tasks, "duplicate_task")
        item = _verify_task(task, images, native)
        unit, case = task["unit_id"], task["case_uid"]
        prior = case_images.setdefault(case, task["image_ids"])
        require(prior == task["image_ids"], "case_image_mismatch")
        tasks[unit], items[unit] = task, item
        primitives[task["parser_metadata"]["primitive"]] += 1
        for iid in task["image_ids"]:
            used[iid].add(case)
    require(len(tasks) == manifest["task_count"] and len(case_images) == manifest["case_count"], "task_or_case_count_mismatch")
    require(dict(primitives) == manifest["primitive_counts"] and manifest["arms"] == {"text_image": len(tasks)}, "arm_or_primitive_count_mismatch")
    require(all(used[iid] == set(im["case_uids"]) for iid, im in images.items()), "dangling_image_or_case")
    exclusions = read_jsonl(root / "exclusions.jsonl")
    require(not exclusions, "complete_reproduction_has_exclusions")
    if profile == "formal":
        views = Counter(im["view"] for im in images.values())
        case_views = Counter(images[iids[0]]["view"] for iids in case_images.values())
        require(views == {"PA": 4018, "AP": 3361} and case_views == {"PA": 4068, "AP": 3447}, "formal_view_count_mismatch")
        require(Counter(len(im["case_uids"]) for im in images.values()) == {1: 7243, 2: 136}, "formal_image_reuse_mismatch")
    pkg = SimpleNamespace(root=root, manifest=manifest, manifest_sha256=digest, images=images,
                          tasks=tasks, items=items, native=native)
    require(read_json(root / "smokelist.json") == smoke_units(pkg), "smokelist_mismatch")
    maximum = {"multipart_bytes": 0, "processed_images_conservative_bytes": 0, "expanded_conservative_bytes": 0}
    for task in tasks.values():
        wire = freeze_request(task, pkg)
        for key in maximum:
            maximum[key] = max(maximum[key], wire["size_estimates"][key])
    pkg.maximum_request_sizes = maximum
    return pkg
