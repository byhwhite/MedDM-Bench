#!/usr/bin/env python3
"""实际图像的离线、拒覆盖构建器；不调用模型、不上传、不读取凭据。

正式 CLI 固定 selected/text/病例/图像来源及分母。研究端映射和来源定位不进入
package。按用户确认的许可，交付原外部 agent 在原环境及同一服务执行对比实验。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace
import uuid
import zipfile

from common import (HEX64, PortableError, checked_path, decode_json, dependency_preflight,
                    disk_files, hashfile, jsonbytes, native_modules, parser_item, read_json,
                    read_jsonl, require, safe_child, sha, utc, write_bytes, write_json)
from image_pipeline import process_image
from request_protocol import (BASE_FILES, ENDPOINT, FORMAT, FORMAL_COUNTS, FORMAL_PRIMITIVES,
                              MODEL, NATIVE_FILES, SELECTED_SHA256, base_input_sha256,
                              payload_for, project_task, smoke_units, validate_package)

ROOT = Path(__file__).resolve().parents[2]
TARGET_NAME = "jev_vlm_image_tests_20261015_v1.zip"
SOURCE_FIELDS = ("unit_id", "condition", "item_id", "case_id", "state", "question", "gold", "metadata", "input_sha256")
SOURCE_SPECS = {
    "source_manifest": ("runs/local-systemone-20261010/frozen/manifest.json", "d076a91b9087b7c8e48ac6fe968613e587b454ffe371688e9c1f6a1abfc4f3e3"),
    "text": ("runs/local-systemone-20261010/frozen/tasks/text.jsonl", "a1f4a5570f30dfc1766cfffa9d89ad9409346560ea1dd9ebe6099e4606aaece2"),
    "selected": ("runs/local-systemone-20261010/frozen/selected_item_ids.json", SELECTED_SHA256),
    "cases": ("staging/v3-mm-20261003/cases.jsonl.gz", "4a2a8adce70559959aa79b7d189fad7a85e00a17dab8127310ab94c031bf0782"),
    "private": ("staging/v3-mm-20261003/cases_private.jsonl.gz", "0d6dfd2da133c1067a28b785583f3ce2c00f22348007157999bbe90f3188c52b"),
    "image_manifest": ("staging/v3-mm-20261003/image_manifest.json", "d949a373c854538d0436b079b7706ff00ba2933c781b1efd3af608a940bd9623"),
    "assembly": ("staging/v3-mm-20261003/assembly_manifest.json", "c31024cb3281f196697c39c48cb9cdbd0203d0969da72b2948416a6fe0c0db70"),
    "inventory": ("private/cxr-download-20261002/archive_inventory_20261003.csv", "f79a4fdee9b94c31a07f55095562500cd703a1a92ad75a0d81ae7ed0cd9207b2"),
    "metadata": ("public_benchmarks/MIMIC-metadata/mimic-cxr-2.0.0-metadata.csv.gz", "6a3748ce77724c0dfe7d2def8f47643e989e3bbf0795bc13b89c1578e1649d6b"),
    "upstream_readme": ("public_benchmarks/MIMIC-metadata/README", "af51555bca6c6caa60ac75759ad9f022cf86a7ce8e24c9bdb3fe497e159795fb"),
    "existing_spotchecks": ("private/cxr-download-20261002/formal_spotchecks_20261003.json", "a565819ce85a78200d21c5a243de7df3cba1cde530343ea0a16c3a4cca60af74"),
}
INVENTORY_FIELDS = {"path", "bytes", "sha256", "width", "height", "mode", "decode_ok", "source_dimensions_match", "error"}
METADATA_FIELDS = {"dicom_id", "subject_id", "study_id", "ViewPosition", "Rows", "Columns"}
SOURCE_PATH = re.compile(r"files/p([0-9]{2})/p([0-9]{8})/s([0-9]{8})/([0-9a-f-]{36,64})\.jpg\Z")


@dataclass(frozen=True)
class SyntheticFixture:
    """仅程序测试接口；CLI 不接受此对象、路径覆写或正式分母覆写。

    fixture 的 root 及所有数据必须为新建独立目录；显式声明 synthetic 不是
    从数据推断为真。原生代码从可信 native_src 读取，不导入数据目录。
    """
    sources: dict
    expected_counts: dict
    expected_primitives: dict
    native_src: Path
    image_root: Path
    declaration: str = "synthetic-only-no-clinical-data"


def fingerprint(path, role=None):
    path = checked_path(path)
    require(path.is_file() and stat.S_ISREG(path.stat().st_mode), "source_regular_file_required")
    result = {"path": str(path), "sha256": hashfile(path), "size_bytes": path.stat().st_size}
    if role is not None:
        result["role"] = role
    return result


def unchanged(pins):
    for pin in pins:
        now = fingerprint(pin["path"])
        require(all(now[k] == pin[k] for k in ("sha256", "size_bytes")), "source_changed_during_build")


def _jsonl_gz(path):
    result = []
    with gzip.open(checked_path(path), "rb") as stream:
        for line in stream:
            require(bool(line.strip()), "blank_source_row")
            result.append(decode_json(line))
    return result


def _index(rows, key, code):
    result = {}
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get(key), str) and bool(row[key])
                and row[key] not in result, code)
        result[row[key]] = row
    return result


def _csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(checked_path(path), "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)), "csv_fields_invalid")
        yield set(reader.fieldnames)
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), "csv_row_invalid")
            yield row


def _integer(value, code):
    require(type(value) in {int, str} and not isinstance(value, bool), code)
    try:
        result = int(value)
    except (ValueError, TypeError):
        raise PortableError(code) from None
    require(str(result) == str(value) and result > 0, code)
    return result


def _source_setup(root, fixture):
    if fixture is None:
        require(root == checked_path(ROOT), "formal_root_override_forbidden")
        sources = {role: {"path": safe_child(root, relative), "sha256": digest}
                   for role, (relative, digest) in SOURCE_SPECS.items()}
        return sources, dict(FORMAL_COUNTS), dict(FORMAL_PRIMITIVES), root / "src", root / "mimic-cxr-images", "formal"
    require(isinstance(fixture, SyntheticFixture)
            and fixture.declaration == "synthetic-only-no-clinical-data", "explicit_synthetic_fixture_required")
    require(set(fixture.sources) == set(SOURCE_SPECS), "fixture_source_closure_invalid")
    require(set(fixture.expected_counts) == set(FORMAL_COUNTS)
            and all(type(x) is int and x > 0 for x in fixture.expected_counts.values()), "fixture_counts_invalid")
    require(set(fixture.expected_primitives) <= set(FORMAL_PRIMITIVES)
            and sum(fixture.expected_primitives.values()) == fixture.expected_counts["task_count"], "fixture_primitives_invalid")
    return fixture.sources, dict(fixture.expected_counts), dict(fixture.expected_primitives), checked_path(fixture.native_src), checked_path(fixture.image_root), "synthetic"


def _freeze_sources(root, sources):
    paths, pins = {}, []
    for role in SOURCE_SPECS:
        entry = sources[role]
        require(isinstance(entry, dict) and set(entry) == {"path", "sha256"}
                and isinstance(entry["sha256"], str) and HEX64.fullmatch(entry["sha256"]), "source_spec_invalid")
        path = checked_path(entry["path"])
        require(path.is_relative_to(root), "source_boundary_invalid")
        pin = fingerprint(path, role)
        require(pin["sha256"] == entry["sha256"], "source_anchor_mismatch")
        paths[role] = path
        pins.append(pin)
    return paths, pins


def _load_sources(paths, counts, primitives):
    frozen = read_json(paths["source_manifest"])
    require(isinstance(frozen, dict) and frozen.get("version") == "local-systemone-freeze-v1"
            and frozen.get("status") == "complete" and frozen.get("question_key") == "answer", "frozen_manifest_invalid")
    outputs = frozen.get("outputs")
    require(isinstance(outputs, list), "frozen_outputs_invalid")
    for role, relative in (("text", "tasks/text.jsonl"), ("selected", "selected_item_ids.json")):
        entries = [entry for entry in outputs if entry.get("relative_path") == relative]
        require(len(entries) == 1, "frozen_output_binding_invalid")
        pin, entry = fingerprint(paths[role]), entries[0]
        require(entry.get("path") == str(paths[role]) and all(entry.get(k) == pin[k] for k in ("sha256", "size_bytes")), "frozen_output_binding_invalid")
    condition = frozen.get("conditions", {}).get("text", {})
    require(condition.get("path") == str(paths["text"]) and condition.get("count") == counts["task_count"]
            and condition.get("case_count") == counts["case_count"], "frozen_text_counts_invalid")
    selected = read_json(paths["selected"])
    require(isinstance(selected, dict) and set(selected) == {"item_ids"}
            and isinstance(selected["item_ids"], list)
            and all(isinstance(x, str) and x for x in selected["item_ids"]), "selected_schema_invalid")
    selected = selected["item_ids"]
    require(len(selected) == len(set(selected)) == counts["task_count"], "selected_count_invalid")
    rows = read_jsonl(paths["text"])
    ids, cases, prim = [], set(), Counter()
    for row in rows:
        require(isinstance(row, dict) and tuple(row) == SOURCE_FIELDS, "frozen_text_fields_invalid")
        item, case = row["item_id"], row["case_id"]
        require(isinstance(item, str) and isinstance(case, str) and bool(case)
                and row["condition"] == "text" and row["unit_id"] == "text:" + item, "frozen_text_identity_invalid")
        require(row["input_sha256"] == base_input_sha256(row["state"], row["question"]), "frozen_text_hash_invalid")
        metadata = row["metadata"]
        require(isinstance(metadata, dict) and set(metadata) == {"dataset", "item", "case"}
                and metadata["dataset"] == "v3-mm" and metadata["item"].get("item_id") == item
                and metadata["item"].get("primitive") == row["question"].get("type")
                and metadata["case"].get("case_id") == case, "frozen_metadata_identity_invalid")
        ids.append(item)
        cases.add(case)
        prim[row["question"]["type"]] += 1
    require(len(ids) == len(set(ids)) == counts["task_count"] and set(ids) == set(selected), "selected_text_set_mismatch")
    # selected 文件顺序与冻结 text 行序本就不同；仅冻结 text 的行序是投影顺序。
    ordered = json.dumps(ids, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    require(sha(ordered) == condition.get("ordered_item_ids_sha256"), "frozen_text_order_mismatch")
    require(len(cases) == counts["case_count"] and dict(prim) == primitives, "frozen_denominator_mismatch")
    public = _index(_jsonl_gz(paths["cases"]), "case_id", "cases_identity_invalid")
    private = _index(_jsonl_gz(paths["private"]), "case_id", "private_identity_invalid")
    require(set(public) == set(private) and cases <= set(public), "case_source_closure_invalid")
    assembly = read_json(paths["assembly"])
    for role, key in (("cases", "cases"), ("private", "cases_private")):
        require(assembly.get("files_sha256", {}).get(key) == hashfile(paths[role]), "assembly_source_hash_mismatch")
    images = read_json(paths["image_manifest"])
    require(isinstance(images, dict) and set(images) == {p["image"] for p in private.values()}, "source_image_manifest_closure_invalid")
    for relative, entry in images.items():
        require(isinstance(relative, str) and SOURCE_PATH.fullmatch(relative)
                and isinstance(entry, dict) and set(entry) == {"sha256", "bytes"}
                and isinstance(entry["sha256"], str) and HEX64.fullmatch(entry["sha256"])
                and type(entry["bytes"]) is int and entry["bytes"] > 0, "source_image_manifest_invalid")
    for row in rows:
        cid = row["case_id"]
        case = public[cid]
        require(set(case) == {"case_id", "track", "view", "report"}
                and case["view"] in {"AP", "PA"}
                and row["metadata"]["case"] == {k: case[k] for k in ("case_id", "track", "view")}, "case_metadata_mismatch")
    return rows, public, private, images


def _associations(rows, public, private, images, paths, counts, profile):
    selected_cases = list(dict.fromkeys(row["case_id"] for row in rows))
    case_map, groups = {}, {}
    for cid in selected_cases:
        source = private[cid]
        require(set(source) == {"case_id", "image", "image_size", "study_id", "subject_id", "encounter", "report_match"}, "private_fields_invalid")
        relative = source["image"]
        require(isinstance(relative, str) and SOURCE_PATH.fullmatch(relative), "source_image_path_invalid")
        match = SOURCE_PATH.fullmatch(relative)
        subject, study = _integer(source["subject_id"], "subject_invalid"), _integer(source["study_id"], "study_invalid")
        require(type(source["subject_id"]) is int and type(source["study_id"]) is int
                and int(match[2]) == subject and int(match[3]) == study and match[1] == match[2][:2], "patient_study_path_mismatch")
        size = source["image_size"]
        require(isinstance(size, list) and len(size) == 2 and all(type(n) is int and n > 0 for n in size), "source_dimensions_invalid")
        require(isinstance(source["encounter"], str) and source["encounter"], "encounter_invalid")
        case_uid = "c_" + uuid.uuid4().hex
        view = public[cid]["view"]
        if relative not in groups:
            groups[relative] = {"image_id": "i_" + uuid.uuid4().hex, "identity": (subject, study, view, tuple(size)), "cases": [], "encounters": set()}
        group = groups[relative]
        require(group["identity"] == (subject, study, view, tuple(size))
                and source["encounter"] not in group["encounters"] and len(group["cases"]) < 2, "image_reuse_identity_invalid")
        group["cases"].append(case_uid)
        group["encounters"].add(source["encounter"])
        case_map[cid] = {"case_uid": case_uid, "case_id": cid, "image_id": group["image_id"],
                         "subject_id": subject, "study_id": study, "encounter": source["encounter"], "view": view}
    require(len(groups) == counts["image_count"], "selected_image_count_mismatch")
    require(len({g["image_id"] for g in groups.values()}) == len(groups)
            and len({c["case_uid"] for c in case_map.values()}) == len(case_map), "opaque_id_collision")
    inventory_iter = iter(_csv(paths["inventory"]))
    require(next(inventory_iter) == INVENTORY_FIELDS, "inventory_fields_invalid")
    inventory = {}
    seen_inventory = set()
    for entry in inventory_iter:
        relative = entry["path"]
        require(relative not in seen_inventory, "inventory_duplicate_path")
        seen_inventory.add(relative)
        if relative in groups:
            require(entry["decode_ok"] == "True" and entry["source_dimensions_match"] == "True"
                    and not entry["error"], "source_inventory_rejected")
            group, manifest = groups[relative], images[relative]
            width, height = (_integer(entry[k], "inventory_dimensions_invalid") for k in ("width", "height"))
            require((width, height) == group["identity"][3] and entry["mode"] == "L"
                    and entry["sha256"] == manifest["sha256"]
                    and _integer(entry["bytes"], "inventory_bytes_invalid") == manifest["bytes"], "inventory_source_mismatch")
            inventory[relative] = entry
    require(set(inventory) == set(groups), "inventory_selected_missing")
    by_dicom = {Path(relative).stem: relative for relative in groups}
    require(len(by_dicom) == len(groups), "source_dicom_collision")
    metadata_iter = iter(_csv(paths["metadata"]))
    require(METADATA_FIELDS <= next(metadata_iter), "metadata_fields_invalid")
    seen_metadata = set()
    for entry in metadata_iter:
        dicom = entry["dicom_id"]
        if dicom not in by_dicom:
            continue
        require(dicom not in seen_metadata, "metadata_duplicate_dicom")
        seen_metadata.add(dicom)
        relative = by_dicom[dicom]
        subject, study, view, size = groups[relative]["identity"]
        require(_integer(entry["subject_id"], "metadata_identity_invalid") == subject
                and _integer(entry["study_id"], "metadata_identity_invalid") == study
                and entry["ViewPosition"] == view
                and (_integer(entry["Columns"], "metadata_dimensions_invalid"),
                     _integer(entry["Rows"], "metadata_dimensions_invalid")) == size, "metadata_source_mismatch")
    require(seen_metadata == set(by_dicom), "metadata_selected_missing")
    if profile == "formal":
        require(Counter(c["view"] for c in case_map.values()) == {"PA": 4068, "AP": 3447}
                and Counter(g["identity"][2] for g in groups.values()) == {"PA": 4018, "AP": 3361}
                and Counter(len(g["cases"]) for g in groups.values()) == {1: 7243, 2: 136}, "formal_view_reuse_mismatch")
    return case_map, groups


def _metadata(row, native):
    primitive = row["question"]["type"]
    schemas = native[0]
    classes = {"choice": schemas.ChoiceCriteria, "noul": schemas.NoulCriteria, "score": schemas.ScoreCriteria}
    require(primitive in classes, "primitive_invalid")
    try:
        criteria = classes[primitive].model_validate(row["metadata"]["item"]["criteria"]).model_dump(mode="json")
    except Exception:
        raise PortableError("native_metadata_invalid") from None
    return {"primitive": primitive, "criteria": criteria}


def _write_rows(path, rows):
    # 每个文件先完整写入独立 staging；最终发布拒覆盖。
    write_bytes(path, b"".join(jsonbytes(row) + b"\n" for row in rows), exclusive=True)


def _copy(source, destination):
    # 此闭包仅为少量代码；图像由 pipeline 流程独立创建。
    write_bytes(destination, checked_path(source).read_bytes(), exclusive=True)


def _release(profile):
    if profile == "synthetic":
        return {"status": "blocked", "basis": "synthetic_fixture_not_for_model_execution", "synthetic_only": True}
    return {"status": "approved", "basis": "user_confirmed_authorized_comparative_vlm_experiment",
            "authorized_use": "original_agent_original_environment_typesafe_only",
            "data_use_authorization": "user_granted_actual_local_image_packaging_and_original_service_execution",
            "upstream_deidentification_statement": "MIMIC-CXR-JPG_v2.0.0_HIPAA_Safe_Harbor_README",
            "additional_pixel_privacy_certification_claimed": False}


def _zip_package(package, archive, manifest, out, source_pins):
    expected = {**manifest["files"], "manifest.json": {"sha256": hashfile(package / "manifest.json"), "size_bytes": (package / "manifest.json").stat().st_size}}
    require(disk_files(package) == set(expected), "zip_source_closure_mismatch")
    temporary = safe_child(out, ".staging") / (uuid.uuid4().hex + ".zip.part")
    temporary.parent.mkdir(mode=0o700, exist_ok=True)
    with temporary.open("xb") as stream:
        os.chmod(temporary, 0o600)
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zipped:
            for relative in sorted(expected):
                path = safe_child(package, relative)
                require(path.stat().st_size == expected[relative]["size_bytes"]
                        and hashfile(path) == expected[relative]["sha256"], "zip_source_pin_mismatch")
                info = zipfile.ZipInfo("package/" + relative, date_time=(2026, 10, 15, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source, zipped.open(info, "w", force_zip64=True) as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(block)
        stream.flush()
        os.fsync(stream.fileno())
    with zipfile.ZipFile(temporary) as zipped:
        names = zipped.namelist()
        require(len(names) == len(set(names)) and set(names) == {"package/" + p for p in expected}, "zip_member_closure_mismatch")
        for info in zipped.infolist():
            relative = info.filename.removeprefix("package/")
            require(stat.S_ISREG(info.external_attr >> 16) and not info.flag_bits & 1
                    and info.file_size == expected[relative]["size_bytes"], "zip_member_invalid")
            digest, size = hashlib.sha256(), 0
            with zipped.open(info) as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            require(digest.hexdigest() == expected[relative]["sha256"] and size == info.file_size, "zip_member_hash_mismatch")
    # Recheck the full source chain after streaming ZIP verification but before
    # publishing any official target name. A changing source leaves only staging.
    unchanged(source_pins)
    # hard-link publication is exclusive and atomic, never os.replace over an existing ZIP.
    os.link(temporary, archive, follow_symlinks=False)
    temporary.unlink()
    fd = os.open(str(archive.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return fingerprint(archive)


def build_bundle(out, archive=None, *, root=ROOT, fixture=None):
    """构建 package 与本地回执；真实图像构建由主协调者显式统一执行。

    archive=None 不生成 ZIP。正式完整包按用户确认的实验许可归档；
    合成夹具仅允许 local-only_*.zip，不可冒充正式图像交付。
    """
    root, out = checked_path(root), checked_path(out)
    sources, counts, primitives, native_src, image_root, profile = _source_setup(root, fixture)
    require(out != root and out.is_relative_to(root / "runs"), "output_boundary_invalid")
    require(not out.exists(), "output_already_exists")
    archive = checked_path(archive) if archive is not None else None
    if archive is not None:
        require(archive.parent.is_dir() and archive.suffix == ".zip"
                and archive.is_relative_to(root) and not archive.is_relative_to(out)
                and (archive.name.startswith("local-only_") or profile == "formal" and archive == root / TARGET_NAME), "archive_boundary_invalid")
        require(not archive.exists() and not archive.with_name(archive.name + ".sha256").exists(), "output_already_exists")
    out.mkdir(mode=0o700, parents=False)
    package = out / "package"
    package.mkdir(mode=0o700)
    exclusions = []
    source_image_pins = []
    started = utc()
    try:
        dependency = dependency_preflight()
        paths, input_pins = _freeze_sources(root, sources)
        require(image_root.is_relative_to(root), "image_root_boundary_invalid")
        code_root = checked_path(Path(__file__).parent)
        copies = {name: code_root / name for name in BASE_FILES if name.endswith(".py") and "/" not in name}
        copies.update({name: code_root / name for name in ("README_ZH.md", "requirements.txt")})
        copies.update({"src/jev2llm_benchmark/" + name: safe_child(native_src / "jev2llm_benchmark", name) for name in NATIVE_FILES})
        code_pins = [fingerprint(path, "code") for path in copies.values()]
        rows, public, private, source_images = _load_sources(paths, counts, primitives)
        case_map, groups = _associations(rows, public, private, source_images, paths, counts, profile)
        native = native_modules(native_src)
        for relative, path in copies.items():
            _copy(path, safe_child(package, relative))
        _write_rows(out / "local_case_mapping.jsonl", case_map.values())
        images, image_mappings = {}, []
        affected = defaultdict(list)
        units = []
        for ordinal, row in enumerate(rows):
            unit = "u_" + uuid.uuid4().hex
            units.append(unit)
            affected[private[row["case_id"]]["image"]].append(unit)
        require(len(set(units)) == len(units), "opaque_id_collision")
        def prepare_one(entry):
            relative, group = entry
            pin = None
            try:
                source = safe_child(image_root, relative)
                image_id = group["image_id"]
                target = safe_child(package, "images/" + image_id + ".jpg")
                pin = fingerprint(source, "source_image")
                require(pin["sha256"] == source_images[relative]["sha256"]
                        and pin["size_bytes"] == source_images[relative]["bytes"], "source_image_pin_mismatch")
                pin["image_id"] = image_id
                derived = process_image(source, target)
                processing = derived["processing"]
                require(processing["source_sha256"] == pin["sha256"]
                        and processing["source_bytes"] == pin["size_bytes"]
                        and (processing["source_width"], processing["source_height"]) == group["identity"][3]
                        and processing["source_mode"] == "L", "source_decode_inventory_mismatch")
                return relative, group, pin, derived, None
            except Exception as exc:
                return relative, group, pin, None, _error_code(exc)

        # 图像相互独立；少量本地线程重叠 NAS 读写，不改变顺序、像素或题集。
        with ThreadPoolExecutor(max_workers=8) as pool:
            for relative, group, pin, derived, error in pool.map(prepare_one, groups.items()):
                image_id = group["image_id"]
                if pin is not None:
                    source_image_pins.append(pin)
                if error is not None:
                    exclusions.append({"image_id": image_id, "case_uids": group["cases"],
                                       "unit_ids": affected[relative], "error_code": error})
                    continue
                source = safe_child(image_root, relative)
                image = {"image_id": image_id, "path": "images/" + image_id + ".jpg", **derived,
                         "view": group["identity"][2], "case_uids": group["cases"]}
                images[image_id] = image
                image_mappings.append({"image_id": image_id, "source_relative_path": relative,
                                       "source_path": str(source), "source_sha256": pin["sha256"],
                                       "source_bytes": pin["size_bytes"], "case_uids": group["cases"]})
        _write_rows(package / "exclusions.jsonl", exclusions)
        _write_rows(out / "local_image_mapping.jsonl", image_mappings)
        _write_rows(package / "image_manifest.jsonl", images.values())
        local_pins = {"source_manifest": next(p for p in input_pins if p["role"] == "source_manifest"),
                      "inputs": input_pins, "code": code_pins, "source_images": source_image_pins}
        write_json(out / "local_source_pins.json", local_pins, exclusive=True)
        require(not exclusions and len(images) == counts["image_count"], "source_image_exclusions_block_complete_reproduction")
        tasks, mappings = {}, []
        for ordinal, (unit, row) in enumerate(zip(units, rows)):
            case = case_map[row["case_id"]]
            image = images[case["image_id"]]
            task = project_task(row, unit, case["case_uid"], image, _metadata(row, native))
            parser_item(task["parser_metadata"], payload_for(task), native)
            tasks[unit] = task
            mappings.append({"unit_id": unit, "source_unit_id": row["unit_id"], "item_id": row["item_id"],
                             "case_id": row["case_id"], "case_uid": case["case_uid"], "source_path": str(paths["text"]),
                             "source_ordinal": ordinal, "base_input_sha256": task["base_input_sha256"], "input_sha256": task["input_sha256"]})
        _write_rows(package / "tasks.jsonl", tasks.values())
        _write_rows(out / "local_unit_mapping.jsonl", mappings)
        write_json(package / "smokelist.json", smoke_units(SimpleNamespace(tasks=tasks, images=images)), exclusive=True)
        release = _release(profile)
        binding = {role + "_sha256": pin["sha256"] for role, pin in ((p["role"], p) for p in input_pins)}
        binding["version"] = "frozen-text-selected-case-inventory-metadata-v1"
        files = {relative: {"sha256": hashfile(safe_child(package, relative)),
                            "size_bytes": safe_child(package, relative).stat().st_size} for relative in sorted(disk_files(package))}
        require(set(files) == set(BASE_FILES) | {im["path"] for im in images.values()}, "builder_package_closure_mismatch")
        manifest = {"format": FORMAT, "profile": profile, "model": MODEL, "endpoint": ENDPOINT,
                    **counts, "arms": {"text_image": counts["task_count"]}, "primitive_counts": primitives,
                    "max_posts": counts["task_count"], "source_binding": binding, "release": release, "files": files,
                    "image_preprocessing": "original_vlm_grayscale_max1024_lanczos_jpeg90_with_explicit_exif_rotation",
                    "restricted_use": "original_authorized_agent_environment_and_TypeSafe_service_only"}
        unchanged(input_pins + code_pins + source_image_pins)
        write_json(package / "manifest.json", manifest, exclusive=True)
        package_digest = hashfile(package / "manifest.json")
        pkg = validate_package(package, package_digest, allow_fixture=profile == "synthetic")
        unchanged(input_pins + code_pins + source_image_pins)
        archive_pin = None
        formal_requested = archive == root / TARGET_NAME if archive is not None else False
        if archive is not None and (release["status"] == "approved" or not formal_requested):
            require(not formal_requested or profile == "formal", "synthetic_formal_archive_forbidden")
            archive_pin = _zip_package(package, archive, manifest, out,
                                       input_pins + code_pins + source_image_pins)
            write_bytes(archive.with_name(archive.name + ".sha256"),
                        (archive_pin["sha256"] + "  " + archive.name + "\n").encode(), exclusive=True)
        receipt = {"status": "technical_complete_release_blocked" if release["status"] == "blocked" else "complete",
                   "started_utc": started, "completed_utc": utc(), "profile": profile, **counts,
                   "arms": manifest["arms"], "primitive_counts": primitives, "max_posts": counts["task_count"],
                   "exclusion_count": 0, "release": release, "technical_integrity": "passed",
                   "manifest_sha256": package_digest, "package_file_count": len(files) + 1,
                   "package_bytes": sum(p["size_bytes"] for p in files.values()) + (package / "manifest.json").stat().st_size,
                   "source_inputs_unchanged": True, "source_image_hash_decode_checked": len(source_image_pins),
                   "local_mappings_exported": False, "formal_delivery_created": bool(formal_requested and archive_pin),
                   "formal_archive_request_blocked": bool(formal_requested and release["status"] == "blocked"),
                   "archive": ({"sha256": archive_pin["sha256"], "size_bytes": archive_pin["size_bytes"],
                                "name": archive.name, "local_only": not formal_requested} if archive_pin else None),
                   "maximum_request_sizes": pkg.maximum_request_sizes, "dependency_preflight": dependency,
                   "network_calls": 0, "model_requests": 0, "uploads": 0, "gpu_calls": 0,
                   "fresh_dependency_install_tested": False, "external_service_compatibility_tested": False}
        write_json(out / "build_receipt.json", receipt, exclusive=True)
        return receipt
    except Exception as exc:
        if not (package / "exclusions.jsonl").exists():
            exclusions.append({"error_code": _error_code(exc), "scope": "complete_selected_denominator",
                               "affected_task_count": counts["task_count"], "affected_case_count": counts["case_count"],
                               "affected_image_count": counts["image_count"]})
            _write_rows(package / "exclusions.jsonl", exclusions)
        write_json(out / "build_failure.json", {"status": "blocked", "started_utc": started, "completed_utc": utc(),
                   "error_code": _error_code(exc), "expected": counts, "exclusion_count": len(exclusions),
                   "release": {"status": "blocked", "basis": "technical_build_incomplete"},
                   "formal_delivery_created": False, "network_calls": 0, "model_requests": 0, "uploads": 0, "gpu_calls": 0}, exclusive=True)
        raise PortableError(_error_code(exc)) from None


def _error_code(exc):
    return str(exc) if isinstance(exc, PortableError) and re.fullmatch(r"[a-z][a-z0-9_]{1,100}", str(exc)) else "builder_operation_failed"


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线打包已获许可的原 VLM 完整带图判断测试，不调用模型。")
    parser.add_argument("--out", required=True, type=Path, help="项目 runs/ 下不存在的新目录")
    parser.add_argument("--zip", type=Path, help="精确正式目标或明确 local-only_*.zip 技术归档；默认不归档")
    args = parser.parse_args(argv)
    try:
        receipt = build_bundle(args.out, args.zip)
        print(jsonbytes({key: receipt[key] for key in ("status", "profile", "task_count", "case_count", "image_count", "exclusion_count", "manifest_sha256", "formal_delivery_created", "archive", "network_calls", "uploads", "gpu_calls")}).decode())
        return 0 if receipt["formal_delivery_created"] else 3
    except Exception as exc:
        print(jsonbytes({"status": "blocked", "error_code": _error_code(exc)}).decode())
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
