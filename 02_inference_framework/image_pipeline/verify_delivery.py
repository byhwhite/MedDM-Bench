#!/usr/bin/env python3
"""可信入口离线检查 ZIP；不导入或执行待验归档内的执行器。"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import stat
import zipfile

from common import (NATIVE_FILES, checked_path, decode_json, disk_files, hashfile, jsonbytes,
                    read_json, require, safe_child, sha)
from request_protocol import CODE_FILES, FORMAT, validate_package

HERE = Path(__file__).resolve().parent
MAX_EXPANDED = 16 * 1024**3
MAX_FILES = 200_000


def member_name(info):
    name = info.filename
    require(isinstance(name, str) and name and "\\" not in name and "\x00" not in name
            and getattr(info, "orig_filename", name) == name, "zip_name_invalid")
    require(not name.startswith("/") and not re.match(r"^[A-Za-z]:", name), "zip_absolute_path")
    require(all(piece not in {"", ".", ".."} for piece in name.split("/")), "zip_path_traversal")
    require(not info.is_dir(), "zip_directory_entry_unnecessary")
    mode = (info.external_attr >> 16) & 0xFFFF
    require(stat.S_IFMT(mode) in {0, stat.S_IFREG}, "zip_special_member")
    require(not info.flag_bits & 1, "zip_encrypted_member")
    return name


def archive_inventory(archive, *, max_expanded=MAX_EXPANDED, max_files=MAX_FILES):
    infos = archive.infolist()
    require(0 < len(infos) <= max_files, "zip_member_limit")
    names = [member_name(info) for info in infos]
    require(len(names) == len(set(names)), "zip_duplicate_member")
    require(sum(info.file_size for info in infos) <= max_expanded, "zip_expanded_limit")
    require(all(info.compress_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED} for info in infos), "zip_compression_invalid")
    name_set = set(names)
    require(not any(parent.as_posix() in name_set for name in names for parent in Path(name).parents
                    if parent.as_posix() != "."), "zip_file_directory_collision")
    return dict(zip(names, infos))


def digest_member(archive, info):
    if isinstance(info, str):
        info = archive.getinfo(info)
    digest, size = hashlib.sha256(), 0
    with archive.open(info) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            require(size <= info.file_size, "zip_member_overrun")
            digest.update(block)
    require(size == info.file_size, "zip_member_size_mismatch")
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def extract_checked(archive_path, destination, expected_files, *, max_expanded=MAX_EXPANDED):
    destination = checked_path(destination)
    require(not destination.exists(), "extract_destination_must_be_new")
    with zipfile.ZipFile(checked_path(archive_path)) as archive:
        inventory = archive_inventory(archive, max_expanded=max_expanded)
        require(set(inventory) == set(expected_files), "zip_file_closure_mismatch")
        for name, expected in expected_files.items():
            require(digest_member(archive, inventory[name]) == expected, "zip_file_hash_mismatch")
        destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in inventory:
            target = safe_child(destination, name)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with archive.open(name) as reader, target.open("xb") as writer:
                import os
                os.chmod(target, 0o600)
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(block)
                writer.flush()
                os.fsync(writer.fileno())
    return destination


def trusted_code_pins():
    result = {name: {"sha256": hashfile(HERE / name), "size_bytes": (HERE / name).stat().st_size} for name in CODE_FILES}
    candidates = [HERE / "src/jev2llm_benchmark",
                  HERE.parents[1] / "runs/jev-final-gap-package-20261012/src/jev2llm_benchmark",
                  HERE.parents[1] / "src/jev2llm_benchmark"]
    native = next((p for p in candidates if all((p / n).is_file() for n in NATIVE_FILES)), None)
    require(native is not None, "trusted_native_closure_missing")
    for name in NATIVE_FILES:
        result["src/jev2llm_benchmark/" + name] = {"sha256": hashfile(native / name), "size_bytes": (native / name).stat().st_size}
    return result


def verify_bundle(archive_path, destination, expected_zip_sha256, expected_manifest_sha256=None, *, allow_fixture=False):
    require(isinstance(expected_zip_sha256, str) and hashfile(archive_path) == expected_zip_sha256, "zip_trust_anchor_mismatch")
    with zipfile.ZipFile(checked_path(archive_path)) as archive:
        inventory = archive_inventory(archive)
        require("package/manifest.json" in inventory and inventory["package/manifest.json"].file_size <= 16 * 1024**2, "zip_manifest_missing_or_large")
        raw = archive.read("package/manifest.json")
        digest = sha(raw)
        if expected_manifest_sha256 is not None:
            require(digest == expected_manifest_sha256, "manifest_trust_anchor_mismatch")
        manifest = decode_json(raw)
        require(manifest.get("format") == FORMAT and isinstance(manifest.get("files"), dict), "zip_manifest_contract_invalid")
        for name, pin in trusted_code_pins().items():
            require(manifest["files"].get(name) == pin, "untrusted_archive_code")
        expected = {"package/" + name: pin for name, pin in manifest["files"].items()}
        expected["package/manifest.json"] = {"sha256": digest, "size_bytes": len(raw)}
        require(set(inventory) == set(expected), "zip_file_closure_mismatch")
    extract_checked(archive_path, destination, expected)
    pkg = validate_package(Path(destination) / "package", digest, allow_fixture=allow_fixture)
    return {"verified": True, "zip_sha256": expected_zip_sha256, "manifest_sha256": digest,
            "archive_members": len(expected), "task_count": len(pkg.tasks), "case_count": pkg.manifest["case_count"],
            "image_count": len(pkg.images), "arms": pkg.manifest["arms"], "primitive_counts": pkg.manifest["primitive_counts"],
            "max_posts": pkg.manifest["max_posts"], "release": pkg.manifest["release"],
            "maximum_request_sizes": pkg.maximum_request_sizes,
            "model_requests": 0, "gpu_workers_started": 0, "uploads": 0}


def verify_return(archive_path, destination, package, expected_manifest_sha256, *, allow_fixture=False):
    from portable_runner import verify_work
    pkg = validate_package(package, expected_manifest_sha256, allow_fixture=allow_fixture)
    with zipfile.ZipFile(checked_path(archive_path)) as archive:
        inventory = archive_inventory(archive)
        require("return_manifest.json" in inventory and inventory["return_manifest.json"].file_size <= 64 * 1024**2, "return_manifest_missing_or_large")
        raw = archive.read("return_manifest.json")
        manifest = decode_json(raw)
        require(manifest.get("format") == "jev-vlm-image-return-20261015-v1"
                and manifest.get("package_format") == FORMAT
                and manifest.get("manifest_sha256") == pkg.manifest_sha256, "return_package_mismatch")
        files = manifest.get("files")
        require(isinstance(files, dict) and all(name.startswith("work/") for name in files), "return_file_scope")
        expected = dict(files)
        expected["return_manifest.json"] = {"sha256": sha(raw), "size_bytes": len(raw)}
    extract_checked(archive_path, destination, expected)
    work = Path(destination) / "work"
    before = {name: {"sha256": hashfile(work / name), "size_bytes": (work / name).stat().st_size} for name in disk_files(work)}
    result = verify_work(pkg, work, read_only=True)
    after = {name: {"sha256": hashfile(work / name), "size_bytes": (work / name).stat().st_size} for name in disk_files(work)}
    require(before == after, "verification_modified_evidence")
    require(manifest.get("summary") == result, "return_verification_summary_mismatch")
    return {**result, "evidence_unchanged": True, "zip_sha256": hashfile(archive_path), "new_requests": 0}


def verify_projection(package, build_root, base_tasks_file):
    """研究端逐题对照冻结基底；不把本地映射或原文输出到验收回执。"""
    import copy
    from common import read_jsonl
    from request_protocol import IMAGE_FIELD, IMAGE_PATH, base_input_sha256
    pkg = validate_package(package)
    mapping = read_jsonl(checked_path(build_root) / "local_unit_mapping.jsonl")
    bases = read_jsonl(base_tasks_file)
    require(len(mapping) == len(bases) == len(pkg.tasks), "projection_denominator_mismatch")
    images = {row["image_id"]: row for row in read_jsonl(Path(build_root) / "local_image_mapping.jsonl")}
    cases = {row["case_uid"]: row for row in read_jsonl(Path(build_root) / "local_case_mapping.jsonl")}
    for ordinal, (unit, task) in enumerate(pkg.tasks.items()):
        link, source = mapping[ordinal], bases[ordinal]
        require(link["source_ordinal"] == ordinal and link["unit_id"] == unit
                and link["source_unit_id"] == source["unit_id"] and link["item_id"] == source["item_id"]
                and link["case_id"] == source["case_id"] and link["case_uid"] == task["case_uid"], "local_mapping_identity_mismatch")
        state, question = copy.deepcopy(task["state"]), copy.deepcopy(task["question"])
        added_image = state.pop(IMAGE_FIELD)
        original = source["question"]["instructions"]["evidence_reference"]
        require(question["instructions"]["evidence_reference"] == original[:-1] + ", `" + IMAGE_PATH + "`.", "evidence_patch_not_minimal")
        question["instructions"]["evidence_reference"] = original
        require(jsonbytes(state) == jsonbytes(source["state"]) and jsonbytes(question) == jsonbytes(source["question"]), "original_input_or_order_changed")
        require(task["base_input_sha256"] == source["input_sha256"] == base_input_sha256(state, question)
                and link["base_input_sha256"] == task["base_input_sha256"] and link["input_sha256"] == task["input_sha256"], "projection_hash_mismatch")
        case = cases[task["case_uid"]]
        iid = task["image_ids"][0]
        require(case["case_id"] == source["case_id"] and case["image_id"] == iid
                and case["view"] == added_image[0]["view"] == source["metadata"]["case"]["view"], "projection_image_case_mismatch")
        require(pkg.images[iid]["processing"]["source_sha256"] == images[iid]["source_sha256"], "projection_source_image_hash_mismatch")
        primitive = source["question"]["type"]
        classes = {"choice": pkg.native[0].ChoiceCriteria, "noul": pkg.native[0].NoulCriteria, "score": pkg.native[0].ScoreCriteria}
        criteria = classes[primitive].model_validate(source["metadata"]["item"]["criteria"]).model_dump(mode="json")
        require(task["parser_metadata"] == {"primitive": primitive, "criteria": criteria}, "projection_native_parser_changed")
    return {"verified": True, "all_tasks_recompared_to_frozen_source": True, "task_count": len(pkg.tasks),
            "case_count": len(cases), "image_count": len(images), "original_text_question_and_order_preserved": True,
            "only_image_reference_and_evidence_patch": True, "gold_exported": False, "local_mapping_exported": False,
            "model_requests": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["bundle", "return", "offline"])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--extract-to", type=Path)
    parser.add_argument("--expected-zip-sha256")
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--package", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "bundle":
            require(args.archive is not None and args.extract_to is not None and args.expected_zip_sha256 is not None, "archive_trust_anchor_required")
            result = verify_bundle(args.archive, args.extract_to, args.expected_zip_sha256, args.expected_manifest_sha256)
        elif args.mode == "return":
            require(args.archive is not None and args.extract_to is not None and args.package is not None
                    and args.expected_manifest_sha256 is not None, "return_arguments_required")
            result = verify_return(args.archive, args.extract_to, args.package, args.expected_manifest_sha256)
        else:
            require(args.package is not None and args.expected_manifest_sha256 is not None, "package_trust_anchor_required")
            pkg = validate_package(args.package, args.expected_manifest_sha256)
            result = {"verified": True, "task_count": len(pkg.tasks), "case_count": pkg.manifest["case_count"],
                      "image_count": len(pkg.images), "arms": pkg.manifest["arms"], "release": pkg.manifest["release"],
                      "maximum_request_sizes": pkg.maximum_request_sizes, "model_requests": 0}
        print(jsonbytes(result).decode())
        return 0
    except Exception as exc:
        from common import PortableError
        code = str(exc) if isinstance(exc, PortableError) else "offline_check_failed_" + type(exc).__name__
        print(jsonbytes({"verified": False, "error_code": code}).decode())
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
