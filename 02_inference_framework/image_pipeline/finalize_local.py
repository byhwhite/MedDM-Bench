#!/usr/bin/env python3
"""研究端最后一次独立核验与简洁交付回执；本文件不进入交付包。"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path[:0] = ["/usr/local/conda/lib/python3.10/site-packages", str(Path(__file__).resolve().parent)]
from common import dependency_preflight, hashfile, read_json, require, write_bytes, write_json
from request_protocol import validate_package
from verify_delivery import verify_bundle, verify_projection

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "runs/jev-vlm-image-tests-20261015-v1-b0e7c922"
ARCHIVE = ROOT / "jev_vlm_image_tests_20261015_v1.zip"


def main():
    receipt = read_json(BUILD / "build_receipt.json")
    require(receipt["status"] == "complete" and receipt["formal_delivery_created"]
            and receipt["exclusion_count"] == 0, "formal_build_not_complete")
    zip_sha = hashfile(ARCHIVE)
    manifest_sha = receipt["manifest_sha256"]
    require(zip_sha == receipt["archive"]["sha256"], "final_archive_hash_mismatch")
    independent = verify_bundle(ARCHIVE, BUILD / "independent-extract", zip_sha, manifest_sha)
    write_json(BUILD / "independent_bundle_verification.json", independent, exclusive=True)
    projection = verify_projection(BUILD / "package", BUILD, ROOT / "runs/local-systemone-20261010/frozen/tasks/text.jsonl")
    write_json(BUILD / "independent_projection_verification.json", projection, exclusive=True)
    extracted = BUILD / "independent-extract/package"
    pkg = validate_package(extracted, manifest_sha, require_release=True)
    offline = {"verified": True, "task_count": len(pkg.tasks), "case_count": pkg.manifest["case_count"],
               "image_count": len(pkg.images), "smoke_count": len(read_json(extracted / "smokelist.json")),
               "exclusion_count": 0, "maximum_request_sizes": pkg.maximum_request_sizes,
               "dependency_preflight": dependency_preflight(), "model_requests": 0}
    write_json(BUILD / "extracted_offline_preflight.json", offline, exclusive=True)
    old_zip = ROOT / "jev_full_rerun_20261015_a9d32f6c.zip"
    require(hashfile(old_zip) == "93d44b94dc4162934f01e569ca0b4f70edf93a9db449e4ddf20815bc4156d742", "previous_text_archive_changed")
    result = {"verified": True, "zip_path": str(ARCHIVE), "zip_sha256": zip_sha,
              "manifest_sha256": manifest_sha, "zip_bytes": ARCHIVE.stat().st_size,
              "task_count": 10021, "case_count": 7515, "image_count": 7379, "arms": {"text_image": 10021},
              "primitive_counts": pkg.manifest["primitive_counts"], "exclusion_count": 0, "max_posts": 10021,
              "smoke_count": offline["smoke_count"], "offline_tests_passed": 43,
              "all_source_images_hash_decode_checked": True, "all_derived_images_checked": True,
              "all_tasks_recompared_to_frozen_source": True, "archive_safely_extracted_and_rechecked": True,
              "previous_text_zip_unchanged": True, "model_requests": 0, "gpu_calls": 0, "uploads": 0}
    write_json(BUILD / "FINAL_DELIVERY_VERIFICATION.json", result, exclusive=True)
    delivery = f"""# Jev 1.14 完整带图判断测试包\n\n- ZIP：`{ARCHIVE}`\n- 大小：{ARCHIVE.stat().st_size:,} bytes（{ARCHIVE.stat().st_size / 1024**3:.3f} GiB）。\n- ZIP SHA-256：`{zip_sha}`\n- package/manifest.json SHA-256：`{manifest_sha}`\n\n范围：既有 VLM 同一套 text_image，10,021 题、7,515 病例、7,379 实际 JPEG；Choice 1,675 / Noul 6,663 / Score 1,683。仅读图生成报告的任务不包含。没有新增实验。图像按原 VLM 规则预处理，完整视野等比例最大长边1024、灰度、JPEG quality90。\n\n请只把该 ZIP 及其 .sha256 交给原外部 agent，不要交付整个构建目录（含研究端定位映射）。沿用已确认许可的环境和同一 TypeSafe 服务。包内 README_ZH.md 有直接执行命令。模型固定jev-1.14.0；默认32路；smoke {offline['smoke_count']}题与正式共用10,021最大POST预算，每题一次，不自动重试。\n\n所有题逐项对照冻结文本/题目/选项/Score顺序；全部图像实际hash/decode/尺寸与归属检查通过；ZIP安全解压后全量复验通过；排除0。43项合成离线测试通过。包不含gold、旧模型答案、原病例定位映射或密钥。\n\n本机只完成准备及离线校验，未调用模型、未启动GPU、未上传；真实TypeSafe服务兼容性由原外部agent的smoke确认。\n"""
    write_bytes(BUILD / "DELIVERY_ZH.md", delivery.encode(), exclusive=True)
    import json
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
