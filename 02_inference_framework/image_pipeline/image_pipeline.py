#!/usr/bin/env python3
"""复现原 VLM 的完整视野 JPEG 预处理；删除 metadata 不代表像素已去标识。"""
from __future__ import annotations

import io
from pathlib import Path
import warnings

from PIL import Image, ImageOps

from common import checked_path, require, sha, write_bytes

MIB = 1024 * 1024
MAX_SIDE = 1024
MIN_AXIS = 256
MAX_AXIS = 1568
MIN_PIXELS = 78_400
MAX_PIXELS = 2_458_624
MAX_FILE = 16 * MIB
MAX_SOURCE_PIXELS = 20_000_000


def jpeg_sof(data):
    require(data[:2] == b"\xff\xd8", "jpeg_signature_invalid")
    position = 2
    while position < len(data):
        require(data[position] == 0xFF, "jpeg_marker_invalid")
        while position < len(data) and data[position] == 0xFF:
            position += 1
        require(position < len(data), "jpeg_truncated")
        marker = data[position]
        position += 1
        require(marker not in {0xD9, 0xDA}, "jpeg_sof_missing")
        if marker in {0x01, *range(0xD0, 0xD9)}:
            continue
        require(position + 2 <= len(data), "jpeg_truncated")
        length = int.from_bytes(data[position:position + 2], "big")
        require(length >= 2 and position + length <= len(data), "jpeg_segment_invalid")
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            require(length >= 8, "jpeg_sof_invalid")
            return {"marker": marker, "precision": data[position + 2],
                    "height": int.from_bytes(data[position + 3:position + 5], "big"),
                    "width": int.from_bytes(data[position + 5:position + 7], "big")}
        position += length
    require(False, "jpeg_sof_missing")


def _loaded(data, *, source=False):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as probe:
            require(probe.format in ({"JPEG"} if source else {"JPEG", "PNG"}), "image_format_invalid")
            require(getattr(probe, "n_frames", 1) == 1 and not getattr(probe, "is_animated", False), "animated_image_rejected")
            require(probe.width > 0 and probe.height > 0 and probe.width * probe.height <= MAX_SOURCE_PIXELS, "source_pixel_limit")
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    return image


def inspect_image(path):
    path = checked_path(path)
    require(path.is_file() and path.stat().st_size <= MAX_FILE, "image_file_size_invalid")
    data = path.read_bytes()
    with _loaded(data) as image:
        require(MIN_AXIS <= image.width <= MAX_AXIS and MIN_AXIS <= image.height <= MAX_AXIS, "image_dimensions_invalid")
        require(MIN_PIXELS <= image.width * image.height <= MAX_PIXELS, "image_pixel_count_invalid")
        require(image.mode in {"L", "RGB"}, "image_mode_invalid")
        require(not image.getexif() and not image.info.get("exif") and not image.info.get("comment")
                and not image.info.get("icc_profile"), "derived_metadata_rejected")
        allowed = {"jfif", "jfif_version", "jfif_unit", "jfif_density"} if image.format == "JPEG" else set()
        require(set(image.info) <= allowed, "derived_metadata_unexpected")
        if image.format == "JPEG":
            sof = jpeg_sof(data)
            require(sof["marker"] == 0xC0 and sof["precision"] == 8, "jpeg_baseline_8bit_required")
            require((sof["width"], sof["height"]) == image.size, "jpeg_header_dimensions_mismatch")
        return {"sha256": sha(data), "size_bytes": len(data), "format": image.format,
                "mode": image.mode, "width": image.width, "height": image.height}


def process_image(source, destination):
    source, destination = checked_path(source), checked_path(destination)
    require(source.is_file() and source.stat().st_size <= 32 * MIB, "source_file_invalid")
    require(not destination.exists(), "derived_output_already_exists")
    data = source.read_bytes()
    with _loaded(data, source=True) as image:
        sof = jpeg_sof(data)
        require(sof["precision"] == 8, "source_jpeg_precision_unsupported")
        orientation = image.getexif().get(274, 1)
        require(type(orientation) is int and orientation in range(1, 9), "exif_orientation_invalid")
        processing = {"version": "original-vlm-L-1024-lanczos-q90-with-upright-v1",
                      "source_sha256": sha(data), "source_bytes": len(data),
                      "source_width": image.width, "source_height": image.height,
                      "source_mode": image.mode, "source_sof_marker": sof["marker"],
                      "exif_orientation": orientation,
                      "source_metadata_present": bool(image.getexif() or image.info.get("comment") or image.info.get("icc_profile")),
                      "operations": [], "pixel_privacy_certified": False}
        upright = ImageOps.exif_transpose(image)
        if orientation != 1:
            processing["operations"].append({"operation": "exif_transpose", "orientation": orientation})
        derived = upright.convert("L")
        processing["operations"].append({"operation": "grayscale", "mode": "L"})
        scale = MAX_SIDE / max(derived.size)
        if scale < 1:
            dimensions = (round(derived.width * scale), round(derived.height * scale))
            derived = derived.resize(dimensions, Image.Resampling.LANCZOS)
            processing["operations"].append({"operation": "resize", "max_side": MAX_SIDE,
                                              "width": dimensions[0], "height": dimensions[1], "resample": "LANCZOS"})
        # 新图像对象避免无意继承源 info/exif；不执行任何像素文字遮挡。
        clean = Image.frombytes("L", derived.size, derived.tobytes())
        output = io.BytesIO()
        clean.save(output, format="JPEG", quality=90, progressive=False)
        processing["operations"].append({"operation": "encode", "format": "JPEG", "quality": 90,
                                          "progressive": False, "metadata": "not_copied"})
    write_bytes(destination, output.getvalue(), exclusive=True)
    result = inspect_image(destination)
    result["processing"] = processing
    return result
