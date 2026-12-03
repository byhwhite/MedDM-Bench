#!/usr/bin/env python3
"""图像交付公共基础：严格 JSON、路径、原子证据与未放宽的原生解析。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from types import ModuleType, SimpleNamespace
import uuid

import orjson

sys.dont_write_bytecode = True
NATIVE_FILES = ("schemas.py", "prompts.py", "composite.py", "io.py", "safety.py",
                "providers/http.py", "providers/replay.py", "providers/typesafe.py")
PINS = {"pydantic": "2.11.10", "pydantic-core": "2.33.2", "annotated-types": "0.7.0",
        "typing-extensions": "4.15.0", "typing-inspection": "0.4.2",
        "orjson": "3.11.9", "Pillow": "10.2.0"}
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class PortableError(RuntimeError):
    """异常只携带固定码，不携带临床输入或密钥。"""


def require(ok, code):
    if not ok:
        raise PortableError(code)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashfile(path):
    digest = hashlib.sha256()
    with checked_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_json(value):
    if isinstance(value, float):
        require(math.isfinite(value), "nonfinite_json_rejected")
    elif isinstance(value, dict):
        require(all(isinstance(k, str) for k in value), "json_key_invalid")
        for child in value.values():
            finite_json(child)
    elif isinstance(value, list):
        for child in value:
            finite_json(child)
    else:
        require(value is None or type(value) in {str, int, bool}, "json_value_invalid")
    return value


def jsonbytes(value):
    finite_json(value)
    return orjson.dumps(value)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def decode_json(raw):
    try:
        return finite_json(json.loads(raw, object_pairs_hook=_pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError())))
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise PortableError("json_invalid") from None


def read_json(path):
    return decode_json(checked_path(path).read_bytes())


def read_jsonl(path):
    result = []
    with checked_path(path).open("rb") as stream:
        for line in stream:
            require(bool(line.strip()), "blank_jsonl_record")
            result.append(decode_json(line))
    return result


def checked_path(value):
    path = Path(os.path.abspath(os.fspath(value)))
    for part in (path, *path.parents):
        require(not part.is_symlink(), "symlink_rejected")
    return path


def safe_child(root, relative):
    require(isinstance(relative, str) and bool(relative) and "\\" not in relative
            and "\x00" not in relative and not Path(relative).is_absolute()
            and not re.match(r"^[A-Za-z]:", relative)
            and all(p not in {"", ".", ".."} for p in relative.split("/")), "unsafe_relative_path")
    root = checked_path(root)
    target = checked_path(root / relative)
    require(target.is_relative_to(root), "unsafe_relative_path")
    return target


def disk_files(root):
    root = checked_path(root)
    result = set()
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symlink_rejected")
        require(path.is_dir() or path.is_file(), "special_file_rejected")
        if path.is_file():
            result.add(path.relative_to(root).as_posix())
    return result


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_bytes(path, data, *, exclusive=False, staging_root=None):
    path = checked_path(path)
    root = checked_path(staging_root if staging_root is not None else path.parent)
    require(path.is_relative_to(root) and not path.is_relative_to(root / ".staging"), "staging_destination_invalid")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = safe_child(root, ".staging")
    staging.mkdir(mode=0o700, exist_ok=True)
    temporary = staging / (uuid.uuid4().hex + ".part")
    with temporary.open("xb") as stream:
        os.chmod(temporary, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if exclusive:
        os.link(temporary, path, follow_symlinks=False)
        fsync_dir(path.parent)
        temporary.unlink()
    else:
        os.replace(temporary, path)
        fsync_dir(path.parent)
    fsync_dir(staging)


def write_json(path, value, *, exclusive=False, staging_root=None):
    write_bytes(path, jsonbytes(value) + b"\n", exclusive=exclusive, staging_root=staging_root)


def staging_files(root):
    folder = safe_child(root, ".staging")
    if not folder.exists():
        return set()
    require(folder.is_dir(), "staging_directory_invalid")
    result = set()
    for path in folder.iterdir():
        require(path.is_file() and not path.is_symlink()
                and re.fullmatch(r"[0-9a-f]{32}\.part", path.name), "staging_artifact_invalid")
        result.add(".staging/" + path.name)
    return result


def native_modules(src, closure_sha256=None):
    src = checked_path(src) / "jev2llm_benchmark"
    require(all(safe_child(src, name).is_file() for name in NATIVE_FILES), "native_closure_missing")
    identity = closure_sha256 or sha(jsonbytes({name: hashfile(src / name) for name in NATIVE_FILES}))
    name = "_jev_image_native_" + identity
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(src)]
        sys.modules[name] = package
        providers = ModuleType(name + ".providers")
        providers.__path__ = [str(src / "providers")]
        sys.modules[providers.__name__] = providers
    return (importlib.import_module(name + ".schemas"),
            importlib.import_module(name + ".providers.typesafe"))


def parser_item(metadata, payload, native):
    schemas, single = native
    require(isinstance(metadata, dict) and set(metadata) == {"primitive", "criteria"}, "parser_metadata_fields_invalid")
    primitive = metadata["primitive"]
    require(primitive in {"choice", "noul", "score"}, "parser_primitive_invalid")
    question = payload["questions"]["answer"]
    require(set(payload["questions"]) == {"answer"} and set(question) == {"type", "instructions", "criteria"}
            and question["type"] == primitive, "primitive_payload_mismatch")
    classes = {"choice": schemas.ChoiceCriteria, "noul": schemas.NoulCriteria, "score": schemas.ScoreCriteria}
    try:
        criteria = classes[primitive].model_validate(metadata["criteria"])
        # 只复用 question 验证。完整图像 payload 由新 request_protocol 验证，绝不删 assets 兼容旧 validator。
        single._validate_question(question)
    except Exception:
        raise PortableError("native_criteria_or_question_invalid") from None
    wire = question["criteria"]
    if primitive == "choice":
        require(list(wire) == [option.id for option in criteria.options], "choice_ids_or_order_mismatch")
    elif primitive == "noul":
        expected = {
            "true": {"answer": "yes", "condition": criteria.condition, "definition": criteria.yes_means},
            "false": {"answer": "no", "condition_not_satisfied": criteria.condition, "definition": criteria.no_means},
        }
        require(wire == expected, "noul_native_mapping_unverified")
    else:
        expected = [{"value": x.value, "label": x.label, "description": x.description} for x in criteria.levels]
        require(wire == expected, "score_native_mapping_unverified")
        if [re.sub(r"[^a-z0-9]", "", x.label.lower()) for x in criteria.levels] == ["esi" + str(i) for i in range(1, 6)]:
            require([x.value for x in criteria.levels] == list(range(1, 6)), "esi_native_values_invalid")
    return SimpleNamespace(primitive=schemas.Primitive(primitive), criteria=criteria)


def parse_body(task, body, native, model="jev-1.14.0"):
    result = {"valid": False, "model": None, "prediction": None, "error": None,
              "stop": False, "receipt": None, "normalization": None}
    try:
        envelope = decode_json(body)
        require(isinstance(envelope, dict) and isinstance(envelope.get("model"), str), "response_invalid")
        result["model"] = envelope["model"]
        require(envelope["model"] == model, "response_model_mismatch")
        item = parser_item(task["parser_metadata"], {"questions": {"answer": task["question"]}}, native)
        single = native[1]
        receipt = single.project_typesafe_receipt(item, envelope)
        result["receipt"] = receipt
        require(receipt.get("errors") == [], "receipt_invalid")
        require(envelope["answers"]["answer"].get("type") == item.primitive.value, "response_invalid")
        parsed, normalization = single.parse_typesafe_envelope(item, envelope, expected_model=model)
        result.update(valid=True, prediction=finite_json(parsed.model_dump(mode="json")), normalization=normalization)
    except Exception as exc:
        allowed = {"response_invalid", "response_model_mismatch", "receipt_invalid"}
        result.update(error=str(exc) if isinstance(exc, PortableError) and str(exc) in allowed else "response_invalid", stop=True)
    return result


def dependency_preflight(*, exact=True):
    from PIL import Image
    import pydantic
    import pydantic_core
    import sqlite3
    import ssl
    versions = {name: importlib.metadata.version(name) for name in PINS}
    if exact:
        require(platform.python_version() == "3.10.14" and platform.python_implementation() == "CPython", "python_pin_mismatch")
        require(versions == PINS, "dependency_pin_mismatch")
    origins = {}
    for name in ("PIL.Image", "pydantic", "pydantic_core", "orjson", "annotated_types", "typing_extensions", "typing_inspection"):
        module = importlib.import_module(name)
        origins[name] = str(checked_path(module.__file__))
    image = Image.new("L", (400, 300), 127)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
        decoded.load()
        require(decoded.size == (400, 300), "pillow_jpeg_roundtrip_failed")
    pydantic.TypeAdapter(dict[str, int]).validate_python({"probe": 1}, strict=True)
    require(orjson.loads(orjson.dumps({"probe": 1})) == {"probe": 1}, "orjson_probe_failed")
    require(sqlite3.connect(":memory:").execute("select 1").fetchone() == (1,), "sqlite_probe_failed")
    return {"verified": True, "python": platform.python_version(), "versions": versions,
            "origins": origins, "sqlite": sqlite3.sqlite_version, "ssl": ssl.OPENSSL_VERSION,
            "fresh_install_tested": False, "pth_executed_by_entrypoint": False}
