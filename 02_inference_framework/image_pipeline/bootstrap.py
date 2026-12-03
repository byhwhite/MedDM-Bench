#!/usr/bin/env python3
"""-I -S -B 隔离入口：不执行 .pth，不加入数据 cwd，不安装依赖。"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

DEFAULT_SITE = "/usr/local/conda/lib/python3.10/site-packages"
MODULES = ("preflight", "build_bundle", "portable_runner", "verify_delivery", "test_offline", "test_builder_offline")
DEPENDENCIES = {"pydantic": "2.11.10", "pydantic-core": "2.33.2", "annotated-types": "0.7.0",
                "typing-extensions": "4.15.0", "typing-inspection": "0.4.2", "orjson": "3.11.9", "Pillow": "10.2.0"}
IMPORTS = ("pydantic", "pydantic_core", "pydantic_core._pydantic_core", "annotated_types",
           "typing_extensions", "typing_inspection", "orjson", "orjson.orjson", "PIL.Image", "PIL._imaging")


def _check(ok, code):
    if not ok:
        raise RuntimeError(code)


def _path(value):
    path = Path(value)
    _check(path.is_absolute(), "bootstrap_absolute_path_required")
    for part in (path, *path.parents):
        _check(not part.is_symlink(), "bootstrap_symlink_rejected")
    return path


def configure(site):
    _check(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
           "bootstrap_requires_I_S_B")
    site = _path(site)
    code = _path(str(Path(__file__).absolute().parent))
    _check(site.is_dir() and code.is_dir(), "bootstrap_trusted_directory_missing")
    _check(site.name == "site-packages" and not site.is_relative_to(code), "bootstrap_site_directory_invalid")
    # Preserve the isolated stdlib/dynload paths only. site is explicitly trusted by
    # the caller; no site.addsitedir, .pth, PYTHONPATH, user site or cwd is processed.
    base = Path(sys.base_prefix)
    standard = []
    for entry in sys.path:
        if entry:
            path = _path(entry)
            _check(path.is_relative_to(base) and "site-packages" not in path.parts,
                   "bootstrap_unexpected_initial_import_path")
            standard.append(str(path))
    sys.path[:] = standard + [str(site), str(code)]
    _check(os.getcwd() not in sys.path or Path(os.getcwd()) in (site, code), "bootstrap_data_cwd_on_import_path")
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCIES}
    _check(versions == DEPENDENCIES, "dependency_pin_mismatch")
    for name in DEPENDENCIES:
        distribution = importlib.metadata.distribution(name)
        _check(_path(str(distribution.locate_file(""))).is_relative_to(site), "bootstrap_distribution_origin_invalid")
    for name in IMPORTS:
        module = importlib.import_module(name)
        _check(getattr(module, "__file__", None) is not None
               and _path(module.__file__).is_relative_to(site), "bootstrap_dependency_origin_invalid")
    return site


def preflight(site):
    from common import dependency_preflight, write_bytes
    result = dependency_preflight()
    result["dependency_origins_within_explicit_trusted_site"] = all(
        _path(path).is_relative_to(site) for path in result["origins"].values())
    _check(result["dependency_origins_within_explicit_trusted_site"], "bootstrap_dependency_origin_invalid")
    with tempfile.TemporaryDirectory(prefix="jev-image-atomic-preflight-") as directory:
        root = Path(directory)
        target = root / "atomic-probe.bin"
        write_bytes(target, b"first", exclusive=True)
        _check(target.read_bytes() == b"first", "atomic_publish_probe_failed")
        rejected = False
        try:
            write_bytes(target, b"must-not-overwrite", exclusive=True)
        except FileExistsError:
            rejected = True
        _check(rejected and target.read_bytes() == b"first", "atomic_exclusive_probe_failed")
        write_bytes(target, b"second", exclusive=False)
        _check(target.read_bytes() == b"second", "atomic_replace_probe_failed")
    result["atomic_exclusive_publish_and_replace_tested"] = True
    result["network_calls"] = 0
    result["model_requests"] = 0
    result["uploads"] = 0
    result["gpu_calls"] = 0
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-packages", default=DEFAULT_SITE, help="调用者明确受信的精确依赖目录；不执行其中 .pth")
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        site = configure(args.site_packages)
        if args.module == "preflight":
            _check(not args.args, "bootstrap_preflight_arguments_invalid")
            return preflight(site)
        module_path = _path(str(Path(__file__).absolute().parent / (args.module + ".py")))
        _check(module_path.is_file(), "bootstrap_module_missing")
        sys.argv = [str(module_path), *args.args]
        runpy.run_path(str(module_path), run_name="__main__")
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        allowed = {"bootstrap_requires_I_S_B", "bootstrap_absolute_path_required", "bootstrap_symlink_rejected",
                   "bootstrap_trusted_directory_missing", "bootstrap_site_directory_invalid", "bootstrap_unexpected_initial_import_path",
                   "bootstrap_data_cwd_on_import_path", "dependency_pin_mismatch", "python_pin_mismatch",
                   "bootstrap_distribution_origin_invalid", "bootstrap_dependency_origin_invalid", "atomic_publish_probe_failed",
                   "atomic_exclusive_probe_failed", "atomic_replace_probe_failed", "bootstrap_preflight_arguments_invalid", "bootstrap_module_missing"}
        code = str(exc) if str(exc) in allowed else "bootstrap_preflight_or_module_failed"
        print(json.dumps({"status": "blocked", "error_code": code}, separators=(",", ":")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
