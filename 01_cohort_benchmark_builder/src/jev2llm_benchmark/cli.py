"""Command-line interface for offline benchmark construction and audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .assembly import assemble_unified, explicit_source_triple, resolve_source_bundle, resolve_staging_bundle
from .builder.structuring import iter_normalized, structure_candidates
from .config import load_build_config
from .evaluation import evaluate_records
from .io import AppendOnlyJsonlWriter, iter_jsonl, iter_models, write_jsonl_atomic, write_shards_atomic
from .mimic import MimicSourceConfig, build_balanced_to_jsonl, build_to_jsonl
from .providers import OpenAICompatAdapter, OpenAICompatStructuringAdapter, ProviderError, RetryPolicy, TypeSafeJevAdapter
from .quota import quota_plan
from .release import build_audit_report, package_release, validate_release, write_audit_reports
from .safety import safe_exception_code
from .run_manifest import build_run_manifest, write_run_manifest
from .schemas import BenchmarkItem, GoldRecord
from .source_manifest import build_source_manifest, parse_checksum_manifest, write_manifest
from .split import build_unified_set
from .taxonomy import load_taxonomy
from .validation import validate_files


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mimic_provenance_key(args: argparse.Namespace, *, formal: bool) -> tuple[str | None, str | None]:
    key = os.environ.get(args.provenance_key_env)
    if not key and args.provenance_key_file:
        key = Path(args.provenance_key_file).read_text(encoding="utf-8").strip()
    if key:
        if len(key) < 16:
            raise ValueError("mimic.provenance_key_too_short")
        return key, None
    unsafe = getattr(args, "unsafe_provenance_salt", None)
    if unsafe and not formal:
        return None, unsafe
    raise ValueError("mimic.provenance_key_required")


def _write_run_manifest(output: Path, *, config: MimicSourceConfig, args: argparse.Namespace) -> Path:
    source_manifest_path = Path(args.source_manifest).resolve() if args.source_manifest else None
    source_manifest: dict[str, Any] | None = None
    if source_manifest_path is not None:
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    config_payload = config.model_dump(mode="json", exclude={"provenance_key", "unsafe_provenance_salt"})
    command_payload = {
        "command": "mimic-balance",
        "seed": args.seed,
        "per_organ": args.per_organ,
        "per_scenario": args.per_scenario,
        "per_cell": args.per_cell,
        "max_per_patient": args.max_per_patient,
        "max_per_cell_patient": args.max_per_cell_patient,
        "max_per_admission": args.max_per_admission,
        "max_same_state_across_tasks": args.max_same_state_across_tasks,
        "state_similarity_threshold": args.state_similarity_threshold,
        "readmission_days": list(config.readmission_days),
        "early_hours": config.early_window_hours,
    }
    manifest = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "build": {"package": "jev2llm-benchmark", "version": "0.1.0"},
        "rule_version": "mimic_formal_balance_v3",
        "config": config_payload,
        "config_sha256": _canonical_hash(config_payload),
        "command": command_payload,
        "command_sha256": _canonical_hash(command_payload),
        "seed": args.seed,
        "source_manifest": {
            "path": str(source_manifest_path) if source_manifest_path else None,
            "manifest_sha256": source_manifest.get("manifest_sha256") if source_manifest else None,
        },
    }
    path = output / "run_manifest.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _validate(args: argparse.Namespace) -> int:
    taxonomy = load_taxonomy(args.taxonomy) if args.taxonomy else None
    report = validate_files(args.items, gold_path=args.gold, taxonomy=taxonomy)
    _print_json(report.model_dump(mode="json"))
    return 0 if report.valid else 1


def _manifest(args: argparse.Namespace) -> int:
    checksums = parse_checksum_manifest(args.checksum_manifest) if args.checksum_manifest else None
    manifest = build_source_manifest(args.source, source_name=args.name, hash_files=not args.no_hash, checksums=checksums)
    write_manifest(args.output, manifest)
    _print_json({"output": str(Path(args.output).resolve()), "files": manifest.file_count, "bytes": manifest.total_bytes})
    return 0


def _quota_plan(args: argparse.Namespace) -> int:
    config = load_build_config(args.config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    plan = quota_plan(taxonomy, config.quota_config())
    total_target = sum(plan.values())
    if not 14400 <= total_target <= 17000:
        raise ValueError(f"quota total_target must be within 14400-17000, got {total_target}")
    _print_json({"cells": len(plan), "total_target": total_target, "targets": {f"{a}/{b}": n for (a, b), n in plan.items()}})
    return 0


def _source_triples(args: argparse.Namespace) -> list[Any]:
    sources = [resolve_source_bundle(path) for path in (args.source_bundle or ())]
    items = args.source_items or ()
    gold = args.source_gold or ()
    private = args.source_private or ()
    if not (len(items) == len(gold) == len(private)):
        raise ValueError("--source-items, --source-gold, and --source-private must be repeated equally")
    for index, (item_path, gold_path, private_path) in enumerate(zip(items, gold, private), 1):
        sources.append(explicit_source_triple(item_path, gold_path, private_path, name=f"triple-{index}"))
    return sources


def _assemble_unified(args: argparse.Namespace) -> int:
    config = load_build_config(args.config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    result = assemble_unified(
        _source_triples(args),
        taxonomy=taxonomy,
        config=config.quota_config(),
        output_dir=args.output,
        near_threshold=args.near_duplicate_threshold,
    )
    selection = result.coverage["selection"]
    _print_json(
        {
            "output": str(result.output),
            "release_policy": result.coverage["release_policy"],
            "items": str(result.items_path),
            "gold": str(result.gold_path),
            "private": str(result.private_path),
            "coverage": str(result.coverage_path),
            "shortage": str(result.shortage_path),
            "selected": selection["selected"],
            "requested": selection["requested"],
            "shortage_cells": selection["shortage_cells"],
            "source_counts": result.coverage["source_counts"]["selected"],
        }
    )
    return 0


def _build(args: argparse.Namespace) -> int:
    config = load_build_config(args.config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    result = build_unified_set(iter_models(args.candidates, BenchmarkItem), taxonomy, config.quota_config())
    shards = write_shards_atomic(
        args.output,
        result.items,
        records_per_shard=config.records_per_shard,
        gzip_output=config.gzip_output,
    )
    _print_json(
        {
            "split": result.split_name,
            "items": len(result.items),
            "shards": [str(path) for path in shards],
            "dedup": asdict(result.dedup),
            "quota": {
                "requested": result.quota.requested,
                "selected": result.quota.selected,
                "shortage_cells": len(result.quota.shortages),
                "by_primitive": result.quota.by_primitive,
                "by_difficulty": result.quota.by_difficulty,
            },
        }
    )
    return 0


def _mimic_build(args: argparse.Namespace) -> int:
    provenance_key, unsafe_salt = _mimic_provenance_key(args, formal=False)
    config = MimicSourceConfig(
        root=Path(args.source),
        early_window_hours=args.early_hours,
        readmission_days=args.readmission_days,
        max_rows_per_table=args.max_rows_per_table,
        provenance_key=provenance_key,
        unsafe_provenance_salt=unsafe_salt,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stats = build_to_jsonl(
        config,
        item_path=output / "candidates.jsonl.gz",
        gold_path=output / "gold.jsonl.gz",
        provenance_path=output / "private_provenance.jsonl.gz",
        admission_limit=args.admission_limit,
        max_candidates=args.max_candidates,
        resume=not args.no_resume,
    )
    _print_json(
        {
            "mode": "smoke_first_n",
            "warning": "admission_limit/max_rows_per_table are development-only and must not be used for a formal pilot",
            "output": str(output.resolve()),
            "admissions_indexed": stats.admissions_indexed,
            "candidates_generated": stats.candidates_generated,
            "records_written": stats.records_written,
            "records_rejected": stats.records_rejected,
            "rejection_counts": stats.rejection_counts,
        }
    )
    return 0


def _mimic_balance(args: argparse.Namespace) -> int:
    provenance_key, _ = _mimic_provenance_key(args, formal=True)
    config = MimicSourceConfig(
        root=Path(args.source),
        early_window_hours=args.early_hours,
        readmission_days=tuple(args.readmission_days or (30, 90, 365)),
        provenance_key=provenance_key,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stats = build_balanced_to_jsonl(
        config,
        item_path=output / "items.jsonl.gz",
        gold_path=output / "gold.jsonl.gz",
        provenance_path=output / "private_provenance.jsonl.gz",
        rejected_path=output / "rejected_audit.jsonl.gz",
        per_organ=args.per_organ,
        per_scenario=args.per_scenario,
        per_cell=args.per_cell,
        seed=args.seed,
        max_per_patient=args.max_per_patient,
        max_per_cell_patient=args.max_per_cell_patient,
        max_per_admission=args.max_per_admission,
        max_same_state_across_tasks=args.max_same_state_across_tasks,
        state_similarity_threshold=args.state_similarity_threshold,
        resume=not args.no_resume,
    )
    report_path = Path(args.report) if args.report else output / "coverage.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = stats.coverage or {}
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    package_root = Path(__file__).resolve().parents[1]
    source_manifest_paths = [args.source_manifest] if args.source_manifest else []
    reproducibility_manifest = build_run_manifest(
        code_root=package_root,
        config_paths=(),
        schema_paths=sorted(package_root.parent.joinpath("schemas").glob("*.json")),
        prompt_paths=(package_root / "jev2llm_benchmark" / "builder" / "prompts.py",),
        source_manifest_paths=source_manifest_paths,
        model="deterministic",
        seed=args.seed,
        command=sys.argv,
        inline_config=config.model_dump(mode="json", exclude={"provenance_key", "unsafe_provenance_salt"}),
    )
    run_manifest_path = write_run_manifest(output / "run_manifest.json", reproducibility_manifest)
    candidate_report = report.get("candidates", {}) if isinstance(report, dict) else {}
    _print_json(
        {
            "mode": "balanced_reservoir",
            "output": str(output.resolve()),
            "coverage_report": str(report_path.resolve()),
            "run_manifest": str(run_manifest_path.resolve()),
            "admissions_indexed": stats.admissions_indexed,
            "candidates_generated": stats.candidates_generated,
            "records_written": stats.records_written,
            "records_rejected": stats.records_rejected,
            "rejection_counts": stats.rejection_counts,
            "shortage_cells": candidate_report.get("shortage_cells", 0),
            "selected_distribution": candidate_report.get("selected_distribution", {}),
        }
    )
    return 0


def _provider_run(args: argparse.Namespace) -> int:
    retry = RetryPolicy(max_attempts=args.max_attempts, base_delay=args.base_delay, max_delay=args.max_delay, jitter=args.jitter)
    api_key_env = args.api_key_env or ("OPENAI_API_KEY" if args.provider == "openai-compat" else "TYPESAFE_API_KEY")
    base_url = args.base_url or ("https://api.typesafe.ai" if args.provider == "typesafe" else None)
    model = args.model or ("jev-1.13.0" if args.provider == "typesafe" else None)
    if not base_url or not model:
        raise ValueError("openai-compat requires --base-url and --model")
    if args.provider == "openai-compat":
        adapter: Any = OpenAICompatAdapter(
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            timeout=args.timeout,
            retry=retry,
            replay_path=args.replay,
            mock=args.mock,
        )
    else:
        adapter = TypeSafeJevAdapter(
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            timeout=args.timeout,
            retry=retry,
            replay_path=args.replay,
            mock=args.mock,
        )
    written = 0
    with AppendOnlyJsonlWriter(args.output, id_field="item_id", resume=not args.no_resume, fsync_every=1) as writer:
        for index, item in enumerate(iter_models(args.items, BenchmarkItem)):
            if args.limit is not None and index >= args.limit:
                break
            response = adapter.infer(item)
            if writer.append({"item_id": item.item_id, "provider": args.provider, "model": model, "response": response.model_dump(mode="json")}):
                written += 1
    _print_json({"output": str(Path(args.output).resolve()), "records_written": written, "mock": args.mock})
    return 0


def _structure_candidates(args: argparse.Namespace) -> int:
    if args.provider != "openai-compat":
        raise ValueError("structure-candidates currently supports provider=openai-compat only")
    if not args.base_url or not args.model:
        raise ValueError("openai-compat structuring requires --base-url and --model")
    retry = RetryPolicy(
        max_attempts=args.max_attempts,
        base_delay=args.base_delay,
        max_delay=args.max_delay,
        jitter=args.jitter,
    )
    adapter = OpenAICompatStructuringAdapter(
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
        retry=retry,
        replay_path=args.replay,
        mock=args.mock,
    )
    stats = structure_candidates(
        iter_normalized(iter_jsonl(args.input), source_family=args.source_family),
        adapter,
        output_dir=args.output_dir,
        limit=args.limit,
        resume=not args.no_resume,
        review_existing=not args.restructure_existing,
    )
    _print_json({"output_dir": str(Path(args.output_dir).resolve()), "mock": args.mock, **asdict(stats)})
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    report = evaluate_records(
        iter_models(args.items, BenchmarkItem),
        iter_models(args.gold, GoldRecord),
        iter_jsonl(args.predictions),
        strata=tuple(args.strata.split(",")) if args.strata else (),
        ece_bins=args.ece_bins,
    )
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_json(report)
    return 0


def _release_validate(args: argparse.Namespace) -> int:
    config = load_build_config(args.config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    if args.staging:
        items_path, gold_path, private_path = resolve_staging_bundle(args.staging)
    else:
        if not args.items or not args.gold or not args.private:
            raise ValueError("provide --staging or all of --items, --gold, and --private")
        items_path, gold_path, private_path = Path(args.items), Path(args.gold), Path(args.private)
    report = validate_release(
        items_path,
        gold_path=gold_path,
        private_path=private_path,
        taxonomy=taxonomy,
        config=config,
        license_manifest_path=args.license_manifest,
        expected_total=args.expected_total,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_json(report)
    return 0 if report["valid"] else 1


def _build_report(args: argparse.Namespace) -> int:
    report = build_audit_report(
        items_path=args.items,
        review_paths=args.review or (),
        rejected_paths=args.rejected or (),
    )
    write_audit_reports(args.output_json, args.output_markdown, report)
    _print_json(
        {
            "output_json": str(Path(args.output_json).resolve()),
            "output_markdown": str(Path(args.output_markdown).resolve()),
            "totals": report["totals"],
        }
    )
    return 0


def _package_release(args: argparse.Namespace) -> int:
    config = load_build_config(args.config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    manifest = None
    if args.run_manifest:
        manifest = json.loads(Path(args.run_manifest).read_text(encoding="utf-8"))
    if args.staging:
        if args.items or args.gold or args.private:
            raise ValueError("release.staging_conflict")
        items_path, gold_path, private_path = resolve_staging_bundle(args.staging)
    else:
        if not args.items or not args.gold or not args.private:
            raise ValueError("provide --staging or all of --items, --gold, and --private")
        items_path, gold_path, private_path = Path(args.items), Path(args.gold), Path(args.private)
    result = package_release(
        args.output,
        item_path=items_path,
        gold_path=gold_path,
        private_path=private_path,
        taxonomy=taxonomy,
        config=config,
        license_manifest_path=args.license_manifest,
        expected_total=args.expected_total,
        near_duplicate_threshold=args.near_duplicate_threshold,
        records_per_shard=args.records_per_shard,
        release_manifest=manifest,
        staging_dir=args.staging,
        attestation_path=args.blind_attestation,
    )
    _print_json(result)
    return 0


def _run_manifest(args: argparse.Namespace) -> int:
    manifest = build_run_manifest(
        code_root=args.code_root,
        config_paths=args.config or (),
        schema_paths=args.schema or (),
        prompt_paths=args.prompt or (),
        source_manifest_paths=args.source_manifest or (),
        model=args.model,
        seed=args.seed,
        command=args.recorded_command or sys.argv,
    )
    output = write_run_manifest(args.output, manifest)
    _print_json({"output": str(output.resolve()), "tree_sha256": manifest["code_tree"]["tree_sha256"], "manifest_sha256": manifest["manifest_sha256"]})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jev2llm-benchmark")
    parser.add_argument("--version", action="version", version="jev2llm-benchmark 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate public items and optional independent gold")
    validate.add_argument("--items", required=True)
    validate.add_argument("--gold")
    validate.add_argument("--taxonomy")
    validate.set_defaults(func=_validate)

    manifest = commands.add_parser("manifest", help="inventory source files without modifying them")
    manifest.add_argument("--source", required=True)
    manifest.add_argument("--name", required=True)
    manifest.add_argument("--output", required=True)
    manifest.add_argument("--no-hash", action="store_true")
    manifest.add_argument("--checksum-manifest", help="official SHA-256 manifest; referenced checksums take precedence")
    manifest.set_defaults(func=_manifest)

    plan = commands.add_parser("quota-plan", help="print the configured 16x9 quota plan")
    plan.add_argument("--config", required=True)
    plan.set_defaults(func=_quota_plan)

    build = commands.add_parser(
        "build-unified",
        help="legacy items-only selection; prefer assemble-unified so gold/private remain synchronized",
    )
    build.add_argument("--config", required=True)
    build.add_argument("--candidates", required=True)
    build.add_argument("--output", required=True, help="new items-only staging directory; existing paths are never replaced")
    build.set_defaults(func=_build)

    assemble = commands.add_parser(
        "assemble-unified",
        help="strictly pair, deduplicate, quota-select, and stage multiple item/gold/private sources",
    )
    assemble.add_argument("--config", required=True)
    assemble.add_argument("--source-bundle", action="append", help="directory containing one items/gold/private candidate bundle; repeat as needed")
    assemble.add_argument("--source-items", action="append", help="explicit source items path; repeat in triple order")
    assemble.add_argument("--source-gold", action="append", help="explicit source gold path; repeat in triple order")
    assemble.add_argument("--source-private", action="append", help="explicit source private provenance path; repeat in triple order")
    assemble.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    assemble.add_argument("--output", required=True, help="new restricted staging directory; never a final release package")
    assemble.set_defaults(func=_assemble_unified)

    mimic = commands.add_parser("mimic-build", help="development-only first-N MIMIC smoke build")
    mimic.add_argument("--source", required=True, help="read-only MIMIC-IV root")
    mimic.add_argument("--output", required=True, help="candidate/gold/private output directory")
    mimic.add_argument("--admission-limit", type=int, help="SMOKE ONLY: inspect the first N admissions")
    mimic.add_argument("--max-candidates", type=int, help="SMOKE ONLY: stop after this many generated candidates")
    mimic.add_argument("--max-rows-per-table", type=int, help="SMOKE ONLY: front-of-file cap for fact tables")
    mimic.add_argument("--early-hours", type=int, default=24)
    mimic.add_argument("--readmission-days", type=int, default=30)
    mimic.add_argument("--provenance-key-env", default="MIMIC_PROVENANCE_KEY")
    mimic.add_argument("--provenance-key-file")
    mimic.add_argument("--unsafe-provenance-salt", help="SMOKE ONLY: explicit unkeyed compatibility salt")
    mimic.add_argument("--no-resume", action="store_true")
    mimic.set_defaults(func=_mimic_build)

    mimic_balance = commands.add_parser("mimic-balance", help="fixed-seed balanced MIMIC pilot with bounded reservoirs")
    mimic_balance.add_argument("--source", required=True, help="read-only MIMIC-IV root")
    mimic_balance.add_argument("--output", required=True, help="items/gold/private/rejected output directory")
    mimic_balance.add_argument("--report", help="coverage/shortage JSON; defaults under output")
    mimic_balance.add_argument("--per-organ", type=int, default=64, help="admission reservoir size per primary organ")
    mimic_balance.add_argument("--per-scenario", type=int, default=64, help="admission reservoir size per high-risk scenario")
    mimic_balance.add_argument("--per-cell", type=int, default=10, help="candidate target per 16x9 organ/task cell")
    mimic_balance.add_argument("--max-per-patient", type=int, default=8, help="maximum selected items contributed by one patient")
    mimic_balance.add_argument("--max-per-cell-patient", type=int, default=2, help="maximum selected items per patient within one cell")
    mimic_balance.add_argument("--max-per-admission", type=int, default=4, help="maximum selected items contributed by one admission")
    mimic_balance.add_argument("--max-same-state-across-tasks", type=int, default=1, help="maximum exact same-state selections across tasks")
    mimic_balance.add_argument("--state-similarity-threshold", type=float, default=0.98, help="cross-task state Jaccard threshold for near-duplicate rejection")
    mimic_balance.add_argument("--seed", type=int, default=20260922)
    mimic_balance.add_argument("--early-hours", type=int, default=24)
    mimic_balance.add_argument("--readmission-days", type=int, action="append", choices=(30, 90, 365), help="repeat for one or more horizons; defaults to 30,90,365")
    mimic_balance.add_argument("--source-manifest", help="precomputed source manifest JSON to reference from run_manifest.json")
    mimic_balance.add_argument("--provenance-key-env", default="MIMIC_PROVENANCE_KEY")
    mimic_balance.add_argument("--provenance-key-file")
    mimic_balance.add_argument("--no-resume", action="store_true")
    mimic_balance.set_defaults(func=_mimic_balance)

    provider = commands.add_parser("provider-run", help="run OpenAI-compatible or TypeSafe with resumable JSONL and offline replay")
    provider.add_argument("--provider", required=True, choices=("openai-compat", "typesafe"))
    provider.add_argument("--items", required=True)
    provider.add_argument("--output", required=True)
    provider.add_argument("--replay", required=True, help="JSONL response envelope cache used by --mock")
    provider.add_argument("--base-url", help="defaults to https://api.typesafe.ai for TypeSafe")
    provider.add_argument("--model", help="defaults to fixed jev-1.13.0 for reproducible TypeSafe evaluation")
    provider.add_argument("--api-key-env")
    provider.add_argument("--timeout", type=float, default=60.0)
    provider.add_argument("--max-attempts", type=int, default=4)
    provider.add_argument("--base-delay", type=float, default=0.5)
    provider.add_argument("--max-delay", type=float, default=8.0)
    provider.add_argument("--jitter", type=float, default=0.25)
    provider.add_argument("--limit", type=int)
    provider.add_argument("--mock", action="store_true", help="replay only; never contact an external service")
    provider.add_argument("--no-resume", action="store_true")
    provider.set_defaults(func=_provider_run)

    structure = commands.add_parser("structure-candidates", help="turn MIMIC candidates into validated items or review queue records")
    structure.add_argument("--provider", default="openai-compat", choices=("openai-compat",))
    structure.add_argument("--source-family", required=True, choices=("mimic",))
    structure.add_argument("--input", required=True, help="MIMIC candidate/BenchmarkItem JSONL")
    structure.add_argument("--output-dir", required=True, help="items/gold/private provenance/review queue output directory")
    structure.add_argument("--replay", required=True, help="request-hash keyed response envelope cache")
    structure.add_argument("--base-url", required=True)
    structure.add_argument("--model", required=True)
    structure.add_argument("--api-key-env", default="OPENAI_API_KEY")
    structure.add_argument("--timeout", type=float, default=60.0)
    structure.add_argument("--max-attempts", type=int, default=4)
    structure.add_argument("--base-delay", type=float, default=0.5)
    structure.add_argument("--max-delay", type=float, default=8.0)
    structure.add_argument("--jitter", type=float, default=0.25)
    structure.add_argument("--limit", type=int)
    structure.add_argument("--mock", action="store_true", help="replay only; never contact an external service")
    structure.add_argument("--no-resume", action="store_true")
    structure.add_argument("--restructure-existing", action="store_true", help="allow formal MIMIC items to be rebuilt; default is review-only and gold-free")
    structure.set_defaults(func=_structure_candidates)

    evaluate = commands.add_parser("evaluate", help="compute overall and stratified benchmark metrics")
    evaluate.add_argument("--items", required=True)
    evaluate.add_argument("--gold", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--output")
    evaluate.add_argument("--ece-bins", type=int, default=10)
    evaluate.add_argument("--strata", default="source_family,organ,task_type,primitive,difficulty,gold_grade")
    evaluate.set_defaults(func=_evaluate)

    release_validate = commands.add_parser("release-validate", help="run the complete unified release gate without publishing")
    release_validate.add_argument("--staging", help="assemble-unified output directory containing items/gold/private")
    release_validate.add_argument("--items")
    release_validate.add_argument("--gold")
    release_validate.add_argument("--private")
    release_validate.add_argument("--config", required=True)
    release_validate.add_argument("--license-manifest", required=True)
    release_validate.add_argument("--expected-total", type=int, help="override the configured total for controlled partial audits")
    release_validate.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    release_validate.add_argument("--output", help="optional audit JSON path")
    release_validate.set_defaults(func=_release_validate)

    report = commands.add_parser("build-report", help="write aggregate build audit JSON and Markdown without text or IDs")
    report.add_argument("--items", help="accepted public item stream")
    report.add_argument("--review", action="append", help="review queue stream; repeat as needed")
    report.add_argument("--rejected", action="append", help="rejected audit stream; repeat as needed")
    report.add_argument("--output-json", required=True)
    report.add_argument("--output-markdown", required=True)
    report.set_defaults(func=_build_report)

    package = commands.add_parser("package-release", help="immutably package separated items/gold/private gzip shards")
    package.add_argument("--staging", help="validated assemble-unified output directory")
    package.add_argument("--items")
    package.add_argument("--gold")
    package.add_argument("--private")
    package.add_argument("--output", required=True)
    package.add_argument("--config", required=True)
    package.add_argument("--license-manifest", required=True)
    package.add_argument("--expected-total", type=int)
    package.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    package.add_argument("--records-per-shard", type=int, default=5000)
    package.add_argument("--run-manifest")
    package.add_argument("--blind-attestation", help="restricted blind review attestation.json for v2 staging")
    package.set_defaults(func=_package_release)

    run_manifest = commands.add_parser("run-manifest", help="record code tree and all reproducibility inputs")
    run_manifest.add_argument("--code-root", required=True)
    run_manifest.add_argument("--config", action="append")
    run_manifest.add_argument("--schema", action="append")
    run_manifest.add_argument("--prompt", action="append")
    run_manifest.add_argument("--source-manifest", action="append")
    run_manifest.add_argument("--model", required=True)
    run_manifest.add_argument("--seed", required=True, type=int)
    run_manifest.add_argument("--recorded-command", action="append", help="repeat to record argv exactly; defaults to current argv")
    run_manifest.add_argument("--output", required=True)
    run_manifest.set_defaults(func=_run_manifest)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, ProviderError) as exc:
        print(f"error: {safe_exception_code(exc)}", file=sys.stderr)
        return 2

