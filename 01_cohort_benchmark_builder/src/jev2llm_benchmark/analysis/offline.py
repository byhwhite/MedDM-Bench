"""冻结正式预测的只读医学分析；不请求模型、不改写预测或旧报告。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

from ..evaluation import metrics as core
from ..evaluation.report import evaluate_records
from ..io import iter_jsonl, iter_models
from ..schemas import BenchmarkItem, ChoiceResponse, GoldRecord
from .bootstrap import metric_summary, resample_intervals


MAIN_MODELS = {"gpt-6_1-sol": "GPT", "gemini-3_5-flash": "Gemini",
               "bailian-deepseek-v4_1-flash": "DeepSeek", "zhipu-glm-5_3-flashx": "GLM"}
PARTIAL_MODELS = {"qwen3_8-max-0902": "Qwen", "claude-opus-5-5": "Claude"}
MODEL_NAMES = {**MAIN_MODELS, **PARTIAL_MODELS}
JEV_ROOT = "runs/jev-final-gap-acceptance-20261012-4bk72z2x/final-v2"
MM_ROOT = "runs/mm-v3-formal-resume-20261007"
PUBLIC_ROOT = "runs/public-formal-resume-20261007"
DATA_ROOT = "staging/v3-mm-20261003"
SEED = 20261012


class AnalysisError(RuntimeError):
    """固定错误码，不携带原始值、病例或回答正文。"""


def require(condition, code):
    if not condition:
        raise AnalysisError(code)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate_json_key")
            result[key] = value
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_pairs)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def stable_seed(label):
    return (SEED + int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)) % (2**63)


def derive_strict(predictions, rounding, selected, strict_report, supplemental_report):
    """只恢复已保存的严格有效集合，不归一化或修复任何答案。"""
    p, r, s = set(predictions), set(rounding), set(selected)
    require(p <= s and r <= p, "strict_registry_membership_failed")
    failures = strict_report.get("failures", [])
    require(isinstance(failures, list), "strict_failure_schema_failed")
    failed = [v["item_id"] for v in failures]
    require(len(failed) == len(set(failed)) and set(failed) <= s, "strict_failure_membership_failed")
    strict = p - r
    require(len(strict) == strict_report["parsed"], "strict_count_failed")
    require(strict == s - set(failed), "strict_set_crosscheck_failed")
    require(len(p) == supplemental_report["parsed"], "supplemental_count_failed")
    require(len(p) - len(strict) == len(r), "rounding_difference_failed")
    require(strict_report["selected"] == supplemental_report["selected"] == len(s), "public_selected_failed")
    return {item: predictions[item] for item in predictions if item in strict}


@dataclass
class Arm:
    spec: dict
    predictions: dict
    selected: set
    original_selected: set
    attempted: int | None


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.pins = {}
        self.public_inventory = self.read("reports/PUBLIC_RESULT_INVENTORY_20261011.json")
        self.mm_inventory = self.read("reports/MM_RESULT_INVENTORY_20261011.json")
        self.old_pins = {k: v["sha256"] for k, v in self.public_inventory["source_files"].items() if v.get("sha256")}
        self.old_pins.update({k: v["sha256"] for k, v in self.mm_inventory["sources"].items() if v.get("sha256")})
        self.items, self.gold, self.registry, self.public = {}, {}, {}, {}
        self.arms, self.strict_checks, self.reader_rows = [], [], []
        self.unavailable_arms = []
        self.read_data()
        self.read_arms()

    def path(self, relative):
        path = self.root / relative
        require(path.resolve().is_relative_to(self.root) and path.is_file(), "input_path_invalid")
        return path

    def pin(self, relative, expected=None, historical=False):
        path = self.path(relative)
        value = {"bytes": path.stat().st_size, "sha256": sha(path)}
        if historical:
            require(relative in self.old_pins, "historical_pin_missing")
            expected = self.old_pins[relative]
        if expected:
            require(value["sha256"] == expected, "input_fingerprint_drift")
        if relative in self.pins:
            require(self.pins[relative] == value, "input_changed_during_read")
        self.pins[relative] = value
        return path

    def read(self, relative, expected=None, historical=False):
        return load(self.pin(relative, expected, historical))

    def read_data(self):
        frozen = self.read(f"{MM_ROOT}/freeze.json", historical=True)
        selected = self.read(f"{MM_ROOT}/selected_item_ids.json", frozen["selection_sha256"], historical=True)["item_ids"]
        require(len(selected) == len(set(selected)) == 10021, "mm_selected_invalid")
        registry = self.read(f"{MM_ROOT}/selection_registry.json", historical=True)
        require(len(registry) == len(selected), "mm_registry_count_failed")
        self.registry = {r["item_id"]: r for r in registry}
        require(set(self.registry) == set(selected), "mm_registry_pair_failed")
        manifest = self.read(f"{DATA_ROOT}/assembly_manifest.json", frozen["source_manifest_sha256"])
        for name, schema, store in (("items", BenchmarkItem, self.items), ("gold", GoldRecord, self.gold)):
            path = self.pin(f"{DATA_ROOT}/{name}.jsonl.gz", manifest["files_sha256"][name])
            for record in iter_models(path, schema):
                if record.item_id in self.registry:
                    require(record.item_id not in store, "duplicate_formal_record")
                    store[record.item_id] = record
        require(set(self.items) == set(self.gold) == set(self.registry), "mm_item_gold_pair_failed")
        for item, row in self.registry.items():
            require(row["cluster_id"] == self.items[item].metadata.cluster_id, "patient_cluster_mismatch")
            require(bool(row["cluster_id"]), "patient_cluster_missing")
            require(row["task"] == self.gold[item].rule_output["task"], "task_mapping_mismatch")
            require(row["case_id"] == self.gold[item].rule_output["case_id"], "case_mapping_mismatch")
            require(row["primitive"] == self.items[item].primitive.value == self.gold[item].answer.kind, "primitive_mapping_mismatch")
        public_freeze = self.read(f"{PUBLIC_ROOT}/freeze.json", historical=True)
        registry = self.read(f"{PUBLIC_ROOT}/selection_registry.json", historical=True)
        require(isinstance(registry, list), "public_registry_schema_failed")
        registry_map = {(r["dataset"], r["item_id"]): r for r in registry}
        require(len(registry_map) == len(registry), "public_registry_duplicate")
        for dataset, pin in public_freeze["datasets"].items():
            path = self.pin(f"runs/public-formal-20261004/data/{dataset}.jsonl", pin["canonical_sha256"])
            rows = {}
            for row in iter_jsonl(path):
                item = row["item_id"]
                require(item not in rows and row["dataset"] == dataset, "public_row_identity_failed")
                require(row["gold_option"] in row["options"], "public_gold_option_failed")
                require((dataset, item) in registry_map and row["source"] == registry_map[(dataset, item)]["source"], "public_source_registry_failed")
                rows[item] = row
            require(len(rows) == pin["selected"], "public_selected_count_failed")
            require(set(rows) == {i for d, i in registry_map if d == dataset}, "public_selection_set_failed")
            self.public[dataset] = rows
        require(sum(map(len, self.public.values())) == 12507, "public_total_failed")

    def read_arms(self):
        manifest = self.read(f"{JEV_ROOT}/integration_manifest.json")
        require(manifest["totals"] == {"selected": 72633, "baseline_valid": 72257, "new_valid": 376,
                                      "final_valid": 72633, "missing_valid": 0}, "jev_totals_failed")
        for relative, pin in manifest["files"].items():
            self.pin(f"{JEV_ROOT}/{relative}", pin["sha256"])
        for arm_id, coverage in manifest["arms"].items():
            dataset = coverage["dataset"]
            selected = set(self.registry if coverage["scope"] == "mm" else self.public[dataset])
            path = f"{JEV_ROOT}/arms/{arm_id}/predictions.json"
            predictions = self.read(path)
            require(set(predictions) == selected, "jev_prediction_set_failed")
            self.arms.append(Arm({"arm_id": arm_id, "scope": coverage["scope"], "model": "JEV",
                                  "condition": coverage["condition"], "reader": coverage["reader"],
                                  "dataset": dataset, "parse_policy": "native", "partial": False,
                                  "source_predictions": path}, predictions, selected, selected, len(selected)))
        for directory, meta in self.mm_inventory["arms"].items():
            slug = meta["owner_model_slug"]
            if slug not in MODEL_NAMES or meta["stage"] != "answer" or meta["role"] not in ("text", "text_report", "text_image", "reading"):
                continue
            if not isinstance(meta.get("predictions"), dict) or not meta["predictions"].get("source"):
                self.unavailable_arms.append({"model": MODEL_NAMES[slug], "condition": meta["role"],
                                              "scope": "mm", "target_selected": len(self.registry),
                                              "saved_predictions_available": False,
                                              "reason": "no_saved_prediction_projection",
                                              "attempted_unique": None, "valid": None})
                continue
            path = meta["predictions"]["source"]
            predictions = self.read(path, historical=True)
            report = self.read(meta["report"]["source"], historical=True)
            require(len(predictions) == meta["predictions"]["entries"], "mm_saved_count_failed")
            selected = set(self.registry)
            require(set(predictions) <= selected, "mm_unknown_prediction")
            reachable = meta.get("original_reader_reachable_selection")
            original = set(self.mm_inventory["id_sets"][reachable["id_set_ref"]]["sorted_ids"]) if reachable else selected
            frozen = report.get("frozen")
            require(frozen == len(original), "mm_original_selection_count_failed")
            require(set(predictions) <= original, "mm_prediction_not_original_selected")
            attempted = report.get("attempted")
            require(attempted is None or len(predictions) <= attempted <= frozen, "mm_attempted_count_failed")
            self.arms.append(Arm({"arm_id": f"mm-{MODEL_NAMES[slug].lower()}-{meta['role']}",
                                  "scope": "mm", "model": MODEL_NAMES[slug], "condition": meta["role"],
                                  "reader": MODEL_NAMES[slug].lower() if meta["role"] == "reading" else None,
                                  "dataset": None, "parse_policy": "native", "partial": slug in PARTIAL_MODELS,
                                  "source_predictions": path}, predictions, selected, original, attempted))
        for slug, meta in self.public_inventory["models"].items():
            if slug not in MODEL_NAMES:
                continue
            for dataset, entry in meta["configurations"].items():
                predictions = self.read(entry["predictions"]["source_path"], historical=True)
                selected = set(self.public[dataset])
                require(set(predictions) <= selected, "public_unknown_prediction")
                repaired = meta["primary_parse_definition"] == "supplemental_rounding_tolerant"
                report = self.read(entry["primary_report"]["source_path"], historical=True)
                require(len(predictions) == report["parsed"], "public_prediction_count_failed")
                spec = {"arm_id": f"public-{MODEL_NAMES[slug].lower()}-{dataset}", "scope": "public",
                        "model": MODEL_NAMES[slug], "condition": "text", "reader": None,
                        "dataset": dataset, "parse_policy": "strict", "partial": slug in PARTIAL_MODELS,
                        "source_predictions": entry["predictions"]["source_path"]}
                if repaired:
                    rounding = self.read(entry["rounding"]["source_path"], historical=True)
                    strict_report = self.read(entry["strict"]["source_path"], historical=True)
                    strict = derive_strict(predictions, rounding, selected, strict_report, report)
                    self.strict_checks.append({"model": MODEL_NAMES[slug], "dataset": dataset,
                                               "strict_valid": len(strict), "supplemental_valid": len(predictions),
                                               "rounding_entries": len(rounding), "set_crosscheck_passed": True})
                    self.arms.append(Arm(spec, strict, selected, selected, strict_report["attempted"]))
                    spec = {**spec, "arm_id": spec["arm_id"] + "-supplemental", "parse_policy": "rounding_supplemental"}
                self.arms.append(Arm(spec, predictions, selected, selected, report["attempted"]))
        self.read_readers()
        self.arms.sort(key=lambda a: a.spec["arm_id"])
        require(len({a.spec["arm_id"] for a in self.arms}) == len(self.arms), "duplicate_arm_identity")

    def read_readers(self):
        all_cases = {r["case_id"] for r in self.registry.values()}
        for directory, meta in self.mm_inventory["arms"].items():
            slug = meta["owner_model_slug"]
            if meta["stage"] != "read" or slug not in MODEL_NAMES or not isinstance(meta.get("readings"), dict):
                continue
            source = meta["readings"].get("source")
            if not source:
                continue
            readings = self.read(source, historical=True)
            require(set(readings) <= all_cases, "reader_unknown_case")
            self.reader_rows.append({"model": MODEL_NAMES[slug], "version": "original", "selected_cases": len(all_cases),
                                     "valid_cases": len(readings), "judgment_reachable": sum(r["case_id"] in readings for r in self.registry.values()),
                                     "source": source})
        audit = self.read("runs/reader-alignment-20261010/audit.json")
        for reader, model in (("gpt", "GPT"), ("gemini", "Gemini"), ("deepseek", "DeepSeek"), ("glm", "GLM")):
            source = f"runs/reader-alignment-20261010/{reader}/readings.json"
            readings = self.read(source)
            require(set(readings) == all_cases and len(readings) == 7515, "aligned_reader_case_set_failed")
            self.reader_rows.append({"model": model, "version": "aligned", "selected_cases": len(all_cases),
                                     "valid_cases": len(readings), "judgment_reachable": len(self.registry), "source": source})
        # 保持回执并不证明每个历史消费者的实际请求语义相等，因此不升级same-reader模型效应。
        self.reader_equivalence = {"original_readings_preservation_audit_present": bool(audit),
                                   "consumer_payload_equivalence_verified": False,
                                   "same_reader_model_effect_contrasts_enabled": False}

    def config(self, replicates):
        code = ["scripts/analyze_medical_results_20261012.py", "src/jev2llm_benchmark/analysis/__init__.py",
                "src/jev2llm_benchmark/analysis/offline.py", "src/jev2llm_benchmark/analysis/bootstrap.py",
                "src/jev2llm_benchmark/analysis/presentation.py", "src/jev2llm_benchmark/evaluation/metrics.py",
                "src/jev2llm_benchmark/evaluation/report.py", "src/jev2llm_benchmark/schemas.py",
                "src/jev2llm_benchmark/io.py", "runs/score_mm_v3_aligned.py",
                "tests/test_analysis_bootstrap.py", "tests/test_offline_analysis.py",
                "tests/test_analysis_presentation.py", "tests/test_mm_ordinal_readout.py",
                "tests/test_mm_v3_scoring.py"]
        for relative in code:
            self.pin(relative)
        for relative in ("reports/EXPERIMENT_INTEGRATION_SNAPSHOT_20261012.json",
                         "reports/EXPERIMENT_ANALYSIS_HANDOFF_20261012_ZH.md", "README.md"):
            self.pin(relative)
        return {"analysis_version": "medical-results-20261012-v1", "seed": SEED, "replicates": replicates,
                "runtime": {"python": sys.version.split()[0], "numpy": np.__version__},
                "ci": "patient/source-cluster percentile 95%, numpy linear quantile, pointwise descriptive",
                "ece_bins": 10, "binary_brier": "mean((p-y)^2); legacy two-class sum divided by 2",
                "score_readout": "distribution expectation and lowest-level tied mode; raw scalar separate",
                "choice_decision": "original option_id; accepted alternatives allowed; never replace by argmax",
                "missing": "no imputation; valid metrics plus observed-correct/target-selected lower and upper bounds",
                "public_population": "separate nine configurations; no pooled inference or cross-suite dedup claim",
                "contrast_templates": ["JEV_vs_four_models_matched_text_and_report", "JEV_vs_four_models_public_strict",
                                       "VLM_text_image_minus_text", "VLM_text_report_minus_text", "JEV_reader_minus_JEV_report"],
                "reader_input_equivalence": self.reader_equivalence,
                "excluded": ["unaccepted_retry_91", "KEV_LAYA_formal_zero", "partial_models_from_main_contrasts"],
                "arm_specs": [a.spec for a in self.arms], "input_pins": dict(sorted(self.pins.items())),
                "scientific_metrics_computed": True, "network_requests": 0, "gpu_workers_started": 0}

    def recheck(self):
        for relative, pin in self.pins.items():
            path = self.path(relative)
            require(path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"], "input_changed_after_analysis")


def load_ordinal(root):
    spec = importlib.util.spec_from_file_location("analysis_ordinal_readout", Path(root) / "runs/score_mm_v3_aligned.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ordinal_readout


def calibrated_bins(truth, prediction):
    rows = []
    y, p = np.asarray(truth), np.asarray(prediction)
    for index in range(10):
        mask = (p >= index / 10) & ((p < (index + 1) / 10) | ((index == 9) & (p == 1)))
        n = int(mask.sum())
        rows.append({"lower": index / 10, "upper": (index + 1) / 10, "n": n,
                     "mean_probability": float(p[mask].mean()) if n else None,
                     "event_rate": float(y[mask].mean()) if n else None})
    return rows


def public_validate(row, response):
    require(response.get("kind") == "choice", "public_primitive_invalid")
    for field in ("confidence",):
        value = response.get(field)
        require(value is None or isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value), "public_nonfinite_value")
    probabilities = response.get("probabilities", {})
    require(isinstance(probabilities, dict), "public_probability_schema_invalid")
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1 for v in probabilities.values()), "public_probability_value_invalid")
    parsed = ChoiceResponse.model_validate(response)
    require(parsed.option_id in row["options"], "public_option_unknown")
    if probabilities:
        require(set(probabilities) == set(row["options"]), "public_probability_keys_invalid")
        require(abs(math.fsum(probabilities.values()) - 1) <= 1e-5, "public_probability_sum_invalid")
    return parsed


def metric_data(inputs, arm, task, ids, ordinal):
    """仅在内存保留题/患者键；输出方只使用聚合字段。"""
    selected = [i for i in ids if i in arm.selected]
    valid = [i for i in selected if i in arm.predictions]
    if arm.spec["scope"] == "mm":
        primitive = inputs.registry[selected[0]]["primitive"] if selected else "noul"
        # 当前评分器用于严格类型/契约验证和一次点估计对照；不保存其逐题缺失字段。
        report = evaluate_records([inputs.items[i] for i in selected], [inputs.gold[i] for i in selected],
                                  [{"item_id": i, "response": arm.predictions[i]} for i in valid], strata=())
        expected_report = report["overall"]
        clusters = {i: inputs.registry[i]["cluster_id"] for i in selected}
        cases = {i: inputs.registry[i]["case_id"] for i in selected}
    else:
        primitive = "choice"
        expected_report = None
        clusters = {i: json.dumps([inputs.public[task][i]["source"][k] for k in ("file", "split", "row_index")], separators=(",", ":")) for i in selected}
        cases = clusters
        for i in valid:
            public_validate(inputs.public[task][i], arm.predictions[i])
    available, kwargs, correct, modal, extras = valid, {}, [], [], {}
    if primitive == "noul":
        y = [int(inputs.gold[i].answer.label if inputs.gold[i].answer.label is not None else inputs.gold[i].answer.probability >= .5) for i in valid]
        p = [arm.predictions[i]["probability"] for i in valid]
        kwargs = {"kind": "binary", "truth": np.asarray(y), "prediction": np.asarray(p)}
        correct = [int((v >= .5) == t) for t, v in zip(y, p)]
        extras = {"mean_probability": float(np.mean(p)) if p else None, "prevalence": float(np.mean(y)) if y else None,
                  "calibration_bins": calibrated_bins(y, p)}
    elif primitive == "choice":
        options = sorted({k for i in selected for k in (inputs.public[task][i]["options"] if arm.spec["scope"] == "public" else [o.id for o in inputs.items[i].criteria.options])})
        codes = {k: j for j, k in enumerate(options)}
        y, pred, probabilities = [], [], []
        available = []
        for i in valid:
            gold = inputs.public[task][i]["gold_option"] if arm.spec["scope"] == "public" else inputs.gold[i].answer.option_id
            accepted = {gold} if arm.spec["scope"] == "public" else {gold, *inputs.gold[i].answer.acceptable_option_ids}
            response = arm.predictions[i]
            y.append(codes[gold]); pred.append(codes[response["option_id"]])
            correct.append(int(response["option_id"] in accepted))
            if response.get("probabilities"):
                available.append(i)
                probabilities.append([response["probabilities"].get(k, 0.0) for k in options])
        kwargs = {"kind": "choice", "truth": np.asarray(y, dtype=int), "prediction": np.asarray(pred, dtype=int)}
        valid_positions = {i: j for j, i in enumerate(valid)}
        positions = [valid_positions[i] for i in available]
        probability_kwargs = {"kind": "choice", "truth": np.asarray(y, dtype=int)[positions], "prediction": np.asarray(pred, dtype=int)[positions],
                              "probabilities": np.asarray(probabilities, dtype=float).reshape(len(available), len(options))}
        extras = {"probability_kwargs": probability_kwargs, "primary_accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))) if y else None,
                  "accepted_alternative_count": sum(c != int(a == b) for c, a, b in zip(correct, y, pred))}
        if arm.spec["scope"] == "public" and task == "pubmedqa" and valid:
            # 原生语义类别可计算F1；其它考试字母跨题没有统一临床语义。
            true_labels = [inputs.public[task][i]["options"][inputs.public[task][i]["gold_option"]] for i in valid]
            pred_labels = [inputs.public[task][i]["options"][arm.predictions[i]["option_id"]] for i in valid]
            extras["semantic_macro_f1"] = core.f1_score(true_labels, pred_labels)
    else:
        y, expectation, scalars = [], [], []
        available = []
        raw_y, raw_scalar = [], []
        for i in valid:
            raw_y.append(inputs.gold[i].answer.value); raw_scalar.append(arm.predictions[i]["score"])
            probabilities = arm.predictions[i].get("probabilities")
            if probabilities:
                point, mode = ordinal(probabilities)
                available.append(i); y.append(inputs.gold[i].answer.value); expectation.append(point); scalars.append(arm.predictions[i]["score"])
                modal.append(int(mode == inputs.gold[i].answer.value))
        kwargs = {"kind": "score", "truth": np.asarray(y), "prediction": np.asarray(expectation), "scalar": np.asarray(scalars)}
        extras = {"raw_scalar_mae": core.mae(raw_y, raw_scalar) if raw_y else None,
                  "raw_scalar_denominator": len(raw_y),
                  "scalar_mean_disagreement_gt005_rate": float(np.mean(np.abs(np.asarray(scalars) - expectation) > .05)) if scalars else None}
    data = {"primitive": primitive, "selected": selected, "valid": valid, "available": available,
            "kwargs": kwargs, "clusters": clusters, "cases": cases, "correct": correct, "modal": modal,
            "extras": extras, "expected_report": expected_report}
    return data


def select_kwargs(data, ids, probability=False):
    base = data["available"] if data["primitive"] == "score" or probability else data["valid"]
    kwargs = data["extras"]["probability_kwargs"] if probability and data["primitive"] == "choice" else data["kwargs"]
    position = {item: index for index, item in enumerate(base)}
    indices = [position[i] for i in ids]
    return {key: np.asarray(value)[indices] if key != "kind" else value for key, value in kwargs.items()}


def interval(data, metrics, label, replicates, ids=None, probability=False, right=None):
    if ids is None:
        ids = data["available"] if probability or data["primitive"] == "score" else data["valid"]
    kwargs = select_kwargs(data, ids, probability)
    other = select_kwargs(right, ids, probability) if right else None
    return resample_intervals(kwargs, [data["clusters"][i] for i in ids], metrics,
                              seed=stable_seed(label), replicates=replicates, paired_inputs=other)


def decision_kwargs(data, ids=None, mode=False):
    base = data["available"] if mode else data["valid"]
    values = data["modal"] if mode else data["correct"]
    index = {i: j for j, i in enumerate(base)}
    ids = base if ids is None else ids
    return {"kind": "binary", "truth": np.ones(len(ids), dtype=int),
            "prediction": np.asarray([values[index[i]] for i in ids], dtype=float)}


def arm_task_summary(inputs, arm, task, ids, ordinal, replicates):
    data = metric_data(inputs, arm, task, ids, ordinal)
    kind, valid, available = data["primitive"], data["valid"], data["available"]
    point = metric_summary(**data["kwargs"])
    extra = data["extras"]
    ci = {}
    if kind == "noul":
        point.update({k: v for k, v in extra.items() if k != "calibration_bins"})
        ci = interval(data, ["accuracy", "auroc", "binary_brier"], arm.spec["arm_id"] + "/" + task, replicates)
    elif kind == "choice":
        if available:
            probability_point = metric_summary(**extra["probability_kwargs"])
            point.update({k: v for k, v in probability_point.items() if k != "accuracy"})
        point["primary_accuracy"] = extra["primary_accuracy"]
        point["accuracy"] = float(np.mean(data["correct"])) if valid else None
        if "semantic_macro_f1" in extra:
            point["semantic_macro_f1"] = extra["semantic_macro_f1"]
        ci = resample_intervals(decision_kwargs(data), [data["clusters"][i] for i in valid], ["accuracy"],
                                seed=stable_seed(arm.spec["arm_id"] + "/" + task), replicates=replicates)
        if available:
            ci.update(interval(data, ["multiclass_brier"], arm.spec["arm_id"] + "/" + task + "/prob", replicates, probability=True))
    else:
        point.update(extra)
        point["modal_accuracy"] = float(np.mean(data["modal"])) if available else None
        ci = interval(data, ["mae"], arm.spec["arm_id"] + "/" + task, replicates)
        modal_ci = resample_intervals(decision_kwargs(data, mode=True), [data["clusters"][i] for i in available], ["accuracy"],
                                     seed=stable_seed(arm.spec["arm_id"] + "/" + task + "/mode"), replicates=replicates)
        ci["modal_accuracy"] = modal_ci["accuracy"]
    count = len(data["selected"])
    if kind != "score":
        correct = sum(data["correct"])
        point.update(correct=correct, accuracy_selected_lower=correct / count if count else None,
                     accuracy_selected_upper=(correct + count - len(valid)) / count if count else None)
    report = data["expected_report"]
    if report:
        if kind != "score" and valid:
            require(math.isclose(point["accuracy"], report["accuracy"], abs_tol=1e-12), "point_accuracy_oracle_failed")
        if kind == "noul" and valid:
            require(math.isclose(point["binary_brier"] * 2, report["brier"], abs_tol=1e-12), "point_binary_brier_oracle_failed")
            if point["auroc"] is not None:
                require(math.isclose(point["auroc"], report["auroc"], abs_tol=1e-12), "point_auc_oracle_failed")
        if kind == "score" and valid:
            require(math.isclose(point["raw_scalar_mae"], report["mae"], abs_tol=1e-12), "point_scalar_mae_oracle_failed")
    diagnostics = {"calibration_bins": extra.get("calibration_bins"),
                   "accepted_alternative_count": extra.get("accepted_alternative_count", 0),
                   "original_queue_selected": sum(i in arm.original_selected for i in data["selected"]),
                   "formal_target_missing_due_to_reader_selection": sum(i not in arm.original_selected for i in data["selected"]),
                   "point_oracle_checked": bool(report),
                   "bootstrap_unit": "patient_cluster" if arm.spec["scope"] == "mm" else "canonical_source_row",
                   "ci_interpretation": "pointwise descriptive; no multiplicity-adjusted superiority claim"}
    row = {**arm.spec, "task": task, "primitive": kind, "selected_count": count, "valid_count": len(valid),
           "missing_count": count - len(valid), "metric_available": len(available),
           "cluster_count": len({data["clusters"][i] for i in valid}), "point": point, "ci": ci, "diagnostics": diagnostics}
    return row, data


def contrast_specs(arms):
    main = [a for a in arms if not a.spec["partial"] and a.spec["parse_policy"] != "rounding_supplemental"]
    by = {(a.spec["scope"], a.spec["model"], a.spec["condition"], a.spec["dataset"], a.spec["reader"]): a for a in main}
    contrasts = []
    for model in MAIN_MODELS.values():
        for condition in ("text", "text_report"):
            left, right = by[("mm", "JEV", condition, None, None)], by[("mm", model, condition, None, None)]
            contrasts.append((f"JEV_minus_{model}_{condition}", left, right, "同题匹配条件模型差异，JEV减比较模型"))
        for condition in ("text_image", "text_report"):
            left, right = by[("mm", model, condition, None, None)], by[("mm", model, "text", None, None)]
            contrasts.append((f"{model}_{condition}_minus_text", left, right, "同模型辅助信息条件差异；非临床因果效应"))
        datasets = sorted({a.spec["dataset"] for a in main if a.spec["scope"] == "public"})
        for dataset in datasets:
            left, right = by[("public", "JEV", "text", dataset, None)], by[("public", model, "text", dataset, None)]
            contrasts.append((f"JEV_minus_{model}_{dataset}", left, right, "同配置严格集合共同有效题的模型差异"))
    for reader in ("gpt", "gemini", "deepseek", "glm"):
        left, right = by[("mm", "JEV", "reading", None, reader)], by[("mm", "JEV", "text_report", None, None)]
        contrasts.append((f"JEV_{reader}_reader_minus_report", left, right, "固定JEV的输入条件差异，不归因于权重变化"))
    return contrasts


def compare(contrast_id, left, right, task, a, b, replicates, interpretation):
    selected = sorted(set(a["selected"]) & set(b["selected"]))
    valid_set = set(a["valid"]) & set(b["valid"])
    available_set = set(a["available"]) & set(b["available"])
    valid = [i for i in selected if i in valid_set]
    probability = [i for i in valid if i in available_set]
    kind = a["primitive"]
    require(kind == b["primitive"], "contrast_primitive_mismatch")
    require(all(a["clusters"][i] == b["clusters"][i] for i in selected), "contrast_cluster_mismatch")
    outputs = []
    primary = {"noul": ["accuracy", "auroc", "binary_brier"], "choice": ["accuracy", "multiclass_brier"],
               "score": ["mae", "modal_accuracy"]}[kind]
    for metric in primary:
        is_probability = metric in ("multiclass_brier", "mae", "modal_accuracy")
        ids = probability if is_probability else valid
        if metric in ("accuracy", "modal_accuracy") and kind != "noul":
            k1, k2 = decision_kwargs(a, ids, mode=kind == "score"), decision_kwargs(b, ids, mode=kind == "score")
            values = resample_intervals(k1, [a["clusters"][i] for i in ids], ["accuracy"],
                                        seed=stable_seed(contrast_id + "/" + task + "/" + metric), replicates=replicates, paired_inputs=k2)["accuracy"]
        else:
            values = interval(a, [metric], contrast_id + "/" + task + "/" + metric, replicates,
                              ids=ids, probability=is_probability, right=b)[metric]
        outputs.append({"contrast_id": contrast_id, "scope": left.spec["scope"], "left_arm": left.spec["arm_id"],
                        "right_arm": right.spec["arm_id"], "task": task, "dataset": left.spec["dataset"], "metric": metric,
                        "common_selected": len(selected), "common_valid": len(valid), "metric_common_valid": len(ids),
                        "cluster_count": len({a["clusters"][i] for i in ids}), **values,
                        "method": "paired patient/source-cluster bootstrap, pointwise 95% percentile",
                        "interpretation": interpretation})
    return outputs


def analyze(inputs, config, progress=None):
    replicates = config["replicates"]
    ordinal = load_ordinal(inputs.root)
    rows, coverage, cache = [], [], {}
    mm_tasks = {task: sorted(i for i, r in inputs.registry.items() if r["task"] == task)
                for task in sorted({r["task"] for r in inputs.registry.values()})}
    for number, arm in enumerate(inputs.arms, 1):
        tasks = mm_tasks if arm.spec["scope"] == "mm" else {arm.spec["dataset"]: sorted(inputs.public[arm.spec["dataset"]])}
        probability_count = 0
        for task, ids in tasks.items():
            row, data = arm_task_summary(inputs, arm, task, ids, ordinal, replicates)
            rows.append(row); cache[(arm.spec["arm_id"], task)] = data
            probability_count += len(data["available"])
        coverage.append({**arm.spec, "target_selected": len(arm.selected), "frozen_selected": len(arm.original_selected),
                         "attempted_unique": arm.attempted, "valid": len(arm.predictions), "missing": len(arm.selected) - len(arm.predictions),
                         "probability_available": probability_count,
                         "unattempted_in_original_queue": len(arm.original_selected) - arm.attempted if arm.attempted is not None else None,
                         "attempted_without_valid": arm.attempted - len(arm.predictions) if arm.attempted is not None else None,
                         "unselected_due_to_original_reader": len(arm.selected - arm.original_selected)})
        if progress:
            progress({"stage": "arm_metrics", "completed_arms": number, "total_arms": len(inputs.arms), "arm": arm.spec["arm_id"]})
    paired = []
    specs = contrast_specs(inputs.arms)
    for number, (name, left, right, interpretation) in enumerate(specs, 1):
        tasks = mm_tasks if left.spec["scope"] == "mm" else {left.spec["dataset"]: []}
        for task in tasks:
            paired.extend(compare(name, left, right, task, cache[(left.spec["arm_id"], task)],
                                  cache[(right.spec["arm_id"], task)], replicates, interpretation))
        if progress:
            progress({"stage": "paired_deltas", "completed_contrasts": number, "total_contrasts": len(specs), "contrast": name})
    inputs.recheck()
    return {"config": {k: v for k, v in config.items() if k != "input_pins"},
            "dataset_summary": {"selected": len(inputs.registry), "cases": len({r["case_id"] for r in inputs.registry.values()}),
                                "patient_clusters": len({r["cluster_id"] for r in inputs.registry.values()}),
                                "tasks": {k: len(v) for k, v in mm_tasks.items()}, "public_configurations": len(inputs.public),
                                "public_configuration_records": sum(map(len, inputs.public.values()))},
            "coverage_rows": coverage, "metric_rows": rows, "paired_rows": paired,
            "reader_coverage_rows": inputs.reader_rows,
            "unavailable_arms": inputs.unavailable_arms,
            "verification": {"input_files": len(inputs.pins), "input_fingerprints_unchanged": True,
                              "strict_checks": inputs.strict_checks, "reader_input_equivalence": inputs.reader_equivalence,
                              "scientific_metrics_computed": True, "native_predictions_modified": False,
                              "gold_modified": False, "network_requests": 0, "gpu_workers_started": 0},
            "not_analyzed": ["未合入另组91条补跑", "KEV/LAYA正式0，不能科学评分", "Qwen/Claude部分覆盖，不进主比较",
                             "未证实全部历史消费者读片payload等价，不给same-reader模型效应区间",
                             "未读取原病例/图像/private，未独立AP/PA分层", "无跨MetaMedQA/MedQA完整同源映射",
                             "未计算真实币种费用；不同请求预算/服务日期不解释为相同计算预算"]}
