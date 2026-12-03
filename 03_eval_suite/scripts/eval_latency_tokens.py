"""Join accepted clinical predictions to historical request and local generation timing."""

import csv
import hashlib
import json
import math
import sqlite3
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean, quantiles


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/eval_followup"
RUNS = ROOT / "runs"
INVENTORY = RUNS / "paper-scoring-sources-v1/source_inventory.csv"
JEV14 = RUNS / "jev114-result-integration-20261015-v1"
JEV13 = RUNS / "jev-final-gap-acceptance-20261012-4bk72z2x"
SPECIALISTS = RUNS / "medical-specialist-eval-20261102-v1/results"
CONDITIONS = ("text", "text_image", "text_report")
SPECIALIST_NAMES = ("Lingshu-32B", "HuatuoGPT-Vision-34B")


def read_json(path):
    return json.loads(path.read_text())


def json_lines(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def db(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def stats_record(seconds, usage, source, timing, sends=None):
    usage = usage or {}
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    for tokens in (input_tokens, output_tokens):
        assert tokens is None or type(tokens) is int and tokens >= 0, (source, tokens)
    assert seconds is None or math.isfinite(seconds) and seconds >= 0, (source, seconds)
    assert sends is None or sends >= 1
    return seconds, input_tokens, output_tokens, source, timing, sends


def standard_ledger(path, source):
    with db(path) as con:
        rows = con.execute("""
            SELECT f.unit_id, t.elapsed_seconds, t.usage, a.sends
            FROM frozen f JOIN attempts a USING (ordinal) LEFT JOIN telemetry t USING (ordinal)
            WHERE a.state = 'done' AND a.unit_id = f.unit_id
        """)
        return {
            item: stats_record(seconds, json.loads(usage) if usage else None,
                               source, "api_ordinal", sends)
            for item, seconds, usage, sends in rows
        }


def original_jev_ledger():
    base = RUNS / "mm-v3-formal-resume-20261007/arms"
    out = {}
    path = JEV13 / "unpacked/return/ledger.sqlite3"
    portable = defaultdict(dict)
    with db(path) as con:
        for (value,) in con.execute("SELECT record_json FROM attempts WHERE outcome = 'valid'"):
            row = json.loads(value)
            arm, item = row["arm_id"], row["item_id"]
            assert item not in portable[arm]
            portable[arm][item] = row

    for condition, base_arm in (("text", "jev-text"), ("text_report", "jev-report")):
        arm = f"mm-jev-{condition}"
        own = standard_ledger(base / base_arm / "ledger.sqlite3", "JEV1.13 initial ledger")
        provenance = read_json(JEV13 / f"final-v2/arms/{arm}/provenance.json")
        final_predictions = read_json(JEV13 / f"final-v2/arms/{arm}/predictions.json")
        old_predictions = read_json(base / base_arm / "predictions.json")
        selected = {}
        for item, evidence in provenance.items():
            if evidence["source"] == "portable_final_gap":
                row = portable[arm][item]
                assert row["parsed"] == final_predictions[item]
                selected[item] = stats_record(row["elapsed_seconds"], row["receipt"]["usage"],
                                              "JEV1.13 portable retry ledger", "api_request", 1)
            else:
                assert ROOT / evidence["source"] == base / base_arm / "predictions.json"
                assert old_predictions[item] == final_predictions[item]
                if item in own:
                    selected[item] = own[item]
        out[condition] = selected
    return out


def jev14_text():
    mapping = {
        row["unit_id"]: (row["arm_id"], row["item_id"])
        for row in json_lines(RUNS / "jev-full-rerun-20261015-a9d32f6c/local_unit_mapping.jsonl")
        if row["arm_id"] in ("text", "text_report")
    }
    predictions = {
        condition: read_json(JEV14 / f"arms/jev114-{condition}/predictions.json")
        for condition in ("text", "text_report")
    }
    out = defaultdict(dict)
    ledgers = sorted((JEV14 / "evidence/text").glob("ledger-*/ledger.sqlite3"))
    assert len(ledgers) == 5
    for path in ledgers:
        with db(path) as con:
            rows = con.execute("""
                SELECT r.unit_id, a.record_json
                FROM attempts a JOIN reservations r USING (reservation_id)
                JOIN frozen f ON f.unit_id = r.unit_id
                WHERE a.outcome = 'valid' AND f.arm_id IN ('text','text_report')
            """)
            for unit, value in rows:
                condition, item = mapping[unit]
                row = json.loads(value)
                assert row["unit_id"] == unit and row["arm_id"] == condition
                assert item not in out[condition]
                assert row["parsed"]["kind"] == predictions[condition][item]["kind"]
                if row["parsed"]["kind"] == "noul":
                    assert row["parsed"]["probability"] == predictions[condition][item]["probability"]
                out[condition][item] = stats_record(
                    row["elapsed_seconds"], row["receipt"]["usage"], f"JEV1.14 {path.parent.name}", "api_request", 1
                )
    return out


def jev14_image():
    evidence = JEV14 / "evidence/image"
    by_round = defaultdict(list)
    for row in json_lines(JEV14 / "image_imported.jsonl"):
        batch, record_folder, filename = row["selected_record"].split("/")
        assert record_folder == "records" and filename == row["unit_id"] + ".json"
        by_round[batch].append(row)
    selected = {}
    for batch, rows in sorted(by_round.items()):
        with zipfile.ZipFile(evidence / f"{batch}_audit.zip") as archive:
            for row in rows:
                unit, item = row["unit_id"], row["item_id"]
                record = json.loads(archive.read(f"work/records/{unit}.json"))
                raw_metadata = archive.read(f"work/raw/{unit}.json")
                raw = json.loads(raw_metadata)
                assert hashlib.sha256(raw_metadata).hexdigest() == record["raw_metadata_sha256"]
                assert unit == raw["unit_id"] == record["unit_id"] and item not in selected
                assert row["original_receipt"]["usage"] == record["receipt"]["usage"]
                selected[item] = stats_record(raw["elapsed_seconds"], record["receipt"]["usage"],
                                              "JEV1.14 image audit archives", "api_request", 1)
    return selected


def microsoft_ledger():
    out = defaultdict(dict)
    predictions = {
        condition: read_json(
            RUNS / f"all-model-result-integration-20261015-v1/arms/microsoft-decision1-{condition}/predictions.json"
        ) for condition in ("text", "text_report")
    }
    path = RUNS / "microsoft-decision1-20261015-v1/ledger.sqlite"
    with db(path) as con:
        rows = con.execute("""
            SELECT t.arm, t.unit_id, a.elapsed, a.body, a.record
            FROM tasks t JOIN attempts a ON a.id = t.valid_id AND a.unit_id = t.unit_id
            WHERE t.arm IN ('text', 'text_report')
        """)
        for condition, unit, seconds, body, record in rows:
            arm, item = unit.split(":", 1)
            assert arm == condition and item not in out[condition]
            row = json.loads(record)
            assert row["valid"] and row["parsed"]["prediction"] == predictions[condition][item]
            out[condition][item] = stats_record(
                seconds, json.loads(body).get("usage"), "Microsoft final valid attempt", "api_request", 1
            )
    return out


def specialist(model):
    directory = SPECIALISTS / model
    predictions = read_json(directory / "predictions.json")
    status = defaultdict(Counter)
    selected = defaultdict(dict)
    for path in sorted(directory.glob("shard-*.jsonl")):
        for row in json_lines(path):
            if row["scope"] != "mm":
                continue
            condition, task, item = row["condition"], row["task"], row["item_id"]
            status[condition][row["status"]] += 1
            if row["status"] != "valid":
                continue
            assert item not in selected[condition]
            assert row["response"] == predictions[f"mm/{condition}/{task}"][item]
            selected[condition][item] = stats_record(
                row["seconds"], dict(input_tokens=row["input_tokens"], output_tokens=row["generated_tokens"]),
                f"{model} H20 shards", "local_sample",
            )
    return selected, status


def collect():
    registry = read_json(RUNS / "mm-v3-formal-resume-20261007/selection_registry.json")
    universe = {row["item_id"]: row["task"] for row in registry}
    filtered = read_json(RUNS / "paper-report-time-filter-20261102-v1/text_report_selection_registry.restricted.json")
    report_ids = {row["item_id"] for row in filtered}
    assert len(universe) == 10021 and len(report_ids) == 10020 and report_ids <= set(universe)
    expected = {
        "text": set(universe), "text_image": set(universe), "text_report": report_ids
    }
    selected, joined, known_status = {}, {}, {}
    originals = original_jev_ledger()
    j14 = jev14_text()
    j14["text_image"] = jev14_image()
    ms = microsoft_ledger()
    print("Decision model receipts loaded", flush=True)
    with INVENTORY.open() as source:
        for row in csv.DictReader(source):
            model, condition = row["model"], row["condition"]
            if row["scope"] != "mm" or row["main_candidate"] != "True" or condition not in CONDITIONS:
                continue
            key = model, condition
            path = ROOT / row["source_predictions"]
            selected[key] = set(read_json(path)) & expected[condition]
            if model == "JEV-1.14":
                known = j14[condition]
            elif model == "Microsoft decision-1":
                known = ms[condition]
            elif model == "JEV":
                known = originals[condition]
            else:
                known = standard_ledger(path.with_name("ledger.sqlite3"), "formal API ledger")
            assert set(known) <= set(universe)
            joined[key] = {item: known[item] for item in selected[key] if item in known}
    for model in SPECIALIST_NAMES:
        receipts, status = specialist(model)
        for condition, rows in receipts.items():
            key = model, condition
            selected[key] = set(rows)
            joined[key] = rows
            known_status[key] = status[condition]

    assert len(joined) == 23
    return selected, joined, expected, universe, known_status


def distribution(rows):
    seconds = [row[0] for row in rows if row[0] is not None]
    inputs = [row[1] for row in rows if row[1] is not None]
    outputs = [row[2] for row in rows if row[2] is not None]
    result = {
        "timing_n": len(seconds), "input_tokens_n": len(inputs), "output_tokens_n": len(outputs),
        "input_tokens_mean": fmean(inputs) if inputs else None,
        "output_tokens_mean": fmean(outputs) if outputs else None,
        "telemetry_multiple_sends_n": sum(row[5] is not None and row[5] > 1 for row in rows),
    }
    if seconds:
        q = quantiles(seconds, n=100, method="inclusive") if len(seconds) > 1 else seconds * 99
        result.update(dict(
            elapsed_mean_seconds=fmean(seconds), elapsed_p25_seconds=q[24], elapsed_median_seconds=q[49],
            elapsed_p75_seconds=q[74], elapsed_iqr_seconds=q[74] - q[24], elapsed_p95_seconds=q[94],
        ))
    return result


def summarize(selected, joined, expected, universe, known_status):
    summaries, breakdown = [], []
    for condition in CONDITIONS:
        arm_keys = sorted(key for key in selected if key[1] == condition)
        common = set.intersection(*(set(joined[key]) for key in arm_keys))
        for model, _ in arm_keys:
            key = model, condition
            by_source = Counter((v[3], v[4]) for v in joined[key].values())
            for (source, timing), count in sorted(by_source.items()):
                breakdown.append(dict(model=model, condition=condition, source=source,
                                      timing_definition=timing, n=count))
            for kind, ids in (("own_accepted", selected[key]), ("same_items_all_supported_models", common)):
                for task in ("all", *sorted(set(universe.values()))):
                    selected_ids = ids if task == "all" else {item for item in ids if universe[item] == task}
                    rows = [joined[key][item] for item in sorted(selected_ids) if item in joined[key]]
                    timing_types = "|".join(sorted({row[4] for row in rows}))
                    metadata = dict(model=model, condition=condition, task=task, support=kind,
                                    support_model_count=1 if kind == "own_accepted" else len(arm_keys),
                                    eligible_n=len(expected[condition]) if task == "all"
                                    else sum(universe[item] == task for item in expected[condition]),
                                    selected_n=len(selected_ids), telemetry_join_n=len(rows),
                                    timing_definition=timing_types)
                    if key in known_status and task == "all" and kind == "own_accepted":
                        metadata.update(context_overflow_n=known_status[key]["context_overflow"],
                                        invalid_output_n=known_status[key]["invalid_output"])
                    summaries.append(dict(**metadata, **distribution(rows)))
    return summaries, breakdown


def save_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    selected, joined, expected, universe, statuses = collect()
    summary, sources = summarize(selected, joined, expected, universe, statuses)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUTPUT / "A3_latency_tokens.csv", summary)
    save_csv(OUTPUT / "A3_telemetry_sources.csv", sources)
    print(f"Wrote {len(summary)} summary rows from {sum(len(arm) for arm in joined.values()):,} joined records")


if __name__ == "__main__":
    main()
