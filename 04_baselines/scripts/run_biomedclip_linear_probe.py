"""Fit image-only, patient-out-of-fold BiomedCLIP linear probes for eight findings."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys

EVAL_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "03_eval_suite" / "scripts"
if str(EVAL_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

import analyze_additional_docx_20261105 as prior
from eval_variance_decomposition import patient_folds


ROOT = prior.ROOT
RUN = ROOT / "runs/eval-followup-v1/cxr"
REPORT = ROOT / "reports/eval_followup"
REGISTRY = ROOT / "runs/mm-v3-formal-resume-20261007/selection_registry.json"
GOLD = ROOT / "staging/v3-mm-20261003/gold.jsonl.gz"
IMAGES = ROOT / "staging/v3-mm-20261003/cases_private.jsonl.gz"
DENSENET = ROOT / "runs/traditional-baselines-20261109-v1/cxr/predictions.restricted.json"
CHECKPOINT = "open_clip_pytorch_model.bin"
CHECKPOINT_SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)


def load_cohort():
    registry = {
        row["item_id"]: row for row in json.loads(REGISTRY.read_text())
        if row["task"] in prior.CXR
    }
    paths = {}
    with gzip.open(IMAGES, "rt") as file:
        for row in map(json.loads, file):
            paths[row["case_id"]] = row["image"]
    with gzip.open(GOLD, "rt") as file:
        labels = {row["item_id"]: row["answer"]["label"] for row in map(json.loads, file)
                  if row["item_id"] in registry}
    folds = patient_folds(registry)
    rows = [
        dict(row, y=labels[item], image=paths[row["case_id"]], fold=folds[row["cluster_id"]])
        for item, row in sorted(registry.items())
    ]
    assert len(rows) == 1897 and len({row["cluster_id"] for row in rows}) == 1645
    assert len({row["image"] for row in rows}) == 1699
    return rows


def extract(checkpoint_dir, batch_size, threads, device, smoke):
    from importlib.metadata import version

    from open_clip.model import _build_vision_tower
    from open_clip.transform import image_transform_v2, PreprocessCfg
    from PIL import Image
    import torch

    paths = sorted({row["image"] for row in load_cohort()})
    if smoke:
        paths = paths[:batch_size]
    checkpoint = checkpoint_dir / CHECKPOINT
    assert prior.digest(checkpoint) == CHECKPOINT_SHA256
    config_path = checkpoint_dir / "open_clip_config.json"
    config = json.loads(config_path.read_text())
    model_config = config["model_cfg"]
    assert not model_config["vision_cfg"]["timm_model_pretrained"]
    torch.set_num_threads(threads)
    tower = _build_vision_tower(model_config["embed_dim"], model_config["vision_cfg"])
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    vision = {name.removeprefix("visual."): value for name, value in state.items() if name.startswith("visual.")}
    tower.load_state_dict(vision, strict=True)
    del vision, state
    tower.eval().to(device)
    preprocessor = image_transform_v2(
        PreprocessCfg(size=model_config["vision_cfg"]["image_size"], **config["preprocess_cfg"]),
        is_train=False,
    )
    features = []
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            batch = []
            for rel in paths[offset:offset + batch_size]:
                with Image.open(ROOT / "mimic-cxr-images" / rel) as image:
                    batch.append(preprocessor(image))
            embedding = tower(torch.stack(batch).to(device)).cpu().numpy()
            assert np.isfinite(embedding).all()
            features.append(embedding)
            if offset % (8 * batch_size) == 0 or offset + len(batch) == len(paths):
                print(f"BiomedCLIP {offset + len(batch)}/{len(paths)} {time.monotonic() - start:.1f}s", flush=True)
    matrix = np.concatenate(features)
    assert matrix.shape == (len(paths), model_config["embed_dim"])
    if smoke:
        return
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez(RUN / "embeddings.restricted.npz", image_paths=np.array(paths), embedding=matrix)
    metadata = {
        "model": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model_config_sha256": prior.digest(config_path),
        "feature": "raw projected 512-dimensional vision embedding, deterministic official evaluation transform",
        "image_count": len(paths),
        "seconds": time.monotonic() - start,
        "device": device,
        "torch": torch.__version__,
        "open_clip_torch": version("open_clip_torch"),
        "timm": version("timm"),
    }
    (RUN / "encoder.json").write_text(json.dumps(metadata, indent=2) + "\n")


def fit(x, y, c):
    assert np.unique(y).size == 2
    # Fold-local scaling makes the L2 penalty comparable across embedding dimensions.
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, tol=1e-8))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return estimator.fit(x, y)


def crossfit(task, x, y, fold_ids):
    scores = np.full(len(y), np.nan)
    audit = []
    for outer in range(5):
        test = fold_ids == outer
        training = ~test
        assert test.any()
        losses = {}
        for c in C_GRID:
            loss = 0.0
            for inner in range(5):
                if inner == outer:
                    continue
                hold = fold_ids == inner
                train = training & ~hold
                predictor = fit(x[train], y[train], c)
                prediction = predictor.predict_proba(x[hold])[:, 1]
                loss += np.sum((prediction - y[hold]) ** 2)
            losses[c] = loss / training.sum()
        chosen = min(losses, key=losses.get)
        scores[test] = fit(x[training], y[training], chosen).predict_proba(x[test])[:, 1]
        audit.append(dict(task=task, fold=outer, train_n=int(training.sum()), test_n=int(test.sum()),
                          train_positive=int(y[training].sum()), test_positive=int(y[test].sum()),
                          selected_C=chosen, inner_brier=losses[chosen]))
    assert (np.isfinite(scores) & (0 <= scores) & (scores <= 1)).all()
    return scores, audit


def score():
    cohort = load_cohort()
    with np.load(RUN / "embeddings.restricted.npz") as file:
        embeddings = dict(zip(file["image_paths"], file["embedding"]))
    assert set(embeddings) == {row["image"] for row in cohort}
    densenet = {row["item_id"]: row for row in json.loads(DENSENET.read_text())}
    results, predictions, fold_audit = [], [], []
    for task in prior.CXR:
        rows = [row for row in cohort if row["task"] == task]
        clusters = [row["cluster_id"] for row in rows]
        x = np.stack([embeddings[row["image"]] for row in rows])
        y = np.array([row["y"] for row in rows])
        predictions_for_task, audit = crossfit(task, x, y, np.array([row["fold"] for row in rows]))
        fold_audit.extend(audit)
        predictions.extend(
            dict(task=task, item_sha256=prior.anonymous(row["item_id"]),
                 patient_sha256=prior.anonymous(row["cluster_id"]), fold=row["fold"], y=row["y"], p=float(p))
            for row, p in zip(rows, predictions_for_task)
        )
        weights = prior.weights(clusters, "b2:" + task)
        auc = prior.aucs(y, predictions_for_task, weights)
        brier = (weights @ (predictions_for_task - y) ** 2) / weights.sum(axis=1)
        result = dict(task=task, n=len(rows), patients=len(set(clusters)), positive=int(y.sum()))
        prior.metric(result, "biomedclip_auroc", auc)
        prior.metric(result, "biomedclip_brier", brier)
        if task != "cxr_support_devices":
            assert all(densenet[row["item_id"]]["y"] == row["y"] for row in rows)
            reference = np.array([densenet[row["item_id"]]["p"] for row in rows])
            ref_auc = prior.aucs(y, reference, weights)
            ref_brier = (weights @ (reference - y) ** 2) / weights.sum(axis=1)
            for name, values in (
                ("densenet_auroc", ref_auc), ("densenet_brier", ref_brier),
                ("biomedclip_minus_densenet_auroc", auc - ref_auc),
                ("biomedclip_minus_densenet_brier", brier - ref_brier),
            ):
                prior.metric(result, name, values)
        results.append(result)
        print(task, len(rows), float(auc[0]), float(brier[0]), flush=True)
    (RUN / "predictions.restricted.json").write_text(json.dumps(predictions, allow_nan=False) + "\n")
    REPORT.mkdir(parents=True, exist_ok=True)
    for name, data in (("B2_cxr_linear_probe.csv", results), ("B2_probe_folds.csv", fold_audit)):
        with (REPORT / name).open("w", newline="") as file:
            fields = list(dict.fromkeys(key for row in data for key in row))
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    verification = {
        "encoder": json.loads((RUN / "encoder.json").read_text()),
        "input_sha256": {str(path.relative_to(ROOT)): prior.digest(path)
                         for path in (REGISTRY, GOLD, IMAGES, DENSENET, RUN / "embeddings.restricted.npz")},
        "fold_rows": len(fold_audit),
        "out_of_fold_predictions": len(predictions),
        "eligible_patient_count": len({row["patient_sha256"] for row in predictions}),
        "grid_C": C_GRID,
        "paired_bootstrap": prior.B,
    }
    assert len(fold_audit) == 40 and len(predictions) == 1897
    assert sum(row["n"] for row in results if "densenet_auroc" in row) == 1622
    (REPORT / "B2_verification.json").write_text(json.dumps(verification, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    extract_args = modes.add_parser("extract")
    extract_args.add_argument("--checkpoint-dir", type=Path, required=True)
    extract_args.add_argument("--device", default="cpu")
    extract_args.add_argument("--threads", type=int, default=10)
    extract_args.add_argument("--batch-size", type=int, default=16)
    extract_args.add_argument("--smoke", action="store_true")
    modes.add_parser("score")
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.checkpoint_dir, args.batch_size, args.threads, args.device, args.smoke)
    else:
        score()


if __name__ == "__main__":
    main()
