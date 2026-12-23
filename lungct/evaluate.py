import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from .common import CLASSES, device, digest, save_json
from .data import CTDataset, read_image, transform
from .models import load_checkpoint
from .prepare import validate_manifest


def metrics(y, probabilities):
    predicted = probabilities.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
    auc = {}
    for i, c in enumerate(CLASSES):
        binary = np.asarray(y) == i
        auc[c] = float(roc_auc_score(binary, probabilities[:, i])) if len(np.unique(binary)) == 2 else None
    return {"accuracy": float(accuracy_score(y, predicted)), "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
            "per_class": classification_report(y, predicted, labels=[0, 1, 2], target_names=CLASSES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist(), "ovr_auc": auc}


def cluster_ci(frame, probabilities, repeats, seed):
    if frame.patient_id.eq("").any():
        return {"status": "Unavailable: reliable patient IDs are missing; no independent-slice confidence interval substituted."}
    # Resample independent split components, which contain entire patients and duplicate links.
    clusters = list(frame.groupby("group_id").indices.values())
    if len(clusters) < 2:
        return {"status": "Unavailable: fewer than two independent patient components"}
    y = frame["class"].map(CLASSES.index).to_numpy()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        indexes = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        if len(np.unique(y[indexes])) == 3:
            values.append(metrics(y[indexes], probabilities[indexes])["macro_f1"])
    return {"unit": "patient/duplicate component", "statistic": "slice macro F1", "valid_resamples": len(values),
            "requested_resamples": repeats, "percentile_95": np.quantile(values, [.025, .975]).tolist() if values else None,
            "note": "Resamples without all three classes are excluded; intervals may be unstable with few patients."}


def evaluate(cfg, name):
    root = Path(cfg["artifacts"])
    selection = json.loads((root / "selection.json").read_text())
    manifest = root / "data/manifest.csv"
    checkpoint_path = root / "models" / name / "best.pt"
    if digest(manifest) != selection["manifest_sha256"] or digest(checkpoint_path) != selection["checkpoint_hashes"][name]:
        raise ValueError("Manifest/checkpoint changed after validation selection was locked")
    out = root / "evaluation" / name
    if (out / "metrics.json").exists():
        raise FileExistsError("Final evaluation already exists. Preserve it; do not tune using test results.")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest, keep_default_na=False)
    validate_manifest(df)
    frame = df[df.split == "test"].reset_index(drop=True)
    dev = device()
    model, ckpt = load_checkpoint(checkpoint_path, dev)
    if ckpt["manifest_sha256"] != digest(manifest):
        raise ValueError("Checkpoint uses a different split")
    size = ckpt["config"]["image_size"]
    loader = DataLoader(CTDataset(frame, size), batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    chunks = []
    with torch.inference_mode():
        for x, _ in loader:
            chunks.append(model(x.to(dev)).softmax(1).cpu().numpy())
    probabilities = np.concatenate(chunks)
    y = frame["class"].map(CLASSES.index).to_numpy()
    result = metrics(y, probabilities)
    result.update({"metric_unit": "slice (deduplicated)", "protocol": ckpt["protocol"], "patient_cluster_ci": cluster_ci(frame, probabilities, cfg["bootstrap_repeats"], cfg["seed"]),
                   "checkpoint_sha256": digest(checkpoint_path), "manifest_sha256": digest(manifest)})
    predictions = frame.copy()
    predictions["predicted"] = [CLASSES[i] for i in probabilities.argmax(1)]
    for i, c in enumerate(CLASSES):
        predictions[f"score_{c}"] = probabilities[:, i]
    predictions.to_csv(out / "predictions.csv", index=False)
    # Explicit, fixed batch-one latency in FP32, excluding preprocessing and transfer.
    pre_times = []
    for _ in range(10):
        t = time.perf_counter()
        x = transform(size)(read_image(frame.iloc[0].path)).unsqueeze(0)
        pre_times.append((time.perf_counter()-t)*1000)
    x = x.to(dev)
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()
    durations = []
    with torch.inference_mode():
        for _ in range(cfg["latency_warmup"]):
            model(x)
        sync()
        for _ in range(cfg["latency_runs"]):
            sync()
            t = time.perf_counter()
            model(x)
            sync()
            durations.append((time.perf_counter()-t)*1000)
    result["latency"] = {"batch_size": 1, "precision": "FP32", "warmup": cfg["latency_warmup"], "runs": cfg["latency_runs"],
                          "model_ms_median": float(np.median(durations)), "model_ms_p95": float(np.quantile(durations, .95)),
                          "preprocessing_ms_median": float(np.median(pre_times)), "excludes": "host-to-device transfer; model timing excludes preprocessing",
                          "hardware": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(), "device": str(dev), "torch": str(torch.__version__)}
    result["training"] = json.loads((root / "models" / name / "summary.json").read_text())
    px.imshow(result["confusion_matrix"], x=CLASSES, y=CLASSES, text_auto=True,
              labels={"x": "Predicted", "y": "True"}, title="Slice confusion matrix").write_html(out / "confusion.html")
    figure = go.Figure()
    for i, c in enumerate(CLASSES):
        if result["ovr_auc"][c] is not None:
            fpr, tpr, _ = roc_curve(y == i, probabilities[:, i])
            figure.add_scatter(x=fpr, y=tpr, name=f"{c}: AUC {result['ovr_auc'][c]:.3f}", mode="lines")
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Chance", mode="lines")
    figure.update_layout(title="One-vs-rest slice ROC", xaxis_title="False positive rate", yaxis_title="True positive rate")
    figure.write_html(out / "roc.html")
    save_json(out / "metrics.json", result)
    return result
