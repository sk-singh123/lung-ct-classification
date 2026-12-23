"""Make the figures used in the README, straight from the saved metrics.

No torch needed. It only reads artifacts/comparison.csv and the per-model
metrics.json files, so you can regenerate the charts on any machine after an
experiment without loading the models again.

    python scripts/plot_results.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "images"
CLASSES = ["normal", "benign", "malignant"]
# Colour-blind friendly, consistent across every chart.
BLUE, ORANGE, GREEN = "#2a6f97", "#e76f51", "#2a9d8f"


def read_comparison():
    rows = []
    with open(ART / "comparison.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def model_comparison(rows):
    models = [r["model"] for r in rows]
    val = [float(r["validation_macro_f1"]) for r in rows]
    acc = [float(r["test_accuracy"]) for r in rows]
    f1 = [float(r["test_macro_f1"]) for r in rows]
    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w, val, w, label="Validation macro-F1", color=BLUE)
    ax.bar(x, acc, w, label="Test accuracy", color=ORANGE)
    ax.bar(x + w, f1, w, label="Test macro-F1", color=GREEN)
    for i in range(len(models)):
        for off, v in zip((-w, 0, w), (val[i], acc[i], f1[i])):
            ax.text(x[i] + off, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the held-out test slices")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def confusion(model="densenet121"):
    m = json.loads((ART / "evaluation" / model / "metrics.json").read_text())
    cm = np.array(m["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{model}: confusion matrix (test slices)")
    thresh = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def per_class_f1(model="densenet121"):
    m = json.loads((ART / "evaluation" / model / "metrics.json").read_text())
    f1 = [m["per_class"][c]["f1-score"] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(CLASSES, f1, color=[BLUE, ORANGE, GREEN])
    for b, v in zip(bars, f1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title(f"{model}: per-class F1 on the test set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f"per_class_f1_{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_comparison()
    model_comparison(rows)
    confusion()
    per_class_f1()
    print("Saved figures to", OUT)


if __name__ == "__main__":
    main()
