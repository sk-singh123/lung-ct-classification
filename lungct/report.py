"""Generate a measured-results appendix; never substitute missing results."""
import json
from pathlib import Path

from .common import CLASSES, MODELS


def write_results(cfg):
    import pandas as pd
    import plotly.express as px
    root = Path(cfg["artifacts"])
    selection = json.loads((root / "selection.json").read_text())
    results = {m: json.loads((root / "evaluation" / m / "metrics.json").read_text()) for m in MODELS}
    comparison = pd.DataFrame([{
        "model": m, "validation_macro_f1": r["training"]["best_val_macro_f1"],
        "test_accuracy": r["accuracy"], "test_macro_f1": r["macro_f1"],
        "inference_ms": r["latency"]["model_ms_median"],
        "training_seconds": r["training"]["training_seconds"],
        "parameters": r["training"]["parameters"],
        "checkpoint_bytes": r["training"]["checkpoint_bytes"]} for m, r in results.items()])
    comparison.to_csv(root / "comparison.csv", index=False)
    px.bar(comparison, x="model", y=["validation_macro_f1", "test_macro_f1"], barmode="group",
           title="Slice macro F1: validation selection and final test reporting").write_html(root / "comparison.html")
    for m in MODELS:
        history = pd.read_csv(root / "models" / m / "history.csv")
        px.line(history, x="epoch", y=["train_macro_f1", "val_macro_f1"],
                title=f"{m}: learning curves (no test-set tuning)").write_html(root / "evaluation" / m / "learning_curves.html")
    exploratory = any("EXPLORATORY" in r["protocol"] for r in results.values())
    protocol_note = ("Exploratory image-level experiment. No claim of unseen-patient performance or clinical readiness."
                     if exploratory else "Patient-grouped research experiment based on supplied metadata. Not clinically validated.")
    lines = ["# Measured results", "", f"**{protocol_note}**", "",
             "All classification metrics below are per deduplicated test slice. The test set was used only after the validation selection was locked.", "",
             f"Preferred model: **{selection['preferred_model']}**. Rule: {selection['rule']}", "",
             "| Model | Best validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for m, r in results.items():
        lines.append(f"| {m} | {r['training']['best_val_macro_f1']:.4f} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} |")
    lines += ["", "| Model | Training seconds | Model median ms | Model p95 ms | Preprocessing median ms | Parameters | Checkpoint MB |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m, r in results.items():
        t, l = r['training'], r['latency']
        lines.append(f"| {m} | {t['training_seconds']:.2f} | {l['model_ms_median']:.2f} | {l['model_ms_p95']:.2f} | {l['preprocessing_ms_median']:.2f} | {t['parameters']:,} | {t['checkpoint_bytes']/1e6:.3f} |")
    lines += ["", "Timing uses batch one in FP32. Model time excludes preprocessing and host-to-device transfer. Hardware and timing settings are recorded in each metrics.json; compare models only when these match.", ""]
    for m, r in results.items():
        lines += [f"## {m}", "", "| Class | Precision | Recall | F1 | Support | OVR AUC |", "|---|---:|---:|---:|---:|---:|"]
        for c in CLASSES:
            p = r['per_class'][c]
            auc = r['ovr_auc'][c]
            auc_text = f"{auc:.4f}" if auc is not None else "Unavailable"
            lines.append(f"| {c} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1-score']:.4f} | {int(p['support'])} | {auc_text} |")
        lines += ["", "Confusion matrix (rows true, columns predicted; order normal, benign, malignant):", "", "```text"]
        lines += [str(row) for row in r['confusion_matrix']]
        lines += ["```", "", f"Confidence interval status: {r['patient_cluster_ci'].get('status', json.dumps(r['patient_cluster_ci']))}", ""]
    budgets = {m: json.loads((root / 'models' / m / 'config.json').read_text())['epochs'] for m in MODELS}
    lines += ["## Interpretation limits", "", f"Predeclared epoch budgets: {budgets}.", "",
              "This is an initial, limited-budget comparison, not proof that any architecture has reached its best performance. Unknown patient overlap, source-specific shortcuts, a small benign test class, and a single seeded split limit interpretation. Test results must not be reused to tune this experiment. Grad-CAM provides attribution, not lesion validation.", ""]
    destination = root / "RESULTS.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination
