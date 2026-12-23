# Resume bullets

Ready-to-paste lines for this project. Pick the set that matches the role. Every number here is real and measured, so you can defend it in an interview. Keep the "educational, not clinical" framing — it reads as maturity, not weakness.

**Project title line (any role):**
> Explainable Lung CT Classification — PyTorch, Grad-CAM, Streamlit · [github.com/sk-singh123/lung-ct-classification](https://github.com/sk-singh123/lung-ct-classification)

---

## Data Science / ML

- Built an end-to-end pipeline to classify lung CT scans into normal, benign and malignant, comparing a from-scratch CNN against fine-tuned ResNet18 and DenseNet121 on the IQ-OTH/NCCD dataset.
- Selected DenseNet121 on validation macro-F1 before touching the test set; it reached 83.5% test accuracy and 0.75 macro-F1, clearly beating the from-scratch CNN (0.38 macro-F1) and showing the value of transfer learning on small data.
- Handled class imbalance with inverse-frequency weighted loss and reported per-class precision/recall/F1, confusion matrices and one-vs-rest ROC/AUC instead of accuracy alone.

## AI / Deep Learning research

- Designed a leakage-safe evaluation: grouped exact and perceptual near-duplicate images into connected components so no scan could appear in both train and test, and scored metrics on deduplicated slices only.
- Added Grad-CAM explanations for all three architectures to inspect which regions drove each prediction, and kept honest limitations front and centre (exploratory run, no verified patient IDs, no unseen-patient claim).
- Made the study fully reproducible with fixed seeds, deterministic ops, locked model selection and SHA-256 hashes on checkpoints and the data manifest, so results can't be silently tuned on the test set.

## ML Engineer / MLOps

- Packaged the project as an installable Python tool with a single CLI (prepare / train / select / evaluate / report), plus a Streamlit app, a FastAPI inference endpoint and an ONNX export with a PyTorch-vs-ONNX numerical check.
- Set up GitHub Actions CI (lint + tests on Python 3.10 and 3.12), a CPU Dockerfile, a Makefile and a pytest suite covering data audit, leak-free splitting, preprocessing, model I/O, Grad-CAM and the app.
- Wrote an artifact-verification step that re-checks every saved prediction, metric and hash for consistency without retraining, so results stay auditable.

---

## Short version (one or two lines)

> **Explainable Lung CT Classification** — Compared CNN / ResNet18 / DenseNet121 on lung CT scans (DenseNet121: 83.5% test accuracy, 0.75 macro-F1). Built a leakage-safe, reproducible PyTorch pipeline with Grad-CAM explanations, a Streamlit app, ONNX export, a FastAPI endpoint, Docker and CI. *(Educational project, not a medical device.)*

## Talking points for the interview

- Why DenseNet beat ResNet here despite fewer parameters (dense connections, feature reuse on small data).
- Why the from-scratch CNN failed on benign (tiny class, no pretraining prior).
- How duplicate-aware splitting prevents the fake-high scores that are common in medical-image papers.
- What you'd do next: a verified patient-grouped split and a longer GPU run with the 30-epoch config.
