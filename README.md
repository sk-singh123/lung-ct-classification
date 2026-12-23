# Explainable Lung CT Classification (CNN vs ResNet18 vs DenseNet121)

A small research project where I compare three image models on lung CT scans and try to make their decisions explainable with Grad-CAM. It ships with a reproducible training pipeline, a Streamlit app to explore the results, an ONNX export path, a tiny inference API and tests.

> **Please read this first.** This is an educational / research project, **not a medical device**. It does not diagnose cancer, do staging, or give any treatment advice. The softmax scores are model outputs, not a patient's real probability of having cancer. Do not use it for any clinical decision.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![Tests](https://img.shields.io/badge/tests-pytest-green)
![License](https://img.shields.io/badge/license-MIT-black)

---

## What this project does

The dataset is the public **IQ-OTH/NCCD** lung cancer CT collection, with three labels: **normal**, **benign** and **malignant**. I wanted to answer a simple question honestly: on this data, how far does a plain CNN get, and how much does ImageNet transfer learning (ResNet18, DenseNet121) actually help?

So the pipeline does the full loop end to end:

1. **Audit the data** before touching it. It hashes every image, finds exact and near-duplicate copies, and groups them so the same scan can never land in both train and test.
2. **Build one fixed train/val/test split** (roughly 70/15/15) that respects those groups.
3. **Train all three models** with the same preprocessing and class-weighted loss.
4. **Pick the best model on validation only** (macro-F1), then look at the test set exactly once.
5. **Report everything** — accuracy, per-class precision/recall/F1, confusion matrices, ROC/AUC, latency and model size.
6. **Explain predictions** with Grad-CAM, so you can see which part of the image pushed the score.

The whole thing is run as one command-line tool (`python -m lungct ...`) plus a Streamlit app on top.

## Results

These are the real measured numbers from the delivered run. It was a short, exploratory 5-epoch run on CPU, so treat them as a baseline comparison, not the best these models can do. All metrics are per deduplicated test slice.

![Model comparison](docs/images/model_comparison.png)

| Model | Val macro-F1 | Test accuracy | Test macro-F1 | Params | Checkpoint |
|---|---:|---:|---:|---:|---:|
| Small CNN (from scratch) | 0.565 | 54.5% | 0.376 | 23.8K | 0.1 MB |
| ResNet18 (pretrained) | 0.589 | 77.2% | 0.668 | 11.2M | 44.8 MB |
| **DenseNet121 (pretrained)** | **0.663** | **83.5%** | **0.750** | 7.0M | 28.4 MB |

**DenseNet121 was selected** (highest validation macro-F1, ties broken by smaller parameter count — chosen before any test numbers were seen). The gap between the from-scratch CNN and the pretrained models is the main takeaway: transfer learning clearly wins on a dataset this small.

<p align="center">
  <img src="docs/images/confusion_densenet121.png" width="46%" alt="DenseNet121 confusion matrix">
  <img src="docs/images/per_class_f1_densenet121.png" width="46%" alt="DenseNet121 per-class F1">
</p>

The benign class is the weak spot for every model — it has very few examples (only 15 test slices), so the numbers there are shaky. The confusion matrix shows the models mostly get malignant right and struggle to separate normal from benign.

### Explainability

For each model I export a Grad-CAM example on a held-out image, so you can sanity-check where the model is looking.

![Grad-CAM example](artifacts/evaluation/densenet121/example_gradcam.png)

Grad-CAM shows influence, not a tumor boundary. A bright region does not prove the prediction is correct.

## How I kept the evaluation honest

This was the part I cared about most, because it is very easy to get fake-high numbers on medical image data.

- **No data leakage.** Exact duplicates (byte and decoded-pixel hashes) and near-duplicates (perceptual difference hash, Hamming distance ≤ 4) are joined into connected components. A whole component always stays on one side of the split. The manifest is checked for leakage before every train/eval run.
- **Deduplicated metrics.** Only one canonical copy of each decoded image is scored, so repeated images don't inflate the test score.
- **Selection locked before test.** The best model is chosen on validation macro-F1. Checkpoint and manifest SHA-256 hashes are recorded, and evaluation refuses to run if either changed, or if a final metrics file already exists. You can't quietly tune on the test set.
- **Honest about patients.** The public files don't come with reliable patient IDs. Without them, slices from the same patient *might* still cross the split, so I label the run **exploratory** and do **not** claim unseen-patient performance. If you supply a verified `path,patient_id` CSV, the pipeline switches to proper patient-grouped splitting.
- **Reproducible.** Seeds for Python/NumPy/PyTorch, deterministic algorithms where possible, fixed preprocessing, and every config saved next to the checkpoints.

If any of this sounds over-careful — that is the point. On small medical datasets the methodology matters more than the architecture.

## Quick start

You need Python 3.10+ and a matched `torch`/`torchvision` pair. CPU is fine for everything except fast training.

```bash
# 1. environment
python -m venv .venv
# Windows:  .\.venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install -e ".[app]"
# install torch for your machine from https://pytorch.org (CPU or CUDA build)

# 2. run the full pipeline
python -m lungct prepare --data-root "path/to/Dataset" --exploratory
python -m lungct train    --model all
python -m lungct select
python -m lungct evaluate --model all
python -m lungct report

# 3. explore the results
python -m streamlit run app.py
```

On Windows if `python` opens the Microsoft Store, use `py -3.12` instead. The pretrained ResNet/DenseNet weights download on first run, so you need internet for that step.

### The Streamlit app

Five pages: an **overview**, a **dataset explorer**, **image prediction** (upload a CT image and get scores + Grad-CAM from any model), **model comparison** (metrics, confusion matrix, ROC, learning curves) and **error analysis** (filter the held-out mistakes and inspect them one by one). Uploaded images stay in session memory and are not written to disk.

## Extra tooling

A few things I added to make it closer to real ML-engineering practice:

- **`scripts/plot_results.py`** — regenerates the README charts from the saved metrics, no torch needed.
- **`scripts/export_onnx.py`** — exports a trained checkpoint to ONNX and checks the ONNX output matches PyTorch.
- **`serve.py`** — a tiny FastAPI service that loads the selected model and returns class scores for an uploaded image.
- **`scripts/verify_artifacts.py`** — re-checks that every saved prediction, hash and metric is internally consistent, without retraining.
- **`Dockerfile`** — CPU image to run the app or the API anywhere.
- **GitHub Actions CI** — installs CPU torch and runs the test suite on every push.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use small synthetic images (random textures), so they only check that the software behaves — audit, duplicate grouping, leak-free splits, preprocessing, model shapes, save/reload, Grad-CAM, a one-epoch train/eval, and all five app pages when artifacts are missing. They do **not** download pretrained weights and they do **not** measure medical accuracy.

## Project layout

```text
lungct/
  prepare.py     data audit + duplicate-aware splitting
  data.py        preprocessing and dataset
  models.py      SmallCNN, ResNet18, DenseNet121 + Grad-CAM target layers
  train.py       training loop + validation-only model selection
  evaluate.py    test metrics, ROC, latency, confidence intervals
  explain.py     prediction + Grad-CAM
  report.py      builds RESULTS.md and comparison charts
app.py           Streamlit app
serve.py         FastAPI inference service
scripts/         plotting, ONNX export, verification, example export
tests/           pytest suite (synthetic data only)
configs/         default (30-epoch) and exploratory (5-epoch) settings
artifacts/       metrics, selection, per-model results (weights are git-ignored)
docs/            report, audit notes, verification notes, figures
```

## Notes and limits

- Images are converted to grayscale then to 3 channels, resized to 224×224 and normalized with ImageNet stats. The original CT Hounsfield units can't be recovered from JPEGs, so this is a pragmatic baseline.
- Only single-frame 8-bit JPEG/PNG/BMP/TIFF is supported. Raw DICOM / 16-bit needs a documented windowed export first.
- Results only compare fairly on matching hardware, precision and batch size (all timing settings are saved in each `metrics.json`).
- This is one seeded split with a tiny benign class — read `docs/REPORT.md` and `docs/AUDIT_NOTES.md` before quoting any number.

## References

- Dataset: [IQ-OTH/NCCD on Kaggle](https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset) · [Mendeley Data (DOI 10.17632/bhmdr45bh2.4)](https://data.mendeley.com/datasets/bhmdr45bh2/4)
- [ResNet](https://arxiv.org/abs/1512.03385) · [DenseNet](https://arxiv.org/abs/1608.06993) · [Grad-CAM](https://arxiv.org/abs/1610.02391)

## License

MIT — see [LICENSE](LICENSE).
