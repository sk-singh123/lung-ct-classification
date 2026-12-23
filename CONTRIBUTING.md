# Contributing

Thanks for taking a look. This is a personal research project, but issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"
# install a matching torch/torchvision build from https://pytorch.org
```

## Before you open a PR

- Run the tests: `pytest -q`
- Run the linter: `ruff check .`
- Keep the honesty rules intact. Anything that could let the test set leak into training, or that hides a duplicate across splits, will be rejected. The point of this repo is a trustworthy comparison.
- Don't commit model weights (`*.pt`), the dataset, or the large generated HTML. They are git-ignored on purpose.

## Things that would genuinely help

- A verified `path,patient_id` mapping for the dataset, so the split can be patient-grouped.
- A longer GPU training run with the 30-epoch config, reported honestly.
- More explainability methods (Score-CAM, Integrated Gradients) next to Grad-CAM.
