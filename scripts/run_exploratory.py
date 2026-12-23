"""Reproduce the delivered five-epoch sequential run in a fresh artifacts directory.

Run from project root: python scripts/run_exploratory.py
The default manifest must already exist. Existing models/results are protected.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(2)
from lungct.common import MODELS, config
from lungct.evaluate import evaluate
from lungct.train import select, train


def main():
    cfg = config("configs/exploratory.json")
    for name in MODELS:
        train(cfg, name)
    select(cfg)
    for name in MODELS:
        evaluate(cfg, name)


if __name__ == "__main__":
    main()
