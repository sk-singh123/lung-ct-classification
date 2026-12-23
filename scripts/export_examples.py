"""Export one labeled held-out Grad-CAM example per evaluated model.

Uses the first incorrect test prediction, or first test image if no errors exist.
These examples illustrate model behavior; they are not a representative error-rate estimate.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from lungct.common import CLASSES, MODELS, digest
from lungct.data import read_image
from lungct.explain import gradcam, overlay
from lungct.models import load_checkpoint


def main():
    torch.set_num_threads(4)
    root = Path("artifacts")
    for name in MODELS:
        folder = root / "evaluation" / name
        measured = json.loads((folder / "metrics.json").read_text())
        checkpoint = root / "models" / name / "best.pt"
        if measured["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError("Checkpoint changed since final evaluation")
        frame = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
        errors = frame[frame["class"] != frame.predicted]
        row = (errors if len(errors) else frame).iloc[0]
        image = read_image(row.path)
        model, ckpt = load_checkpoint(checkpoint)
        heat, target = gradcam(model, name, image, ckpt["config"]["image_size"])
        canvas = Image.new("RGB", (960, 450), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), f"{name} | True case label: {row['class']} | Predicted: {row.predicted} | CAM class: {CLASSES[target]}", fill="black")
        heat_rgb = Image.fromarray(np.uint8(heat*255)).convert("RGB")
        overlay_rgb = Image.fromarray(np.uint8(overlay(image, heat)*255))
        for i, (im, title) in enumerate(zip([image, heat_rgb, overlay_rgb], ["Original", "Grad-CAM intensity", "Overlay"])):
            im = im.copy()
            im.thumbnail((310, 330))
            canvas.paste(im, (i*320+(320-im.width)//2, 65))
            draw.text((i*320+12, 44), title, fill="black")
        scores = " | ".join(f"{c}: {row['score_'+c]:.4f}" for c in CLASSES)
        draw.text((12, 402), "Model scores: " + scores, fill="black")
        draw.text((12, 426), "Exploratory only. Attribution is not a tumor boundary or proof of correctness.", fill="black")
        canvas.save(folder / "example_gradcam.png")
        print(folder / "example_gradcam.png")


if __name__ == "__main__":
    main()
