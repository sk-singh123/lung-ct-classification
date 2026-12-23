"""Export a trained checkpoint to ONNX and check it matches PyTorch.

By default it exports the model that `select` locked in. ONNX makes the model
easy to serve outside Python (ONNX Runtime, Triton, browser, mobile).

    python scripts/export_onnx.py                 # export the selected model
    python scripts/export_onnx.py --model resnet18
    python scripts/export_onnx.py --model densenet121 --output densenet121.onnx

Needs the onnx extra:  pip install -e ".[onnx]"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from lungct.common import CLASSES
from lungct.models import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--model", default=None, help="cnn / resnet18 / densenet121 (default: the selected model)")
    parser.add_argument("--output", default=None, help="output .onnx path")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    root = Path(args.artifacts)
    name = args.model
    if name is None:
        name = json.loads((root / "selection.json").read_text())["preferred_model"]
        print(f"No --model given, using the selected model: {name}")

    checkpoint_path = root / "models" / name / "best.pt"
    model, ckpt = load_checkpoint(checkpoint_path, "cpu")
    size = ckpt["config"]["image_size"]
    output = Path(args.output or f"{name}.onnx")

    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, dummy, output.as_posix(),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"Exported {name} to {output}  (input 1x3x{size}x{size}, classes={CLASSES})")

    # Verify the ONNX output matches PyTorch.
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping numerical check. Install with: pip install -e \".[onnx]\"")
        return
    with torch.inference_mode():
        torch_out = model(dummy).numpy()
    session = ort.InferenceSession(output.as_posix(), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"image": dummy.numpy()})[0]
    max_diff = float(np.abs(torch_out - onnx_out).max())
    assert max_diff < 1e-3, f"ONNX and PyTorch disagree by {max_diff}"
    print(f"Verified: max difference vs PyTorch = {max_diff:.2e}  (OK)")


if __name__ == "__main__":
    main()
