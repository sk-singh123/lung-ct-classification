import numpy as np
import torch
from torch.nn import functional as F

from .data import transform
from .models import target_layer


def predict(model, image, size=224):
    x = transform(size)(image).unsqueeze(0).to(next(model.parameters()).device)
    model.eval()
    with torch.inference_mode():
        return model(x).softmax(1)[0].cpu().numpy()


def gradcam(model, name, image, size=224, class_index=None):
    model.eval()
    captured = {}
    def capture(module, inputs, output):
        captured["activation"] = output
    handle = target_layer(model, name).register_forward_hook(capture)
    try:
        # Fresh tensor outside inference mode; gradients are explicitly enabled.
        with torch.inference_mode(False), torch.enable_grad():
            x = transform(size)(image).unsqueeze(0).to(next(model.parameters()).device).requires_grad_(True)
            logits = model(x)
            target = int(logits.argmax(1)) if class_index is None else int(class_index)
            activation = captured["activation"]
            gradients = torch.autograd.grad(logits[0, target], activation)[0]
            cam = (gradients.mean((2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cam = cam / cam.max().clamp_min(1e-8)
            heat = cam.detach().cpu().numpy()
        if not np.isfinite(heat).all():
            raise ValueError("Nonfinite Grad-CAM")
        return heat, target
    finally:
        handle.remove()


def overlay(image, heat):
    # Red-yellow intensity map; normalized display intensity, not a calibrated measure.
    color = np.stack([heat, heat ** 2, np.zeros_like(heat)], axis=-1)
    original = np.asarray(image.convert("RGB")) / 255
    return np.clip(.65 * original + .35 * color, 0, 1)
