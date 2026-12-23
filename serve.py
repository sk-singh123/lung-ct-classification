"""A tiny FastAPI service around the selected model.

    pip install -e ".[serve]"
    uvicorn serve:app --reload

Then POST an image:
    curl -F "file=@some_ct_image.png" http://127.0.0.1:8000/predict

This is a demo inference endpoint, NOT a medical service. The scores are model
outputs, not a patient's probability of cancer.
"""
import io
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from lungct.common import CLASSES
from lungct.data import read_image
from lungct.explain import predict
from lungct.models import load_checkpoint

ARTIFACTS = Path("artifacts")
DISCLAIMER = "Educational research only. Not a medical device. Scores are model outputs, not a diagnosis."

app = FastAPI(title="Explainable Lung CT", description=DISCLAIMER, version="1.0.0")
_state = {}


def _load():
    """Load the selected model once, lazily."""
    if "model" in _state:
        return _state
    selection = json.loads((ARTIFACTS / "selection.json").read_text())
    name = selection["preferred_model"]
    model, ckpt = load_checkpoint(ARTIFACTS / "models" / name / "best.pt", "cpu")
    _state.update(model=model, name=name, size=ckpt["config"]["image_size"],
                  protocol=ckpt.get("protocol", ""))
    return _state


@app.get("/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.get("/model")
def model_info():
    try:
        s = _load()
    except FileNotFoundError:
        raise HTTPException(503, "No trained/selected model found. Run the pipeline first.") from None
    return {"model": s["name"], "input_size": s["size"], "classes": CLASSES, "protocol": s["protocol"]}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        s = _load()
    except FileNotFoundError:
        raise HTTPException(503, "No trained/selected model found. Run the pipeline first.") from None
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 20 MB")
    try:
        image = read_image(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Could not read image: {exc}") from exc
    scores = predict(s["model"], image, s["size"])
    ranked = sorted(zip(CLASSES, scores.tolist()), key=lambda kv: kv[1], reverse=True)
    return {
        "model": s["name"],
        "predicted": ranked[0][0],
        "scores": {c: float(v) for c, v in zip(CLASSES, scores)},
        "disclaimer": DISCLAIMER,
    }
