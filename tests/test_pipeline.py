import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from lungct.common import CLASSES, MODELS, config
from lungct.data import CTDataset, read_image, transform
from lungct.evaluate import evaluate
from lungct.explain import gradcam, predict
from lungct.models import build_model, load_checkpoint
from lungct.prepare import prepare, validate_manifest
from lungct.train import select, train

torch.set_num_threads(2)


@pytest.fixture
def synthetic(tmp_path):
    """Random textures test software only; they are not CT or performance evidence."""
    root = tmp_path / "images"
    rng = np.random.default_rng(9)
    mappings = []
    for c in CLASSES:
        folder = root / c
        folder.mkdir(parents=True)
        for i in range(10):
            for j in range(2):
                path = folder / f"{i}-{j}.png"
                Image.fromarray(rng.integers(0, 256, (40, 48), dtype=np.uint8)).save(path)
                mappings.append({"path": f"{c}/{path.name}", "patient_id": f"verified-{c}-{i}"})
    (root / "normal" / "copy.png").write_bytes((root / "normal" / "0-0.png").read_bytes())
    mappings.append({"path": "normal/copy.png", "patient_id": "verified-normal-0"})
    (root / "benign" / "broken.png").write_bytes(b"not an image")
    patient_csv = tmp_path / "patients.csv"
    pd.DataFrame(mappings).to_csv(patient_csv, index=False)
    cfg = config()
    cfg.update(artifacts=str(tmp_path / "artifacts"), image_size=32, batch_size=8, epochs=1,
               patience=2, workers=0, bootstrap_repeats=10, latency_warmup=1, latency_runs=2)
    frame = prepare(cfg, root, patient_csv, "Synthetic fixture metadata for software checks only")
    return cfg, frame, root


def test_audit_splits_and_preprocessing(synthetic):
    cfg, frame, root = synthetic
    assert len(frame) == 60
    validate_manifest(frame)
    assert frame.groupby("patient_id").split.nunique().max() == 1
    inventory = pd.read_csv(Path(cfg["artifacts"]) / "data/inventory.csv")
    assert inventory.groupby("pixel_sha256").split.nunique().max() == 1
    audit = json.loads((Path(cfg["artifacts"]) / "data/audit.json").read_text())
    assert len(audit["unreadable"]) == 1
    assert audit["byte_duplicates"] == 1
    x, y = CTDataset(frame, 32)[0]
    assert y == CLASSES.index(frame.iloc[0]["class"])
    assert torch.equal(x, transform(32)(read_image(frame.iloc[0].path)))
    bad = frame.copy()
    group = bad.patient_id.iloc[0]
    indexes = bad.index[bad.patient_id == group]
    bad.loc[indexes[0], "split"] = "test" if bad.loc[indexes[1], "split"] != "test" else "train"
    with pytest.raises(ValueError, match="Leakage"):
        validate_manifest(bad)


def test_missing_patients_blocks_split(synthetic, tmp_path):
    cfg, _, root = synthetic
    cfg = copy.deepcopy(cfg)
    cfg["artifacts"] = str(tmp_path / "ungrouped")
    with pytest.raises(ValueError, match="Reliable patient IDs"):
        prepare(cfg, root)
    assert not (Path(cfg["artifacts"]) / "data/manifest.csv").exists()
    frame = prepare(cfg, root, exploratory=True)
    assert frame.protocol.str.contains("EXPLORATORY").all()


@pytest.mark.parametrize("name", MODELS)
def test_shapes_reload_and_gradcam(name, tmp_path):
    model = build_model(name, pretrained=False).eval()
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 3)
    path = tmp_path / "checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "model": name, "classes": CLASSES}, path)
    loaded, _ = load_checkpoint(path)
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (50, 60, 3), dtype=np.uint8))
    assert np.allclose(predict(model, image, 64), predict(loaded, image, 64))
    with torch.inference_mode():
        heat, target = gradcam(loaded, name, image, 64)
    assert heat.shape == (50, 60)
    assert np.isfinite(heat).all()
    assert 0 <= heat.min() <= heat.max() <= 1
    assert target in range(3)


def test_training_evaluation_smoke(synthetic):
    cfg, frame, _ = synthetic
    for name in MODELS:
        train(cfg, name, pretrained=False)
    chosen = select(cfg)
    assert chosen["preferred_model"] in MODELS
    result = evaluate(cfg, "cnn")
    assert result["metric_unit"] == "slice (deduplicated)"
    predictions = pd.read_csv(Path(cfg["artifacts"]) / "evaluation/cnn/predictions.csv")
    assert len(predictions) == sum(frame.split == "test")
    assert result["latency"]["batch_size"] == 1
    with pytest.raises(FileExistsError):
        evaluate(cfg, "cnn")


def test_app_missing_artifacts(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    app = str(Path(__file__).resolve().parents[1] / "app.py")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(app).run(timeout=30)
    assert not at.exception
    assert any("No trained models" in item.value for item in at.info)
    for page in ["Dataset explorer", "Image prediction", "Model comparison", "Error analysis"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
        assert len(at.info) > 0
