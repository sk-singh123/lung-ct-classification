import numpy as np
import pytest
from PIL import Image

from lungct.common import config
from lungct.prepare import dhash, prepare


def test_nonidentical_near_duplicates_linked(tmp_path):
    root = tmp_path / "source"
    rng = np.random.default_rng(17)
    for label in ["normal", "benign", "malignant"]:
        folder = root / label
        folder.mkdir(parents=True)
        for i in range(10):
            array = rng.integers(20, 200, (40, 40), dtype=np.uint8)
            Image.fromarray(array).save(folder / f"{i}.png")
    original = np.array(Image.open(root / "normal/0.png"))
    brighter = original + 10
    assert dhash(Image.fromarray(original)) == dhash(Image.fromarray(brighter))
    Image.fromarray(brighter).save(root / "normal/brighter.png")
    cfg = config()
    cfg["artifacts"] = str(tmp_path / "out")
    frame = prepare(cfg, root, exploratory=True)
    pair = frame[frame.relative_path.isin(["normal/0.png", "normal/brighter.png"])]
    assert len(pair) == 2
    assert pair.pixel_sha256.nunique() == 2
    assert pair.group_id.nunique() == pair.split.nunique() == 1


def test_conflicting_exact_labels_blocked(tmp_path):
    root = tmp_path / "source"
    for label in ["normal", "benign"]:
        (root / label).mkdir(parents=True)
        Image.fromarray(np.arange(1600, dtype=np.uint8).reshape(40, 40)).save(root / label / "same.png")
    cfg = config()
    cfg["artifacts"] = str(tmp_path / "out")
    with pytest.raises(ValueError, match="conflicting class labels"):
        prepare(cfg, root, exploratory=True)
