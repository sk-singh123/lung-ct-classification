"""Verify saved experiment consistency and source-file integrity without retraining."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from lungct.common import CLASSES, MODELS, digest
from lungct.prepare import validate_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', default='artifacts')
    args = parser.parse_args()
    root = Path(args.artifacts)
    manifest_path = root / 'data/manifest.csv'
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    validate_manifest(manifest)
    inventory = pd.read_csv(root / 'data/inventory.csv', keep_default_na=False)
    validate_manifest(inventory)
    for row in inventory.itertuples():
        if digest(row.path) != row.sha256:
            raise ValueError(f'Source file changed: {row.relative_path}')
    selection = json.loads((root / 'selection.json').read_text())
    assert digest(manifest_path) == selection['manifest_sha256']
    test = manifest[manifest.split == 'test']
    for name in MODELS:
        checksum = digest(root / 'models' / name / 'best.pt')
        assert checksum == selection['checkpoint_hashes'][name]
        folder = root / 'evaluation' / name
        saved = json.loads((folder / 'metrics.json').read_text())
        predictions = pd.read_csv(folder / 'predictions.csv', keep_default_na=False)
        assert list(predictions.path) == list(test.path)
        assert list(predictions['class']) == list(test['class'])
        assert checksum == saved['checkpoint_sha256']
        assert saved['manifest_sha256'] == selection['manifest_sha256']
        scores = predictions[[f'score_{c}' for c in CLASSES]].to_numpy()
        assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1, atol=1e-6)
        labels = np.array(CLASSES)[scores.argmax(1)]
        assert np.array_equal(labels, predictions.predicted.to_numpy())
        matrix = np.zeros((3, 3), dtype=int)
        for truth, pred in zip(predictions['class'], predictions.predicted):
            matrix[CLASSES.index(truth), CLASSES.index(pred)] += 1
        assert np.array_equal(matrix, saved['confusion_matrix'])
        assert np.isclose(matrix.trace() / matrix.sum(), saved['accuracy'])
    print(f'PASS: {len(inventory)} source hashes unchanged, disjoint known groups, three locked checkpoints, and all final predictions/metrics consistent.')


if __name__ == '__main__':
    main()
