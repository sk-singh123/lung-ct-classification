"""Read-only audit and conservative connected-component splitting."""
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import CLASSES, save_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def dhash(image):
    a = np.asarray(image.convert("L").resize((9, 8)))
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flat), 2)


def assign_splits(frame, seed=42):
    """Optimize group allocation using class/size balance only, never model outcomes."""
    groups = frame.groupby("group_id", sort=True)
    ids = list(groups.groups)
    if len(ids) < 3:
        raise ValueError("Fewer than three independent groups; no defensible three-way split.")
    counts = np.array([[sum(g["class"] == c) for c in CLASSES] for _, g in groups])
    if np.any((counts > 0).sum(0) < 3):
        raise ValueError("Each class needs at least three independent groups. Review duplicate links/metadata or acquire more cases.")
    rng = np.random.default_rng(seed)
    target = np.array([.70, .15, .15])
    best = None
    # Random group assignments followed by local moves; deterministic for a fixed seed.
    for _ in range(200):
        alloc = rng.choice(3, len(ids), p=target)
        def score(a):
            totals = np.array([counts[a == s].sum(0) for s in range(3)])
            return float(((totals / counts.sum(0) - target[:, None]) ** 2).sum() + 100 * (totals == 0).sum())
        loss = score(alloc)
        for i in rng.permutation(len(ids)):
            for s in rng.permutation(3):
                trial = alloc.copy()
                trial[i] = s
                value = score(trial)
                if value < loss:
                    alloc, loss = trial, value
        if best is None or loss < best[0]:
            best = loss, alloc.copy()
    labels = ["train", "val", "test"]
    mapping = {g: labels[int(s)] for g, s in zip(ids, best[1])}
    result = frame.copy()
    result["split"] = result.group_id.map(mapping)
    for s in labels:
        if set(result.loc[result.split == s, "class"]) != set(CLASSES):
            raise ValueError("Could not allocate all classes to all splits. Review independent group distribution.")
    validate_manifest(result)
    return result


def validate_manifest(frame):
    if frame.path.duplicated().any():
        raise ValueError("Repeated paths in manifest")
    if not set(frame["class"]).issubset(CLASSES):
        raise ValueError("Unknown class")
    for key in ["patient_id", "group_id", "pixel_sha256", "sha256"]:
        known = frame[frame[key].fillna("").astype(str) != ""]
        if (known.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Leakage across splits: {key}")


def prepare(cfg, root, patient_csv=None, provenance=None, exploratory=False):
    root = Path(root).resolve()
    out = Path(cfg["artifacts"]) / "data"
    if (out / "manifest.csv").exists():
        raise FileExistsError("Manifest already exists. Use a new artifacts directory for a new experiment.")
    if not root.is_dir():
        raise ValueError(f"Dataset folder does not exist: {root}")
    out.mkdir(parents=True, exist_ok=True)
    patient_map = {}
    if patient_csv:
        if not provenance:
            raise ValueError("Provide --patient-provenance describing verified metadata source; filename numbers are not patient IDs.")
        metadata = pd.read_csv(patient_csv, dtype=str, keep_default_na=False)
        if not {"path", "patient_id"}.issubset(metadata.columns) or metadata.path.duplicated().any():
            raise ValueError("Patient CSV needs unique relative path and patient_id columns")
        patient_map = dict(zip(metadata.path.str.replace("\\", "/", regex=False), metadata.patient_id))
    rows, unreadable, ignored = [], [], []
    types = Counter()
    metadata_keys = Counter()
    nonempty_exif = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        types[path.suffix.lower() or "<none>"] += 1
        if path.suffix.lower() not in EXTENSIONS:
            ignored.append(relative)
            continue
        candidates = {cfg["class_folders"][p.lower()] for p in path.relative_to(root).parts[:-1] if p.lower() in cfg["class_folders"]}
        if len(candidates) != 1:
            ignored.append(relative)
            continue
        try:
            with Image.open(path) as im:
                im.load()
                metadata_keys.update(im.info.keys())
                nonempty_exif += bool(im.getexif())
                if getattr(im, "n_frames", 1) != 1 or im.mode not in ("L", "RGB", "RGBA", "P"):
                    raise ValueError("Only single-frame 8-bit raster inputs are supported; export CT windows explicitly")
                gray = im.convert("L")
                width, height = im.size
                pixels = hashlib.sha256(f"{width}x{height}:".encode() + gray.tobytes()).hexdigest()
                perceptual = dhash(im)
            rows.append(dict(path=str(path), relative_path=relative, **{"class": candidates.pop()},
                             patient_id=patient_map.get(relative, ""), width=width, height=height,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(), pixel_sha256=pixels,
                             dhash=f"{perceptual:016x}"))
        except Exception as exc:
            unreadable.append({"path": relative, "error": str(exc)})
    if not rows:
        save_json(out / "audit.json", {"unreadable": unreadable, "ignored": ignored, "file_types": dict(types)})
        raise ValueError("No supported labeled images; inspect audit.json and class_folders configuration")
    df = pd.DataFrame(rows)
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(j)] = find(i)
    for field in ["patient_id", "sha256", "pixel_sha256"]:
        for key, indexes in df.groupby(field).groups.items():
            if key:
                indexes = list(indexes)
                for i in indexes[1:]:
                    union(indexes[0], i)
    near = []
    hashes = [int(h, 16) for h in df.dhash]
    for i in range(len(df)):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= cfg["near_duplicate_hamming"]:
                union(i, j)  # Over-group rather than let suspiciously similar images cross splits.
                near.append({"path_a": df.iloc[j].relative_path, "path_b": df.iloc[i].relative_path, "hamming": distance})
    pd.DataFrame(near, columns=["path_a", "path_b", "hamming"]).to_csv(out / "near_duplicates.csv", index=False)
    df["group_id"] = [f"component-{find(i)}" for i in range(len(df))]
    grouped = bool(df.patient_id.ne("").all())
    conflicts = df.groupby("pixel_sha256")["class"].nunique()
    audit = {"root": str(root), "file_types": dict(types), "class_counts": df["class"].value_counts().to_dict(),
             "metadata_key_counts": dict(metadata_keys), "nonempty_exif_images": nonempty_exif,
             "readable_images": len(df), "published_images": 1190, "difference_from_published": len(df) - 1190,
             "count_explanation": "Observed files may differ by distribution/version. Review ignored and unreadable files; cause is unverified, not inferred.",
             "unreadable": unreadable, "ignored": ignored, "byte_duplicates": int(df.sha256.duplicated().sum()),
             "pixel_duplicates": int(df.pixel_sha256.duplicated().sum()), "near_duplicate_pairs": len(near),
             "patient_ids_complete": grouped, "known_patients": int(df.loc[df.patient_id.ne(""), "patient_id"].nunique()),
             "patient_provenance": provenance, "patient_id_investigation": "Only externally verified mappings accepted. Filename enumeration and visual similarity cannot establish patient identity.",
             "protocol": "patient-grouped" if grouped else "EXPLORATORY image-level; unseen-patient performance cannot be claimed",
             "dimensions": df.groupby(["width", "height"]).size().rename("count").reset_index().to_dict("records")}
    save_json(out / "audit.json", audit)
    df.to_csv(out / "inventory.csv", index=False)
    if (conflicts > 1).any():
        raise ValueError("Identical decoded images have conflicting class labels; resolve using source metadata before splitting")
    if not grouped and not exploratory:
        raise ValueError("Audit saved. Reliable patient IDs missing. Supply verified patient CSV or explicitly pass --exploratory.")
    # Retain one canonical copy per decoded image; all originals remain in inventory.
    unique = df.drop_duplicates("pixel_sha256").copy()
    unique["protocol"] = audit["protocol"]
    split = assign_splits(unique, cfg["seed"])
    split.to_csv(out / "manifest.csv", index=False)
    # Assign excluded copies to the same component split for complete provenance.
    component_split = split.set_index("group_id").split.to_dict()
    df["split"] = df.group_id.map(component_split)
    df["included"] = ~df.pixel_sha256.duplicated()
    df.to_csv(out / "inventory.csv", index=False)
    audit["split_counts"] = split.groupby(["split", "class"]).size().unstack(fill_value=0).to_dict("index")
    audit["split_fractions"] = split.split.value_counts(normalize=True).to_dict()
    audit["split_rationale"] = "Approximate 70/15/15 optimized by class counts. Indivisible patient/duplicate components and deduplication may force deviations. No model results used. Near-duplicate links are heuristic and can over-group."
    save_json(out / "audit.json", audit)
    return split
