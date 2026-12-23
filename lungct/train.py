import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .common import CLASSES, MODELS, device, digest, save_json, seed_everything
from .data import CTDataset
from .models import build_model
from .prepare import validate_manifest


def train(cfg, name, pretrained=True):
    seed_everything(cfg["seed"])
    dev = device()
    root = Path(cfg["artifacts"])
    manifest = root / "data/manifest.csv"
    df = pd.read_csv(manifest, keep_default_na=False)
    validate_manifest(df)
    out = root / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists():
        raise FileExistsError("Checkpoint exists; use a new artifacts directory to avoid overwriting an experiment")
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive")
    loaders = {}
    for split in ["train", "val"]:
        part = df[df.split == split]
        if set(part["class"]) != set(CLASSES):
            raise ValueError(f"All classes must be represented in {split}")
        loaders[split] = DataLoader(CTDataset(part, cfg["image_size"], split == "train"),
            batch_size=cfg["batch_size"], shuffle=split == "train", num_workers=cfg["workers"],
            pin_memory=dev.type == "cuda", generator=torch.Generator().manual_seed(cfg["seed"]))
    counts = df[df.split == "train"]["class"].value_counts().reindex(CLASSES).to_numpy()
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=dev)
    model = build_model(name, pretrained).to(dev)
    head = model.fc if name == "resnet18" else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg["learning_rate"] * (cfg["backbone_lr_factor"] if name != "cnn" else 1)},
        {"params": head.parameters(), "lr": cfg["learning_rate"]}], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=.5)
    amp = bool(cfg["amp"] and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    history, best, stale = [], -1., 0
    started = time.perf_counter()
    save_json(out / "config.json", cfg)
    for epoch in range(cfg["epochs"]):
        record = {"epoch": epoch + 1, "learning_rate": optimizer.param_groups[-1]["lr"]}
        for split, loader in loaders.items():
            model.train(split == "train")
            truths, preds, losses = [], [], []
            for x, y in loader:
                x, y = x.to(dev), y.to(dev)
                # BatchNorm needs more than one value/channel at tiny smoke-test resolutions.
                # Keep the final slice; use accumulated running statistics only for singleton batches.
                if split == "train":
                    for module in model.modules():
                        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                            module.train(len(y) > 1)
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(split == "train"), torch.autocast(dev.type, enabled=amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                if split == "train":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                truths.extend(y.cpu().tolist())
                preds.extend(logits.detach().argmax(1).cpu().tolist())
                losses.append((float(loss.detach()), len(y)))
            record[f"{split}_loss"] = sum(v*n for v, n in losses) / sum(n for _, n in losses)
            record[f"{split}_macro_f1"] = float(f1_score(truths, preds, labels=[0, 1, 2], average="macro", zero_division=0))
        history.append(record)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        score = record["val_macro_f1"]
        scheduler.step(score)
        if score > best:
            best, stale = score, 0
            torch.save({"state_dict": model.state_dict(), "model": name, "classes": CLASSES, "config": cfg,
                        "manifest_sha256": digest(manifest), "best_val_macro_f1": best, "epoch": epoch + 1,
                        "pretrained": pretrained and name != "cnn", "protocol": str(df.protocol.iloc[0])}, out / "best.pt")
        else:
            stale += 1
        print(f"{name} epoch {epoch+1}: validation macro F1={score:.4f}", flush=True)
        if stale >= cfg["patience"]:
            break
    if dev.type == "cuda":
        torch.cuda.synchronize()
    summary = {"model": name, "best_val_macro_f1": best, "training_seconds": time.perf_counter()-started,
               "parameters": sum(p.numel() for p in model.parameters()), "checkpoint_bytes": (out / "best.pt").stat().st_size,
               "manifest_sha256": digest(manifest), "protocol": str(df.protocol.iloc[0]), "device": str(dev),
               "hardware": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU", "torch": str(torch.__version__)}
    save_json(out / "summary.json", summary)
    save_json(out / "class_mapping.json", {c: i for i, c in enumerate(CLASSES)})
    del model, optimizer
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def select(cfg):
    import json
    root = Path(cfg["artifacts"])
    records = [json.loads((root / "models" / m / "summary.json").read_text()) for m in MODELS]
    if len({r["manifest_sha256"] for r in records}) != 1:
        raise ValueError("Models were trained with different manifests")
    winner = sorted(records, key=lambda r: (-r["best_val_macro_f1"], r["parameters"]))[0]
    selection = {"preferred_model": winner["model"], "rule": "Highest validation macro F1; exact ties resolved by smaller parameter count. No test metrics used.",
                 "manifest_sha256": winner["manifest_sha256"], "validation_results": records,
                 "checkpoint_hashes": {m: digest(root / "models" / m / "best.pt") for m in MODELS}}
    path = root / "selection.json"
    if path.exists():
        raise FileExistsError("Selection already locked")
    save_json(path, selection)
    return selection
