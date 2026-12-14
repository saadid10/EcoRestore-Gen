#!/usr/bin/env python3
"""
EcoRestore Gen — Frozen Downstream EuroSAT Classifier Training (3 Seeds)
========================================================================
Trains a ResNet-18 land-cover classifier on EuroSAT (Sentinel-2, 64x64, 10 classes)
across 3 independent random seeds (42, 123, 456) per the common evaluation protocol:
"le modèle applicatif est entraîné avec au moins 3 graines par condition ; rapporter moyenne ± écart-type."

Preloads the compact 64x64 dataset (331 MB) into RAM once to avoid Windows NTFS
per-epoch small-file I/O overhead. Strictly used ONLY for evaluation (frozen).
"""

import argparse
import json
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models

ssl._create_default_https_context = ssl._create_unverified_context

EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class InMemoryEuroSAT(Dataset):
    def __init__(self, images_u8: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images_u8  # (N, 64, 64, 3) uint8
        self.labels = labels     # (N,) int64
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :]
            if np.random.rand() < 0.5:
                img = img[::-1, :, :]
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k)
            img = np.ascontiguousarray(img)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN) / STD
        return x, int(self.labels[idx])


def load_eurosat_in_memory(data_dir: str, val_ratio: float = 0.2, split_seed: int = 2026) -> Tuple[InMemoryEuroSAT, InMemoryEuroSAT]:
    t0 = time.time()
    base = datasets.EuroSAT(root=data_dir, download=True)
    samples = base.samples  # list of (path, class_idx)

    def _read_one(item):
        p, lbl = item
        im = Image.open(p).convert("RGB")
        if im.size != (64, 64):
            im = im.resize((64, 64))
        return np.asarray(im, dtype=np.uint8), lbl

    with ThreadPoolExecutor(max_workers=16) as ex:
        loaded = list(ex.map(_read_one, samples))

    imgs = np.stack([x[0] for x in loaded], axis=0)
    lbls = np.array([x[1] for x in loaded], dtype=np.int64)
    print(f"Preloaded {len(imgs)} EuroSAT tiles into RAM in {time.time()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(imgs))
    n_val = int(len(imgs) * val_ratio)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    return (
        InMemoryEuroSAT(imgs[tr_idx], lbls[tr_idx], augment=True),
        InMemoryEuroSAT(imgs[va_idx], lbls[va_idx], augment=False),
    )


def build_eurosat_resnet18(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def evaluate_classifier(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float((y_pred == y_true).mean() * 100.0)
    f1s = []
    for c in range(10):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        f1s.append((2 * tp) / max(1, 2 * tp + fp + fn))
    return acc, float(np.mean(f1s) * 100.0)


def train_single_seed(
    seed: int,
    train_ds: InMemoryEuroSAT,
    val_ds: InMemoryEuroSAT,
    out_path: Path,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = build_eurosat_resnet18(num_classes=10, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_acc, best_f1 = 0.0, 0.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        acc, f1 = evaluate_classifier(model, val_loader, device)
        if acc > best_acc:
            best_acc, best_f1 = acc, f1
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)
        if ep in (1, epochs // 2, epochs):
            print(f"  [EuroSAT seed={seed}] Epoch {ep:2d}/{epochs} | val_acc={acc:.2f}% | val_macroF1={f1:.2f}%", flush=True)

    elapsed = time.time() - t0
    print(f"  --> Saved {out_path.name}: best_acc={best_acc:.2f}%, macroF1={best_f1:.2f}% ({elapsed:.1f}s)", flush=True)
    return {"seed": seed, "val_acc": round(best_acc, 3), "val_macro_f1": round(best_f1, 3), "seconds": round(elapsed, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data/eurosat")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    train_ds, val_ds = load_eurosat_in_memory(args.data_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    results = [
        train_single_seed(s, train_ds, val_ds, ckpt_dir / f"eurosat_seed{s}.pth", epochs=args.epochs, batch_size=args.batch_size)
        for s in args.seeds
    ]

    accs = [r["val_acc"] for r in results]
    f1s = [r["val_macro_f1"] for r in results]
    summary = {
        "classes": EUROSAT_CLASSES,
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "per_seed": results,
        "val_acc_mean": round(float(np.mean(accs)), 2),
        "val_acc_std": round(float(np.std(accs)), 2),
        "val_macro_f1_mean": round(float(np.mean(f1s)), 2),
        "val_macro_f1_std": round(float(np.std(f1s)), 2),
    }

    out_json = Path("./results/evaluation/eurosat_classifier_metrics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\nEuroSAT 3-Seed Summary: Acc = {summary['val_acc_mean']:.2f}% ± {summary['val_acc_std']:.2f}% | "
        f"Macro-F1 = {summary['val_macro_f1_mean']:.2f}% ± {summary['val_macro_f1_std']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
