#!/usr/bin/env python3
"""
EcoRestore Gen — PyTorch Datasets & DataLoaders (Controlled & Realistic Protocols)
==================================================================================
Loads paired 64x64 Sentinel-2 RGB crops partitioned strictly by ROI.
All image tensors (`clear`, `cloudy`) are returned in [-1, 1] for DDPM consistency;
`mask` is returned as float32 in {0.0, 1.0} of shape (1, H, W).
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class EcoRestorePairedDataset(Dataset):
    """
    Paired dataset supporting both Fiche 08 protocols:
    - 'controlled': Real extracted cloud masks & opacities superimposed on clear tiles (exact GT).
    - 'realistic':  True multi-temporal SEN12MS-CR (cloudy, clear) pairs from disjoint dates.
    - 'hybrid_train': 85% controlled + 15% low-temporal-drift realistic pairs for robust training.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        protocol: str = "controlled",
        augment: bool = False,
        cloud_coverage_range: Tuple[float, float] = (0.0, 1.0),
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.protocol = protocol
        self.augment = augment and (split == "train")

        if protocol == "hybrid_train" and split == "train":
            ctrl = np.load(self.data_dir / "train_controlled.npz")
            with open(self.data_dir / "train_controlled_meta.json", "r", encoding="utf-8") as f:
                ctrl_meta = json.load(f)

            real = np.load(self.data_dir / "train_realistic.npz")
            with open(self.data_dir / "train_realistic_meta.json", "r", encoding="utf-8") as f:
                real_meta = json.load(f)

            # Select realistic pairs whose clear zones have low seasonal drift (<0.06 MAE)
            r_clear, r_cloudy, r_mask = real["clear"], real["cloudy"], real["mask"]
            non_cloud = (1.0 - r_mask.astype(np.float32))[:, :, :, None]
            drift = (np.abs(r_clear - r_cloudy) * non_cloud).sum(axis=(1, 2, 3)) / (
                non_cloud.sum(axis=(1, 2, 3)) * 3.0 + 1e-6
            )
            keep_real = np.where(drift < 0.065)[0][:1000]

            self.clear = np.concatenate([ctrl["clear"], r_clear[keep_real]], axis=0)
            self.cloudy = np.concatenate([ctrl["cloudy"], r_cloudy[keep_real]], axis=0)
            self.mask = np.concatenate([ctrl["mask"], r_mask[keep_real]], axis=0)
            self.metadata = ctrl_meta + [real_meta[int(i)] for i in keep_real]
        else:
            npz_path = self.data_dir / f"{split}_{protocol}.npz"
            meta_path = self.data_dir / f"{split}_{protocol}_meta.json"
            data = np.load(npz_path)
            self.clear = data["clear"]
            self.cloudy = data["cloudy"]
            self.mask = data["mask"]
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        # Filter by coverage bin if requested
        low, high = cloud_coverage_range
        if low > 0.0 or high < 1.0:
            keep = [
                i for i, m in enumerate(self.metadata)
                if (low <= m["cloud_coverage"] < high if high < 1.0 else low <= m["cloud_coverage"] <= high)
            ]
            self.clear = self.clear[keep]
            self.cloudy = self.cloudy[keep]
            self.mask = self.mask[keep]
            self.metadata = [self.metadata[i] for i in keep]

    def __len__(self) -> int:
        return len(self.clear)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        clear = self.clear[idx].copy()    # (H, W, 3) in [0, 1]
        cloudy = self.cloudy[idx].copy()  # (H, W, 3) in [0, 1]
        mask = self.mask[idx].copy()      # (H, W) in {0, 1}

        # Exact pixel-preserving D4 dihedral symmetries (rot90 + flips) for nadir satellite tiles
        if self.augment:
            k = np.random.randint(0, 4)
            if k > 0:
                clear = np.rot90(clear, k)
                cloudy = np.rot90(cloudy, k)
                mask = np.rot90(mask, k)
            if np.random.rand() < 0.5:
                clear = np.fliplr(clear)
                cloudy = np.fliplr(cloudy)
                mask = np.fliplr(mask)
            if np.random.rand() < 0.5:
                clear = np.flipud(clear)
                cloudy = np.flipud(cloudy)
                mask = np.flipud(mask)
            clear = np.ascontiguousarray(clear)
            cloudy = np.ascontiguousarray(cloudy)
            mask = np.ascontiguousarray(mask)

        # Map RGB [0, 1] -> [-1, 1] for DDPM
        clear_t = torch.from_numpy(clear).permute(2, 0, 1).float() * 2.0 - 1.0
        cloudy_t = torch.from_numpy(cloudy).permute(2, 0, 1).float() * 2.0 - 1.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        return {
            "clear": clear_t.clamp(-1.0, 1.0),
            "cloudy": cloudy_t.clamp(-1.0, 1.0),
            "mask": mask_t.clamp(0.0, 1.0),
            "cloud_coverage": float(self.metadata[idx]["cloud_coverage"]),
            "roi": self.metadata[idx]["roi"],
        }


def get_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    data_dir = config["data"]["processed_dir"]
    bs = config["training"]["batch_size"]
    nw = config["training"].get("num_workers", 0)
    pm = config["training"].get("pin_memory", True)

    train_ds = EcoRestorePairedDataset(data_dir, split="train", protocol="hybrid_train", augment=True)
    val_ds = EcoRestorePairedDataset(data_dir, split="val", protocol="controlled", augment=False)
    test_ds = EcoRestorePairedDataset(data_dir, split="test", protocol="controlled", augment=False)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pm, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pm)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pm)
    return train_loader, val_loader, test_loader
