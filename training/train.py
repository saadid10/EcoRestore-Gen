#!/usr/bin/env python3
"""
EcoRestore Gen — DDPM Training Script (Variants A, B, C)
========================================================
Trains Conditional DDPM from scratch with FP16 mixed precision, EMA,
cosine LR schedule with warmup, deterministic validation, and full GPU timing logs.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import get_dataloaders
from models.ddpm import create_diffusion, create_model


class EMA:
    """Exponential Moving Average for U-Net weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, start_step: int = 100):
        self.decay = decay
        self.start_step = start_step
        self.step = 0
        self.shadow = {k: p.data.clone() for k, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    def update(self, model: torch.nn.Module):
        self.step += 1
        params = [p.data for k, p in model.named_parameters() if p.requires_grad and k in self.shadow]
        shadows = [self.shadow[k] for k, p in model.named_parameters() if p.requires_grad and k in self.shadow]
        if self.step < self.start_step:
            torch._foreach_copy_(shadows, params)
            return
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        torch._foreach_mul_(shadows, d)
        torch._foreach_add_(shadows, params, alpha=1.0 - d)

    def apply_shadow(self, model: torch.nn.Module):
        self.backup = {}
        for k, p in model.named_parameters():
            if p.requires_grad and k in self.shadow:
                self.backup[k] = p.data.clone()
                p.data.copy_(self.shadow[k])

    def restore(self, model: torch.nn.Module):
        for k, p in model.named_parameters():
            if p.requires_grad and k in self.backup:
                p.data.copy_(self.backup[k])
        self.backup = {}

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "start_step": self.start_step,
            "step": self.step,
            "shadow": {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict):
        self.decay = state["decay"]
        self.start_step = state["start_step"]
        self.step = state["step"]
        self.shadow = state["shadow"]


class Trainer:
    def __init__(self, config: dict, variant: str = "A"):
        self.config = copy.deepcopy(config)
        self.variant = variant
        use_cuda = (self.config["hardware"]["device"] == "cuda") and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.amp_enabled = bool(self.config["training"]["mixed_precision"] and use_cuda)

        self._setup_variant()
        self.model = create_model(self.config).to(self.device)
        self.diffusion = create_diffusion(self.config, self.model)
        self.ema = EMA(
            self.model,
            decay=float(self.config["training"]["ema_rate"]),
            start_step=int(self.config["training"]["ema_start_step"]),
        )

        total_params = sum(p.numel() for p in self.model.parameters())
        print(
            f"[Variant {self.variant}] Device={self.device} | Params={total_params/1e6:.2f}M | "
            f"mask_cond={self.config['model']['condition_on_mask']} | pres_loss={self.use_preservation_loss}"
        )

        # Windows DataLoader safety: num_workers=0 avoids spawn overhead on fast in-memory datasets
        if sys.platform.startswith("win"):
            self.config["training"]["num_workers"] = 0

        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(self.config)
        print(f"Train samples={len(self.train_loader.dataset)} ({len(self.train_loader)} batches/epoch) | Val={len(self.val_loader.dataset)}")

        tr_cfg = self.config["training"]
        base_lr = float(tr_cfg["learning_rate"])
        min_lr = float(tr_cfg["min_lr"])
        warmup = int(tr_cfg["warmup_steps"])
        total_steps = int(tr_cfg["total_steps"])

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=base_lr,
            weight_decay=float(tr_cfg["weight_decay"]),
            betas=(float(tr_cfg["beta1"]), float(tr_cfg["beta2"])),
            eps=float(tr_cfg["eps"]),
        )

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return max(1e-2, step / max(1, warmup))
            prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.checkpoint_dir = Path(tr_cfg["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(self.config["logging"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.history = {"variant": self.variant, "params_millions": round(total_params / 1e6, 3), "train": [], "val": []}

        if tr_cfg.get("resume_from"):
            self.load_checkpoint(tr_cfg["resume_from"])

    def _setup_variant(self):
        m = self.config["model"]
        if self.variant == "A":
            m["condition_on_mask"] = False
            m["condition_on_image"] = True
            self.use_preservation_loss = False
            self.preservation_weight = 0.0
        elif self.variant == "B":
            m["condition_on_mask"] = True
            m["condition_on_image"] = True
            self.use_preservation_loss = False
            self.preservation_weight = 0.0
        elif self.variant == "C":
            m["condition_on_mask"] = True
            m["condition_on_image"] = True
            self.use_preservation_loss = True
            self.preservation_weight = float(m.get("preservation_loss_weight", 2.0))
        else:
            raise ValueError(f"Unknown variant: {self.variant}")

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.model.train()
        clear = batch["clear"].to(self.device, non_blocking=True)
        cloudy = batch["cloudy"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True)

        t = torch.randint(0, self.diffusion.num_timesteps, (clear.shape[0],), device=self.device)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=self.amp_enabled):
            losses = self.diffusion.training_losses(
                clear,
                t,
                cloud_mask=mask if self.config["model"]["condition_on_mask"] else None,
                cloudy_image=cloudy,
                preservation_weight=self.preservation_weight,
                use_preservation_loss=self.use_preservation_loss,
            )
            loss = losses["total"].mean()

        self.scaler.scale(loss).backward()
        if self.config["training"]["gradient_clip"] > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config["training"]["gradient_clip"]))

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.ema.update(self.model)

        out = {k: float(v.mean().item()) for k, v in losses.items()}
        out["lr"] = float(self.scheduler.get_last_lr()[0])
        return out

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Deterministic validation over fixed timesteps [100, 300, 500, 700, 900]."""
        self.model.eval()
        self.ema.apply_shadow(self.model)

        fixed_ts = [100, 300, 500, 700, 900]
        diff_losses, total_losses = [], []

        rng_state = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        torch.manual_seed(999)

        for batch in self.val_loader:
            clear = batch["clear"].to(self.device)
            cloudy = batch["cloudy"].to(self.device)
            mask = batch["mask"].to(self.device)
            bs = clear.shape[0]
            for t_val in fixed_ts:
                t = torch.full((bs,), t_val, device=self.device, dtype=torch.long)
                with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                    losses = self.diffusion.training_losses(
                        clear,
                        t,
                        cloud_mask=mask if self.config["model"]["condition_on_mask"] else None,
                        cloudy_image=cloudy,
                        preservation_weight=self.preservation_weight,
                        use_preservation_loss=self.use_preservation_loss,
                    )
                    diff_losses.append(float(losses["diffusion"].mean().item()))
                    total_losses.append(float(losses["total"].mean().item()))

        torch.set_rng_state(rng_state)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)

        self.ema.restore(self.model)
        return {
            "val_diff_loss": float(np.mean(diff_losses)),
            "val_total_loss": float(np.mean(total_losses)),
        }

    def save_checkpoint(self, is_best: bool = False):
        ckpt = {
            "step": self.step,
            "epoch": self.epoch,
            "variant": self.variant,
            "config": self.config,
            "best_val_loss": self.best_val_loss,
            "model_state": self.model.state_dict(),
            "ema_state": self.ema.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
        }
        torch.save(ckpt, self.checkpoint_dir / f"variant_{self.variant}_latest.pth")
        if is_best:
            torch.save(ckpt, self.checkpoint_dir / f"variant_{self.variant}_best.pth")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.ema.load_state_dict(ckpt["ema_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt["epoch"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed Variant {self.variant} from step {self.step}")

    def train(self):
        total_steps = int(self.config["training"]["total_steps"])
        log_int = int(self.config["training"]["log_interval"])
        eval_int = int(self.config["training"]["eval_interval"])

        t0 = time.time()
        running = {}

        while self.step < total_steps:
            self.epoch += 1
            for batch in self.train_loader:
                metrics = self.train_step(batch)
                self.step += 1

                for k, v in metrics.items():
                    running[k] = running.get(k, 0.0) + v

                if self.step % log_int == 0:
                    avg = {k: v / log_int for k, v in running.items()}
                    elapsed = time.time() - t0
                    it_s = self.step / max(elapsed, 1e-3)
                    eta_m = (total_steps - self.step) / max(it_s, 1e-3) / 60.0
                    pres_str = f" | pres={avg['preservation']:.4f}" if "preservation" in avg else ""
                    print(
                        f"[{self.variant}] step {self.step:5d}/{total_steps} | "
                        f"diff={avg['diffusion']:.4f}{pres_str} | lr={avg['lr']:.2e} | "
                        f"{it_s:.1f} it/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                    self.history["train"].append({"step": self.step, "elapsed_sec": round(elapsed, 1), **avg})
                    running = {}

                if self.step % eval_int == 0 or self.step == total_steps:
                    val_m = self.validate()
                    elapsed = time.time() - t0
                    # Track best by diffusion MSE for fair comparison across steps
                    score = val_m["val_total_loss"]
                    is_best = score < self.best_val_loss
                    if is_best:
                        self.best_val_loss = score
                    self.save_checkpoint(is_best=is_best)
                    self.history["val"].append({"step": self.step, "elapsed_sec": round(elapsed, 1), **val_m})
                    print(
                        f"  --> [VAL {self.variant}] step {self.step} | val_diff={val_m['val_diff_loss']:.4f} | "
                        f"val_total={val_m['val_total_loss']:.4f} {'(BEST)' if is_best else ''}",
                        flush=True,
                    )

                if self.step >= total_steps:
                    break

        total_sec = time.time() - t0
        self.history["total_gpu_seconds"] = round(total_sec, 2)
        self.history["total_gpu_minutes"] = round(total_sec / 60.0, 2)
        hist_path = self.log_dir / f"train_history_variant_{self.variant}.json"
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        print(f"[Variant {self.variant}] Training complete in {total_sec/60.0:.2f} min! Saved history to {hist_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--variant", type=str, choices=["A", "B", "C"], required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.steps is not None:
        config["training"]["total_steps"] = args.steps
    if args.resume:
        config["training"]["resume_from"] = args.resume

    seed = int(config["hardware"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    trainer = Trainer(config, variant=args.variant)
    trainer.train()


if __name__ == "__main__":
    main()
