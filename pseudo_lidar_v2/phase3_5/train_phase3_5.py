#!/usr/bin/env python3
"""Phase 3.5 unified screening trainer on Kvasir fixed 800/200 split (seed=0, bs=8).

Supports controlled ablation of all Phase 3.5 improvements on top of Phase 2 Proposed 12ch:
  - Arch : ssg | ssg_fp1skip | msg_fp1skip
  - Loss : ce_dice | ce_per_image_dice | softw_ce_per_image_dice | unweighted_ce_per_image_dice | ce_tversky
  - EMA  : optional exponential moving average of model weights (--use-ema --ema-decay 0.995)
  - Aug  : none | v1 (Phase 2 Z-rot/flip/scale/jitter) | v2 (+Pitch/Yaw +Z-ratio +label-consistent Random Point Dropout)
  - Pool : uniform_random | jittered_grid (stochastic 2D stratified grid resampling from dense pool with pixel_xy)
  - Eval : canonical K=1, Dihedral K=8 (th=0.50 & diagnostic optimal threshold on val) for Final & EMA weights
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
P35_ROOT = V2_ROOT / "phase3_5"
sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))

import models_v2
import step1_priority_s_eval as pri_s

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.runner_common import DEFAULT_SPLIT_CSV, atomic_torch_save, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--pool-dataset", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--arch", choices=("ssg", "ssg_fp1skip", "msg_fp1skip"), default="ssg_fp1skip")
    p.add_argument(
        "--loss",
        choices=(
            "ce_dice",
            "ce_per_image_dice",
            "softw_ce_per_image_dice",
            "unweighted_ce_per_image_dice",
            "ce_tversky",
        ),
        default="softw_ce_per_image_dice",
    )
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--tversky-alpha", type=float, default=0.6, help="FP penalty weight in Tversky (alpha>0.5 boosts precision)")
    p.add_argument("--tversky-beta", type=float, default=0.4, help="FN penalty weight in Tversky")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--augment", choices=("none", "v1", "v2"), default="v1")
    p.add_argument("--resampling-mode", choices=("uniform_random", "jittered_grid"), default="uniform_random")
    p.add_argument("--has-xyz-copy", type=int, choices=(0, 1), default=1, help="1 if ch 6..8 duplicate ch 0..2 (12ch layout), 0 otherwise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=5, help="Run validation every N epochs (always runs final 5 epochs)")
    return p.parse_args()


def load_fixed_split_dataset(npz_path: Path):
    with DEFAULT_SPLIT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected_ids = np.array([r["sample_id"] for r in rows], dtype=str)
    expected_splits = np.array([r["split"] for r in rows], dtype=str)

    with np.load(npz_path) as z:
        sample_ids = z["sample_ids"].astype(str)
        splits = z["split"].astype(str)
        features = np.asarray(z["features_e"], dtype=np.float32)
        labels = np.asarray(z["point_labels"], dtype=np.int64)
        pixel_xy = np.asarray(z["pixel_xy"], dtype=np.int32)

    if not np.array_equal(sample_ids, expected_ids) or not np.array_equal(splits, expected_splits):
        raise ValueError("Dataset sample_ids or splits do not match canonical split CSV.")
    return features, labels, sample_ids, splits, pixel_xy


class PoolResamplingDataset(Dataset):
    """Per-epoch resampling (uniform_random or jittered_grid) from a dense valid-FOV pool."""

    def __init__(
        self,
        pool_features: np.ndarray,
        pool_labels: np.ndarray,
        pool_pixel_xy: np.ndarray | None,
        num_points: int,
        base_seed: int,
        mode: str = "uniform_random",
    ):
        self.pool_features = pool_features  # (N_train, M, C)
        self.pool_labels = pool_labels      # (N_train, M)
        self.pool_pixel_xy = pool_pixel_xy  # (N_train, M, 2) int16/int32 or None
        self.num_points = num_points
        self.base_seed = base_seed
        self.mode = mode
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.pool_features.shape[0]

    def _sample_jittered_grid(self, xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Stochastic 2D stratified grid sampling with random grid offset each epoch."""
        m = len(xy)
        n_pts = self.num_points
        if m <= n_pts:
            return rng.choice(m, size=n_pts, replace=True)

        x = xy[:, 0].astype(np.float32)
        y = xy[:, 1].astype(np.float32)
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        span_x = max(xmax - xmin, 1.0)
        span_y = max(ymax - ymin, 1.0)

        # Target ~32x32 = 1024 grid cells scaled by aspect ratio, with random shift in [0, 1) cell
        aspect = span_x / span_y
        ny = max(8, int(round(np.sqrt(n_pts / max(aspect, 0.25)))))
        nx = max(8, int(round(ny * aspect)))
        # Slightly oversample cells so non-empty cells inside circular endoscope FOV ~ 900-1100
        nx = int(round(nx * 1.15))
        ny = int(round(ny * 1.15))

        off_x = rng.uniform(0.0, 1.0)
        off_y = rng.uniform(0.0, 1.0)
        gx = np.floor(((x - xmin) / span_x) * nx + off_x).astype(np.int32)
        gy = np.floor(((y - ymin) / span_y) * ny + off_y).astype(np.int32)
        cell_id = gy * (nx + 2) + gx

        # Vectorized random pick of 1 point per non-empty cell:
        # Shuffle indices first, then keep first occurrence of each unique cell_id
        perm = rng.permutation(m)
        shuf_cells = cell_id[perm]
        _, first_pos = np.unique(shuf_cells, return_index=True)
        chosen = perm[first_pos]

        if len(chosen) >= n_pts:
            return rng.choice(chosen, size=n_pts, replace=False)

        # Top up remaining points uniformly from unselected pool points
        mask = np.ones(m, dtype=bool)
        mask[chosen] = False
        rem_idx = np.flatnonzero(mask)
        need = n_pts - len(chosen)
        extra = rng.choice(rem_idx, size=need, replace=len(rem_idx) < need)
        return np.concatenate([chosen, extra], axis=0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 10007 + idx)
        pool_size = self.pool_features.shape[1]
        if self.mode == "jittered_grid" and self.pool_pixel_xy is not None:
            sel = self._sample_jittered_grid(self.pool_pixel_xy[idx], rng)
        else:
            sel = rng.choice(pool_size, size=self.num_points, replace=pool_size < self.num_points)
        feat = self.pool_features[idx, sel].astype(np.float32)
        lbl = self.pool_labels[idx, sel].astype(np.int64)
        return torch.from_numpy(feat), torch.from_numpy(lbl)


def apply_3d_augmentation(
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    mode: str,
    has_xyz_copy: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "none":
        return batch_x, batch_y

    x = batch_x.clone()
    y = batch_y.clone()
    bsz, npts, _ = x.shape
    device = x.device
    vec_starts = (0, 3, 6) if has_xyz_copy else (0, 3)

    # 1) Full Z-axis roll rotation (0..360 deg)
    angles = torch.rand(bsz, device=device) * (2.0 * np.pi)
    cos_a = torch.cos(angles).view(bsz, 1)
    sin_a = torch.sin(angles).view(bsz, 1)
    for st in vec_starts:
        px = x[:, :, st]
        py = x[:, :, st + 1]
        x[:, :, st] = px * cos_a - py * sin_a
        x[:, :, st + 1] = px * sin_a + py * cos_a

    # 2) Random X and Y flips
    flip_x = torch.randint(0, 2, (bsz, 1), device=device, dtype=x.dtype) * 2.0 - 1.0
    flip_y = torch.randint(0, 2, (bsz, 1), device=device, dtype=x.dtype) * 2.0 - 1.0
    for st in vec_starts:
        x[:, :, st] = x[:, :, st] * flip_x
        x[:, :, st + 1] = x[:, :, st + 1] * flip_y

    if mode == "v2":
        # 3a) Small endoscope Pitch (X-rot) & Yaw (Y-rot) in [-12 deg, +12 deg] with coupled normal rotation
        max_rad = float(np.deg2rad(12.0))
        rx_a = torch.empty(bsz, device=device).uniform_(-max_rad, max_rad)
        ry_a = torch.empty(bsz, device=device).uniform_(-max_rad, max_rad)
        cx, sx = torch.cos(rx_a), torch.sin(rx_a)
        cy, sy = torch.cos(ry_a), torch.sin(ry_a)
        # Build R = Ry @ Rx of shape (B, 3, 3)
        zero = torch.zeros_like(cx)
        one = torch.ones_like(cx)
        Rx = torch.stack([
            torch.stack([one, zero, zero], dim=-1),
            torch.stack([zero, cx, -sx], dim=-1),
            torch.stack([zero, sx, cx], dim=-1),
        ], dim=-2)
        Ry = torch.stack([
            torch.stack([cy, zero, sy], dim=-1),
            torch.stack([zero, one, zero], dim=-1),
            torch.stack([-sy, zero, cy], dim=-1),
        ], dim=-2)
        R = torch.bmm(Ry, Rx)  # (B, 3, 3)
        # Apply to XYZ and normals
        x[:, :, 0:3] = torch.bmm(x[:, :, 0:3], R.transpose(1, 2))
        nrm = torch.bmm(x[:, :, 3:6], R.transpose(1, 2))

        # 3b) Depth-ratio Z-axis anisotropic scale perturbation in [0.85, 1.15] + physically exact normal update
        sz = torch.empty((bsz, 1), device=device).uniform_(0.85, 1.15)
        x[:, :, 2] = x[:, :, 2] * sz
        # Under (x, y, z) -> (x, y, sz*z), surface normal transforms as (nx, ny, nz / sz) normalized
        nrm[:, :, 2] = nrm[:, :, 2] / sz
        nrm = F.normalize(nrm, dim=-1, eps=1e-6)
        x[:, :, 3:6] = nrm

    # 4) Isotropic scale + micro jitter on XYZ
    scale = torch.empty((bsz, 1, 1), device=device).uniform_(0.92, 1.08)
    jitter = torch.clamp(torch.randn((bsz, npts, 3), device=device) * 0.005, -0.02, 0.02)
    xyz_aug = x[:, :, 0:3] * scale + jitter
    x[:, :, 0:3] = xyz_aug
    if has_xyz_copy:
        x[:, :, 6:9] = xyz_aug

    if mode == "v2":
        # 5) Label-consistent Random Input Dropout (Qi et al. 2017): up to 25% points replaced by surviving points
        for b in range(bsz):
            drop_ratio = float(torch.empty(1, device=device).uniform_(0.0, 0.25).item())
            n_drop = int(npts * drop_ratio)
            if n_drop > 0:
                perm = torch.randperm(npts, device=device)
                drop_idx = perm[:n_drop]
                keep_idx = perm[n_drop:]
                repl_idx = keep_idx[torch.randint(0, len(keep_idx), (n_drop,), device=device)]
                x[b, drop_idx] = x[b, repl_idx]
                y[b, drop_idx] = y[b, repl_idx]

    return x, y


def compute_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    full_class_weights: torch.Tensor,
    sqrt_class_weights: torch.Tensor,
    loss_type: str,
    dice_weight: float,
    tversky_alpha: float = 0.6,
    tversky_beta: float = 0.4,
) -> torch.Tensor:
    polyp_prob = torch.exp(log_probs[:, :, 1])  # (B, N)
    polyp_gt = (targets == 1).float()           # (B, N)

    if loss_type == "ce_dice":
        nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1), weight=full_class_weights)
        inter = (polyp_prob * polyp_gt).sum()
        denom = polyp_prob.sum() + polyp_gt.sum()
        dice_loss = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        return (1.0 - dice_weight) * nll + dice_weight * dice_loss

    # Per-image soft Dice (mean over images in batch, smooth=1.0 prevents div0 on empty-polyp draws)
    inter_img = (polyp_prob * polyp_gt).sum(dim=1)
    p_sum_img = polyp_prob.sum(dim=1)
    g_sum_img = polyp_gt.sum(dim=1)
    per_img_dice = 1.0 - (2.0 * inter_img + 1.0) / (p_sum_img + g_sum_img + 1.0)
    per_img_dice_loss = per_img_dice.mean()

    if loss_type == "ce_per_image_dice":
        nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1), weight=full_class_weights)
        return (1.0 - dice_weight) * nll + dice_weight * per_img_dice_loss

    if loss_type == "softw_ce_per_image_dice":
        nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1), weight=sqrt_class_weights)
        return (1.0 - dice_weight) * nll + dice_weight * per_img_dice_loss

    if loss_type == "unweighted_ce_per_image_dice":
        nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1))
        return (1.0 - dice_weight) * nll + dice_weight * per_img_dice_loss

    if loss_type == "ce_tversky":
        nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1), weight=sqrt_class_weights)
        fp_img = (polyp_prob * (1.0 - polyp_gt)).sum(dim=1)
        fn_img = ((1.0 - polyp_prob) * polyp_gt).sum(dim=1)
        tversky = (inter_img + 1.0) / (inter_img + tversky_alpha * fp_img + tversky_beta * fn_img + 1.0)
        return (1.0 - dice_weight) * nll + dice_weight * (1.0 - tversky.mean())

    raise ValueError(f"Unknown loss_type: {loss_type}")


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            if b_ema.is_floating_point():
                b_ema.data.mul_(decay).add_(b.data, alpha=1.0 - decay)
            else:
                b_ema.copy_(b)


def predict_k1(model: nn.Module, feats: np.ndarray, device: torch.device, seed: int = 0) -> np.ndarray:
    model.eval()
    seed_everything(seed)
    t = torch.from_numpy(feats)
    out = []
    with torch.no_grad():
        for st in range(0, len(feats), 8):
            bx = t[st:st + 8].to(device).transpose(2, 1).contiguous()
            lp, _ = model(bx)
            out.append(torch.exp(lp[:, :, 1]).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def transform_pc_general(clouds: np.ndarray, angle_rad: float, flip_x: bool, has_xyz_copy: bool) -> np.ndarray:
    out = clouds.copy()
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    starts = (0, 3, 6) if has_xyz_copy else (0, 3)
    for st in starts:
        px = out[..., st]
        py = out[..., st + 1]
        rx = px * c - py * s
        ry = px * s + py * c
        if flip_x:
            rx = -rx
        out[..., st] = rx
        out[..., st + 1] = ry
    return out


def predict_dihedral_k8(
    model: nn.Module,
    feats: np.ndarray,
    device: torch.device,
    has_xyz_copy: bool,
    seed: int = 0,
) -> np.ndarray:
    model.eval()
    transforms = [
        (0.0, False), (0.5 * np.pi, False), (np.pi, False), (1.5 * np.pi, False),
        (0.0, True),  (0.5 * np.pi, True),  (np.pi, True),  (1.5 * np.pi, True),
    ]
    prob_sum = np.zeros((len(feats), feats.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for t_idx, (ang, fx) in enumerate(transforms):
            seed_everything(seed + t_idx * 101)
            tf = transform_pc_general(feats, ang, fx, has_xyz_copy)
            t = torch.from_numpy(tf)
            preds = []
            for st in range(0, len(feats), 8):
                bx = t[st:st + 8].to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                preds.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            prob_sum += np.concatenate(preds, axis=0)
    return (prob_sum / 8.0).astype(np.float32)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    if summary_path.is_file():
        print(f"[{args.name}] Already completed ({summary_path}), skipping.", flush=True)
        return

    seed_everything(args.seed)
    device = torch.device("cuda")
    has_xyz_copy = bool(args.has_xyz_copy)

    features, labels, sample_ids, splits, pixel_xy = load_fixed_split_dataset(args.dataset)
    in_ch = int(features.shape[2])
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "validation")

    val_feats = features[val_idx]
    val_labels = labels[val_idx]

    # Compute train-only class weights
    if args.pool_dataset is not None:
        with np.load(args.pool_dataset) as pz:
            feat_key = "train_pool_features" if "train_pool_features" in pz else "features_e"
            lbl_key = "train_pool_labels" if "train_pool_labels" in pz else "point_labels"
            px_key = "train_pool_pixel_xy" if "train_pool_pixel_xy" in pz else ("pixel_xy" if "pixel_xy" in pz else None)
            pool_feats = np.asarray(pz[feat_key])
            pool_labels = np.asarray(pz[lbl_key])
            pool_px = np.asarray(pz[px_key]) if px_key is not None else None
        train_ds: Dataset = PoolResamplingDataset(
            pool_feats, pool_labels, pool_px, 1024, args.seed, mode=args.resampling_mode
        )
        counts = np.bincount(pool_labels.ravel(), minlength=2).astype(np.float64)
    else:
        train_ds = TensorDataset(torch.from_numpy(features[train_idx]), torch.from_numpy(labels[train_idx]))
        counts = np.bincount(labels[train_idx].ravel(), minlength=2).astype(np.float64)

    w_raw = 1.0 / np.maximum(counts, 1.0)
    w_full = (w_raw / w_raw.sum()) * 2.0
    w_sqrt = np.sqrt(w_full)
    w_sqrt = (w_sqrt / w_sqrt.sum()) * 2.0
    full_cw = torch.tensor(w_full, dtype=torch.float32, device=device)
    sqrt_cw = torch.tensor(w_sqrt, dtype=torch.float32, device=device)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen, num_workers=0
    )

    model = models_v2.build_model(args.arch, input_channels=in_ch, num_classes=2, input_points=1024).to(device)
    ema_model = copy.deepcopy(model).to(device) if args.use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.name}] arch={args.arch} in_ch={in_ch} params={n_params:,} loss={args.loss} "
        f"ep={args.epochs} ema={args.use_ema} aug={args.augment} resamp={args.resampling_mode} "
        f"w_full={[round(float(x),3) for x in w_full]} w_sqrt={[round(float(x),3) for x in w_sqrt]}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_iou = -1.0
    best_epoch = 0
    best_ema_iou = -1.0
    best_ema_epoch = 0

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        if isinstance(train_ds, PoolResamplingDataset):
            train_ds.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        nb = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bx, by = apply_3d_augmentation(bx, by, args.augment, has_xyz_copy)
            optimizer.zero_grad(set_to_none=True)
            lp, _ = model(bx.transpose(2, 1).contiguous())
            loss = compute_loss(
                lp, by, full_cw, sqrt_cw, args.loss, args.dice_weight, args.tversky_alpha, args.tversky_beta
            )
            loss.backward()
            optimizer.step()
            if ema_model is not None:
                # Warmup EMA decay in early steps so EMA catches up quickly
                step_num = (ep - 1) * len(train_loader) + nb + 1
                eff_decay = min(args.ema_decay, (1.0 + step_num) / (10.0 + step_num))
                update_ema(ema_model, model, eff_decay)
            loss_sum += float(loss.item())
            nb += 1

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        tr_loss = loss_sum / max(1, nb)

        do_val = (ep % args.val_every == 0) or (ep > args.epochs - 5) or (ep == 1)
        row: dict[str, Any] = {
            "epoch": ep,
            "lr": cur_lr,
            "train_loss": round(tr_loss, 5),
            "sec": round(time.perf_counter() - ep_t0, 2),
        }
        if do_val:
            probs = predict_k1(model, val_feats, device, seed=0)
            m = pri_s.metrics_at_threshold(probs, val_labels, 0.50)
            row["val_k1_iou"] = m["polyp_iou"]
            row["val_k1_prec"] = m["polyp_precision"]
            row["val_k1_rec"] = m["polyp_recall"]
            row["val_k1_img_iou"] = m["per_image_mean_polyp_iou"]
            if m["polyp_iou"] > best_val_iou:
                best_val_iou = m["polyp_iou"]
                best_epoch = ep
                atomic_torch_save(
                    {"epoch": ep, "model_state_dict": model.state_dict(), "args": vars(args)},
                    args.output_dir / "best_checkpoint.pth",
                )
            ema_msg = ""
            if ema_model is not None:
                e_probs = predict_k1(ema_model, val_feats, device, seed=0)
                em = pri_s.metrics_at_threshold(e_probs, val_labels, 0.50)
                row["ema_k1_iou"] = em["polyp_iou"]
                if em["polyp_iou"] > best_ema_iou:
                    best_ema_iou = em["polyp_iou"]
                    best_ema_epoch = ep
                    atomic_torch_save(
                        {"epoch": ep, "model_state_dict": ema_model.state_dict(), "args": vars(args)},
                        args.output_dir / "best_ema_checkpoint.pth",
                    )
                ema_msg = f" | ema_iou={em['polyp_iou']*100:.2f}%"
            print(
                f"[{args.name}] Ep {ep:3d}/{args.epochs} lr={cur_lr:.5f} tr={tr_loss:.4f} "
                f"val_iou={m['polyp_iou']*100:.2f}% (P={m['polyp_precision']*100:.1f}% R={m['polyp_recall']*100:.1f}%) "
                f"img={m['per_image_mean_polyp_iou']*100:.2f}%{ema_msg} ({row['sec']:.1f}s)",
                flush=True,
            )
        history.append(row)

    # Save final & EMA checkpoints
    atomic_torch_save(
        {"epoch": args.epochs, "model_state_dict": model.state_dict(), "args": vars(args)},
        args.output_dir / "final_checkpoint.pth",
    )
    if ema_model is not None:
        atomic_torch_save(
            {"epoch": args.epochs, "model_state_dict": ema_model.state_dict(), "args": vars(args)},
            args.output_dir / "final_ema_checkpoint.pth",
        )

    # Final canonical evaluation (K=1 & Dihedral K=8 at th=0.50 + diagnostic val threshold sweep)
    def _full_eval(eval_m: nn.Module) -> dict[str, Any]:
        p_k1 = predict_k1(eval_m, val_feats, device, seed=0)
        p_d8 = predict_dihedral_k8(eval_m, val_feats, device, has_xyz_copy=has_xyz_copy, seed=0)
        th_k1, _ = pri_s.find_best_threshold(p_k1, val_labels)
        th_d8, _ = pri_s.find_best_threshold(p_d8, val_labels)
        return {
            "k1_th050": pri_s.metrics_at_threshold(p_k1, val_labels, 0.50),
            "k1_val_opt_th": {"threshold": th_k1, **pri_s.metrics_at_threshold(p_k1, val_labels, th_k1)},
            "dihedral8_th050": pri_s.metrics_at_threshold(p_d8, val_labels, 0.50),
            "dihedral8_val_opt_th": {"threshold": th_d8, **pri_s.metrics_at_threshold(p_d8, val_labels, th_d8)},
        }

    eval_final = _full_eval(model)
    eval_ema = _full_eval(ema_model) if ema_model is not None else None

    # Save val predictions for downstream comparison
    np.savez_compressed(
        args.output_dir / "val_final_probs.npz",
        sample_ids=sample_ids[val_idx],
        targets=val_labels,
        probs_k1=predict_k1(model, val_feats, device, seed=0),
        probs_dihedral8=predict_dihedral_k8(model, val_feats, device, has_xyz_copy=has_xyz_copy, seed=0),
    )

    summary = {
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "input_channels": in_ch,
        "num_params": n_params,
        "best_val_k1_iou": best_val_iou,
        "best_val_epoch": best_epoch,
        "best_ema_k1_iou": best_ema_iou if ema_model is not None else None,
        "best_ema_epoch": best_ema_epoch if ema_model is not None else None,
        "eval_final": eval_final,
        "eval_final_ema": eval_ema,
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== [{args.name}] DONE in {summary['elapsed_seconds']:.1f}s (peak VRAM {summary['peak_gpu_mem_mb']} MiB) ===\n"
        f"  Final K1 (th=0.50): {eval_final['k1_th050']['polyp_iou']*100:.2f}% | "
        f"Dihedral8 (th=0.50): {eval_final['dihedral8_th050']['polyp_iou']*100:.2f}% | "
        f"Dihedral8 (val-opt th={eval_final['dihedral8_val_opt_th']['threshold']:.2f}): {eval_final['dihedral8_val_opt_th']['polyp_iou']*100:.2f}%",
        flush=True,
    )
    if eval_ema is not None:
        print(
            f"  EMA   K1 (th=0.50): {eval_ema['k1_th050']['polyp_iou']*100:.2f}% | "
            f"Dihedral8 (th=0.50): {eval_ema['dihedral8_th050']['polyp_iou']*100:.2f}% | "
            f"Dihedral8 (val-opt th={eval_ema['dihedral8_val_opt_th']['threshold']:.2f}): {eval_ema['dihedral8_val_opt_th']['polyp_iou']*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
