#!/usr/bin/env python3
"""Phase 2 unified PointNet++ trainer supporting all endoscopic adaptations cleanly.

Supports controlled 1-factor-at-a-time ablations on top of E_new (R=2.5, FOV=90):
  - input_channels: 9 (XYZ+normals+XYZ) or 12 (+multiscale log normal var & signed curvature)
  - resampling_pool: optional NPZ pool (e.g. 16384 pts/image) resampled to 1024 pts each epoch during training
  - lr_scheduler: 'none' | 'cosine'
  - loss: 'nll' (weighted NLL) | 'ce_dice' (0.5 * weighted NLL + 0.5 * soft Dice on polyp)
  - augment: geometric 3D endoscopic point-cloud augmentation (Z-axis roll rotation, X/Y flip, scale, jitter)
  - Always evaluates on fixed validation set + runs canonical seed-0 re-eval and K=5 FPS multi-pass TTA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import (
    DEFAULT_SPLIT_CSV,
    atomic_torch_save,
    seed_everything,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--dataset", type=Path, required=True, help="Main dataset NPZ (provides train & fixed val)")
    p.add_argument("--resampling-pool", type=Path, default=None, help="Optional dense pool NPZ for per-epoch train resampling")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    p.add_argument("--loss", choices=("nll", "ce_dice"), default="nll")
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_fixed_dataset(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(npz_path) as z:
        features = np.asarray(z["features_e"], dtype=np.float32)
        labels = np.asarray(z["point_labels"], dtype=np.int64)
        sample_ids = z["sample_ids"].astype(str)
        splits = z["split"].astype(str)

    with DEFAULT_SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["dataset_index"]))
    expected_ids = np.array([r["sample_id"] for r in rows])
    expected_splits = np.array([r["split"] for r in rows])
    if not np.array_equal(sample_ids, expected_ids):
        raise ValueError("Dataset sample_ids do not match canonical split CSV.")
    if not np.array_equal(splits, expected_splits):
        raise ValueError("Dataset splits do not match canonical split CSV.")
    return features, labels, sample_ids, splits


class ResamplingPoolDataset(Dataset):
    """Per-epoch uniform random resampling of 1024 points from a pre-built dense valid-FOV pool."""

    def __init__(self, pool_features: np.ndarray, pool_labels: np.ndarray, num_points: int, base_seed: int):
        self.pool_features = pool_features  # (N_train, M, C) float16 or float32
        self.pool_labels = pool_labels      # (N_train, M) uint8
        self.num_points = num_points
        self.base_seed = base_seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.pool_features.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 10007 + idx)
        pool_size = self.pool_features.shape[1]
        sel = rng.choice(pool_size, size=self.num_points, replace=pool_size < self.num_points)
        feat = self.pool_features[idx, sel].astype(np.float32)
        lbl = self.pool_labels[idx, sel].astype(np.int64)
        return torch.from_numpy(feat), torch.from_numpy(lbl)


def apply_3d_endoscope_augmentation(batch_x: torch.Tensor) -> torch.Tensor:
    """Apply physically consistent 3D endoscopic augmentations on GPU batch (B, N, C).

    Channel layout: [0..2]=XYZ, [3..5]=normals, [6..8]=XYZ_copy, [9..]=scalar invariants.
    Applies:
      1) Random roll rotation around optical Z-axis (0..360 deg) to (X,Y) and (nx,ny)
      2) Random horizontal (X) and vertical (Y) flips to coords & normals
      3) Random isotropic scale in [0.92, 1.08]
      4) Micro Gaussian coordinate jitter (sigma=0.005)
    """
    x = batch_x.clone()
    bsz, npts, _ = x.shape
    device = x.device

    # 1) Z-axis rotation
    angles = torch.rand(bsz, device=device) * (2.0 * np.pi)
    cos_a = torch.cos(angles).view(bsz, 1)
    sin_a = torch.sin(angles).view(bsz, 1)

    for start in (0, 3, 6):
        px = x[:, :, start]
        py = x[:, :, start + 1]
        rx = px * cos_a - py * sin_a
        ry = px * sin_a + py * cos_a
        x[:, :, start] = rx
        x[:, :, start + 1] = ry

    # 2) Random X and Y flips
    flip_x = (torch.randint(0, 2, (bsz, 1), device=device, dtype=x.dtype) * 2.0 - 1.0)
    flip_y = (torch.randint(0, 2, (bsz, 1), device=device, dtype=x.dtype) * 2.0 - 1.0)
    for start in (0, 3, 6):
        x[:, :, start] = x[:, :, start] * flip_x
        x[:, :, start + 1] = x[:, :, start + 1] * flip_y

    # 3) Isotropic scale + micro jitter on XYZ (ch 0..2 and ch 6..8)
    scale = torch.empty((bsz, 1, 1), device=device).uniform_(0.92, 1.08)
    jitter = torch.randn((bsz, npts, 3), device=device) * 0.005
    jitter = torch.clamp(jitter, -0.02, 0.02)

    xyz_aug = x[:, :, 0:3] * scale + jitter
    x[:, :, 0:3] = xyz_aug
    x[:, :, 6:9] = xyz_aug
    return x


def compute_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    loss_type: str,
    dice_weight: float,
) -> torch.Tensor:
    nll = F.nll_loss(log_probs.reshape(-1, 2), targets.reshape(-1), weight=class_weights)
    if loss_type == "nll":
        return nll
    # Soft Dice loss on polyp class (computed per batch across all points)
    polyp_prob = torch.exp(log_probs[:, :, 1]).reshape(-1)
    polyp_gt = (targets == 1).float().reshape(-1)
    smooth = 1.0
    inter = (polyp_prob * polyp_gt).sum()
    denom = polyp_prob.sum() + polyp_gt.sum()
    soft_dice_loss = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return (1.0 - dice_weight) * nll + dice_weight * soft_dice_loss


def compute_metrics_from_preds(preds: np.ndarray, targets: np.ndarray, loss_val: float) -> dict[str, Any]:
    flat_p = preds.ravel()
    flat_t = targets.ravel()
    cm = np.bincount(2 * flat_t + flat_p, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    bg_iou = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    polyp_iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    miou = 0.5 * (bg_iou + polyp_iou)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)

    img_ious = []
    for p_img, t_img in zip(preds, targets):
        tp_i = int(np.sum((p_img == 1) & (t_img == 1)))
        fp_i = int(np.sum((p_img == 1) & (t_img == 0)))
        fn_i = int(np.sum((p_img == 0) & (t_img == 1)))
        d = tp_i + fp_i + fn_i
        img_ious.append(tp_i / d if d > 0 else 0.0)
    arr = np.array(img_ious, dtype=np.float64)

    return {
        "loss": float(loss_val),
        "polyp_iou": float(polyp_iou),
        "polyp_precision": float(precision),
        "polyp_recall": float(recall),
        "background_iou": float(bg_iou),
        "miou": float(miou),
        "accuracy": float(accuracy),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "per_image_mean_polyp_iou": float(arr.mean()),
        "per_image_median_polyp_iou": float(np.median(arr)),
        "per_image_iou_zero_count": int(np.sum(arr == 0.0)),
        "per_image_iou_lt_010_count": int(np.sum(arr < 0.10)),
        "per_image_iou_ge_050_count": int(np.sum(arr >= 0.50)),
    }


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    loss_type: str,
    dice_weight: float,
    num_tta_passes: int = 1,
    tta_base_seed: int = 0,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    n_batches = 0
    all_prob_sums: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for pass_idx in range(num_tta_passes):
            if num_tta_passes > 1:
                seed_everything(tta_base_seed + pass_idx * 101)
            pass_probs: list[np.ndarray] = []
            pass_targets: list[np.ndarray] = []
            for features, targets in loader:
                features = features.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                log_probs, _ = model(features.transpose(2, 1).contiguous())
                if pass_idx == 0:
                    loss = compute_loss(log_probs, targets, class_weights, loss_type, dice_weight)
                    loss_sum += loss.item()
                    n_batches += 1
                    pass_targets.append(targets.cpu().numpy())
                pass_probs.append(torch.exp(log_probs).cpu().numpy())

            pass_probs_arr = np.concatenate(pass_probs, axis=0)
            if pass_idx == 0:
                all_prob_sums = pass_probs_arr
                all_targets_arr = np.concatenate(pass_targets, axis=0)
            else:
                all_prob_sums += pass_probs_arr

    avg_probs = all_prob_sums / float(num_tta_passes)
    preds_arr = avg_probs.argmax(axis=2)
    avg_loss = loss_sum / max(1, n_batches)
    return compute_metrics_from_preds(preds_arr, all_targets_arr, avg_loss)


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required.")
    torch.cuda.reset_peak_memory_stats(device)

    features, labels, sample_ids, splits = load_fixed_dataset(args.dataset)
    train_mask = splits == "train"
    val_mask = splits == "validation"
    num_points = int(features.shape[1])
    input_channels = int(features.shape[2])

    train_counts = np.bincount(labels[train_mask].ravel(), minlength=2)
    class_weights_vals = (train_counts.sum() / (2.0 * np.maximum(train_counts, 1))).astype(np.float32).tolist()
    class_weights = torch.tensor(class_weights_vals, dtype=torch.float32, device=device)

    pool_ds: ResamplingPoolDataset | None = None
    if args.resampling_pool is not None:
        with np.load(args.resampling_pool) as pz:
            p_ids = pz["train_sample_ids"].astype(str)
            if not np.array_equal(p_ids, sample_ids[train_mask]):
                raise ValueError("Resampling pool train_sample_ids mismatch!")
            pool_feats = np.asarray(pz["train_pool_features"])
            pool_lbls = np.asarray(pz["train_pool_labels"])
        if pool_feats.shape[2] != input_channels:
            raise ValueError(f"Pool channels {pool_feats.shape[2]} != dataset channels {input_channels}")
        pool_ds = ResamplingPoolDataset(pool_feats, pool_lbls, num_points=num_points, base_seed=args.seed)
        train_ds: Dataset = pool_ds
    else:
        train_ds = TensorDataset(torch.from_numpy(features[train_mask]), torch.from_numpy(labels[train_mask]))

    val_ds = TensorDataset(torch.from_numpy(features[val_mask]), torch.from_numpy(labels[val_mask]))
    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=shuffle_gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    seed_everything(args.seed)
    model = get_model(num_classes=2, input_channels=input_channels, input_points=num_points).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        if args.lr_scheduler == "cosine"
        else None
    )

    config = {
        "name": args.name,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "resampling_pool": str(args.resampling_pool.resolve()) if args.resampling_pool else None,
        "input_channels": input_channels,
        "points_per_image": num_points,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler": args.lr_scheduler,
        "loss": args.loss,
        "dice_weight": args.dice_weight if args.loss == "ce_dice" else 0.0,
        "augment": args.augment,
        "seed": args.seed,
        "class_weights_bg_polyp": class_weights_vals,
        "gpu_name": torch.cuda.get_device_name(device),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    seed_everything(args.seed)
    started = time.perf_counter()
    best_iou = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    final_metrics: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    log_csv = out_dir / "training_log.csv"
    fieldnames = [
        "epoch", "lr", "train_loss", "val_loss", "polyp_iou", "polyp_precision",
        "polyp_recall", "background_iou", "miou", "accuracy",
        "per_image_mean_polyp_iou", "per_image_median_polyp_iou",
        "per_image_iou_zero_count", "best_checkpoint", "elapsed_seconds",
    ]

    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        if pool_ds is not None:
            pool_ds.set_epoch(epoch)
        model.train()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        loss_sum = 0.0
        n_batches = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            if args.augment:
                batch_x = apply_3d_endoscope_augmentation(batch_x)
            optimizer.zero_grad(set_to_none=True)
            log_probs, _ = model(batch_x.transpose(2, 1).contiguous())
            loss = compute_loss(log_probs, batch_y, class_weights, args.loss, args.dice_weight)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        train_loss = loss_sum / max(1, n_batches)
        val_metrics = evaluate(model, val_loader, device, class_weights, args.loss, args.dice_weight, num_tta_passes=1)
        final_metrics = val_metrics

        improved = val_metrics["polyp_iou"] > best_iou
        if improved:
            best_iou = val_metrics["polyp_iou"]
            best_epoch = epoch
            best_metrics = val_metrics
            atomic_torch_save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "config": config, "val_metrics": val_metrics},
                out_dir / "best_checkpoint.pth",
            )
        if epoch == args.epochs:
            atomic_torch_save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "config": config, "val_metrics": val_metrics},
                out_dir / "final_checkpoint.pth",
            )

        ep_sec = time.perf_counter() - ep_start
        rows.append({
            "epoch": epoch,
            "lr": round(cur_lr, 7),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_metrics["loss"], 6),
            "polyp_iou": round(val_metrics["polyp_iou"], 6),
            "polyp_precision": round(val_metrics["polyp_precision"], 6),
            "polyp_recall": round(val_metrics["polyp_recall"], 6),
            "background_iou": round(val_metrics["background_iou"], 6),
            "miou": round(val_metrics["miou"], 6),
            "accuracy": round(val_metrics["accuracy"], 6),
            "per_image_mean_polyp_iou": round(val_metrics["per_image_mean_polyp_iou"], 6),
            "per_image_median_polyp_iou": round(val_metrics["per_image_median_polyp_iou"], 6),
            "per_image_iou_zero_count": val_metrics["per_image_iou_zero_count"],
            "best_checkpoint": improved,
            "elapsed_seconds": round(ep_sec, 2),
        })
        with log_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if epoch == 1 or epoch % 10 == 0 or improved or epoch == args.epochs:
            print(
                f"[{args.name}] Ep {epoch:3d}/{args.epochs} (lr={cur_lr:.5f}) | "
                f"tr={train_loss:.4f} val={val_metrics['loss']:.4f} | "
                f"PolypIoU={val_metrics['polyp_iou']*100:.2f}% "
                f"(P={val_metrics['polyp_precision']*100:.1f}%, R={val_metrics['polyp_recall']*100:.1f}%, "
                f"imgMean={val_metrics['per_image_mean_polyp_iou']*100:.2f}%) | "
                f"{ep_sec:.1f}s{' *BEST*' if improved else ''}",
                flush=True,
            )

    # Canonical re-eval (K=1) and FPS multi-pass TTA (K=5) for best & final
    best_ckpt = torch.load(out_dir / "best_checkpoint.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    seed_everything(args.seed)
    best_reeval_k1 = evaluate(model, val_loader, device, class_weights, args.loss, args.dice_weight, num_tta_passes=1)
    best_reeval_k5 = evaluate(model, val_loader, device, class_weights, args.loss, args.dice_weight, num_tta_passes=5, tta_base_seed=args.seed)

    final_ckpt = torch.load(out_dir / "final_checkpoint.pth", map_location=device, weights_only=False)
    model.load_state_dict(final_ckpt["model_state_dict"], strict=True)
    seed_everything(args.seed)
    final_reeval_k1 = evaluate(model, val_loader, device, class_weights, args.loss, args.dice_weight, num_tta_passes=1)
    final_reeval_k5 = evaluate(model, val_loader, device, class_weights, args.loss, args.dice_weight, num_tta_passes=5, tta_base_seed=args.seed)

    total_sec = time.perf_counter() - started
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "config": config,
        "elapsed_seconds": round(total_sec, 2),
        "elapsed_minutes": round(total_sec / 60.0, 2),
        "best_epoch": best_epoch,
        "best_during_training": best_metrics,
        "final_during_training": final_metrics,
        "best_canonical_reeval_k1": best_reeval_k1,
        "best_fps_tta_k5": best_reeval_k5,
        "final_canonical_reeval_k1": final_reeval_k1,
        "final_fps_tta_k5": final_reeval_k5,
    }
    (out_dir / "final_evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{args.name}] DONE in {total_sec/60.0:.1f} min | "
        f"Best ep {best_epoch}: {best_metrics['polyp_iou']*100:.2f}% "
        f"(K1={best_reeval_k1['polyp_iou']*100:.2f}%, K5={best_reeval_k5['polyp_iou']*100:.2f}%) | "
        f"Final ep {args.epochs}: {final_metrics['polyp_iou']*100:.2f}% "
        f"(K1={final_reeval_k1['polyp_iou']*100:.2f}%, K5={final_reeval_k5['polyp_iou']*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
