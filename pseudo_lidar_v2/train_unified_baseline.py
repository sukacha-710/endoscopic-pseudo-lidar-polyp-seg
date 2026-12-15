#!/usr/bin/env python3
"""Unified PointNet++ trainer for Pseudo-LiDAR v2 baseline comparisons.

Trains 9ch [XYZ, normals, XYZ] PointNet++ on fixed 800/200 Kvasir-SEG split
under identical hyperparameters (batch_size, seed, epochs, optimizer, train-only weights).
Records per-epoch metrics, best/final checkpoints, per-image IoU stats, and canonical re-eval.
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
from torch.utils.data import DataLoader, TensorDataset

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
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_dataset(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(npz_path) as z:
        features = np.asarray(z["features_e"], dtype=np.float32)
        labels = np.asarray(z["point_labels"], dtype=np.int64)
        sample_ids = z["sample_ids"].astype(str)
        splits = z["split"].astype(str)

    # Cross-check against canonical split CSV
    with DEFAULT_SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["dataset_index"]))
    expected_ids = np.array([r["sample_id"] for r in rows])
    expected_splits = np.array([r["split"] for r in rows])
    if not np.array_equal(sample_ids, expected_ids):
        raise ValueError("Dataset sample_ids do not match canonical split CSV.")
    if not np.array_equal(splits, expected_splits):
        raise ValueError("Dataset splits do not match canonical split CSV.")
    return features, labels, sample_ids, splits


def compute_metrics_from_preds(
    preds: np.ndarray,
    targets: np.ndarray,
    loss_val: float,
) -> dict[str, Any]:
    # preds, targets: (N_images, N_points)
    flat_p = preds.ravel()
    flat_t = targets.ravel()
    cm = np.bincount(2 * flat_t + flat_p, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    bg_union = tn + fp + fn
    polyp_union = tp + fp + fn
    bg_iou = tn / bg_union if bg_union > 0 else 0.0
    polyp_iou = tp / polyp_union if polyp_union > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    miou = 0.5 * (bg_iou + polyp_iou)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)

    # Per-image polyp IoU distribution
    img_ious: list[float] = []
    for p_img, t_img in zip(preds, targets):
        tp_i = int(np.sum((p_img == 1) & (t_img == 1)))
        fp_i = int(np.sum((p_img == 1) & (t_img == 0)))
        fn_i = int(np.sum((p_img == 0) & (t_img == 1)))
        denom = tp_i + fp_i + fn_i
        img_ious.append(tp_i / denom if denom > 0 else 0.0)
    img_ious_arr = np.array(img_ious, dtype=np.float64)

    return {
        "loss": float(loss_val),
        "polyp_iou": float(polyp_iou),
        "polyp_precision": float(precision),
        "polyp_recall": float(recall),
        "background_iou": float(bg_iou),
        "miou": float(miou),
        "accuracy": float(accuracy),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "per_image_mean_polyp_iou": float(img_ious_arr.mean()),
        "per_image_median_polyp_iou": float(np.median(img_ious_arr)),
        "per_image_iou_zero_count": int(np.sum(img_ious_arr == 0.0)),
        "per_image_iou_lt_010_count": int(np.sum(img_ious_arr < 0.10)),
        "per_image_iou_ge_050_count": int(np.sum(img_ious_arr >= 0.50)),
    }


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    weighted_loss_sum = 0.0
    weighted_denom = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            log_probs, _ = model(features.transpose(2, 1).contiguous())
            flat_t = targets.reshape(-1)
            loss = F.nll_loss(log_probs.reshape(-1, 2), flat_t, weight=class_weights)
            w_sum = class_weights[flat_t].sum().item()
            weighted_loss_sum += loss.item() * w_sum
            weighted_denom += w_sum
            all_preds.append(log_probs.argmax(dim=2).cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    preds_arr = np.concatenate(all_preds, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    avg_loss = weighted_loss_sum / max(1e-12, weighted_denom)
    return compute_metrics_from_preds(preds_arr, targets_arr, avg_loss)


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device is required for training.")
    torch.cuda.reset_peak_memory_stats(device)

    features, labels, sample_ids, splits = load_dataset(args.dataset)
    train_mask = splits == "train"
    val_mask = splits == "validation"

    train_counts = np.bincount(labels[train_mask].ravel(), minlength=2)
    class_weights_vals = (train_counts.sum() / (2.0 * np.maximum(train_counts, 1))).astype(np.float32).tolist()
    class_weights = torch.tensor(class_weights_vals, dtype=torch.float32, device=device)

    train_ds = TensorDataset(torch.from_numpy(features[train_mask]), torch.from_numpy(labels[train_mask]))
    val_ds = TensorDataset(torch.from_numpy(features[val_mask]), torch.from_numpy(labels[val_mask]))

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=shuffle_gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    seed_everything(args.seed)
    model = get_model(num_classes=2, input_channels=9, input_points=features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "name": args.name,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "train_images": int(train_mask.sum()),
        "val_images": int(val_mask.sum()),
        "points_per_image": int(features.shape[1]),
        "train_label_counts_bg_polyp": train_counts.tolist(),
        "class_weights_bg_polyp": class_weights_vals,
        "gpu_name": torch.cuda.get_device_name(device),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Reset RNG identically after model init
    seed_everything(args.seed)
    started = time.perf_counter()
    best_iou = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    final_metrics: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []

    log_csv = out_dir / "training_log.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "polyp_iou",
        "polyp_precision",
        "polyp_recall",
        "background_iou",
        "miou",
        "accuracy",
        "per_image_mean_polyp_iou",
        "per_image_median_polyp_iou",
        "per_image_iou_zero_count",
        "best_checkpoint",
        "elapsed_seconds",
    ]

    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        w_loss_sum = 0.0
        w_denom = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            log_probs, _ = model(batch_x.transpose(2, 1).contiguous())
            flat_y = batch_y.reshape(-1)
            loss = F.nll_loss(log_probs.reshape(-1, 2), flat_y, weight=class_weights)
            loss.backward()
            optimizer.step()
            bw = class_weights[flat_y].sum().item()
            w_loss_sum += loss.item() * bw
            w_denom += bw

        train_loss = w_loss_sum / max(1e-12, w_denom)
        val_metrics = evaluate(model, val_loader, device, class_weights)
        final_metrics = val_metrics

        improved = val_metrics["polyp_iou"] > best_iou
        if improved:
            best_iou = val_metrics["polyp_iou"]
            best_epoch = epoch
            best_metrics = val_metrics
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "val_metrics": val_metrics,
                },
                out_dir / "best_checkpoint.pth",
            )

        if epoch == args.epochs:
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "val_metrics": val_metrics,
                },
                out_dir / "final_checkpoint.pth",
            )

        ep_sec = time.perf_counter() - ep_start
        row = {
            "epoch": epoch,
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
        }
        rows.append(row)
        with log_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if epoch == 1 or epoch % 10 == 0 or improved or epoch == args.epochs:
            print(
                f"[{args.name}] Ep {epoch:3d}/{args.epochs} | "
                f"tr_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
                f"PolypIoU={val_metrics['polyp_iou']*100:.2f}% "
                f"(P={val_metrics['polyp_precision']*100:.1f}%, R={val_metrics['polyp_recall']*100:.1f}%, "
                f"imgMean={val_metrics['per_image_mean_polyp_iou']*100:.2f}%) | "
                f"{ep_sec:.1f}s{' *BEST*' if improved else ''}",
                flush=True,
            )

    # Canonical independent re-evaluation of best and final checkpoints with fresh seed 0
    best_ckpt = torch.load(out_dir / "best_checkpoint.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    seed_everything(args.seed)
    best_reeval = evaluate(model, val_loader, device, class_weights)

    final_ckpt = torch.load(out_dir / "final_checkpoint.pth", map_location=device, weights_only=False)
    model.load_state_dict(final_ckpt["model_state_dict"], strict=True)
    seed_everything(args.seed)
    final_reeval = evaluate(model, val_loader, device, class_weights)

    total_sec = time.perf_counter() - started
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "config": config,
        "elapsed_seconds": round(total_sec, 2),
        "elapsed_minutes": round(total_sec / 60.0, 2),
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
        "best_epoch": best_epoch,
        "best_during_training": best_metrics,
        "final_during_training": final_metrics,
        "best_canonical_reeval_seed0": best_reeval,
        "final_canonical_reeval_seed0": final_reeval,
    }
    (out_dir / "final_evaluation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[{args.name}] COMPLETED in {total_sec/60.0:.1f} min | "
        f"Best ep {best_epoch}: {best_metrics['polyp_iou']*100:.2f}% "
        f"(re-eval {best_reeval['polyp_iou']*100:.2f}%) | "
        f"Final ep {args.epochs}: {final_metrics['polyp_iou']*100:.2f}% "
        f"(re-eval {final_reeval['polyp_iou']*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
