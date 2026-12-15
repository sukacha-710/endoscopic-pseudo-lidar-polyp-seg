#!/usr/bin/env python3
"""Step 1-1: Benchmark PointNet++ speed and peak VRAM across batch sizes.

Read-only with respect to existing datasets/models. Uses the existing E dataset
(9ch, 1024 points) and archived PointNet++ architecture to measure realistic
train/eval step latency, peak CUDA memory, and extrapolated epoch/CV runtimes.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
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
    DEFAULT_E_DATASET,
    DEFAULT_SPLIT_CSV,
    load_prepared_kvasir,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 32],
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
    )
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-train-steps", type=int, default=12)
    parser.add_argument("--measure-eval-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _benchmark_one_batch_size(
    batch_size: int,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    warmup_steps: int,
    measure_train_steps: int,
    measure_eval_steps: int,
    seed: int,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    seed_everything(seed)
    class_weights = torch.tensor(
        [0.5942769050598145, 3.1517632007598877],
        dtype=torch.float32,
        device=device,
    )

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    try:
        model = get_model(num_classes=2, input_channels=9, input_points=1024).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

        # Train benchmark
        model.train()
        train_times: list[float] = []
        train_iter = iter(train_loader)
        total_train_steps = warmup_steps + measure_train_steps
        for step in range(total_train_steps):
            try:
                features, targets = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                features, targets = next(train_iter)
            # Keep full-size batches during timing so per-step latency matches typical steps
            if features.shape[0] != batch_size:
                train_iter = iter(train_loader)
                features, targets = next(train_iter)

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            model_input = features.transpose(2, 1).contiguous()
            optimizer.zero_grad(set_to_none=True)
            log_probs, _ = model(model_input)
            loss = F.nll_loss(
                log_probs.reshape(-1, 2),
                targets.reshape(-1),
                weight=class_weights,
            )
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if step >= warmup_steps:
                train_times.append(dt)

        # Eval benchmark
        model.eval()
        eval_times: list[float] = []
        val_iter = iter(val_loader)
        total_eval_steps = warmup_steps + measure_eval_steps
        with torch.no_grad():
            for step in range(total_eval_steps):
                try:
                    features, targets = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    features, targets = next(val_iter)
                if features.shape[0] != batch_size:
                    val_iter = iter(val_loader)
                    features, targets = next(val_iter)

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                features = features.to(device, non_blocking=True)
                model_input = features.transpose(2, 1).contiguous()
                log_probs, _ = model(model_input)
                _ = log_probs.argmax(dim=2)
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                if step >= warmup_steps:
                    eval_times.append(dt)

        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        train_med = statistics.median(train_times)
        train_mean = statistics.mean(train_times)
        eval_med = statistics.median(eval_times)
        eval_mean = statistics.mean(eval_times)

        train_steps_per_epoch = int(np.ceil(len(train_x) / batch_size))
        eval_steps_per_epoch = int(np.ceil(len(val_x) / batch_size))

        est_train_epoch_sec = train_med * train_steps_per_epoch
        est_eval_epoch_sec = eval_med * eval_steps_per_epoch
        est_total_epoch_sec = est_train_epoch_sec + est_eval_epoch_sec

        # Extrapolations:
        # 1) Fixed split 100 epochs (train + val every epoch)
        est_100ep_with_val_hr = (est_total_epoch_sec * 100) / 3600.0
        # 2) CV 1 fold = 50 epochs train + 1 final eval
        est_cv_1fold_50ep_hr = (est_train_epoch_sec * 50 + est_eval_epoch_sec) / 3600.0
        est_cv_5fold_50ep_hr = est_cv_1fold_50ep_hr * 5
        # 3) CV 1 fold = 100 epochs train + 1 final eval
        est_cv_5fold_100ep_hr = ((est_train_epoch_sec * 100 + est_eval_epoch_sec) * 5) / 3600.0

        result = {
            "batch_size": batch_size,
            "status": "ok",
            "train_step_median_sec": round(train_med, 4),
            "train_step_mean_sec": round(train_mean, 4),
            "eval_step_median_sec": round(eval_med, 4),
            "eval_step_mean_sec": round(eval_mean, 4),
            "train_steps_per_epoch": train_steps_per_epoch,
            "eval_steps_per_epoch": eval_steps_per_epoch,
            "est_train_epoch_sec": round(est_train_epoch_sec, 2),
            "est_eval_epoch_sec": round(est_eval_epoch_sec, 2),
            "est_total_epoch_sec": round(est_total_epoch_sec, 2),
            "est_100ep_with_val_hours": round(est_100ep_with_val_hr, 3),
            "est_cv_1fold_50ep_hours": round(est_cv_1fold_50ep_hr, 3),
            "est_cv_5fold_50ep_hours": round(est_cv_5fold_50ep_hr, 3),
            "est_cv_5fold_100ep_hours": round(est_cv_5fold_100ep_hr, 3),
            "peak_allocated_mib": round(peak_alloc_mib, 2),
            "peak_reserved_mib": round(peak_res_mib, 2),
            "train_images_per_sec": round(batch_size / train_med, 2),
        }
    except torch.cuda.OutOfMemoryError as exc:
        result = {
            "batch_size": batch_size,
            "status": "oom",
            "error": str(exc),
        }
    finally:
        for obj_name in ("model", "optimizer"):
            if obj_name in locals():
                del locals()[obj_name]
        gc.collect()
        torch.cuda.empty_cache()

    return result


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)

    data = load_prepared_kvasir(
        DEFAULT_E_DATASET,
        DEFAULT_SPLIT_CSV,
        modalities=("E",),
        include_epoch_samples=False,
    )
    train_mask = data.splits == "train"
    val_mask = data.splits == "validation"

    train_x = torch.from_numpy(data.features["E"][train_mask])
    train_y = torch.from_numpy(data.labels[train_mask].astype(np.int64))
    val_x = torch.from_numpy(data.features["E"][val_mask])
    val_y = torch.from_numpy(data.labels[val_mask].astype(np.int64))

    results: list[dict[str, Any]] = []
    for bs in args.batch_sizes:
        print(f"Benchmarking batch_size={bs} on {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})...", flush=True)
        res = _benchmark_one_batch_size(
            batch_size=bs,
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            device=device,
            warmup_steps=args.warmup_steps,
            measure_train_steps=args.measure_train_steps,
            measure_eval_steps=args.measure_eval_steps,
            seed=args.seed,
        )
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": gpu_name,
        "gpu_free_mib_before_start": round(free_bytes / (1024 ** 2), 2),
        "gpu_total_mib": round(total_bytes / (1024 ** 2), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dataset": str(DEFAULT_E_DATASET),
        "train_images": int(train_mask.sum()),
        "val_images": int(val_mask.sum()),
        "points_per_image": 1024,
        "input_channels": 9,
        "warmup_steps": args.warmup_steps,
        "measure_train_steps": args.measure_train_steps,
        "measure_eval_steps": args.measure_eval_steps,
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved benchmark JSON to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
