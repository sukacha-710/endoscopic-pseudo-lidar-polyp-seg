"""Training & evaluation runner for Polyp-DAM (M^2ixNet) re-implementation.

Supports:
  1) --mode sanity : Original paper split (Kvasir 900 + CVC 550 train ->
                     Kvasir 100 / CVC 62 / ETIS 196 eval) for Step 1 Sanity Check.
  2) --mode cv     : Strict leak-zero 5-fold CV on Kvasir-SEG (`cv_folds_candidate.csv`)
                     with out-of-fold probability saving for Step 2 comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.m2ixnet import M2ixNet
from losses import polyp_dam_deep_supervision_loss
from data.polyp_dataset import (
    PolypDAMDataset,
    build_kvasir_records,
    load_cv_folds,
    make_sanity_split,
)
from metrics import evaluate_models_on_records, predict_prob_maps


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: M2ixNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    img_size: int = 352,
    grad_accum: int = 2,
    multiscale_rates: List[float] = (0.75, 1.0, 1.25),
    clip_grad: float = 1.0,
) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    loss_o_sum = 0.0
    n_batches = 0

    for step, (imgs, gts) in enumerate(loader, start=1):
        # Sample one multi-scale rate per batch (expected scale = 1.0, 3x faster than 3-pass/batch)
        rate = random.choice(multiscale_rates)
        cur_size = int(round(img_size * rate / 32.0) * 32)
        imgs = imgs.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)
        if cur_size != img_size:
            imgs = F.interpolate(imgs, size=(cur_size, cur_size), mode="bilinear", align_corners=False)
            gts = F.interpolate(gts, size=(cur_size, cur_size), mode="nearest")

        outs = model(imgs)
        loss, stats = polyp_dam_deep_supervision_loss(outs, gts)
        (loss / grad_accum).backward()

        loss_sum += stats["loss_total"]
        loss_o_sum += stats["loss_o"]
        n_batches += 1

        if step % grad_accum == 0 or step == len(loader):
            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return {
        "train_loss_total": loss_sum / max(n_batches, 1),
        "train_loss_o": loss_o_sum / max(n_batches, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "cv"], required=True)
    parser.add_argument("--input_mode", choices=["rgb_depth", "depth_only", "rgb_only"], default="rgb_depth")
    parser.add_argument("--fold", type=int, default=0, help="Fold index 0..4 when --mode cv")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8, help="Micro-batch size")
    parser.add_argument("--grad_accum", type=int, default=2, help="Effective batch size = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--img_size", type=int, default=352)
    parser.add_argument("--internal_scale", type=float, default=0.5)
    parser.add_argument("--interp_size", type=int, default=64)
    parser.add_argument("--local_mid_channels", type=int, default=28)
    parser.add_argument("--depth_repr", choices=["inferno", "gray3"], default="inferno")
    parser.add_argument("--use_checkpoint", action="store_true", default=True)
    parser.add_argument("--no_checkpoint", dest="use_checkpoint", action="store_false")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed + (args.fold if args.mode == "cv" else 0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False  # keeps VRAM lean & deterministic on shared GPUs

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    model = M2ixNet(
        input_mode=args.input_mode,
        interp_size=args.interp_size,
        local_mid_channels=args.local_mid_channels,
        internal_scale=args.internal_scale,
        use_checkpoint=args.use_checkpoint,
    ).to(device)
    pinfo = model.count_parameters()

    print(f"=== Polyp-DAM M^2ixNet Runner ===")
    print(f"mode={args.mode} input_mode={args.input_mode} fold={args.fold} gpu={args.gpu} "
          f"epochs={args.epochs} bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum} "
          f"lr={args.lr} sched={args.scheduler} internal_scale={args.internal_scale} depth_repr={args.depth_repr}")
    print(f"Parameters: {pinfo['total']:,} ({pinfo['total_millions']:.4f}M) | {pinfo}")

    # Build splits
    if args.mode == "sanity":
        split = make_sanity_split(seed=42)
        train_recs = split["train"]
        val_sets = {
            "kvasir100": ("kvasir", split["test_kvasir"]),
            "cvc62": ("cvc", split["test_cvc"]),
            "etis196": ("etis", split["test_etis"]),
        }
        split_manifest = {k: [r.sample_id for r in v] for k, v in split.items()}
        (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    else:
        folds = load_cv_folds()
        all_kvasir = build_kvasir_records()
        train_recs = [r for r in all_kvasir if folds[r.sample_id] != args.fold]
        val_recs = [r for r in all_kvasir if folds[r.sample_id] == args.fold]
        assert len(train_recs) == 800 and len(val_recs) == 200, (len(train_recs), len(val_recs))
        val_sets = {f"kvasir_fold{args.fold}": ("kvasir", val_recs)}

    train_ds = PolypDAMDataset(
        records=train_recs,
        input_mode=args.input_mode,
        img_size=args.img_size,
        augment=True,
        depth_repr=args.depth_repr,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        # ep_idx is 0-based
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(args.warmup_epochs)
        if args.scheduler == "constant":
            return 1.0
        progress = float(ep_idx - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    config = vars(args).copy()
    config["param_info"] = pinfo
    config["n_train"] = len(train_recs)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    log_csv = out_dir / "training_log.csv"
    log_fields = ["epoch", "lr", "train_loss_total", "train_loss_o", "epoch_sec", "eval_summary"]
    with open(log_csv, "w", newline="", encoding="utf-8") as fp:
        csv.DictWriter(fp, fieldnames=log_fields).writeheader()

    best_score = -1.0
    best_epoch = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        cur_lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            img_size=args.img_size,
            grad_accum=args.grad_accum,
        )
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        eval_summary = ""
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_eval:
            eval_results = {}
            for name, (ds_name, recs) in val_sets.items():
                res = evaluate_models_on_records(
                    models=[model],
                    records=recs,
                    dataset_name=ds_name,
                    input_mode=args.input_mode,
                    device=device,
                    img_size=args.img_size,
                    depth_repr=args.depth_repr,
                    use_amp=False,
                )
                eval_results[name] = res

            parts = []
            for name, res in eval_results.items():
                m2 = res["metrics_2d"]
                m1 = res["metrics_1024pt"]
                parts.append(
                    f"{name}: mDice={m2['mDice']:.4f} mIoU={m2['mIoU']:.4f} "
                    f"pool2D={m2['pooled_polyp_iou']:.4f} MAE={m2['mae']:.4f} | "
                    f"1024pt={m1['pooled_polyp_iou']:.4f}"
                )
            eval_summary = " || ".join(parts)

            # Selection metric:
            # - For sanity: average of Kvasir100 mDice and CVC62 mDice (monitoring only)
            # - For cv: Kvasir fold val pooled_polyp_iou (or mDice); we also always save final_checkpoint.pth
            #   for strict leak-zero final evaluation!
            if args.mode == "sanity":
                sel_score = 0.5 * (
                    eval_results["kvasir100"]["metrics_2d"]["mDice"]
                    + eval_results["cvc62"]["metrics_2d"]["mDice"]
                )
            else:
                k_key = f"kvasir_fold{args.fold}"
                sel_score = eval_results[k_key]["metrics_2d"]["mDice"]

            if sel_score > best_score:
                best_score = sel_score
                best_epoch = epoch
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "config": config},
                    out_dir / "best_checkpoint.pth",
                )
                (out_dir / "best_eval.json").write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

        print(
            f"[Ep {epoch:03d}/{args.epochs:03d}] lr={cur_lr:.2e} "
            f"loss={tr['train_loss_total']:.4f} (o={tr['train_loss_o']:.4f}) "
            f"t={ep_sec:.1f}s"
            + (f" | {eval_summary}" if eval_summary else ""),
            flush=True,
        )

        with open(log_csv, "a", newline="", encoding="utf-8") as fp:
            csv.DictWriter(fp, fieldnames=log_fields).writerow(
                {
                    "epoch": epoch,
                    "lr": f"{cur_lr:.6e}",
                    "train_loss_total": f"{tr['train_loss_total']:.6f}",
                    "train_loss_o": f"{tr['train_loss_o']:.6f}",
                    "epoch_sec": f"{ep_sec:.2f}",
                    "eval_summary": eval_summary,
                }
            )

    # Save final checkpoint & final evaluation (strictly leak-free for CV)
    torch.save(
        {"epoch": args.epochs, "model_state_dict": model.state_dict(), "config": config},
        out_dir / "final_checkpoint.pth",
    )

    final_eval = {}
    for name, (ds_name, recs) in val_sets.items():
        res = evaluate_models_on_records(
            models=[model],
            records=recs,
            dataset_name=ds_name,
            input_mode=args.input_mode,
            device=device,
            img_size=args.img_size,
            depth_repr=args.depth_repr,
            use_amp=False,
        )
        final_eval[name] = res
    (out_dir / "final_eval.json").write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    # For CV mode, also save raw OOF probabilities at 1,024 points and 352x352 for exact ensemble/analysis
    if args.mode == "cv":
        val_recs = val_sets[f"kvasir_fold{args.fold}"][1]
        sids, probs, _ = predict_prob_maps(
            models=[model],
            records=val_recs,
            input_mode=args.input_mode,
            device=device,
            img_size=args.img_size,
            depth_repr=args.depth_repr,
            use_amp=False,
        )
        # Save compact float16 352x352 OOF probs for fast downstream analysis
        import cv2
        probs_352 = np.stack(
            [cv2.resize(p, (args.img_size, args.img_size), interpolation=cv2.INTER_LINEAR).astype(np.float16) for p in probs],
            axis=0,
        )
        np.savez_compressed(
            out_dir / f"oof_fold{args.fold}_probs.npz",
            sample_ids=np.array(sids),
            probs_352=probs_352,
        )

    total_min = (time.perf_counter() - t_start) / 60.0
    summary = {
        "mode": args.mode,
        "input_mode": args.input_mode,
        "fold": args.fold,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "total_minutes": total_min,
        "param_info": pinfo,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== DONE in {total_min:.1f} min | best_ep={best_epoch} best_score={best_score:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
