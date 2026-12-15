#!/usr/bin/env python3
"""Strict leak-zero 5-fold CV trainer for 2D RGB PraNet (Res2Net-50_v1b_26w_4s).

Aligns 100% with Phase 4C 3D & Polyp-DAM 5-fold CV protocol:
  - Exact same Kvasir-SEG 5-fold split (`cv_folds_candidate.csv`, 800 train / 200 val)
  - Exact same RGB data augmentation pipeline (`PolypDAMDataset`, input_mode="rgb_only")
  - Official PraNet (MICCAI 2020) recipe:
      * ImageNet-pretrained Res2Net-50_v1b_26w_4s backbone (loaded deterministically from local cache)
      * Multi-scale training {0.75, 1.0, 1.25} -> {256, 352, 448} per batch
      * 4-head structure_loss (weighted BCE + weighted IoU, k=31)
      * batch_size=16, AdamW(lr=1e-4, wd=1e-4), 3-epoch linear warmup + CosineAnnealing (min 1e-6)
      * Element-wise gradient clipping at 0.5 (official PraNet clip_gradient)
      * 50 epochs x 50 batches x 3 scales = 7,500 updates (matches Polyp-DAM 5-fold CV step count)
  - Strict leak-zero policy: always saves `final_checkpoint.pth` (epoch 50) for official CV & external evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE = Path("/home/stanaka/research_master")
PRANET_REPO = WORKSPACE / "program/2D_method/PraNet"
POLYPDAM_DIR = WORKSPACE / "pseudo_lidar_v2/polyp_dam_repro"
PRETRAINED_RES2NET_PATH = Path.home() / ".cache/torch/hub/checkpoints/res2net50_v1b_26w_4s-3cf99910.pth"

sys.path.insert(0, str(PRANET_REPO))
sys.path.insert(0, str(POLYPDAM_DIR))

from lib.PraNet_Res2Net import PraNet  # noqa: E402
from lib.Res2Net_v1b import Res2Net, Bottle2neck  # noqa: E402
from data.polyp_dataset import (  # noqa: E402
    PolypDAMDataset,
    SampleRecord,
    build_kvasir_records,
    load_cv_folds,
)
from metrics import (  # noqa: E402
    compute_2d_metrics_from_probs,
    compute_1024pt_metrics_from_probs,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pranet_offline(pretrained: bool = True, in_channels: int = 3) -> PraNet:
    """Build PraNet with ImageNet-pretrained Res2Net-50_v1b_26w_4s loaded strictly offline."""
    if pretrained:
        if not PRETRAINED_RES2NET_PATH.is_file():
            raise FileNotFoundError(
                f"Cached Res2Net-50 weights not found at {PRETRAINED_RES2NET_PATH}"
            )
        # Monkey-patch res2net loader inside PraNet_Res2Net to guarantee zero network calls
        import lib.PraNet_Res2Net as pranet_mod

        orig_fn = pranet_mod.res2net50_v1b_26w_4s

        def _offline_res2net(pretrained: bool = False, in_channels: int = 3, **kwargs):
            m = Res2Net(Bottle2neck, [3, 4, 6, 3], in_channels=in_channels, baseWidth=26, scale=4, **kwargs)
            if pretrained:
                state = torch.load(PRETRAINED_RES2NET_PATH, map_location="cpu", weights_only=False)
                m.load_state_dict(state, strict=False)
            return m

        pranet_mod.res2net50_v1b_26w_4s = _offline_res2net
        try:
            model = PraNet(channel=32, in_channels=in_channels)
        finally:
            pranet_mod.res2net50_v1b_26w_4s = orig_fn
    else:
        import lib.PraNet_Res2Net as pranet_mod

        orig_fn = pranet_mod.res2net50_v1b_26w_4s

        def _scratch_res2net(pretrained: bool = False, in_channels: int = 3, **kwargs):
            return Res2Net(Bottle2neck, [3, 4, 6, 3], in_channels=in_channels, baseWidth=26, scale=4, **kwargs)

        pranet_mod.res2net50_v1b_26w_4s = _scratch_res2net
        try:
            model = PraNet(channel=32, in_channels=in_channels)
        finally:
            pranet_mod.res2net50_v1b_26w_4s = orig_fn
    return model


def structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Official PraNet / F3Net weighted BCE + weighted IoU structure loss."""
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    prob = torch.sigmoid(pred)
    inter = ((prob * mask) * weit).sum(dim=(2, 3))
    union = ((prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def clip_gradient(optimizer: torch.optim.Optimizer, grad_clip: float) -> None:
    """Official PraNet element-wise gradient clamping."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


@torch.no_grad()
def predict_pranet_prob_maps(
    models: List[torch.nn.Module],
    records: List[SampleRecord],
    device: torch.device,
    img_size: int = 352,
    batch_size: int = 16,
    num_workers: int = 4,
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    """Run PraNet inference (single model or ensemble) using lateral_map_2 (outputs[-1])."""
    for m in models:
        m.eval()

    ds = PolypDAMDataset(
        records=records,
        input_mode="rgb_only",
        img_size=img_size,
        augment=False,
        return_orig_gt=True,
    )

    def collate_fn(batch):
        return {
            "input": torch.stack([b["input"] for b in batch], dim=0),
            "mask_orig": [b["mask_orig"] for b in batch],
            "orig_hw": [b["orig_hw"] for b in batch],
            "sample_id": [b["sample_id"] for b in batch],
        }

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    all_sids: List[str] = []
    all_probs: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []

    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        prob_sum = None
        for model in models:
            # PraNet returns (lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2)
            # Final refined output is lateral_map_2 (index -1)
            res2 = model(x)[-1]
            p = torch.sigmoid(res2.float())
            prob_sum = p if prob_sum is None else (prob_sum + p)
        prob_avg = (prob_sum / len(models)).cpu().numpy()  # (B, 1, img_size, img_size)

        for i in range(len(batch["sample_id"])):
            oh, ow = batch["orig_hw"][i]
            p_2d = cv2.resize(prob_avg[i, 0], (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            all_sids.append(batch["sample_id"][i])
            all_probs.append(p_2d)
            all_gts.append(batch["mask_orig"][i])

    return all_sids, all_probs, all_gts


def evaluate_pranet_on_records(
    models: List[torch.nn.Module],
    records: List[SampleRecord],
    dataset_name: str,
    device: torch.device,
    img_size: int = 352,
    threshold: float = 0.50,
) -> dict:
    sids, probs, gts = predict_pranet_prob_maps(
        models=models,
        records=records,
        device=device,
        img_size=img_size,
    )
    m2d = compute_2d_metrics_from_probs(probs, gts, threshold=threshold)
    m1024 = compute_1024pt_metrics_from_probs(sids, probs, dataset_name=dataset_name, threshold=threshold)
    return {
        "dataset": dataset_name,
        "threshold": threshold,
        "metrics_2d": {k: v for k, v in m2d.items() if not k.startswith("per_image_")},
        "metrics_1024pt": {k: v for k, v in m1024.items() if not k.startswith("per_image_")},
    }


def train_one_epoch(
    model: PraNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    img_size: int = 352,
    size_rates: Tuple[float, ...] = (0.75, 1.0, 1.25),
    clip: float = 0.5,
) -> dict:
    model.train()
    loss_total_sum = 0.0
    loss2_sum = 0.0
    n_steps = 0

    for imgs, gts in loader:
        imgs_base = imgs.to(device, non_blocking=True)
        gts_base = gts.to(device, non_blocking=True)

        for rate in size_rates:
            optimizer.zero_grad(set_to_none=True)
            trainsize = int(round(img_size * rate / 32.0) * 32)
            if trainsize != img_size:
                x = F.interpolate(imgs_base, size=(trainsize, trainsize), mode="bilinear", align_corners=False)
                y = F.interpolate(gts_base, size=(trainsize, trainsize), mode="nearest")
            else:
                x, y = imgs_base, gts_base

            lat5, lat4, lat3, lat2 = model(x)
            loss5 = structure_loss(lat5, y)
            loss4 = structure_loss(lat4, y)
            loss3 = structure_loss(lat3, y)
            loss2 = structure_loss(lat2, y)
            loss = loss2 + loss3 + loss4 + loss5

            loss.backward()
            if clip > 0:
                clip_gradient(optimizer, clip)
            optimizer.step()

            if rate == 1.0:
                loss_total_sum += float(loss.item())
                loss2_sum += float(loss2.item())
                n_steps += 1

    return {
        "train_loss_total": loss_total_sum / max(n_steps, 1),
        "train_loss_lat2": loss2_sum / max(n_steps, 1),
    }


def run_smoke_test(device: torch.device) -> None:
    print(f"Running PraNet smoke test on {device}...", flush=True)
    model = build_pranet_offline(pretrained=True, in_channels=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,} ({n_params / 1e6:.4f}M)", flush=True)
    print(f"Pretrained SHA256: {file_sha256(PRETRAINED_RES2NET_PATH)[:16]}...", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for sz in (256, 352, 448):
        x = torch.randn(16, 3, sz, sz, device=device)
        y = (torch.rand(16, 1, sz, sz, device=device) > 0.5).float()
        optimizer.zero_grad(set_to_none=True)
        outs = model(x)
        assert len(outs) == 4 and all(o.shape == y.shape for o in outs), [tuple(o.shape) for o in outs]
        loss = sum(structure_loss(o, y) for o in outs)
        loss.backward()
        clip_gradient(optimizer, 0.5)
        optimizer.step()
        print(f"  scale {sz}x{sz}: ok | loss={loss.item():.4f}", flush=True)

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"Smoke test PASSED | peak_cuda_mem={peak_mib:.1f} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0, help="Fold index 0..4")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--img_size", type=int, default=352)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.smoke_test:
        set_seed(args.seed)
        run_smoke_test(device)
        return

    if not args.out_dir:
        raise ValueError("--out_dir is required unless --smoke_test is set")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed + args.fold)

    folds = load_cv_folds()
    all_kvasir = build_kvasir_records()
    train_recs = [r for r in all_kvasir if folds[r.sample_id] != args.fold]
    val_recs = [r for r in all_kvasir if folds[r.sample_id] == args.fold]
    assert len(train_recs) == 800 and len(val_recs) == 200, (len(train_recs), len(val_recs))

    train_ds = PolypDAMDataset(
        records=train_recs,
        input_mode="rgb_only",
        img_size=args.img_size,
        augment=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    model = build_pranet_offline(pretrained=True, in_channels=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(args.warmup_epochs)
        progress = float(ep_idx - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    config = vars(args).copy()
    config["n_params"] = n_params
    config["n_params_millions"] = round(n_params / 1e6, 4)
    config["pretrained_backbone"] = "Res2Net-50_v1b_26w_4s (ImageNet)"
    config["pretrained_sha256"] = file_sha256(PRETRAINED_RES2NET_PATH)
    config["multiscale_rates"] = [0.75, 1.0, 1.25]
    config["augmentation"] = "PolypDAMDataset (hflip, vflip, rot90, affine +-15deg/0.9-1.1/+-5%, RGB brightness/contrast)"
    config["n_train"] = len(train_recs)
    config["n_val"] = len(val_recs)
    config["total_updates"] = args.epochs * len(train_loader) * 3
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"=== PraNet 5-Fold CV | fold={args.fold} gpu={args.gpu} "
        f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} params={n_params/1e6:.2f}M ===",
        flush=True,
    )

    log_csv = out_dir / "training_log.csv"
    log_fields = ["epoch", "lr", "train_loss_total", "train_loss_lat2", "epoch_sec", "eval_summary"]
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
            size_rates=(0.75, 1.0, 1.25),
            clip=args.clip,
        )
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        eval_summary = ""
        do_eval = (epoch == 1) or (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if do_eval:
            res = evaluate_pranet_on_records(
                models=[model],
                records=val_recs,
                dataset_name="kvasir",
                device=device,
                img_size=args.img_size,
                threshold=0.50,
            )
            m2 = res["metrics_2d"]
            m1 = res["metrics_1024pt"]
            eval_summary = (
                f"kvasir_fold{args.fold}: mDice={m2['mDice']:.4f} mIoU={m2['mIoU']:.4f} "
                f"pool2D={m2['pooled_polyp_iou']:.4f} MAE={m2['mae']:.4f} | "
                f"1024pt={m1['pooled_polyp_iou']:.4f} img1024={m1['mean_image_iou_all']:.4f}"
            )
            if m2["mDice"] > best_score:
                best_score = m2["mDice"]
                best_epoch = epoch
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "config": config},
                    out_dir / "best_checkpoint.pth",
                )
                (out_dir / "best_eval.json").write_text(
                    json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )

        print(
            f"[Fold {args.fold} Ep {epoch:02d}/{args.epochs:02d}] lr={cur_lr:.2e} "
            f"loss={tr['train_loss_total']:.4f} (lat2={tr['train_loss_lat2']:.4f}) t={ep_sec:.1f}s"
            + (f" | {eval_summary}" if eval_summary else ""),
            flush=True,
        )

        with open(log_csv, "a", newline="", encoding="utf-8") as fp:
            csv.DictWriter(fp, fieldnames=log_fields).writerow(
                {
                    "epoch": epoch,
                    "lr": f"{cur_lr:.6e}",
                    "train_loss_total": f"{tr['train_loss_total']:.6f}",
                    "train_loss_lat2": f"{tr['train_loss_lat2']:.6f}",
                    "epoch_sec": f"{ep_sec:.2f}",
                    "eval_summary": eval_summary,
                }
            )

    # Save strictly leak-zero final checkpoint
    torch.save(
        {"epoch": args.epochs, "model_state_dict": model.state_dict(), "config": config},
        out_dir / "final_checkpoint.pth",
    )
    final_eval = evaluate_pranet_on_records(
        models=[model],
        records=val_recs,
        dataset_name="kvasir",
        device=device,
        img_size=args.img_size,
        threshold=0.50,
    )
    final_eval["best_epoch_monitored"] = best_epoch
    final_eval["best_mDice_monitored"] = best_score
    final_eval["total_train_sec"] = round(time.perf_counter() - t_start, 2)
    (out_dir / "final_eval.json").write_text(
        json.dumps(final_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"=== Fold {args.fold} DONE in {final_eval['total_train_sec']/60.0:.2f} min | "
        f"final 2D mDice={final_eval['metrics_2d']['mDice']*100:.2f}% "
        f"1024pt pool={final_eval['metrics_1024pt']['pooled_polyp_iou']*100:.2f}% ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
