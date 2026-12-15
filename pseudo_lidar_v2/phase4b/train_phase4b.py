#!/usr/bin/env python3
"""Phase 4B screening trainer: extends Phase 3.5 Proposed v2 with Pseudo-LiDAR Domain Randomization & geo16.

Supports exact 1-to-1 controlled screening against d1_proposed_v2_msg_grid_augv2_180ep on Kvasir fixed 800/200 split,
plus automatic zero-shot evaluation on BOTH external CVC-ClinicDB (612) and ETIS-LaribPolypDB (196) right at completion!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
P4B_ROOT = V2_ROOT / "phase4b"
POINTNET_REPO = WORKSPACE / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(P4_ROOT))
sys.path.insert(0, str(P4B_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import domain_randomization as dr_mod
import build_geo15_dataset as g15
import build_geo16_dataset as g16
from modality_ablation.runner_common import atomic_torch_save, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--geo-kind", choices=("geo15", "geo16"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--use-dr", action="store_true", help="Enable physically consistent Pseudo-LiDAR Domain Randomization")
    p.add_argument("--dr-prob", type=float, default=0.75)
    p.add_argument("--dr-fov-min", type=float, default=70.0)
    p.add_argument("--dr-fov-max", type=float, default=130.0)
    p.add_argument("--dr-z-min", type=float, default=0.75)
    p.add_argument("--dr-z-max", type=float, default=1.35)
    p.add_argument("--arch", choices=("ssg_fp1skip", "msg_fp1skip"), default="msg_fp1skip")
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=5)
    return p.parse_args()


def apply_aug_with_dr(
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    use_dr: bool,
    dr_prob: float,
    fov_range: tuple[float, float],
    z_range: tuple[float, float],
    elev_indices: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Pseudo-LiDAR Domain Randomization (in canonical camera frame) BEFORE 3D Aug v2."""
    x = batch_x
    if use_dr:
        x = dr_mod.apply_pseudo_lidar_domain_randomization(
            x,
            fov_range_deg=fov_range,
            z_contrast_range=z_range,
            elev_indices=elev_indices,
            prob=dr_prob,
        )
    # Apply 3D Aug v2 (Z-roll, X/Y flip, Pitch/Yaw +-12 deg, scale, jitter, label-consistent Random Dropout)
    # Note: when DR already applies strong Z contrast [0.75, 1.35], we apply v2 cleanly (its mild +-15% Z jitter
    # acts only on residual, or we keep identical v2 function for clean 1-factor control!)
    return tr35.apply_3d_augmentation(x, batch_y, mode="v2", has_xyz_copy=False)


def eval_external_dataset(
    model: torch.nn.Module,
    npz_path: Path,
    geo_kind: str,
    norm_params: dict[str, float],
    device: torch.device,
) -> dict[str, Any]:
    with np.load(npz_path) as z:
        pts = np.asarray(z["points"], dtype=np.float32)
        nrm = np.asarray(z["normals"], dtype=np.float32)
        tgts = np.asarray(z["point_labels"], dtype=np.int64)
        if geo_kind == "geo15":
            sc = g15.apply_geo9_norm(np.asarray(z["raw_geo9"], dtype=np.float32), norm_params)
        else:
            sc = g16.apply_geo10_norm(np.asarray(z["raw_geo10"], dtype=np.float32), norm_params)
    feats = np.concatenate([pts, nrm, sc], axis=-1).astype(np.float32)
    pk1 = tr35.predict_k1(model, feats, device, seed=0)
    pd8 = tr35.predict_dihedral_k8(model, feats, device, has_xyz_copy=False, seed=0)
    return {
        "k1_th050": pri_s.metrics_at_threshold(pk1, tgts, 0.50),
        "dihedral8_th050": pri_s.metrics_at_threshold(pd8, tgts, 0.50),
    }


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

    if args.geo_kind == "geo15":
        ds_path = P35_ROOT / "datasets/kvasir_geo15_fixed_split.npz"
        pool_path = P35_ROOT / "datasets/kvasir_geo15_fixed_pool16k.npz"
        manifest_path = P35_ROOT / "datasets/geo15_manifest.json"
        cvc_npz = P35_ROOT / "datasets/cvc_raw15_test.npz"
        etis_npz = P4_ROOT / "datasets/etis_raw15_test.npz"
        elev_indices = (11, 12, 13)
    else:
        ds_path = P4B_ROOT / "datasets/kvasir_geo16_fixed_split.npz"
        pool_path = P4B_ROOT / "datasets/kvasir_geo16_fixed_pool16k.npz"
        manifest_path = P4B_ROOT / "datasets/geo16_manifest.json"
        cvc_npz = P4B_ROOT / "datasets/cvc_raw16_test.npz"
        etis_npz = P4B_ROOT / "datasets/etis_raw16_test.npz"
        elev_indices = (11, 12, 13, 14, 15)

    norm_params = json.loads(manifest_path.read_text(encoding="utf-8"))["fixed_split_train_only_norm_params"]
    features, labels, sample_ids, splits, _ = tr35.load_fixed_split_dataset(ds_path)
    in_ch = int(features.shape[2])
    val_idx = np.flatnonzero(splits == "validation")
    val_feats = features[val_idx]
    val_labels = labels[val_idx]

    with np.load(pool_path) as pz:
        pool_feats = np.asarray(pz["train_pool_features"])
        pool_labels = np.asarray(pz["train_pool_labels"])
        pool_px = np.asarray(pz["train_pool_pixel_xy"])

    train_ds = tr35.PoolResamplingDataset(pool_feats, pool_labels, pool_px, 1024, args.seed, mode="jittered_grid")
    counts = np.bincount(pool_labels.ravel(), minlength=2).astype(np.float64)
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
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.name}] geo={args.geo_kind} in_ch={in_ch} arch={args.arch} params={n_params:,} "
        f"use_dr={args.use_dr} (p={args.dr_prob}, fov=[{args.dr_fov_min},{args.dr_fov_max}], "
        f"z=[{args.dr_z_min},{args.dr_z_max}], elev={elev_indices}) ep={args.epochs}",
        flush=True,
    )

    history = []
    best_ema_iou = -1.0
    best_ema_ep = 0

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        nb = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bx, by = apply_aug_with_dr(
                bx, by, args.use_dr, args.dr_prob,
                (args.dr_fov_min, args.dr_fov_max), (args.dr_z_min, args.dr_z_max), elev_indices
            )
            optimizer.zero_grad(set_to_none=True)
            lp, _ = model(bx.transpose(2, 1).contiguous())
            loss = tr35.compute_loss(lp, by, full_cw, sqrt_cw, "softw_ce_per_image_dice", 0.5)
            loss.backward()
            optimizer.step()
            step_num = (ep - 1) * len(train_loader) + nb + 1
            eff_decay = min(args.ema_decay, (1.0 + step_num) / (10.0 + step_num))
            tr35.update_ema(ema_model, model, eff_decay)
            loss_sum += float(loss.item())
            nb += 1

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        tr_loss = loss_sum / max(1, nb)

        do_val = (ep % args.val_every == 0) or (ep > args.epochs - 5) or (ep == 1)
        row: dict[str, Any] = {"epoch": ep, "lr": cur_lr, "train_loss": round(tr_loss, 5), "sec": round(time.perf_counter() - ep_t0, 2)}
        if do_val:
            p_raw = tr35.predict_k1(model, val_feats, device, seed=0)
            p_ema = tr35.predict_k1(ema_model, val_feats, device, seed=0)
            mr = pri_s.metrics_at_threshold(p_raw, val_labels, 0.50)
            me = pri_s.metrics_at_threshold(p_ema, val_labels, 0.50)
            row["val_k1_iou"] = mr["polyp_iou"]
            row["ema_k1_iou"] = me["polyp_iou"]
            row["ema_img_iou"] = me["per_image_mean_polyp_iou"]
            if me["polyp_iou"] > best_ema_iou:
                best_ema_iou = me["polyp_iou"]
                best_ema_ep = ep
                atomic_torch_save({"epoch": ep, "model_state_dict": ema_model.state_dict(), "args": vars(args)}, args.output_dir / "best_ema_checkpoint.pth")
            print(
                f"[{args.name}] Ep {ep:3d}/{args.epochs} lr={cur_lr:.5f} tr={tr_loss:.4f} "
                f"val={mr['polyp_iou']*100:.2f}% | ema={me['polyp_iou']*100:.2f}% "
                f"(P={me['polyp_precision']*100:.1f}% R={me['polyp_recall']*100:.1f}% img={me['per_image_mean_polyp_iou']*100:.2f}%) ({row['sec']:.1f}s)",
                flush=True,
            )
        history.append(row)

    ckpt_meta = {
        "name": args.name,
        "epoch": args.epochs,
        "arch": args.arch,
        "geo_kind": args.geo_kind,
        "input_channels": in_ch,
        "use_dr": args.use_dr,
        "train_only_norm_params": norm_params,
    }
    atomic_torch_save({"model_state_dict": model.state_dict(), **ckpt_meta}, args.output_dir / "final_checkpoint.pth")
    atomic_torch_save({"model_state_dict": ema_model.state_dict(), **ckpt_meta}, args.output_dir / "final_ema_checkpoint.pth")

    # Full screening evaluation on Kvasir Val + External CVC (612) + External ETIS (196)
    p_k1 = tr35.predict_k1(ema_model, val_feats, device, seed=0)
    p_d8 = tr35.predict_dihedral_k8(ema_model, val_feats, device, has_xyz_copy=False, seed=0)
    kvasir_eval = {
        "k1_th050": pri_s.metrics_at_threshold(p_k1, val_labels, 0.50),
        "dihedral8_th050": pri_s.metrics_at_threshold(p_d8, val_labels, 0.50),
    }
    print(f"[{args.name}] Evaluating zero-shot on CVC-ClinicDB (612) & ETIS (196)...", flush=True)
    cvc_eval = eval_external_dataset(ema_model, cvc_npz, args.geo_kind, norm_params, device)
    etis_eval = eval_external_dataset(ema_model, etis_npz, args.geo_kind, norm_params, device)

    summary = {
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "geo_kind": args.geo_kind,
        "input_channels": in_ch,
        "use_dr": args.use_dr,
        "best_ema_k1_iou": best_ema_iou,
        "best_ema_epoch": best_ema_ep,
        "kvasir_ema": kvasir_eval,
        "cvc_zeroshot_ema": cvc_eval,
        "etis_zeroshot_ema": etis_eval,
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== [{args.name}] DONE in {summary['elapsed_seconds']:.1f}s ===\n"
        f"  Kvasir EMA : K1={kvasir_eval['k1_th050']['polyp_iou']*100:.2f}% (img={kvasir_eval['k1_th050']['per_image_mean_polyp_iou']*100:.2f}%) | Dih8={kvasir_eval['dihedral8_th050']['polyp_iou']*100:.2f}%\n"
        f"  CVC    EMA : K1={cvc_eval['k1_th050']['polyp_iou']*100:.2f}% | Dih8={cvc_eval['dihedral8_th050']['polyp_iou']*100:.2f}% (img={cvc_eval['dihedral8_th050']['per_image_mean_polyp_iou']*100:.2f}%)\n"
        f"  ETIS   EMA : K1={etis_eval['k1_th050']['polyp_iou']*100:.2f}% | Dih8={etis_eval['dihedral8_th050']['polyp_iou']*100:.2f}% (img={etis_eval['dihedral8_th050']['per_image_mean_polyp_iou']*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
