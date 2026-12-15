#!/usr/bin/env python3
"""Phase 4B: Leak-free grouped 5-fold CV runner for Proposed v3 (supports geo15/geo16 + Pseudo-LiDAR DR).

Strict CV Protocol (100% identical rigor to Phase 3 & Phase 3.5):
  - Uses cv_folds_candidate.csv (near-duplicate grouped, lesion-area stratified 5-fold split)
  - Outer test fold (200 images) is NEVER used during training, feature scaling, or model selection
  - geo9/geo10 q99 normalization params and sqrt class weights are computed ONLY on train fold (800 images)
  - Evaluates Final EMA checkpoint ONCE on outer test fold:
      * Canonical K=1 single-pass
      * Dihedral K=8 (4 Z-rotations x 2 X-flips)
      * RotFlip-Spatial K=10 (10 independent 1024-pt draws from dense valid FOV -> 5-NN onto canonical eval pixels)
      * Hybrid (0.5 Dihedral K=8 + 0.5 RotFlip-Spatial K=10)
  - Automatically skips completed folds cleanly.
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

import numpy as np
import torch
from PIL import Image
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

import build_kvasir_v2_dataset as v2
import eval_multisampling_tta as tta_mod
import build_geo15_dataset as g15
import build_geo16_dataset as g16
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import train_phase4b as t4b
from modality_ablation.runner_common import atomic_torch_save, seed_everything

CV_SPLIT_CSV = WORKSPACE / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--geo-kind", choices=("geo15", "geo16"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--use-dr", action="store_true")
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
    p.add_argument("--spatial-passes", type=int, default=10)
    p.add_argument("--base-seed", type=int, default=0)
    return p.parse_args()


def load_cv_fold_map() -> dict[str, int]:
    with CV_SPLIT_CSV.open("r", encoding="utf-8", newline="") as f:
        return {row["sample_id"]: int(row["fold"]) for row in csv.DictReader(f)}


def eval_rotflip_spatial_general(
    model: torch.nn.Module,
    sample_ids: np.ndarray,
    eval_px: np.ndarray,
    geo_kind: str,
    norm_params: dict[str, float],
    device: torch.device,
    num_passes: int = 10,
    knn: int = 5,
    seed: int = 0,
) -> np.ndarray:
    model.eval()
    n = len(sample_ids)
    in_ch = 15 if geo_kind == "geo15" else 16
    out_probs = np.zeros((n, 1024), dtype=np.float32)
    rng = np.random.default_rng(seed + 7777)

    for i, sid in enumerate(sample_ids):
        img_path, _ = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)
        if geo_kind == "geo15":
            xyz_norm, raw_map = g15.compute_geo9_maps(xyz, normals, valid, usable)
            scaled_map = g15.apply_geo9_norm(raw_map, norm_params)
            n_g = 9
        else:
            xyz_norm, raw_map = g16.compute_geo10_maps(xyz, normals, valid, usable)
            scaled_map = g16.apply_geo10_norm(raw_map, norm_params)
            n_g = 10

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_v = xyz_norm.reshape(-1, 3)[vflat]
        nrm_v = normals.reshape(-1, 3)[vflat]
        sg_v = scaled_map.reshape(-1, n_g)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]

        batch_clouds = np.zeros((num_passes, 1024, in_ch), dtype=np.float32)
        src_xy_list = []
        for k_i in range(num_passes):
            sel = rng.choice(len(pts_v), size=1024, replace=len(pts_v) < 1024)
            cloud = np.concatenate([pts_v[sel], nrm_v[sel], sg_v[sel]], axis=-1).astype(np.float32)
            ang = 2.0 * np.pi * (k_i / float(num_passes))
            fx = (k_i % 2 == 1)
            batch_clouds[k_i] = tr35.transform_pc_general(cloud, ang, fx, has_xyz_copy=False)
            src_xy_list.append(np.stack([px_x[sel], px_y[sel]], axis=-1))

        with torch.no_grad():
            seed_everything(seed + i)
            pl = []
            for st in range(0, num_passes, 4):
                bx = torch.from_numpy(batch_clouds[st:st + 4]).to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            probs_k = np.concatenate(pl, axis=0)

        out_probs[i] = tta_mod.knn_interpolate_2d(
            eval_px[i], np.concatenate(src_xy_list, axis=0), probs_k.reshape(-1), k=knn
        )
    return out_probs


def run_fold(args: argparse.Namespace, fold: int, fold_map: dict[str, int], device: torch.device) -> None:
    fold_dir = args.output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    eval_json = fold_dir / "outer_test_evaluation.json"
    if eval_json.is_file():
        print(f"[{args.name} fold {fold}] Already completed ({eval_json}), skipping.", flush=True)
        return

    t0 = time.perf_counter()
    fold_seed = args.base_seed + fold * 100
    seed_everything(fold_seed)

    if args.geo_kind == "geo15":
        fixed_npz = P35_ROOT / "datasets/kvasir_raw15_fixed1024.npz"
        pool_npz = P35_ROOT / "datasets/kvasir_raw15_cv_pool16k.npz"
        raw_key = "raw_geo9"
        in_ch = 15
        elev_indices = (11, 12, 13)
    else:
        fixed_npz = P4B_ROOT / "datasets/kvasir_raw16_fixed1024.npz"
        pool_npz = P4B_ROOT / "datasets/kvasir_raw16_cv_pool16k.npz"
        raw_key = "raw_geo10"
        in_ch = 16
        elev_indices = (11, 12, 13, 14, 15)

    with np.load(fixed_npz) as fz:
        sample_ids = fz["sample_ids"].astype(str)
        fix_pts = np.asarray(fz["points"], dtype=np.float32)
        fix_nrm = np.asarray(fz["normals"], dtype=np.float32)
        fix_raw = np.asarray(fz[raw_key], dtype=np.float32)
        fix_lbl = np.asarray(fz["point_labels"], dtype=np.int64)
        fix_px = np.asarray(fz["pixel_xy"], dtype=np.int32)

    folds_arr = np.array([fold_map[s] for s in sample_ids], dtype=np.int64)
    tr_idx = np.flatnonzero(folds_arr != fold)
    te_idx = np.flatnonzero(folds_arr == fold)

    if args.geo_kind == "geo15":
        norm_params = g15.fit_geo9_norm_params(fix_raw[tr_idx])
    else:
        norm_params = g16.fit_geo10_norm_params(fix_raw[tr_idx])

    with np.load(pool_npz) as pz:
        p_pts = np.asarray(pz["points"][tr_idx], dtype=np.float32)
        p_nrm = np.asarray(pz["normals"][tr_idx], dtype=np.float32)
        p_raw = np.asarray(pz[raw_key][tr_idx], dtype=np.float32)
        p_lbl = np.asarray(pz["point_labels"][tr_idx], dtype=np.uint8)
        p_px = np.asarray(pz["pixel_xy"][tr_idx], dtype=np.int16)

    p_scaled = g15.apply_geo9_norm(p_raw, norm_params) if args.geo_kind == "geo15" else g16.apply_geo10_norm(p_raw, norm_params)
    pool_feats = np.concatenate([p_pts, p_nrm, p_scaled], axis=-1).astype(np.float16)
    del p_pts, p_nrm, p_raw, p_scaled

    counts = np.bincount(p_lbl.ravel(), minlength=2).astype(np.float64)
    w_raw = 1.0 / np.maximum(counts, 1.0)
    w_full = (w_raw / w_raw.sum()) * 2.0
    w_sqrt = np.sqrt(w_full)
    w_sqrt = (w_sqrt / w_sqrt.sum()) * 2.0
    full_cw = torch.tensor(w_full, dtype=torch.float32, device=device)
    sqrt_cw = torch.tensor(w_sqrt, dtype=torch.float32, device=device)

    train_ds = tr35.PoolResamplingDataset(pool_feats, p_lbl, p_px, 1024, fold_seed, mode="jittered_grid")
    gen = torch.Generator()
    gen.manual_seed(fold_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen, num_workers=0)

    model = models_v2.build_model(args.arch, input_channels=in_ch, num_classes=2, input_points=1024).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    print(
        f"[{args.name} fold {fold}] geo={args.geo_kind} use_dr={args.use_dr} arch={args.arch} ep={args.epochs}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        nb = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bx, by = t4b.apply_aug_with_dr(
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
        if ep == 1 or ep % 20 == 0 or ep == args.epochs:
            print(
                f"[{args.name} fold {fold}] Ep {ep:3d}/{args.epochs} lr={cur_lr:.5f} "
                f"tr_loss={loss_sum/max(1,nb):.4f} ({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )

    ckpt_meta = {
        "name": args.name,
        "fold": fold,
        "epoch": args.epochs,
        "fold_seed": fold_seed,
        "arch": args.arch,
        "geo_kind": args.geo_kind,
        "input_channels": in_ch,
        "use_dr": args.use_dr,
        "class_weights_sqrt": [float(x) for x in w_sqrt],
        "train_only_norm_params": norm_params,
        "train_only_geo9_norm_params": norm_params if args.geo_kind == "geo15" else None,
    }
    atomic_torch_save({"model_state_dict": model.state_dict(), **ckpt_meta}, fold_dir / "final_checkpoint.pth")
    atomic_torch_save({"model_state_dict": ema_model.state_dict(), **ckpt_meta}, fold_dir / "final_ema_checkpoint.pth")

    te_scaled = g15.apply_geo9_norm(fix_raw[te_idx], norm_params) if args.geo_kind == "geo15" else g16.apply_geo10_norm(fix_raw[te_idx], norm_params)
    te_feats = np.concatenate([fix_pts[te_idx], fix_nrm[te_idx], te_scaled], axis=-1).astype(np.float32)
    te_tgts = fix_lbl[te_idx]
    te_ids = sample_ids[te_idx]
    te_px = fix_px[te_idx]

    p_k1 = tr35.predict_k1(ema_model, te_feats, device, seed=fold_seed)
    p_d8 = tr35.predict_dihedral_k8(ema_model, te_feats, device, has_xyz_copy=False, seed=fold_seed)
    p_sp = eval_rotflip_spatial_general(
        ema_model, te_ids, te_px, args.geo_kind, norm_params, device, num_passes=args.spatial_passes, knn=5, seed=fold_seed
    )
    p_hyb = 0.5 * p_d8 + 0.5 * p_sp
    p_raw_k1 = tr35.predict_k1(model, te_feats, device, seed=fold_seed)

    np.savez_compressed(
        fold_dir / "oof_predictions.npz",
        sample_ids=te_ids, targets=te_tgts,
        probs_k1=p_k1, probs_dihedral8=p_d8, probs_rotflip_spatial=p_sp,
        probs_hybrid_rf=p_hyb, probs_raw_k1=p_raw_k1,
    )
    out = {
        "name": args.name, "fold": fold,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "geo_kind": args.geo_kind, "use_dr": args.use_dr,
        "raw_final_k1_th050": pri_s.metrics_at_threshold(p_raw_k1, te_tgts, 0.50),
        "ema_k1_th050": pri_s.metrics_at_threshold(p_k1, te_tgts, 0.50),
        "ema_dihedral8_th050": pri_s.metrics_at_threshold(p_d8, te_tgts, 0.50),
        "ema_rotflip_spatial_th050": pri_s.metrics_at_threshold(p_sp, te_tgts, 0.50),
        "ema_hybrid_rf_th050": pri_s.metrics_at_threshold(p_hyb, te_tgts, 0.50),
    }
    eval_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== [{args.name} fold {fold}] DONE in {out['elapsed_seconds']:.1f}s ===\n"
        f"  EMA K1={out['ema_k1_th050']['polyp_iou']*100:.2f}% | Dih8={out['ema_dihedral8_th050']['polyp_iou']*100:.2f}% | "
        f"RFSp10={out['ema_rotflip_spatial_th050']['polyp_iou']*100:.2f}% | HybRF={out['ema_hybrid_rf_th050']['polyp_iou']*100:.2f}%",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_map = load_cv_fold_map()
    device = torch.device("cuda")
    for fold in args.folds:
        run_fold(args, fold, fold_map, device)


if __name__ == "__main__":
    main()
