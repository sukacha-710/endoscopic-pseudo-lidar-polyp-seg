#!/usr/bin/env python3
"""Phase 4C — Step 2: Leak-free Stage 2 Coarse-to-Fine Local-Zoom PointNet++ MSG Refiner.

Strictly within the pure-3D Pseudo-LiDAR -> PointNet++ pipeline (ZERO RGB color, ZERO leakage):
  - For each CV fold k (using cv_folds_candidate.csv):
      * Trains ONLY on fold k's 800 training images (from kvasir_raw15_cv_pool16k.npz with fold k's train-only q99)
      * Warm-starts from Stage 1 fold k's own final_ema_checkpoint.pth (which also never saw fold k!)
      * Every epoch, generates zoomed 1024-pt local ROI point clouds per train image:
          - 75% Positive Zoomed-Polyp ROI: jittered padded bbox around GT polyp (25%-60% of image dim)
          - 25% Hard-Negative / Random Mucosal Crop (teaches Stage 2 to reject Stage 1 fold false positives!)
        and re-normalizes cropped 3D coordinates to the local unit sphere (3x-6x higher 3D point resolution!).
      * Evaluates ONCE on fold k's 200 outer test images using ONLY Stage 1 fold k's OOF ROI proposals:
          - For images with candidate ROI area <= 0.65, runs Stage 2 (K=6 RotFlip local-zoom passes -> 5-NN)
            and blends inside the ROI with Stage 1 probabilities (alpha=0.50 canonical + diagnostic alpha sweep).
          - Also saves per-fold Stage 2 checkpoint & OOF refined probabilities cleanly.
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
P4C_ROOT = V2_ROOT / "phase4c"
POINTNET_REPO = WORKSPACE / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(P4_ROOT))
sys.path.insert(0, str(P4C_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15
import eval_multisampling_tta as tta_mod
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import eval_etis_v2 as etis_v2
import step1_zeroshot_zoom_tta as zs_mod
from modality_ablation.runner_common import atomic_torch_save, seed_everything

CV_SPLIT_CSV = WORKSPACE / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"
STAGE1_CV_DIR = P35_ROOT / "cv_runs/proposed_v2_msg_geo15_180ep"
RAW15_FIXED_NPZ = P35_ROOT / "datasets/kvasir_raw15_fixed1024.npz"
RAW15_POOL_NPZ = P35_ROOT / "datasets/kvasir_raw15_cv_pool16k.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, default="stage2_zoom_msg_geo15_80ep")
    p.add_argument("--output-dir", type=Path, default=P4C_ROOT / "stage2_cv_runs/stage2_zoom_msg_geo15_80ep")
    p.add_argument("--folds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--neg-crop-prob", type=float, default=0.25)
    p.add_argument("--zoom-passes", type=int, default=6)
    p.add_argument("--base-seed", type=int, default=0)
    return p.parse_args()


def load_cv_fold_map() -> dict[str, int]:
    with CV_SPLIT_CSV.open("r", encoding="utf-8", newline="") as f:
        return {row["sample_id"]: int(row["fold"]) for row in csv.DictReader(f)}


class ZoomROIPoolDataset(Dataset):
    """Per-epoch zoomed local-ROI 1024-pt crop generator from 16k pool (with local unit-sphere normalization)."""

    def __init__(
        self,
        pool_feats: np.ndarray,
        pool_labels: np.ndarray,
        pool_px: np.ndarray,
        num_points: int = 1024,
        neg_crop_prob: float = 0.25,
        base_seed: int = 0,
    ):
        self.pool_feats = pool_feats    # (N, 16384, 15) float16
        self.pool_labels = pool_labels  # (N, 16384) uint8
        self.pool_px = pool_px          # (N, 16384, 2) int16
        self.num_points = num_points
        self.neg_crop_prob = neg_crop_prob
        self.base_seed = base_seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.pool_feats.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 131071 + idx)
        xy = self.pool_px[idx].astype(np.float32)
        lbl = self.pool_labels[idx]
        x, y = xy[:, 0], xy[:, 1]
        xmin_all, xmax_all = float(x.min()), float(x.max())
        ymin_all, ymax_all = float(y.min()), float(y.max())
        w_span = max(xmax_all - xmin_all, 1.0)
        h_span = max(ymax_all - ymin_all, 1.0)

        pos_mask = lbl == 1
        use_neg = (rng.random() < self.neg_crop_prob) or (int(pos_mask.sum()) < 4)

        if not use_neg:
            px_p, py_p = x[pos_mask], y[pos_mask]
            x0, x1 = float(px_p.min()), float(px_p.max())
            y0, y1 = float(py_p.min()), float(py_p.max())
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)

            # Random context margin & slight center jitter matching Stage 1 ROI proposals
            pad_f = float(rng.uniform(0.10, 0.28))
            pad_x = max(pad_f * w_span, float(rng.uniform(0.25, 0.55)) * bw)
            pad_y = max(pad_f * h_span, float(rng.uniform(0.25, 0.55)) * bh)
            cx = 0.5 * (x0 + x1) + float(rng.uniform(-0.15, 0.15)) * max(bw, 0.15 * w_span)
            cy = 0.5 * (y0 + y1) + float(rng.uniform(-0.15, 0.15)) * max(bh, 0.15 * h_span)

            min_frac = float(rng.uniform(0.26, 0.48))
            half_w = max(0.5 * bw + pad_x, 0.5 * min_frac * w_span)
            half_h = max(0.5 * bh + pad_y, 0.5 * min_frac * h_span)
            # Cap crop at 72% of span so Stage 2 specializes in zoomed/medium views
            half_w = min(half_w, 0.36 * w_span)
            half_h = min(half_h, 0.36 * h_span)

            bx0, bx1 = max(xmin_all, cx - half_w), min(xmax_all, cx + half_w)
            by0, by1 = max(ymin_all, cy - half_h), min(ymax_all, cy + half_h)
        else:
            # Random hard-negative / off-center mucosal crop (30%-55% of image span)
            cw = float(rng.uniform(0.30, 0.55)) * w_span
            ch = float(rng.uniform(0.30, 0.55)) * h_span
            bx0 = float(rng.uniform(xmin_all, max(xmin_all + 1.0, xmax_all - cw)))
            by0 = float(rng.uniform(ymin_all, max(ymin_all + 1.0, ymax_all - ch)))
            bx1, by1 = bx0 + cw, by0 + ch

        in_box = np.flatnonzero((x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1))
        if len(in_box) < 128:
            # Fallback to full pool if degenerate corner box
            in_box = np.arange(len(x))

        # Stratified jittered grid inside the local ROI crop
        sel_local = rng.choice(in_box, size=self.num_points, replace=len(in_box) < self.num_points)
        feat = self.pool_feats[idx, sel_local].astype(np.float32).copy()
        y_sel = lbl[sel_local].astype(np.int64)

        # Re-normalize cropped 3D coordinates (ch 0..2) to local unit sphere!
        # Mathematically identical to normalizing raw XYZ inside the crop.
        pts = feat[:, 0:3]
        pts = pts - pts.mean(axis=0, keepdims=True)
        rad = max(float(np.max(np.linalg.norm(pts, axis=-1))), 1e-6)
        feat[:, 0:3] = pts / rad

        return torch.from_numpy(feat), torch.from_numpy(y_sel)


def infer_stage2_zoom_on_kvasir_fold(
    stage2_model: torch.nn.Module,
    norm_params: dict[str, float],
    sample_ids: np.ndarray,
    eval_px: np.ndarray,
    stage1_probs: np.ndarray,
    device: torch.device,
    k_passes: int = 6,
    max_roi_area: float = 0.65,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Stage 2 Local-Zoom Refiner on Stage 1 proposed ROIs; returns (stage2_raw_probs, roi_mask)."""
    stage2_model.eval()
    n = len(sample_ids)
    out_probs = stage1_probs.copy()
    roi_masks = np.zeros((n, 1024), dtype=bool)
    rng = np.random.default_rng(seed + 4242)

    for i, sid in enumerate(sample_ids):
        img_path, _ = v2.find_image_and_mask(str(sid))
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(v2.DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        x0, y0, x1, y1, area_frac = zs_mod.propose_roi_box_from_stage1(eval_px[i], stage1_probs[i], h, w)
        in_roi_eval = (
            (eval_px[i, :, 0] >= x0) & (eval_px[i, :, 0] <= x1) &
            (eval_px[i, :, 1] >= y0) & (eval_px[i, :, 1] <= y1)
        )
        if area_frac > max_roi_area or int(in_roi_eval.sum()) < 4:
            continue

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        _, raw9_map = g15.compute_geo9_maps(xyz, normals, valid, usable)
        s9_map = g15.apply_geo9_norm(raw9_map, norm_params)

        yy, xx = np.indices((h, w), dtype=np.int32)
        roi_2d = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        roi_valid = np.flatnonzero((valid & roi_2d).reshape(-1))
        if len(roi_valid) < 64:
            continue

        xyz_flat = xyz.reshape(-1, 3)
        nrm_flat = normals.reshape(-1, 3)
        s9_flat = s9_map.reshape(-1, 9)
        px_x_flat = xx.reshape(-1)
        px_y_flat = yy.reshape(-1)

        clouds = np.zeros((k_passes, 1024, 15), dtype=np.float32)
        xy_list = []
        for k_i in range(k_passes):
            sel = rng.choice(roi_valid, size=1024, replace=len(roi_valid) < 1024)
            local_pts = v2.normalize_points(xyz_flat[sel])
            cloud = np.concatenate([local_pts, nrm_flat[sel], s9_flat[sel]], axis=-1).astype(np.float32)
            ang = 2.0 * np.pi * (k_i / float(k_passes))
            fx = (k_i % 2 == 1)
            clouds[k_i] = tr35.transform_pc_general(cloud, ang, fx, has_xyz_copy=False)
            xy_list.append(np.stack([px_x_flat[sel], px_y_flat[sel]], axis=-1))

        with torch.no_grad():
            seed_everything(seed + i)
            pl = []
            for st in range(0, k_passes, 3):
                bx = torch.from_numpy(clouds[st:st + 3]).to(device).transpose(2, 1).contiguous()
                lp, _ = stage2_model(bx)
                pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            pk = np.concatenate(pl, axis=0)

        roi_masks[i] = in_roi_eval
        out_probs[i, in_roi_eval] = tta_mod.knn_interpolate_2d(
            eval_px[i, in_roi_eval], np.concatenate(xy_list, axis=0), pk.reshape(-1), k=5
        )
    return out_probs, roi_masks


def run_fold(args: argparse.Namespace, fold: int, fold_map: dict[str, int], device: torch.device) -> None:
    fold_dir = args.output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    eval_json = fold_dir / "stage2_outer_eval.json"
    if eval_json.is_file():
        print(f"[{args.name} fold {fold}] Already completed ({eval_json}), skipping.", flush=True)
        return

    t0 = time.perf_counter()
    fold_seed = args.base_seed + fold * 100 + 77
    seed_everything(fold_seed)

    # Load Stage 1 fold k checkpoint (strictly train-only for fold k!)
    s1_dir = STAGE1_CV_DIR / f"fold_{fold}"
    s1_ckpt = torch.load(s1_dir / "final_ema_checkpoint.pth", map_location=device, weights_only=False)
    norm_params = s1_ckpt["train_only_geo9_norm_params"]
    s1_oof = np.load(s1_dir / "oof_predictions.npz")

    with np.load(RAW15_FIXED_NPZ) as fz:
        sample_ids = fz["sample_ids"].astype(str)
        fix_px = np.asarray(fz["pixel_xy"], dtype=np.int32)
    id_to_px = {str(s): fix_px[i] for i, s in enumerate(sample_ids)}

    folds_arr = np.array([fold_map[s] for s in sample_ids], dtype=np.int64)
    tr_idx = np.flatnonzero(folds_arr != fold)

    with np.load(RAW15_POOL_NPZ) as pz:
        p_pts = np.asarray(pz["points"][tr_idx], dtype=np.float32)
        p_nrm = np.asarray(pz["normals"][tr_idx], dtype=np.float32)
        p_raw9 = np.asarray(pz["raw_geo9"][tr_idx], dtype=np.float32)
        p_lbl = np.asarray(pz["point_labels"][tr_idx], dtype=np.uint8)
        p_px = np.asarray(pz["pixel_xy"][tr_idx], dtype=np.int16)

    p_s9 = g15.apply_geo9_norm(p_raw9, norm_params)
    pool_feats = np.concatenate([p_pts, p_nrm, p_s9], axis=-1).astype(np.float16)
    del p_pts, p_nrm, p_raw9, p_s9

    # Balanced class weights (unweighted or mild sqrt weight for Stage 2 since zoomed crops have higher polyp density!)
    # Note: In zoomed crops, polyps occupy ~25-40% of points instead of 18%, so unweighted CE + Per-Image Dice
    # prevents Stage 2 from over-predicting on small lesions & boosts Precision!
    full_cw = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    sqrt_cw = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)

    train_ds = ZoomROIPoolDataset(
        pool_feats, p_lbl, p_px, num_points=1024, neg_crop_prob=args.neg_crop_prob, base_seed=fold_seed
    )
    gen = torch.Generator()
    gen.manual_seed(fold_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen, num_workers=0)

    # Warm-start Stage 2 MSG from Stage 1 fold k's own EMA weights (100% leak-free!)
    model = models_v2.build_model("msg_fp1skip", input_channels=15, num_classes=2, input_points=1024).to(device)
    model.load_state_dict(s1_ckpt["model_state_dict"], strict=True)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    print(
        f"[{args.name} fold {fold}] Warm-started from Stage 1 fold {fold} | ep={args.epochs} lr={args.lr} "
        f"neg_crop={args.neg_crop_prob} loss=unweighted_ce_per_image_dice",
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
            bx, by = tr35.apply_3d_augmentation(bx, by, mode="v2", has_xyz_copy=False)
            optimizer.zero_grad(set_to_none=True)
            lp, _ = model(bx.transpose(2, 1).contiguous())
            loss = tr35.compute_loss(lp, by, full_cw, sqrt_cw, "unweighted_ce_per_image_dice", 0.5)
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
        "name": args.name, "fold": fold, "epoch": args.epochs, "arch": "msg_fp1skip",
        "input_channels": 15, "train_only_geo9_norm_params": norm_params,
    }
    atomic_torch_save({"model_state_dict": model.state_dict(), **ckpt_meta}, fold_dir / "stage2_final_checkpoint.pth")
    atomic_torch_save({"model_state_dict": ema_model.state_dict(), **ckpt_meta}, fold_dir / "stage2_final_ema_checkpoint.pth")

    # Evaluate on fold k outer test using ONLY Stage 1 fold k OOF proposals!
    te_ids = s1_oof["sample_ids"].astype(str)
    te_tgts = np.asarray(s1_oof["targets"], dtype=np.int64)
    s1_hyb = np.asarray(s1_oof["probs_hybrid_rf"], dtype=np.float32)
    te_px = np.stack([id_to_px[s] for s in te_ids], axis=0)

    s2_raw, roi_masks = infer_stage2_zoom_on_kvasir_fold(
        ema_model, norm_params, te_ids, te_px, s1_hyb, device, k_passes=args.zoom_passes, max_roi_area=0.65, seed=fold_seed
    )

    np.savez_compressed(
        fold_dir / "stage2_oof_predictions.npz",
        sample_ids=te_ids, targets=te_tgts,
        probs_stage1_hyb=s1_hyb, probs_stage2_zoom=s2_raw, roi_masks=roi_masks,
    )

    s1_m = pri_s.metrics_at_threshold(s1_hyb, te_tgts, 0.50)
    s1_sb = etis_v2.stratified_etis_size_stats((s1_hyb >= 0.50).astype(np.int64), te_tgts)
    blends = {}
    for alpha in (0.3, 0.5, 0.7, 1.0):
        bl = s1_hyb.copy()
        bl[roi_masks] = alpha * s2_raw[roi_masks] + (1.0 - alpha) * s1_hyb[roi_masks]
        blends[f"alpha_{alpha:.1f}"] = {
            "overall": pri_s.metrics_at_threshold(bl, te_tgts, 0.50),
            "size_bins": etis_v2.stratified_etis_size_stats((bl >= 0.50).astype(np.int64), te_tgts),
        }

    out = {
        "name": args.name, "fold": fold,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zoomed_images_count": int(roi_masks.any(axis=1).sum()),
        "stage1_baseline": s1_m,
        "stage1_size_bins": s1_sb,
        "stage2_blends": blends,
    }
    eval_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n=== [{args.name} fold {fold}] DONE in {out['elapsed_seconds']:.1f}s (zoomed {out['zoomed_images_count']}/200) ===\n"
        f"  Stage 1 HybRF : IoU={s1_m['polyp_iou']*100:.2f}% (img={s1_m['per_image_mean_polyp_iou']*100:.2f}%) | "
        f"1-31pts={s1_sb.get('1_31_pts',{}).get('pooled_polyp_iou')}% (P={s1_sb.get('1_31_pts',{}).get('precision')}% R={s1_sb.get('1_31_pts',{}).get('recall')}%)",
        flush=True,
    )
    for k, v in blends.items():
        m = v["overall"]
        sm = v["size_bins"].get("1_31_pts", {})
        print(
            f"  Stage 2 {k:9s}: IoU={m['polyp_iou']*100:.2f}% (img={m['per_image_mean_polyp_iou']*100:.2f}%) | "
            f"1-31pts={sm.get('pooled_polyp_iou')}% (P={sm.get('precision')}% R={sm.get('recall')}%)",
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
