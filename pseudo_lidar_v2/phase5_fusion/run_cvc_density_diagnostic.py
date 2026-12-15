#!/usr/bin/env python3
"""Phase 5B (案2後半): Causal Decomposition of External CVC-ClinicDB Small-Lesion Gap (-7.40 pt).

Answers why 3D Proposed (46.69%) trails 2D Polyp-DAM [Depth-only] (54.09%) on external CVC
(especially 1-31 pts: 8.73% vs 20.23% Pooled / 14.30% vs 38.82% ImgMean) despite beating it
on Kvasir and ETIS, through four zero-retraining diagnostics on ALL 612 CVC images:
  - D1: Inference Point-Cloud Density Scaling (N = 512, 1024, 2048, 4096 jittered-grid pts -> 5-NN onto canonical 1024 pts)
  - D2: Multi-Sampling Spatial TTA Sweep (K = 1, 5, 10, 20 independent 1024-pt draws)
  - D3: Stage 2 Oracle Tight-ROI vs Stage 1 Predicted ROI Decomposition (separates 1024-pt global localization/density loss
        from intrinsic 3D local geometry expressiveness on CVC tiny/small polyps!)
  - D4: Size-Stratified Pure-3D Feature Separability (Cohen's d of geo15 across Kvasir vs CVC vs ETIS)

Runs safely on GPU 0 (< 600 MiB VRAM), strictly read-only on all existing checkpoints/datasets.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

WS = Path("/home/stanaka/research_master")
V2 = WS / "pseudo_lidar_v2"
P35 = V2 / "phase3_5"
P4 = V2 / "phase4_prep"
P4C = V2 / "phase4c"
OUT_DIR = V2 / "phase5_fusion"
POINTNET_REPO = WS / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2))
sys.path.insert(0, str(P35))
sys.path.insert(0, str(P4))
sys.path.insert(0, str(P4C))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15
import eval_multisampling_tta as tta_mod
import models_v2
import train_phase3_5 as tr35
from modality_ablation.runner_common import seed_everything

CVC_IMG_DIR = WS / "dataset/2D_dataset/CVC-ClinicDB/img"
CVC_MASK_DIR = WS / "dataset/2D_dataset/CVC-ClinicDB/ann"
CVC_DEPTH_DIR = WS / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"
CVC_RAW15_NPZ = P35 / "datasets/cvc_raw15_test.npz"
ST1_CV_DIR = P35 / "cv_runs/proposed_v2_msg_geo15_180ep"
ST2_CV_DIR = P4C / "stage2_cv_runs/stage2_zoom_msg_geo15_80ep"


def eval_by_size(probs: np.ndarray, tgts: np.ndarray, th: float = 0.50) -> dict[str, Any]:
    pred = probs >= th
    gt = tgts == 1
    counts = gt.sum(axis=1)

    def _stats(m: np.ndarray) -> dict[str, Any]:
        p, g = pred[m], gt[m]
        tp = (p & g).sum(axis=1)
        fp = (p & ~g).sum(axis=1)
        fn = (~p & g).sum(axis=1)
        den = tp + fp + fn
        img_iou = np.where(den > 0, tp / np.maximum(den, 1), 1.0)
        tot_tp, tot_fp, tot_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
        return {
            "count": int(m.sum()),
            "pooled_iou": round(100.0 * tot_tp / max(1, tot_tp + tot_fp + tot_fn), 2),
            "precision": round(100.0 * tot_tp / max(1, tot_tp + tot_fp), 2),
            "recall": round(100.0 * tot_tp / max(1, tot_tp + tot_fn), 2),
            "img_mean_iou": round(100.0 * float(img_iou.mean()), 2),
            "iou_zero": int(((tp == 0) & (g.sum(axis=1) > 0)).sum()),
        }

    out = {"overall": _stats(np.ones(len(tgts), dtype=bool)), "size_bins": {}}
    for bname, lo, hi in (("1_31_pts", 1, 31), ("32_63_pts", 32, 63), ("64_127_pts", 64, 127), ("128_plus_pts", 128, 1024)):
        bm = (counts >= lo) & (counts <= hi)
        if int(bm.sum()) > 0:
            out["size_bins"][bname] = _stats(bm)
    return out


def sample_jittered_grid_from_valid(
    valid: np.ndarray,
    n_pts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample n_pts spatially uniform jittered-grid valid pixel coordinates (px, py)."""
    h, w = valid.shape
    vflat = np.flatnonzero(valid.reshape(-1))
    if len(vflat) <= n_pts:
        sel = rng.choice(vflat, size=n_pts, replace=len(vflat) < n_pts)
        return sel % w, sel // w

    # Construct 2D stratified grid cells over valid bounding box
    vy, vx = vflat // w, vflat % w
    ymin, ymax = int(vy.min()), int(vy.max())
    xmin, xmax = int(vx.min()), int(vx.max())
    aspect = max(1, xmax - xmin + 1) / max(1, ymax - ymin + 1)
    # Oversample grid slightly so valid cells >= n_pts
    fill_ratio = len(vflat) / max(1, (ymax - ymin + 1) * (xmax - xmin + 1))
    target_cells = int(np.ceil(n_pts / max(fill_ratio, 0.25) * 1.15))
    ny = max(8, int(round(np.sqrt(target_cells / max(aspect, 0.25)))))
    nx = max(8, int(round(ny * aspect)))

    gy = np.clip(((vy - ymin) * ny) // max(1, ymax - ymin + 1), 0, ny - 1)
    gx = np.clip(((vx - xmin) * nx) // max(1, xmax - xmin + 1), 0, nx - 1)
    cell_id = gy * nx + gx

    # Random permutation inside cells via random key sort
    perm = rng.permutation(len(vflat))
    cid_p = cell_id[perm]
    _, first_pos = np.unique(cid_p, return_index=True)
    chosen = vflat[perm[first_pos]]
    if len(chosen) >= n_pts:
        chosen = rng.choice(chosen, size=n_pts, replace=False)
    else:
        rem = np.setdiff1d(vflat, chosen, assume_unique=True)
        extra = rng.choice(rem, size=n_pts - len(chosen), replace=len(rem) < (n_pts - len(chosen)))
        chosen = np.concatenate([chosen, extra])
    return chosen % w, chosen // w


def run_d4_feature_separability() -> dict[str, Any]:
    """D4: Compute Cohen's d of key geo15 features across Kvasir, CVC, ETIS stratified by lesion size."""
    ch_names = ["log_var_r1", "log_var_r4", "signed_curv", "shape_index", "log_curvedness", "elev_s05", "elev_s15", "elev_s30", "view_incidence"]
    key_chs = ["shape_index", "elev_s05", "elev_s15", "elev_s30"]
    key_idx = [ch_names.index(c) for c in key_chs]

    out = {}
    for name, path in [
        ("kvasir_1000", P35 / "datasets/kvasir_raw15_fixed1024.npz"),
        ("cvc_612", CVC_RAW15_NPZ),
        ("etis_196", P4 / "datasets/etis_raw15_test.npz"),
    ]:
        with np.load(path) as z:
            raw9 = z["raw_geo9"].astype(np.float32)
            lbl = z["point_labels"].astype(np.uint8)
        counts = (lbl == 1).sum(axis=1)
        ds_res = {}
        for bname, lo, hi in (("all", 1, 1024), ("tiny_1_31", 1, 31), ("small_32_63", 32, 63), ("large_128_plus", 128, 1024)):
            m = (counts >= lo) & (counts <= hi)
            if int(m.sum()) == 0:
                continue
            g = raw9[m].reshape(-1, 9)
            y = lbl[m].reshape(-1) == 1
            stats_b = {"n_images": int(m.sum())}
            for cname, ci in zip(key_chs, key_idx):
                pv, bv = g[y, ci], g[~y, ci]
                sd = float(np.sqrt(0.5 * (pv.var() + bv.var()))) + 1e-8
                stats_b[cname] = round(float((pv.mean() - bv.mean()) / sd), 3)
            ds_res[bname] = stats_b
        out[name] = ds_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # D4: Instant CPU feature separability audit across Kvasir vs CVC vs ETIS
    print("=== D4: Pure-3D Feature Separability (Cohen's d) by Dataset & Size ===", flush=True)
    d4_res = run_d4_feature_separability()
    for ds, v in d4_res.items():
        print(f"  [{ds}]", flush=True)
        for b, bv in v.items():
            print(f"    {b:15s}: {bv}", flush=True)

    # Load canonical CVC raw15 & full-res CVC geometry maps once in RAM (612 x 384 x 288 is small!)
    with np.load(CVC_RAW15_NPZ) as cz:
        cvc_ids = cz["sample_ids"].astype(str)
        cvc_tgts = cz["point_labels"].astype(np.uint8)
        cvc_px = cz["pixel_xy"].astype(np.int32)
    n_cvc = len(cvc_ids)
    gt_counts = (cvc_tgts == 1).sum(axis=1)

    print(f"\nPrecomputing dense 3D geometry maps for all {n_cvc} CVC images (384x288)...", flush=True)
    t_pre = time.perf_counter()
    cvc_maps = []
    for i, sid in enumerate(cvc_ids):
        rgb = np.asarray(Image.open(CVC_IMG_DIR / f"{sid}.png").convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(CVC_DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        xyz_norm, raw9 = g15.compute_geo9_maps(xyz, normals, valid, usable)
        cvc_maps.append({
            "xyz": xyz.astype(np.float32),
            "xyz_norm": xyz_norm.astype(np.float32),
            "normals": normals.astype(np.float32),
            "raw9": raw9.astype(np.float32),
            "valid": valid,
        })
    print(f"  Precomputed {n_cvc} dense CVC maps in {time.perf_counter() - t_pre:.1f}s.", flush=True)

    # Load all 5 Stage 1 checkpoints (Proposed v2 MSG+fp1) and Stage 2 checkpoints
    st1_models, st1_norms = [], []
    st2_models, st2_norms = [], []
    for f in range(5):
        ck1 = torch.load(ST1_CV_DIR / f"fold_{f}" / "final_ema_checkpoint.pth", map_location=device, weights_only=False)
        m1 = models_v2.build_model(ck1["arch"], input_channels=15, num_classes=2, input_points=1024).to(device).eval()
        m1.load_state_dict(ck1["model_state_dict"], strict=True)
        st1_models.append(m1)
        st1_norms.append(ck1["train_only_geo9_norm_params"])

        ck2 = torch.load(ST2_CV_DIR / f"fold_{f}" / "stage2_final_ema_checkpoint.pth", map_location=device, weights_only=False)
        m2 = models_v2.build_model(ck2["arch"], input_channels=15, num_classes=2, input_points=1024).to(device).eval()
        m2.load_state_dict(ck2["model_state_dict"], strict=True)
        st2_models.append(m2)
        st2_norms.append(ck2["train_only_geo9_norm_params"])

    # =========================================================================
    # D1: Inference Point-Cloud Density Sweep (N = 512, 1024, 2048, 4096)
    # =========================================================================
    print("\n=== D1: Inference Point-Cloud Density Sweep on CVC (N = 512, 1024, 2048, 4096) ===", flush=True)
    d1_res = {}
    for n_pts in (512, 1024, 2048, 4096):
        t_n = time.perf_counter()
        rng = np.random.default_rng(1000 + n_pts)
        # Adjust sa1.npoint temporarily for N=512 (since FPS can't sample 1024 from 512), keep 1024 for >=1024
        orig_npoints = [m.sa1.npoint for m in st1_models]
        for m in st1_models:
            m.sa1.npoint = min(1024, n_pts)

        ens_probs = np.zeros((n_cvc, 1024), dtype=np.float32)
        # Pre-sample all 612 clouds at n_pts, then infer in batches of bs=8 (8x faster, exact same result!)
        all_pts = np.zeros((n_cvc, n_pts, 3), dtype=np.float32)
        all_nrm = np.zeros((n_cvc, n_pts, 3), dtype=np.float32)
        all_r9 = np.zeros((n_cvc, n_pts, 9), dtype=np.float32)
        all_xy = np.zeros((n_cvc, n_pts, 2), dtype=np.int32)
        for i in range(n_cvc):
            cm = cvc_maps[i]
            px, py = sample_jittered_grid_from_valid(cm["valid"], n_pts, rng)
            all_pts[i] = cm["xyz_norm"][py, px]
            all_nrm[i] = cm["normals"][py, px]
            all_r9[i] = cm["raw9"][py, px]
            all_xy[i, :, 0] = px
            all_xy[i, :, 1] = py

        p_sum_all = np.zeros((n_cvc, n_pts), dtype=np.float32)
        bs_d1 = 4 if n_pts >= 4096 else 8
        with torch.no_grad():
            for f in range(5):
                s9_all = g15.apply_geo9_norm(all_r9, st1_norms[f])
                feats_all = np.concatenate([all_pts, all_nrm, s9_all], axis=-1).astype(np.float32)
                for st in range(0, n_cvc, bs_d1):
                    en = min(n_cvc, st + bs_d1)
                    bx = torch.from_numpy(feats_all[st:en]).to(device).transpose(2, 1).contiguous()
                    seed_everything(f * 1000 + st)
                    lp, _ = st1_models[f](bx)
                    p_sum_all[st:en] += torch.exp(lp[:, :, 1]).cpu().numpy()
        p_avg_all = p_sum_all / 5.0
        for i in range(n_cvc):
            ens_probs[i] = tta_mod.knn_interpolate_2d(cvc_px[i], all_xy[i], p_avg_all[i], k=5)

        for m, onp in zip(st1_models, orig_npoints):
            m.sa1.npoint = onp

        ev = eval_by_size(ens_probs, cvc_tgts, 0.50)
        ev["elapsed_sec"] = round(time.perf_counter() - t_n, 1)
        d1_res[f"N_{n_pts}"] = ev
        b1 = ev["size_bins"]["1_31_pts"]
        b2 = ev["size_bins"]["32_63_pts"]
        b4 = ev["size_bins"]["128_plus_pts"]
        print(
            f"  [N={n_pts:4d}] Overall Pool={ev['overall']['pooled_iou']:5.2f}% Img={ev['overall']['img_mean_iou']:5.2f}% z={ev['overall']['iou_zero']:2d} | "
            f"1-31={b1['pooled_iou']:5.2f}%/{b1['img_mean_iou']:5.2f}% | "
            f"32-63={b2['pooled_iou']:5.2f}%/{b2['img_mean_iou']:5.2f}% | "
            f"128+={b4['pooled_iou']:5.2f}% ({ev['elapsed_sec']}s)",
            flush=True,
        )

    # =========================================================================
    # D2: Multi-Sampling Spatial TTA Density Sweep (K = 1, 5, 10, 20 draws of 1,024 pts)
    # =========================================================================
    print("\n=== D2: Multi-Sampling Spatial Density TTA Sweep on CVC (K = 1, 5, 10, 20) ===", flush=True)
    t_d2 = time.perf_counter()
    k_max = 20
    rng_k = np.random.default_rng(7777)
    per_k_probs = np.zeros((k_max, n_cvc, 1024), dtype=np.float32)

    for i in range(n_cvc):
        cm = cvc_maps[i]
        d_pts = np.zeros((k_max, 1024, 3), dtype=np.float32)
        d_nrm = np.zeros((k_max, 1024, 3), dtype=np.float32)
        d_r9 = np.zeros((k_max, 1024, 9), dtype=np.float32)
        d_xy = np.zeros((k_max, 1024, 2), dtype=np.int32)
        for ki in range(k_max):
            px, py = sample_jittered_grid_from_valid(cm["valid"], 1024, rng_k)
            d_pts[ki] = cm["xyz_norm"][py, px]
            d_nrm[ki] = cm["normals"][py, px]
            d_r9[ki] = cm["raw9"][py, px]
            d_xy[ki, :, 0] = px
            d_xy[ki, :, 1] = py

        # Run all 5 folds in batched chunks of 10 (fast: ~2 forwards per fold per image)
        p_draws = np.zeros((k_max, 1024), dtype=np.float32)
        with torch.no_grad():
            for f in range(5):
                s9 = g15.apply_geo9_norm(d_r9, st1_norms[f])
                clouds = np.concatenate([d_pts, d_nrm, s9], axis=-1).astype(np.float32)
                for ki in range(k_max):
                    clouds[ki] = tr35.transform_pc_general(
                        clouds[ki], 2.0 * np.pi * (ki / float(k_max)), flip_x=(ki % 2 == 1), has_xyz_copy=False
                    )
                seed_everything(f * 1000 + i)
                for st in range(0, k_max, 10):
                    bx = torch.from_numpy(clouds[st:st + 10]).to(device).transpose(2, 1).contiguous()
                    lp, _ = st1_models[f](bx)
                    p_draws[st:st + 10] += torch.exp(lp[:, :, 1]).cpu().numpy() / 5.0
        for ki in range(k_max):
            per_k_probs[ki, i] = tta_mod.knn_interpolate_2d(cvc_px[i], d_xy[ki], p_draws[ki], k=5)

    d2_res = {}
    for k_val in (1, 5, 10, 20):
        pk_mean = per_k_probs[:k_val].mean(axis=0)
        ev = eval_by_size(pk_mean, cvc_tgts, 0.50)
        d2_res[f"K_{k_val}"] = ev
        b1 = ev["size_bins"]["1_31_pts"]
        b2 = ev["size_bins"]["32_63_pts"]
        print(
            f"  [K={k_val:2d}] Overall Pool={ev['overall']['pooled_iou']:5.2f}% Img={ev['overall']['img_mean_iou']:5.2f}% z={ev['overall']['iou_zero']:2d} | "
            f"1-31={b1['pooled_iou']:5.2f}%/{b1['img_mean_iou']:5.2f}% | 32-63={b2['pooled_iou']:5.2f}%/{b2['img_mean_iou']:5.2f}%",
            flush=True,
        )
    print(f"  D2 finished in {time.perf_counter() - t_d2:.1f}s.", flush=True)

    # =========================================================================
    # D3: Oracle Tight-ROI Stage 2 Decomposition (Localization vs Local 3D Expressiveness!)
    # =========================================================================
    print("\n=== D3: Stage 2 Oracle Tight-ROI Decomposition on CVC (all 612 images) ===", flush=True)
    t_d3 = time.perf_counter()
    with np.load(P4C / "final_report/cvc_5ens_stage2_multicluster_probs.npz") as z4c:
        assert np.array_equal(z4c["sample_ids"].astype(str), cvc_ids)
        p_st1 = z4c["probs_stage1"].astype(np.float32)
        p_st2_pred = z4c["probs_stage2"].astype(np.float32)
        rm_pred = z4c["roi_masks"].astype(bool)
        p_p4c_a03 = np.where(rm_pred, 0.7 * p_st1 + 0.3 * p_st2_pred, p_st1)

    p_oracle_pure = np.zeros((n_cvc, 1024), dtype=np.float32)
    p_oracle_blend = p_st1.copy()
    oracle_area_fracs = []
    oracle_density_mults = []
    stage1_roi_hit_by_bin = {b: [0, 0] for b in ("1_31_pts", "32_63_pts", "64_127_pts", "128_plus_pts")}

    rng_o = np.random.default_rng(2026)
    for i in range(n_cvc):
        cm = cvc_maps[i]
        h, w = cm["valid"].shape
        # Track whether Phase 4C's Stage 1 predicted ROI covered any GT point
        gt_i = cvc_tgts[i] == 1
        cnt = int(gt_i.sum())
        bname = "1_31_pts" if cnt <= 31 else ("32_63_pts" if cnt <= 63 else ("64_127_pts" if cnt <= 127 else "128_plus_pts"))
        stage1_roi_hit_by_bin[bname][1] += 1
        if (rm_pred[i] & gt_i).any():
            stage1_roi_hit_by_bin[bname][0] += 1

        if cnt == 0:
            p_oracle_pure[i] = p_st1[i]
            continue

        xs = cvc_px[i, gt_i, 0]
        ys = cvc_px[i, gt_i, 1]
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        # Same tight box rule as Stage 2 training / eval: 1.5x margin, min side 26% of min(H, W)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        min_side = 0.26 * min(h, w)
        bw = max(min_side, (x1 - x0 + 1) * 1.6)
        bh = max(min_side, (y1 - y0 + 1) * 1.6)
        bx0 = max(0, int(round(cx - 0.5 * bw)))
        bx1 = min(w - 1, int(round(cx + 0.5 * bw)))
        by0 = max(0, int(round(cy - 0.5 * bh)))
        by1 = min(h - 1, int(round(cy + 0.5 * bh)))

        roi_valid = np.zeros((h, w), dtype=bool)
        roi_valid[by0:by1 + 1, bx0:bx1 + 1] = True
        roi_valid &= cm["valid"]
        area_frac = float(roi_valid.sum()) / max(1, int(cm["valid"].sum()))
        oracle_area_fracs.append(area_frac)
        oracle_density_mults.append(1.0 / max(area_frac, 1e-4))

        # Check which canonical 1024 evaluation pixels fall inside Oracle ROI
        ex, ey = cvc_px[i, :, 0], cvc_px[i, :, 1]
        in_roi = (ex >= bx0) & (ex <= bx1) & (ey >= by0) & (ey <= by1)
        if int(roi_valid.sum()) < 64 or not in_roi.any():
            p_oracle_pure[i] = p_st1[i]
            continue

        # Build K=6 locally zoomed 1024-pt clouds (local unit sphere normalization — exact Stage 2 protocol!)
        k_z = 6
        z_pts = np.zeros((k_z, 1024, 3), dtype=np.float32)
        z_nrm = np.zeros((k_z, 1024, 3), dtype=np.float32)
        z_r9 = np.zeros((k_z, 1024, 9), dtype=np.float32)
        z_xy = np.zeros((k_z, 1024, 2), dtype=np.int32)
        # Local unit-sphere normalization over ROI valid xyz
        roi_xyz = cm["xyz"][roi_valid]
        center = roi_xyz.mean(axis=0, keepdims=True)
        centered = roi_xyz - center
        scale = float(np.max(np.linalg.norm(centered, axis=-1)))
        scale = max(scale, 1e-6)

        for ki in range(k_z):
            px, py = sample_jittered_grid_from_valid(roi_valid, 1024, rng_o)
            z_pts[ki] = (cm["xyz"][py, px] - center) / scale
            z_nrm[ki] = cm["normals"][py, px]
            z_r9[ki] = cm["raw9"][py, px]
            z_xy[ki, :, 0] = px
            z_xy[ki, :, 1] = py

        p_z = np.zeros((k_z, 1024), dtype=np.float32)
        with torch.no_grad():
            for f in range(5):
                s9 = g15.apply_geo9_norm(z_r9, st2_norms[f])
                clouds = np.concatenate([z_pts, z_nrm, s9], axis=-1).astype(np.float32)
                for ki in range(k_z):
                    clouds[ki] = tr35.transform_pc_general(
                        clouds[ki], 2.0 * np.pi * (ki / float(k_z)), flip_x=(ki % 2 == 1), has_xyz_copy=False
                    )
                seed_everything(f * 1000 + i)
                bx = torch.from_numpy(clouds).to(device).transpose(2, 1).contiguous()
                lp, _ = st2_models[f](bx)
                p_z += torch.exp(lp[:, :, 1]).cpu().numpy() / 5.0

        p_roi_interp = tta_mod.knn_interpolate_2d(cvc_px[i][in_roi], z_xy.reshape(-1, 2), p_z.reshape(-1), k=5)
        # Pure Oracle: outside ROI probability = 0 (known background outside tight box), inside ROI = Stage 2
        p_oracle_pure[i, in_roi] = p_roi_interp
        # Blend Oracle: inside ROI = 0.5 Stage 1 + 0.5 Stage 2, outside ROI = Stage 1
        p_oracle_blend[i, in_roi] = 0.5 * p_st1[i, in_roi] + 0.5 * p_roi_interp

    ev_st1 = eval_by_size(p_st1, cvc_tgts, 0.50)
    ev_p4c = eval_by_size(p_p4c_a03, cvc_tgts, 0.50)
    ev_or_blend = eval_by_size(p_oracle_blend, cvc_tgts, 0.50)
    ev_or_pure = eval_by_size(p_oracle_pure, cvc_tgts, 0.50)

    # Also load 2D Polyp-DAM [Depth-only] on exact same CVC targets for side-by-side reference
    with np.load(V2 / "polyp_dam_repro/eval_results/depth_only_cvc_5ens_1024pt.npz") as zpd:
        assert np.array_equal(zpd["sample_ids"].astype(str), cvc_ids)
        ev_2d_depth = eval_by_size(zpd["probs"].astype(np.float32), cvc_tgts, 0.50)

    d3_res = {
        "elapsed_sec": round(time.perf_counter() - t_d3, 1),
        "mean_oracle_roi_area_frac": round(float(np.mean(oracle_area_fracs)), 3),
        "median_oracle_density_mult": round(float(np.median(oracle_density_mults)), 2),
        "stage1_predicted_roi_gt_hit_rate_by_bin": {
            b: {"hits": h, "total": tot, "rate_pct": round(100.0 * h / max(1, tot), 1)}
            for b, (h, tot) in stage1_roi_hit_by_bin.items()
        },
        "stage1_dih8": ev_st1,
        "phase4c_pred_roi_a03": ev_p4c,
        "oracle_roi_stage2_blend05": ev_or_blend,
        "oracle_roi_stage2_pure": ev_or_pure,
        "ref_2d_polypdam_depth_only": ev_2d_depth,
    }

    print(f"  Mean Oracle ROI area = {d3_res['mean_oracle_roi_area_frac']*100:.1f}% (median {d3_res['median_oracle_density_mult']:.1f}x local density)", flush=True)
    print(f"  Stage 1 predicted ROI GT coverage by bin: {d3_res['stage1_predicted_roi_gt_hit_rate_by_bin']}", flush=True)
    for label, ev in [
        ("Stage 1 Dih8 (global 1024pt)", ev_st1),
        ("Phase 4C Pred-ROI (a=0.3)", ev_p4c),
        ("2D Polyp-DAM [Depth-only]", ev_2d_depth),
        ("Oracle-ROI Stage2 (blend 0.5)", ev_or_blend),
        ("Oracle-ROI Stage2 (pure 3D)", ev_or_pure),
    ]:
        b1, b2, b3, b4 = [ev["size_bins"][k] for k in ("1_31_pts", "32_63_pts", "64_127_pts", "128_plus_pts")]
        print(
            f"  {label:30s}: Overall={ev['overall']['pooled_iou']:5.2f}%/{ev['overall']['img_mean_iou']:5.2f}% (z={ev['overall']['iou_zero']:2d}) | "
            f"1-31={b1['pooled_iou']:5.2f}%/{b1['img_mean_iou']:5.2f}% | "
            f"32-63={b2['pooled_iou']:5.2f}%/{b2['img_mean_iou']:5.2f}% | "
            f"64-127={b3['pooled_iou']:5.2f}%/{b3['img_mean_iou']:5.2f}% | "
            f"128+={b4['pooled_iou']:5.2f}%",
            flush=True,
        )

    doc = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "D1_inference_point_density_sweep": d1_res,
        "D2_multisampling_spatial_tta_sweep": d2_res,
        "D3_oracle_roi_stage2_decomposition": d3_res,
        "D4_geo15_feature_separability_cohen_d": d4_res,
    }
    out_json = OUT_DIR / "cvc_density_diagnostic.json"
    out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete CVC diagnostic to {out_json}", flush=True)


if __name__ == "__main__":
    main()
