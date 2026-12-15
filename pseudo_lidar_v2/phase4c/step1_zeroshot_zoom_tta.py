#!/usr/bin/env python3
"""Phase 4C — Step 1: Fast Zero-Shot Coarse-to-Fine Zoom TTA Diagnostic (ZERO retraining).

Tests two adaptive point-cloud resampling strategies on existing Stage 1 Proposed v2 (fold_0):
  - Z1 (Global-Coord Importance-Weighted Resampling):
      70% of 1024 points densely sampled inside Stage 1 candidate ROI + 30% global FOV context,
      keeping global unit-sphere normalized 3D coords (zero coordinate shift for Stage 1 weights!).
  - Z2 (Local-Zoom Re-Normalized Crop):
      100% of 1024 points sampled inside padded Stage 1 candidate ROI, re-normalized to local unit sphere
      (diagnoses whether Stage 1 weights transfer zero-shot to zoomed local coordinates or need Stage 2 training).

Evaluates on BOTH:
  1) Kvasir-SEG Fold 0 Outer Test (200 images, stratified by polyp size 2-31, 32-63, 64-127, 128+)
  2) External ETIS-LaribPolypDB (196 images, ultra-small lesion stress test!)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
P4C_ROOT = V2_ROOT / "phase4c"
POINTNET_REPO = WORKSPACE / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(P4_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15
import eval_multisampling_tta as tta_mod
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import eval_etis_v2 as etis_v2
from modality_ablation.runner_common import seed_everything

FOLD0_DIR = P35_ROOT / "cv_runs/proposed_v2_msg_geo15_180ep/fold_0"
ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_DEPTH_DIR = P4_ROOT / "etis_depth_v1_npy"


def propose_roi_box_from_stage1(
    eval_px: np.ndarray,
    probs: np.ndarray,
    h: int,
    w: int,
    prob_th: float = 0.25,
    pad_frac: float = 0.15,
    min_box_frac: float = 0.30,
) -> tuple[int, int, int, int, float]:
    """Return (x0, y0, x1, y1, area_frac) padded ROI bbox around Stage 1 candidate polyp points."""
    cand = probs >= prob_th
    if int(cand.sum()) < 4:
        # Fallback: top-16 highest probability points
        top_idx = np.argsort(probs)[-16:]
        cand = np.zeros(len(probs), dtype=bool)
        cand[top_idx] = True

    xs = eval_px[cand, 0]
    ys = eval_px[cand, 1]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # Expand with margin and enforce minimum square-ish crop size for geometric context
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad_x = max(int(round(pad_frac * w)), int(round(0.35 * bw)))
    pad_y = max(int(round(pad_frac * h)), int(round(0.35 * bh)))
    x0, x1 = max(0, x0 - pad_x), min(w - 1, x1 + pad_x)
    y0, y1 = max(0, y0 - pad_y), min(h - 1, y1 + pad_y)

    min_w = int(round(min_box_frac * w))
    min_h = int(round(min_box_frac * h))
    if (x1 - x0) < min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_w // 2)
        x1 = min(w - 1, x0 + min_w)
        x0 = max(0, x1 - min_w)
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_h // 2)
        y1 = min(h - 1, y0 + min_h)
        y0 = max(0, y1 - min_h)

    area_frac = float((x1 - x0 + 1) * (y1 - y0 + 1)) / float(max(1, h * w))
    return x0, y0, x1, y1, area_frac


def run_benchmark(
    name: str,
    model: torch.nn.Module,
    norm_params: dict[str, float],
    sample_ids: np.ndarray,
    eval_px: np.ndarray,
    stage1_probs: np.ndarray,
    targets: np.ndarray,
    dataset_kind: str,
    device: torch.device,
    k_passes: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = len(sample_ids)
    z1_probs = stage1_probs.copy()
    z2_probs = stage1_probs.copy()
    roi_masks_eval = np.zeros((n, 1024), dtype=bool)
    area_fracs = []
    etis_img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()} if dataset_kind == "etis" else {}

    rng = np.random.default_rng(42)

    for i, sid in enumerate(sample_ids):
        if dataset_kind == "kvasir":
            img_path, _ = v2.find_image_and_mask(str(sid))
            depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        else:
            img_path = etis_img_map[str(sid)]
            depth_path = ETIS_DEPTH_DIR / f"{sid}_depth.npy"

        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        x0, y0, x1, y1, area_frac = propose_roi_box_from_stage1(eval_px[i], stage1_probs[i], h, w)
        area_fracs.append(area_frac)

        # Which canonical eval points lie inside the ROI?
        in_roi_eval = (
            (eval_px[i, :, 0] >= x0) & (eval_px[i, :, 0] <= x1) &
            (eval_px[i, :, 1] >= y0) & (eval_px[i, :, 1] <= y1)
        )
        roi_masks_eval[i] = in_roi_eval

        # Skip zoom if ROI already covers > 70% of image or has < 4 eval points
        if area_frac > 0.70 or int(in_roi_eval.sum()) < 4:
            continue

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        xyz_norm, raw9_map = g15.compute_geo9_maps(xyz, normals, valid, usable)
        s9_map = g15.apply_geo9_norm(raw9_map, norm_params)

        yy, xx = np.indices((h, w), dtype=np.int32)
        roi_2d = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        roi_valid_flat = np.flatnonzero((valid & roi_2d).reshape(-1))
        bg_valid_flat = np.flatnonzero((valid & (~roi_2d)).reshape(-1))
        if len(roi_valid_flat) < 64:
            continue

        pts_flat = xyz_norm.reshape(-1, 3)
        xyz_raw_flat = xyz.reshape(-1, 3)
        nrm_flat = normals.reshape(-1, 3)
        s9_flat = s9_map.reshape(-1, 9)
        px_x_flat = xx.reshape(-1)
        px_y_flat = yy.reshape(-1)

        # ---- Z1: Global-Coord Importance-Weighted Resampling (70% ROI + 30% global context) ----
        n_roi = 716 if len(bg_valid_flat) >= 308 else 1024
        n_bg = 1024 - n_roi
        z1_clouds = np.zeros((k_passes, 1024, 15), dtype=np.float32)
        z1_roi_xy_list = []
        for k_i in range(k_passes):
            sel_r = rng.choice(roi_valid_flat, size=n_roi, replace=len(roi_valid_flat) < n_roi)
            if n_bg > 0:
                sel_b = rng.choice(bg_valid_flat, size=n_bg, replace=len(bg_valid_flat) < n_bg)
                sel = np.concatenate([sel_r, sel_b], axis=0)
            else:
                sel = sel_r
            cloud = np.concatenate([pts_flat[sel], nrm_flat[sel], s9_flat[sel]], axis=-1).astype(np.float32)
            ang = 2.0 * np.pi * (k_i / float(k_passes))
            fx = (k_i % 2 == 1)
            z1_clouds[k_i] = tr35.transform_pc_general(cloud, ang, fx, has_xyz_copy=False)
            z1_roi_xy_list.append(np.stack([px_x_flat[sel[:n_roi]], px_y_flat[sel[:n_roi]]], axis=-1))

        # ---- Z2: Local-Zoom Re-Normalized Crop (100% ROI, re-normalized to local unit sphere) ----
        z2_clouds = np.zeros((k_passes, 1024, 15), dtype=np.float32)
        z2_xy_list = []
        for k_i in range(k_passes):
            sel_r = rng.choice(roi_valid_flat, size=1024, replace=len(roi_valid_flat) < 1024)
            local_pts = v2.normalize_points(xyz_raw_flat[sel_r])
            cloud = np.concatenate([local_pts, nrm_flat[sel_r], s9_flat[sel_r]], axis=-1).astype(np.float32)
            ang = 2.0 * np.pi * (k_i / float(k_passes))
            fx = (k_i % 2 == 1)
            z2_clouds[k_i] = tr35.transform_pc_general(cloud, ang, fx, has_xyz_copy=False)
            z2_xy_list.append(np.stack([px_x_flat[sel_r], px_y_flat[sel_r]], axis=-1))

        with torch.no_grad():
            seed_everything(i)
            p1_list, p2_list = [], []
            for st in range(0, k_passes, 3):
                bx1 = torch.from_numpy(z1_clouds[st:st + 3]).to(device).transpose(2, 1).contiguous()
                lp1, _ = model(bx1)
                p1_list.append(torch.exp(lp1[:, :n_roi, 1]).cpu().numpy())

                bx2 = torch.from_numpy(z2_clouds[st:st + 3]).to(device).transpose(2, 1).contiguous()
                lp2, _ = model(bx2)
                p2_list.append(torch.exp(lp2[:, :, 1]).cpu().numpy())
            z1_pk = np.concatenate(p1_list, axis=0)
            z2_pk = np.concatenate(p2_list, axis=0)

        q_xy = eval_px[i, in_roi_eval]
        z1_interp = tta_mod.knn_interpolate_2d(q_xy, np.concatenate(z1_roi_xy_list, axis=0), z1_pk.reshape(-1), k=5)
        z2_interp = tta_mod.knn_interpolate_2d(q_xy, np.concatenate(z2_xy_list, axis=0), z2_pk.reshape(-1), k=5)

        z1_probs[i, in_roi_eval] = z1_interp
        z2_probs[i, in_roi_eval] = z2_interp

    # Evaluate Stage 1 vs Z1 (various blend alphas) vs Z2 (various blend alphas)
    res: dict[str, Any] = {
        "dataset": name,
        "num_images": n,
        "zoomed_images_count": int(sum(af <= 0.70 for af in area_fracs)),
        "mean_roi_area_frac": round(float(np.mean(area_fracs)), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "stage1_baseline": pri_s.metrics_at_threshold(stage1_probs, targets, 0.50),
        "stage1_size_bins": etis_v2.stratified_etis_size_stats((stage1_probs >= 0.50).astype(np.int64), targets),
    }

    print(f"\n=== [{name}] Zero-Shot Zoom TTA Diagnostic (zoomed {res['zoomed_images_count']}/{n} imgs, mean ROI={res['mean_roi_area_frac']*100:.1f}%) ===", flush=True)
    b = res["stage1_baseline"]
    b_small = res["stage1_size_bins"].get("1_31_pts", {})
    print(
        f"  Stage 1 Baseline   : IoU={b['polyp_iou']*100:.2f}% (P={b['polyp_precision']*100:.1f} R={b['polyp_recall']*100:.1f} img={b['per_image_mean_polyp_iou']*100:.2f}%) | "
        f"1-31pts IoU={b_small.get('pooled_polyp_iou')}% (P={b_small.get('precision')} R={b_small.get('recall')})",
        flush=True,
    )

    for tag, zp in (("Z1_global_importance", z1_probs), ("Z2_local_crop_renorm", z2_probs)):
        res[tag] = {}
        for alpha in (0.3, 0.5, 0.7, 1.0):
            blended = stage1_probs.copy()
            blended[roi_masks_eval] = alpha * zp[roi_masks_eval] + (1.0 - alpha) * stage1_probs[roi_masks_eval]
            m = pri_s.metrics_at_threshold(blended, targets, 0.50)
            sb = etis_v2.stratified_etis_size_stats((blended >= 0.50).astype(np.int64), targets)
            res[tag][f"alpha_{alpha:.1f}"] = {"overall": m, "size_bins": sb}
            sm = sb.get("1_31_pts", {})
            print(
                f"  {tag:20s} a={alpha:.1f}: IoU={m['polyp_iou']*100:.2f}% (P={m['polyp_precision']*100:.1f} R={m['polyp_recall']*100:.1f} img={m['per_image_mean_polyp_iou']*100:.2f}%) | "
                f"1-31pts IoU={sm.get('pooled_polyp_iou')}% (P={sm.get('precision')} R={sm.get('recall')})",
                flush=True,
            )
    return res


def main() -> None:
    P4C_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    ck = torch.load(FOLD0_DIR / "final_ema_checkpoint.pth", map_location=device, weights_only=False)
    norm_params = ck["train_only_geo9_norm_params"]
    model = models_v2.build_model(ck["arch"], input_channels=15, num_classes=2, input_points=1024).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    # 1) Kvasir Fold 0 Outer Test (200 images)
    oof = np.load(FOLD0_DIR / "oof_predictions.npz")
    raw15 = np.load(P35_ROOT / "datasets/kvasir_raw15_fixed1024.npz")
    id_to_px = {str(s): raw15["pixel_xy"][i] for i, s in enumerate(raw15["sample_ids"].astype(str))}
    kv_ids = oof["sample_ids"].astype(str)
    kv_px = np.stack([id_to_px[s] for s in kv_ids], axis=0)
    kv_res = run_benchmark(
        "Kvasir_Fold0_OOF", model, norm_params, kv_ids, kv_px,
        np.asarray(oof["probs_hybrid_rf"], dtype=np.float32),
        np.asarray(oof["targets"], dtype=np.int64),
        "kvasir", device, k_passes=6,
    )

    # 2) External ETIS-LaribPolypDB (196 images, using Stage 1 5-fold Ensemble probs as ROI proposer & fold_0 as fast Stage 2 test)
    etis_npz = np.load(P4_ROOT / "datasets/etis_raw15_test.npz")
    etis_ens = np.load(P4_ROOT / "etis_proposed_v2_ensemble_probs.npz")
    etis_res = run_benchmark(
        "ETIS_ZeroShot", model, norm_params,
        etis_npz["sample_ids"].astype(str),
        np.asarray(etis_npz["pixel_xy"], dtype=np.int32),
        np.asarray(etis_ens["probs_hybrid_rf"], dtype=np.float32),
        np.asarray(etis_npz["point_labels"], dtype=np.int64),
        "etis", device, k_passes=6,
    )

    out_path = P4C_ROOT / "step1_zeroshot_zoom_tta_results.json"
    out_path.write_text(
        json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), "kvasir_fold0": kv_res, "etis": etis_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved Step 1 Zero-Shot Zoom TTA results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
