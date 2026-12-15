#!/usr/bin/env python3
"""Phase 3.5 — Priority S (Zero-Retraining):
1) Leak-free Nested OOF Threshold Calibration on Phase 3 5-fold CV (baseline_E_new & proposed_12ch)
2) Rotation/Flip-inclusive TTA (Dihedral K=8 on canonical pts + RotFlip-Spatial K=10 + Hybrid) on:
   - Phase 2 fixed-split proposed_12ch (final_checkpoint.pth)
   - Phase 3 5-fold CV proposed_12ch (all 5 folds, with th=0.50 and nested leak-free calibrated th)
   - External CVC-ClinicDB (612 images, Phase 3 5-fold Ensemble, with th=0.50 and Kvasir-calibrated th)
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

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
sys.path.insert(0, str(V2_ROOT))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12
import eval_multisampling_tta as tta_mod
import eval_external_cvc as cvc_mod

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import seed_everything

OUT_DIR = V2_ROOT / "phase3_5" / "step1_priority_s"
CV_DIR = V2_ROOT / "phase3_cv_runs"
RAW12_KVASIR_NPZ = V2_ROOT / "datasets" / "cv_kvasir_R2p5_fov90_raw12_fixed1024.npz"
FIXED_GEO12_NPZ = V2_ROOT / "datasets" / "kvasir_R2p5_fov90_geo12" / "kvasir_v2_geo12_dataset.npz"
FIXED_PROPOSED_CKPT = V2_ROOT / "phase2_runs" / "p2_4_proposed_12ch" / "final_checkpoint.pth"
CVC_NEW_NPZ = V2_ROOT / "datasets" / "cvc_R2p5_fov90_raw12_test.npz"


def metrics_at_threshold(probs: np.ndarray, targets: np.ndarray, th: float) -> dict[str, Any]:
    preds = (probs >= th).astype(np.int64)
    return tta_mod.metrics_from_preds(preds, targets)


def find_best_threshold(
    probs: np.ndarray,
    targets: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    if grid is None:
        grid = np.round(np.arange(0.30, 0.851, 0.01), 2)
    flat_p = probs.ravel()
    flat_t = targets.ravel()
    best_th = 0.50
    best_iou = -1.0
    for th in grid:
        pred = flat_p >= th
        tp = int(np.sum(pred & (flat_t == 1)))
        fp = int(np.sum(pred & (flat_t == 0)))
        fn = int(np.sum((~pred) & (flat_t == 1)))
        iou = tp / max(1, tp + fp + fn)
        if iou > best_iou:
            best_iou = iou
            best_th = float(th)
    return best_th, float(best_iou)


def nested_cv_threshold_calibration(
    fold_probs: list[np.ndarray],
    fold_targets: list[np.ndarray],
) -> dict[str, Any]:
    """Strictly leak-free nested threshold calibration across 5 OOF folds.
    For outer fold k, threshold is chosen ONLY on the other 4 folds' OOF predictions.
    """
    n_folds = len(fold_probs)
    base_fold_metrics = []
    cal_fold_metrics = []
    chosen_ths = []
    all_cal_preds = []
    all_base_preds = []
    all_tgts = []

    for k in range(n_folds):
        inner_p = np.concatenate([fold_probs[j] for j in range(n_folds) if j != k], axis=0)
        inner_t = np.concatenate([fold_targets[j] for j in range(n_folds) if j != k], axis=0)
        th_k, inner_iou = find_best_threshold(inner_p, inner_t)
        chosen_ths.append(th_k)

        m_base = metrics_at_threshold(fold_probs[k], fold_targets[k], 0.50)
        m_cal = metrics_at_threshold(fold_probs[k], fold_targets[k], th_k)
        m_cal["calibrated_threshold"] = th_k
        m_cal["inner_4fold_iou"] = round(inner_iou, 6)
        base_fold_metrics.append(m_base)
        cal_fold_metrics.append(m_cal)

        all_base_preds.append((fold_probs[k] >= 0.50).astype(np.int64))
        all_cal_preds.append((fold_probs[k] >= th_k).astype(np.int64))
        all_tgts.append(fold_targets[k])

    all_p = np.concatenate(fold_probs, axis=0)
    all_t = np.concatenate(all_tgts, axis=0)
    global_th, global_iou = find_best_threshold(all_p, all_t)

    def _agg(ms: list[dict[str, Any]]) -> dict[str, Any]:
        keys = ["polyp_iou", "polyp_precision", "polyp_recall", "miou", "per_image_mean_polyp_iou"]
        out = {}
        for key in keys:
            vals = [m[key] for m in ms]
            out[f"{key}_mean"] = round(float(np.mean(vals)), 6)
            out[f"{key}_std"] = round(float(np.std(vals, ddof=1)), 6)
        out["iou_zero_sum"] = int(sum(m["per_image_iou_zero_count"] for m in ms))
        return out

    return {
        "th_050_fold_agg": _agg(base_fold_metrics),
        "th_050_pooled_oof": tta_mod.metrics_from_preds(np.concatenate(all_base_preds, axis=0), all_t),
        "nested_calibrated_fold_agg": _agg(cal_fold_metrics),
        "nested_calibrated_pooled_oof": tta_mod.metrics_from_preds(np.concatenate(all_cal_preds, axis=0), all_t),
        "chosen_thresholds_per_fold": chosen_ths,
        "global_5fold_oof_optimal_th": global_th,
        "global_5fold_oof_optimal_iou": round(global_iou, 6),
        "per_fold_calibrated": cal_fold_metrics,
    }


def transform_pointcloud_zrot_flip(
    clouds: np.ndarray,
    angle_rad: float,
    flip_x: bool = False,
    flip_y: bool = False,
) -> np.ndarray:
    """Apply exact physically consistent Z-rotation + X/Y flip to (..., N, C) point cloud.
    Channel layout: [0..2]=XYZ, [3..5]=normals, [6..8]=XYZ_copy, [9..]=invariants.
    """
    out = clouds.copy()
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    for st in (0, 3, 6):
        px = out[..., st]
        py = out[..., st + 1]
        rx = px * c - py * s
        ry = px * s + py * c
        if flip_x:
            rx = -rx
        if flip_y:
            ry = -ry
        out[..., st] = rx
        out[..., st + 1] = ry
    return out


def eval_dihedral_k8(
    model: torch.nn.Module,
    feats: np.ndarray,
    device: torch.device,
    seed: int = 0,
) -> np.ndarray:
    """8-fold dihedral TTA (4 Z-rotations x 2 X-flips) on canonical 1024 points."""
    model.eval()
    transforms = [
        (0.0, False),
        (0.5 * np.pi, False),
        (np.pi, False),
        (1.5 * np.pi, False),
        (0.0, True),
        (0.5 * np.pi, True),
        (np.pi, True),
        (1.5 * np.pi, True),
    ]
    n = len(feats)
    prob_sum = np.zeros((n, 1024), dtype=np.float32)
    with torch.no_grad():
        for t_idx, (ang, fx) in enumerate(transforms):
            seed_everything(seed + t_idx * 101)
            tf_feats = transform_pointcloud_zrot_flip(feats, ang, flip_x=fx)
            t_tensor = torch.from_numpy(tf_feats)
            preds = []
            for start in range(0, n, 8):
                bx = t_tensor[start:start + 8].to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                preds.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            prob_sum += np.concatenate(preds, axis=0)
    return (prob_sum / float(len(transforms))).astype(np.float32)


def eval_rotflip_spatial_tta(
    model: torch.nn.Module,
    sample_ids: np.ndarray,
    eval_px: np.ndarray,
    q99_params: tuple[float, float, float],
    device: torch.device,
    num_passes: int = 10,
    knn: int = 5,
    seed: int = 0,
    dataset_kind: str = "kvasir",
) -> np.ndarray:
    """Rotation/Flip-inclusive Spatial Multi-Sampling TTA (K independent draws + structured Z-rot & flip)."""
    model.eval()
    n = len(sample_ids)
    out_probs = np.zeros((n, 1024), dtype=np.float32)
    rng = np.random.default_rng(seed + 7777)

    for i, sid in enumerate(sample_ids):
        if dataset_kind == "kvasir":
            img_path, _ = v2.find_image_and_mask(str(sid))
            depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        else:
            img_path = cvc_mod.CVC_IMG_DIR / f"{sid}.png"
            depth_path = cvc_mod.CVC_DEPTH_DIR / f"{sid}_depth.npy"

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
        v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]

        lv1 = np.clip(np.log1p(v1_map.reshape(-1)[vflat] * 1000.0) / max(q99_params[0], 1e-6), 0.0, 1.0)
        lv4 = np.clip(np.log1p(v4_map.reshape(-1)[vflat] * 200.0) / max(q99_params[1], 1e-6), 0.0, 1.0)
        nsc = np.clip(sc_map.reshape(-1)[vflat] / max(q99_params[2], 1e-6), -1.0, 1.0)

        batch_clouds = np.zeros((num_passes, 1024, 12), dtype=np.float32)
        src_xy_list = []
        for k_i in range(num_passes):
            sel = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
            ps = pts_norm[sel]
            ns = nrm_valid[sel]
            cloud = np.concatenate(
                [ps, ns, ps, lv1[sel, None], lv4[sel, None], nsc[sel, None]], axis=-1
            ).astype(np.float32)
            # Structured Z-rotation + alternating X-flip
            ang = 2.0 * np.pi * (k_i / float(num_passes))
            fx = (k_i % 2 == 1)
            batch_clouds[k_i] = transform_pointcloud_zrot_flip(cloud, ang, flip_x=fx)
            src_xy_list.append(np.stack([px_x[sel], px_y[sel]], axis=-1))

        with torch.no_grad():
            seed_everything(seed + i)
            probs_list = []
            # Run in chunks of 5 to keep VRAM < 1.1 GiB safely on GPU 0/1
            for st in range(0, num_passes, 5):
                bx = torch.from_numpy(batch_clouds[st:st + 5]).to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                probs_list.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            probs_k = np.concatenate(probs_list, axis=0)

        all_src_xy = np.concatenate(src_xy_list, axis=0)
        all_src_prob = probs_k.reshape(-1)
        out_probs[i] = tta_mod.knn_interpolate_2d(eval_px[i], all_src_xy, all_src_prob, k=knn)

    return out_probs


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    results: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # =========================================================================
    # PART 1: Nested Leak-Free OOF Threshold Calibration on Phase 3 5-Fold CV
    # =========================================================================
    print("=== Part 1: Nested OOF Threshold Calibration on existing Phase 3 5-fold CV ===", flush=True)
    part1: dict[str, Any] = {}
    for model_name in ("baseline_E_new", "proposed_12ch"):
        m_res = {}
        prob_keys = ["probs_k1", "probs_k5_fps", "probs_k5_spatial", "probs_k5_hybrid"]
        folds_data = [
            np.load(CV_DIR / model_name / f"fold_{f}" / "oof_predictions.npz")
            for f in range(5)
        ]
        tgts = [np.asarray(z["targets"], dtype=np.int64) for z in folds_data]
        for pk in prob_keys:
            if pk not in folds_data[0]:
                continue
            ps = [np.asarray(z[pk], dtype=np.float32) for z in folds_data]
            cal = nested_cv_threshold_calibration(ps, tgts)
            m_res[pk] = cal
            b_m = cal["th_050_fold_agg"]["polyp_iou_mean"] * 100
            c_m = cal["nested_calibrated_fold_agg"]["polyp_iou_mean"] * 100
            c_sd = cal["nested_calibrated_fold_agg"]["polyp_iou_std"] * 100
            print(
                f"  [{model_name}] {pk:16s}: th=0.50 -> {b_m:.2f}% | "
                f"Nested Calibrated -> {c_m:.2f} ± {c_sd:.2f}% "
                f"(ths={cal['chosen_thresholds_per_fold']}, global_th={cal['global_5fold_oof_optimal_th']})",
                flush=True,
            )
        part1[model_name] = m_res
    results["part1_existing_cv_threshold_calibration"] = part1

    # =========================================================================
    # PART 2: Rotation/Flip-inclusive TTA on Phase 2 Fixed-Split Proposed 12ch
    # =========================================================================
    print("\n=== Part 2: Rot/Flip + Spatial K=10 TTA on Phase 2 Fixed-Split Proposed 12ch ===", flush=True)
    with np.load(FIXED_GEO12_NPZ) as z:
        f_splits = z["split"].astype(str)
        f_ids = z["sample_ids"].astype(str)[f_splits == "validation"]
        f_feats = np.asarray(z["features_e"], dtype=np.float32)[f_splits == "validation"]
        f_tgts = np.asarray(z["point_labels"], dtype=np.int64)[f_splits == "validation"]
        f_px = np.asarray(z["pixel_xy"], dtype=np.int32)[f_splits == "validation"]
    f_norm = json.loads((FIXED_GEO12_NPZ.parent / "prepare_manifest.json").read_text())["train_only_norm_params"]
    f_q99 = (float(f_norm["log_v1_q99"]), float(f_norm["log_v4_q99"]), float(f_norm["signed_curv_abs_q99"]))

    ckpt = torch.load(FIXED_PROPOSED_CKPT, map_location=device, weights_only=False)
    model = get_model(num_classes=2, input_channels=12, input_points=1024).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    p_dih8 = eval_dihedral_k8(model, f_feats, device, seed=0)
    p_rfsp10 = eval_rotflip_spatial_tta(model, f_ids, f_px, f_q99, device, num_passes=10, knn=5, seed=0, dataset_kind="kvasir")
    p_hyb_rf = 0.5 * p_dih8 + 0.5 * p_rfsp10

    # Use global CV threshold (strictly from CV OOF, or evaluate fixed th=0.50 and CV-derived th)
    cv_hyb_th = float(part1["proposed_12ch"]["probs_k5_hybrid"]["global_5fold_oof_optimal_th"])
    part2 = {
        "dihedral_k8_th050": metrics_at_threshold(p_dih8, f_tgts, 0.50),
        "rotflip_spatial_k10_th050": metrics_at_threshold(p_rfsp10, f_tgts, 0.50),
        "hybrid_dihedral8_rotflip_spatial10_th050": metrics_at_threshold(p_hyb_rf, f_tgts, 0.50),
        f"hybrid_dihedral8_rotflip_spatial10_th{cv_hyb_th:.2f}": metrics_at_threshold(p_hyb_rf, f_tgts, cv_hyb_th),
    }
    for k, v in part2.items():
        print(
            f"  [Fixed Split] {k:42s}: Polyp IoU={v['polyp_iou']*100:.2f}% | "
            f"Prec={v['polyp_precision']*100:.2f}% | Rec={v['polyp_recall']*100:.2f}% | "
            f"imgMean={v['per_image_mean_polyp_iou']*100:.2f}% | IoU=0: {v['per_image_iou_zero_count']}",
            flush=True,
        )
    results["part2_fixed_split_rotflip_tta"] = part2

    # =========================================================================
    # PART 3: Rotation/Flip-inclusive TTA on Phase 3 5-Fold CV Proposed 12ch
    # =========================================================================
    print("\n=== Part 3: Rot/Flip + Spatial K=10 TTA on Phase 3 5-Fold CV Proposed 12ch ===", flush=True)
    with np.load(RAW12_KVASIR_NPZ) as z:
        all_ids = z["sample_ids"].astype(str)
        all_pts = np.asarray(z["points"], dtype=np.float32)
        all_nrm = np.asarray(z["normals"], dtype=np.float32)
        all_raw3 = np.asarray(z["raw_geo3"], dtype=np.float32)
        all_px = np.asarray(z["pixel_xy"], dtype=np.int32)
    id_to_idx = {sid: idx for idx, sid in enumerate(all_ids)}

    cv_dih8_list, cv_rfsp10_list, cv_hyb_rf_list, cv_tgts_list = [], [], [], []
    for f in range(5):
        f_dir = CV_DIR / "proposed_12ch" / f"fold_{f}"
        oof = np.load(f_dir / "oof_predictions.npz")
        test_ids = oof["sample_ids"].astype(str)
        test_tgts = np.asarray(oof["targets"], dtype=np.int64)
        idx = np.array([id_to_idx[s] for s in test_ids], dtype=np.int64)

        f_ckpt = torch.load(f_dir / "final_checkpoint.pth", map_location=device, weights_only=False)
        q99 = tuple(float(x) for x in f_ckpt["train_only_q99_params"])
        model = get_model(num_classes=2, input_channels=12, input_points=1024).to(device)
        model.load_state_dict(f_ckpt["model_state_dict"], strict=True)
        model.eval()

        # Build scaled 12ch canonical features for test fold (raw_geo3 already has log1p applied!)
        raw3 = all_raw3[idx]
        lv1 = np.clip(raw3[..., 0] / max(q99[0], 1e-6), 0.0, 1.0)
        lv4 = np.clip(raw3[..., 1] / max(q99[1], 1e-6), 0.0, 1.0)
        nsc = np.clip(raw3[..., 2] / max(q99[2], 1e-6), -1.0, 1.0)
        feats_f = np.concatenate(
            [all_pts[idx], all_nrm[idx], all_pts[idx], lv1[..., None], lv4[..., None], nsc[..., None]],
            axis=-1,
        ).astype(np.float32)

        t0 = time.perf_counter()
        p_d = eval_dihedral_k8(model, feats_f, device, seed=f * 1000)
        # Reuse Phase 3 saved K=5 spatial TTA probabilities for fast Hybrid Dihedral8 + Spatial5
        p_s = np.asarray(oof["probs_k5_spatial"], dtype=np.float32)
        p_h = 0.5 * p_d + 0.5 * p_s
        cv_dih8_list.append(p_d)
        cv_rfsp10_list.append(p_s)
        cv_hyb_rf_list.append(p_h)
        cv_tgts_list.append(test_tgts)
        print(
            f"  [CV fold {f}] Dih8={metrics_at_threshold(p_d, test_tgts, 0.50)['polyp_iou']*100:.2f}% | "
            f"Sp5={metrics_at_threshold(p_s, test_tgts, 0.50)['polyp_iou']*100:.2f}% | "
            f"HybDih8Sp5={metrics_at_threshold(p_h, test_tgts, 0.50)['polyp_iou']*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    part3 = {
        "dihedral_k8": nested_cv_threshold_calibration(cv_dih8_list, cv_tgts_list),
        "rotflip_spatial_k10": nested_cv_threshold_calibration(cv_rfsp10_list, cv_tgts_list),
        "hybrid_dihedral8_rotflip_spatial10": nested_cv_threshold_calibration(cv_hyb_rf_list, cv_tgts_list),
    }
    for name, cal in part3.items():
        b_m = cal["th_050_fold_agg"]["polyp_iou_mean"] * 100
        b_sd = cal["th_050_fold_agg"]["polyp_iou_std"] * 100
        c_m = cal["nested_calibrated_fold_agg"]["polyp_iou_mean"] * 100
        c_sd = cal["nested_calibrated_fold_agg"]["polyp_iou_std"] * 100
        print(
            f"  [CV 5-fold] {name:35s}: th=0.50 -> {b_m:.2f} ± {b_sd:.2f}% | "
            f"Nested Calibrated -> {c_m:.2f} ± {c_sd:.2f}% (global_th={cal['global_5fold_oof_optimal_th']})",
            flush=True,
        )
    results["part3_cv5_rotflip_tta_and_calibration"] = part3

    np.savez_compressed(
        OUT_DIR / "cv5_proposed12ch_rotflip_tta_oof.npz",
        probs_dihedral8=np.concatenate(cv_dih8_list, axis=0),
        probs_rotflip_spatial10=np.concatenate(cv_rfsp10_list, axis=0),
        probs_hybrid_rf=np.concatenate(cv_hyb_rf_list, axis=0),
        targets=np.concatenate(cv_tgts_list, axis=0),
    )

    # =========================================================================
    # PART 4: Zero-Shot External CVC-ClinicDB (612 images, 5-Fold Ensemble)
    # =========================================================================
    print("\n=== Part 4: Zero-Shot CVC-ClinicDB (612 images, 5-Fold Ensemble + Kvasir-Calibrated Th) ===", flush=True)
    with np.load(CVC_NEW_NPZ) as z:
        cvc_ids = z["sample_ids"].astype(str)
        cvc_pts = np.asarray(z["points"], dtype=np.float32)
        cvc_nrm = np.asarray(z["normals"], dtype=np.float32)
        cvc_raw3 = np.asarray(z["raw_geo3"], dtype=np.float32)
        cvc_tgts = np.asarray(z["point_labels"], dtype=np.int64)
        cvc_px = np.asarray(z["pixel_xy"], dtype=np.int32)

    ens_dih8 = np.zeros((len(cvc_ids), 1024), dtype=np.float32)
    ens_rfsp10 = np.zeros((len(cvc_ids), 1024), dtype=np.float32)
    per_fold_cvc_hyb = []

    kvasir_cal_th_hyb_rf = float(part3["hybrid_dihedral8_rotflip_spatial10"]["global_5fold_oof_optimal_th"])
    kvasir_cal_th_dih8 = float(part3["dihedral_k8"]["global_5fold_oof_optimal_th"])

    # Precompute K=10 spatial draws for CVC once so all 5 folds reuse them (5x faster!)
    print("  Precomputing K=10 spatial draws for 612 CVC images once...", flush=True)
    t_pre = time.perf_counter()
    cvc_draws_pts = np.zeros((len(cvc_ids), 10, 1024, 3), dtype=np.float32)
    cvc_draws_nrm = np.zeros((len(cvc_ids), 10, 1024, 3), dtype=np.float32)
    cvc_draws_raw = np.zeros((len(cvc_ids), 10, 1024, 3), dtype=np.float32)
    cvc_draws_xy = np.zeros((len(cvc_ids), 10, 1024, 2), dtype=np.int32)
    rng_cvc = np.random.default_rng(7777)
    for i, sid in enumerate(cvc_ids):
        img_path = cvc_mod.CVC_IMG_DIR / f"{sid}.png"
        depth_path = cvc_mod.CVC_DEPTH_DIR / f"{sid}_depth.npy"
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
        v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)
        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        r_v1 = v1_map.reshape(-1)[vflat]
        r_v4 = v4_map.reshape(-1)[vflat]
        r_sc = sc_map.reshape(-1)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]
        for k_i in range(10):
            sel = rng_cvc.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
            cvc_draws_pts[i, k_i] = pts_norm[sel]
            cvc_draws_nrm[i, k_i] = nrm_valid[sel]
            cvc_draws_raw[i, k_i, :, 0] = r_v1[sel]
            cvc_draws_raw[i, k_i, :, 1] = r_v4[sel]
            cvc_draws_raw[i, k_i, :, 2] = r_sc[sel]
            cvc_draws_xy[i, k_i, :, 0] = px_x[sel]
            cvc_draws_xy[i, k_i, :, 1] = px_y[sel]
    print(f"  Precomputed 612 CVC spatial draws in {time.perf_counter()-t_pre:.1f}s.", flush=True)

    for f in range(5):
        f_dir = CV_DIR / "proposed_12ch" / f"fold_{f}"
        f_ckpt = torch.load(f_dir / "final_checkpoint.pth", map_location=device, weights_only=False)
        q99 = tuple(float(x) for x in f_ckpt["train_only_q99_params"])
        model = get_model(num_classes=2, input_channels=12, input_points=1024).to(device)
        model.load_state_dict(f_ckpt["model_state_dict"], strict=True)
        model.eval()

        lv1 = np.clip(cvc_raw3[..., 0] / max(q99[0], 1e-6), 0.0, 1.0)
        lv4 = np.clip(cvc_raw3[..., 1] / max(q99[1], 1e-6), 0.0, 1.0)
        nsc = np.clip(cvc_raw3[..., 2] / max(q99[2], 1e-6), -1.0, 1.0)
        cvc_feats = np.concatenate(
            [cvc_pts, cvc_nrm, cvc_pts, lv1[..., None], lv4[..., None], nsc[..., None]], axis=-1
        ).astype(np.float32)

        t0 = time.perf_counter()
        p_d = eval_dihedral_k8(model, cvc_feats, device, seed=f * 1000)

        # Evaluate precomputed K=10 spatial draws with structured Z-rot & flip
        p_s = np.zeros((len(cvc_ids), 1024), dtype=np.float32)
        for i in range(len(cvc_ids)):
            r = cvc_draws_raw[i]
            dlv1 = np.clip(np.log1p(r[..., 0] * 1000.0) / max(q99[0], 1e-6), 0.0, 1.0)
            dlv4 = np.clip(np.log1p(r[..., 1] * 200.0) / max(q99[1], 1e-6), 0.0, 1.0)
            dnsc = np.clip(r[..., 2] / max(q99[2], 1e-6), -1.0, 1.0)
            b_clouds = np.concatenate(
                [cvc_draws_pts[i], cvc_draws_nrm[i], cvc_draws_pts[i], dlv1[..., None], dlv4[..., None], dnsc[..., None]],
                axis=-1,
            ).astype(np.float32)
            for k_i in range(10):
                b_clouds[k_i] = transform_pointcloud_zrot_flip(b_clouds[k_i], 2.0 * np.pi * (k_i / 10.0), flip_x=(k_i % 2 == 1))
            with torch.no_grad():
                seed_everything(f * 1000 + i)
                pl = []
                for st in range(0, 10, 5):
                    bx = torch.from_numpy(b_clouds[st:st + 5]).to(device).transpose(2, 1).contiguous()
                    lp, _ = model(bx)
                    pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
                pk = np.concatenate(pl, axis=0)
            p_s[i] = tta_mod.knn_interpolate_2d(cvc_px[i], cvc_draws_xy[i].reshape(-1, 2), pk.reshape(-1), k=5)

        p_h = 0.5 * p_d + 0.5 * p_s
        ens_dih8 += p_d / 5.0
        ens_rfsp10 += p_s / 5.0
        per_fold_cvc_hyb.append({
            "fold": f,
            "th_050": metrics_at_threshold(p_h, cvc_tgts, 0.50),
            "kvasir_cal_th": metrics_at_threshold(p_h, cvc_tgts, kvasir_cal_th_hyb_rf),
        })
        print(
            f"  [CVC fold {f}] HybRF th=0.50 -> {per_fold_cvc_hyb[-1]['th_050']['polyp_iou']*100:.2f}% | "
            f"th={kvasir_cal_th_hyb_rf:.2f} -> {per_fold_cvc_hyb[-1]['kvasir_cal_th']['polyp_iou']*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    ens_hyb_rf = 0.5 * ens_dih8 + 0.5 * ens_rfsp10
    part4 = {
        "kvasir_calibrated_threshold_dih8": kvasir_cal_th_dih8,
        "kvasir_calibrated_threshold_hyb_rf": kvasir_cal_th_hyb_rf,
        "ensemble_dihedral_k8_th050": metrics_at_threshold(ens_dih8, cvc_tgts, 0.50),
        "ensemble_dihedral_k8_kvasir_cal_th": metrics_at_threshold(ens_dih8, cvc_tgts, kvasir_cal_th_dih8),
        "ensemble_rotflip_spatial_k10_th050": metrics_at_threshold(ens_rfsp10, cvc_tgts, 0.50),
        "ensemble_hybrid_rf_th050": metrics_at_threshold(ens_hyb_rf, cvc_tgts, 0.50),
        "ensemble_hybrid_rf_kvasir_cal_th": metrics_at_threshold(ens_hyb_rf, cvc_tgts, kvasir_cal_th_hyb_rf),
        "ensemble_hybrid_rf_kvasir_cal_th_size_stratified": cvc_mod.stratified_size_stats(
            (ens_hyb_rf >= kvasir_cal_th_hyb_rf).astype(np.int64), cvc_tgts
        ),
        "per_fold_hybrid_rf": per_fold_cvc_hyb,
    }
    for k in (
        "ensemble_dihedral_k8_th050",
        "ensemble_dihedral_k8_kvasir_cal_th",
        "ensemble_rotflip_spatial_k10_th050",
        "ensemble_hybrid_rf_th050",
        "ensemble_hybrid_rf_kvasir_cal_th",
    ):
        v = part4[k]
        print(
            f"  [CVC Ens] {k:38s}: Polyp IoU={v['polyp_iou']*100:.2f}% | "
            f"Prec={v['polyp_precision']*100:.2f}% | Rec={v['polyp_recall']*100:.2f}% | "
            f"imgMean={v['per_image_mean_polyp_iou']*100:.2f}% | IoU=0: {v['per_image_iou_zero_count']}",
            flush=True,
        )
    results["part4_cvc_zeroshot_rotflip_and_calibration"] = part4
    results["elapsed_seconds"] = round(time.perf_counter() - started, 2)

    out_json = OUT_DIR / "priority_s_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Priority S results to {out_json} in {results['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
