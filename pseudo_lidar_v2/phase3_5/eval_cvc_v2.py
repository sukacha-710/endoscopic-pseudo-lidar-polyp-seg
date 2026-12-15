#!/usr/bin/env python3
"""Evaluate Phase 3.5 Proposed v2 (geo15) 5-fold CV checkpoints zero-shot on external CVC-ClinicDB (612 images).

Computes:
  - Per-fold K=1, Dihedral K=8, RotFlip-Spatial K=10, and Hybrid (0.5 Dih8 + 0.5 RFSp10)
  - 5-Model Ensemble for all modes
  - Evaluates at native th=0.50 AND at Kvasir 5-fold OOF calibrated threshold (zero leakage to CVC!)
  - Stratified performance by polyp point count (2-31, 32-63, 64-127, 128+)
  - Also aggregates Kvasir 5-fold CV metrics (th=0.50 & strictly leak-free nested OOF calibrated th)
"""

from __future__ import annotations

import argparse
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
P35_ROOT = V2_ROOT / "phase3_5"
sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))

import build_kvasir_v2_dataset as v2
import eval_multisampling_tta as tta_mod
import eval_external_cvc as cvc_mod
import build_geo15_dataset as g15
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))
from modality_ablation.runner_common import seed_everything

CVC_RAW15_NPZ = P35_ROOT / "datasets" / "cvc_raw15_test.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--spatial-passes", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device("cuda")

    # =========================================================================
    # 1) Aggregate Kvasir 5-Fold CV (th=0.50 & strictly leak-free nested OOF th)
    # =========================================================================
    print("=== Part 1: Aggregating Kvasir 5-Fold CV OOF Predictions ===", flush=True)
    folds_oof = [np.load(args.cv_dir / f"fold_{f}" / "oof_predictions.npz") for f in range(5)]
    tgts_list = [np.asarray(z["targets"], dtype=np.int64) for z in folds_oof]

    cv_summary: dict[str, Any] = {}
    for pk in ("probs_raw_k1", "probs_k1", "probs_dihedral8", "probs_rotflip_spatial", "probs_hybrid_rf"):
        ps = [np.asarray(z[pk], dtype=np.float32) for z in folds_oof]
        cal = pri_s.nested_cv_threshold_calibration(ps, tgts_list)
        cv_summary[pk] = cal
        b_m = cal["th_050_fold_agg"]["polyp_iou_mean"] * 100
        b_sd = cal["th_050_fold_agg"]["polyp_iou_std"] * 100
        b_im = cal["th_050_fold_agg"]["per_image_mean_polyp_iou_mean"] * 100
        c_m = cal["nested_calibrated_fold_agg"]["polyp_iou_mean"] * 100
        c_sd = cal["nested_calibrated_fold_agg"]["polyp_iou_std"] * 100
        print(
            f"  [Kvasir CV5] {pk:22s}: th=0.50 -> {b_m:.2f} ± {b_sd:.2f}% (img={b_im:.2f}%) | "
            f"Nested Cal -> {c_m:.2f} ± {c_sd:.2f}% (global_th={cal['global_5fold_oof_optimal_th']})",
            flush=True,
        )

    kvasir_th_k1 = float(cv_summary["probs_k1"]["global_5fold_oof_optimal_th"])
    kvasir_th_dih8 = float(cv_summary["probs_dihedral8"]["global_5fold_oof_optimal_th"])
    kvasir_th_hyb = float(cv_summary["probs_hybrid_rf"]["global_5fold_oof_optimal_th"])

    # =========================================================================
    # 2) Precompute CVC K=10 dense spatial draws ONCE (reused across all 5 folds)
    # =========================================================================
    print("\n=== Part 2: Zero-Shot External CVC-ClinicDB (612 images, 5-Fold Ensemble) ===", flush=True)
    with np.load(CVC_RAW15_NPZ) as cz:
        cvc_ids = cz["sample_ids"].astype(str)
        cvc_pts = np.asarray(cz["points"], dtype=np.float32)
        cvc_nrm = np.asarray(cz["normals"], dtype=np.float32)
        cvc_raw9 = np.asarray(cz["raw_geo9"], dtype=np.float32)
        cvc_tgts = np.asarray(cz["point_labels"], dtype=np.int64)
        cvc_px = np.asarray(cz["pixel_xy"], dtype=np.int32)

    n_cvc = len(cvc_ids)
    k_sp = args.spatial_passes
    print(f"  Precomputing K={k_sp} spatial draws for {n_cvc} CVC images once...", flush=True)
    t_pre = time.perf_counter()
    draws_pts = np.zeros((n_cvc, k_sp, 1024, 3), dtype=np.float32)
    draws_nrm = np.zeros((n_cvc, k_sp, 1024, 3), dtype=np.float32)
    draws_raw9 = np.zeros((n_cvc, k_sp, 1024, 9), dtype=np.float32)
    draws_xy = np.zeros((n_cvc, k_sp, 1024, 2), dtype=np.int32)
    rng = np.random.default_rng(7777)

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
        xyz_norm, raw9_map = g15.compute_geo9_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_v = xyz_norm.reshape(-1, 3)[vflat]
        nrm_v = normals.reshape(-1, 3)[vflat]
        r9_v = raw9_map.reshape(-1, 9)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]
        for k_i in range(k_sp):
            sel = rng.choice(len(pts_v), size=1024, replace=len(pts_v) < 1024)
            draws_pts[i, k_i] = pts_v[sel]
            draws_nrm[i, k_i] = nrm_v[sel]
            draws_raw9[i, k_i] = r9_v[sel]
            draws_xy[i, k_i, :, 0] = px_x[sel]
            draws_xy[i, k_i, :, 1] = px_y[sel]
    print(f"  Precomputed {n_cvc} CVC spatial draws in {time.perf_counter()-t_pre:.1f}s.", flush=True)

    ens_k1 = np.zeros((n_cvc, 1024), dtype=np.float32)
    ens_d8 = np.zeros((n_cvc, 1024), dtype=np.float32)
    ens_sp = np.zeros((n_cvc, 1024), dtype=np.float32)
    per_fold_cvc = []

    for f in range(5):
        f_ckpt = torch.load(args.cv_dir / f"fold_{f}" / "final_ema_checkpoint.pth", map_location=device, weights_only=False)
        arch = f_ckpt["arch"]
        norm_params = f_ckpt["train_only_geo9_norm_params"]
        model = models_v2.build_model(arch, input_channels=15, num_classes=2, input_points=1024).to(device)
        model.load_state_dict(f_ckpt["model_state_dict"], strict=True)
        model.eval()

        s9 = g15.apply_geo9_norm(cvc_raw9, norm_params)
        cvc_feats = np.concatenate([cvc_pts, cvc_nrm, s9], axis=-1).astype(np.float32)

        t_f = time.perf_counter()
        p_k1 = tr35.predict_k1(model, cvc_feats, device, seed=f * 1000)
        p_d8 = tr35.predict_dihedral_k8(model, cvc_feats, device, has_xyz_copy=False, seed=f * 1000)

        p_sp = np.zeros((n_cvc, 1024), dtype=np.float32)
        for i in range(n_cvc):
            ds9 = g15.apply_geo9_norm(draws_raw9[i], norm_params)
            b_clouds = np.concatenate([draws_pts[i], draws_nrm[i], ds9], axis=-1).astype(np.float32)
            for k_i in range(k_sp):
                b_clouds[k_i] = tr35.transform_pc_general(
                    b_clouds[k_i], 2.0 * np.pi * (k_i / float(k_sp)), flip_x=(k_i % 2 == 1), has_xyz_copy=False
                )
            with torch.no_grad():
                seed_everything(f * 1000 + i)
                pl = []
                for st in range(0, k_sp, 4):
                    bx = torch.from_numpy(b_clouds[st:st + 4]).to(device).transpose(2, 1).contiguous()
                    lp, _ = model(bx)
                    pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
                pk = np.concatenate(pl, axis=0)
            p_sp[i] = tta_mod.knn_interpolate_2d(cvc_px[i], draws_xy[i].reshape(-1, 2), pk.reshape(-1), k=5)

        p_hyb = 0.5 * p_d8 + 0.5 * p_sp
        ens_k1 += p_k1 / 5.0
        ens_d8 += p_d8 / 5.0
        ens_sp += p_sp / 5.0

        f_res = {
            "fold": f,
            "k1_th050": pri_s.metrics_at_threshold(p_k1, cvc_tgts, 0.50),
            "dihedral8_th050": pri_s.metrics_at_threshold(p_d8, cvc_tgts, 0.50),
            "rotflip_spatial_th050": pri_s.metrics_at_threshold(p_sp, cvc_tgts, 0.50),
            "hybrid_rf_th050": pri_s.metrics_at_threshold(p_hyb, cvc_tgts, 0.50),
            "hybrid_rf_kvasir_cal_th": pri_s.metrics_at_threshold(p_hyb, cvc_tgts, kvasir_th_hyb),
        }
        per_fold_cvc.append(f_res)
        print(
            f"  [CVC fold {f}] K1={f_res['k1_th050']['polyp_iou']*100:.2f}% | "
            f"Dih8={f_res['dihedral8_th050']['polyp_iou']*100:.2f}% | "
            f"HybRF(0.50)={f_res['hybrid_rf_th050']['polyp_iou']*100:.2f}% | "
            f"HybRF({kvasir_th_hyb:.2f})={f_res['hybrid_rf_kvasir_cal_th']['polyp_iou']*100:.2f}% ({time.perf_counter()-t_f:.1f}s)",
            flush=True,
        )

    ens_hyb = 0.5 * ens_d8 + 0.5 * ens_sp

    def _agg_folds(key: str) -> dict[str, Any]:
        vals = [x[key]["polyp_iou"] for x in per_fold_cvc]
        imgs = [x[key]["per_image_mean_polyp_iou"] for x in per_fold_cvc]
        return {
            "polyp_iou_mean": round(float(np.mean(vals)), 6),
            "polyp_iou_std": round(float(np.std(vals, ddof=1)), 6),
            "per_image_mean_polyp_iou_mean": round(float(np.mean(imgs)), 6),
            "per_image_mean_polyp_iou_std": round(float(np.std(imgs, ddof=1)), 6),
        }

    cvc_out = {
        "kvasir_oof_thresholds": {"k1": kvasir_th_k1, "dihedral8": kvasir_th_dih8, "hybrid_rf": kvasir_th_hyb},
        "per_fold_summary": {
            "k1_th050": _agg_folds("k1_th050"),
            "dihedral8_th050": _agg_folds("dihedral8_th050"),
            "hybrid_rf_th050": _agg_folds("hybrid_rf_th050"),
            "hybrid_rf_kvasir_cal_th": _agg_folds("hybrid_rf_kvasir_cal_th"),
        },
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_k1, cvc_tgts, 0.50),
        "ensemble_dihedral8_th050": pri_s.metrics_at_threshold(ens_d8, cvc_tgts, 0.50),
        "ensemble_rotflip_spatial_th050": pri_s.metrics_at_threshold(ens_sp, cvc_tgts, 0.50),
        "ensemble_hybrid_rf_th050": pri_s.metrics_at_threshold(ens_hyb, cvc_tgts, 0.50),
        "ensemble_hybrid_rf_kvasir_cal_th": pri_s.metrics_at_threshold(ens_hyb, cvc_tgts, kvasir_th_hyb),
        "ensemble_hybrid_rf_th050_size_stratified": cvc_mod.stratified_size_stats(
            (ens_hyb >= 0.50).astype(np.int64), cvc_tgts
        ),
        "ensemble_hybrid_rf_kvasir_cal_th_size_stratified": cvc_mod.stratified_size_stats(
            (ens_hyb >= kvasir_th_hyb).astype(np.int64), cvc_tgts
        ),
        "per_fold_details": per_fold_cvc,
    }

    for k in (
        "ensemble_k1_th050",
        "ensemble_dihedral8_th050",
        "ensemble_rotflip_spatial_th050",
        "ensemble_hybrid_rf_th050",
        "ensemble_hybrid_rf_kvasir_cal_th",
    ):
        v = cvc_out[k]
        print(
            f"  [CVC Ens] {k:34s}: Polyp IoU={v['polyp_iou']*100:.2f}% | "
            f"Prec={v['polyp_precision']*100:.2f}% | Rec={v['polyp_recall']*100:.2f}% | "
            f"imgMean={v['per_image_mean_polyp_iou']*100:.2f}% | IoU=0: {v['per_image_iou_zero_count']}",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_json.parent / "cvc_proposed_v2_ensemble_probs.npz",
        sample_ids=cvc_ids,
        targets=cvc_tgts,
        probs_k1=ens_k1,
        probs_dihedral8=ens_d8,
        probs_rotflip_spatial=ens_sp,
        probs_hybrid_rf=ens_hyb,
    )

    final_doc = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "cv_dir": str(args.cv_dir),
        "kvasir_cv5": cv_summary,
        "cvc_zeroshot": cvc_out,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete Proposed v2 CV+CVC evaluation to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
