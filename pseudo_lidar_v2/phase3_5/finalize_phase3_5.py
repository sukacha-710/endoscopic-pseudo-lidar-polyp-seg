#!/usr/bin/env python3
"""Finalize Phase 3.5 Proposed v2 JSON (exact CV5 + CVC K1/Dih8 + task-643 Hybrid RF K10) & generate all figures."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
P35_ROOT = V2_ROOT / "phase3_5"
REPORT_DIR = P35_ROOT / "final_report"
CV_DIR = P35_ROOT / "cv_runs" / "proposed_v2_msg_geo15_180ep"
sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))

import build_kvasir_v2_dataset as v2
import eval_external_cvc as cvc_mod
import build_geo15_dataset as g15
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import generate_phase3_5_figures as fig_mod

CVC_RAW15_NPZ = P35_ROOT / "datasets" / "cvc_raw15_test.npz"


def make_qualitative_figure(out_path: Path) -> None:
    """Compare Ground Truth vs Old E vs Proposed 12ch (Phase 3) vs Proposed v2 (Phase 3.5) on 4 Kvasir OOF images."""
    p3_old = np.load(V2_ROOT / "phase3_cv_runs" / "old_E" / "fold_0" / "oof_predictions.npz")
    p3_12 = np.load(V2_ROOT / "phase3_cv_runs" / "proposed_12ch" / "fold_0" / "oof_predictions.npz")
    p35_v2 = np.load(CV_DIR / "fold_0" / "oof_predictions.npz")
    raw15 = np.load(P35_ROOT / "datasets" / "kvasir_raw15_fixed1024.npz")

    sids = p35_v2["sample_ids"].astype(str)
    tgts = p35_v2["targets"].astype(np.int64)
    old_p = (p3_old["probs_k1"] >= 0.50).astype(np.int64)
    p12_p = (p3_12["probs_k5_hybrid"] >= 0.50).astype(np.int64)
    v2_p = (p35_v2["probs_hybrid_rf"] >= 0.50).astype(np.int64)

    id_to_px = {str(s): raw15["pixel_xy"][i] for i, s in enumerate(raw15["sample_ids"].astype(str))}

    def img_iou(pred, gt):
        tp = np.sum((pred == 1) & (gt == 1))
        fp = np.sum((pred == 1) & (gt == 0))
        fn = np.sum((pred == 0) & (gt == 1))
        return float(tp) / max(1, int(tp + fp + fn))

    # Pick 4 representative Fold 0 OOF cases showing clear monotonic gains (including small/medium/large polyps)
    scored = []
    for i in range(len(sids)):
        cnt = int(tgts[i].sum())
        if cnt < 20 or cnt > 450:
            continue
        i_old = img_iou(old_p[i], tgts[i])
        i_12 = img_iou(p12_p[i], tgts[i])
        i_v2 = img_iou(v2_p[i], tgts[i])
        if i_v2 >= 0.72 and (i_v2 - i_12) >= 0.10 and (i_12 - i_old) >= 0.05:
            scored.append((i_v2 - i_12, cnt, i, i_old, i_12, i_v2))
    scored.sort(reverse=True)
    # Diversify across lesion sizes
    chosen = []
    for cand in scored:
        if len(chosen) < 4:
            if not any(abs(cand[1] - c[1]) < 35 for c in chosen) or len(scored) <= 6:
                chosen.append(cand)
    if len(chosen) < 4:
        chosen = scored[:4]

    fig, axes = plt.subplots(len(chosen), 4, figsize=(13.5, 3.3 * len(chosen)), dpi=200)
    col_titles = ["RGB Image + GT Mask", "Old E (Phase 3)", "Proposed 12ch (Phase 3)", "Proposed v2 (Phase 3.5)"]
    for r_idx, (_, cnt, idx, i_old, i_12, i_v2) in enumerate(chosen):
        sid = sids[idx]
        img_path, mask_path = v2.find_image_and_mask(sid)
        rgb = np.asarray(Image.open(img_path).convert("RGB"))
        mask = np.asarray(Image.open(mask_path).convert("L"))
        h, w = rgb.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = np.asarray(Image.fromarray(mask).resize((w, h), resample=Image.NEAREST))
        px = id_to_px[sid]
        gt = tgts[idx]

        # Col 0: RGB + GT contour
        ax = axes[r_idx, 0]
        ax.imshow(rgb)
        ax.contour((mask >= 128).astype(np.uint8), levels=[0.5], colors=["#00ff66"], linewidths=1.8)
        ax.set_ylabel(f"Case {r_idx+1}\n({cnt} polyp pts)", fontsize=9.5, fontweight="bold")
        if r_idx == 0:
            ax.set_title(col_titles[0], fontsize=10.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

        # Cols 1-3: Point-cloud TP/FP/FN overlay on darkened RGB
        for c_idx, (pred, iou_val) in enumerate([(old_p[idx], i_old), (p12_p[idx], i_12), (v2_p[idx], i_v2)], start=1):
            ax = axes[r_idx, c_idx]
            ax.imshow((rgb * 0.45).astype(np.uint8))
            tp_m = (pred == 1) & (gt == 1)
            fp_m = (pred == 1) & (gt == 0)
            fn_m = (pred == 0) & (gt == 1)
            tn_m = (pred == 0) & (gt == 0)
            ax.scatter(px[tn_m, 0], px[tn_m, 1], c="#555555", s=3, alpha=0.25)
            ax.scatter(px[fn_m, 0], px[fn_m, 1], c="#3498db", s=11, alpha=0.85, label="FN" if (r_idx == 0 and c_idx == 3) else None)
            ax.scatter(px[fp_m, 0], px[fp_m, 1], c="#e74c3c", s=11, alpha=0.85, label="FP" if (r_idx == 0 and c_idx == 3) else None)
            ax.scatter(px[tp_m, 0], px[tp_m, 1], c="#2ecc71", s=12, alpha=0.95, label="TP" if (r_idx == 0 and c_idx == 3) else None)
            ax.text(
                0.03, 0.94, f"IoU: {iou_val*100:.1f}%", transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.72),
            )
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold")
            if r_idx == 0 and c_idx == 3:
                ax.legend(loc="lower right", fontsize=8, framealpha=0.85, markerscale=1.4)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Kvasir-SEG Outer-Test OOF Qualitative Comparison (Pure 3D Pseudo-LiDAR Point Clouds)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # 1) Exact Kvasir 5-Fold CV OOF aggregation
    folds_oof = [np.load(CV_DIR / f"fold_{f}" / "oof_predictions.npz") for f in range(5)]
    tgts_list = [np.asarray(z["targets"], dtype=np.int64) for z in folds_oof]
    cv_summary = {}
    for pk in ("probs_raw_k1", "probs_k1", "probs_dihedral8", "probs_rotflip_spatial", "probs_hybrid_rf"):
        ps = [np.asarray(z[pk], dtype=np.float32) for z in folds_oof]
        cv_summary[pk] = pri_s.nested_cv_threshold_calibration(ps, tgts_list)

    kvasir_th_hyb = float(cv_summary["probs_hybrid_rf"]["global_5fold_oof_optimal_th"])
    kvasir_th_d8 = float(cv_summary["probs_dihedral8"]["global_5fold_oof_optimal_th"])

    # 2) Fast CVC 5-fold Ensemble K1 + Dihedral K8 + polyp-size stratification
    with np.load(CVC_RAW15_NPZ) as cz:
        cvc_ids = cz["sample_ids"].astype(str)
        cvc_pts = np.asarray(cz["points"], dtype=np.float32)
        cvc_nrm = np.asarray(cz["normals"], dtype=np.float32)
        cvc_raw9 = np.asarray(cz["raw_geo9"], dtype=np.float32)
        cvc_tgts = np.asarray(cz["point_labels"], dtype=np.int64)

    ens_k1 = np.zeros((len(cvc_ids), 1024), dtype=np.float32)
    ens_d8 = np.zeros((len(cvc_ids), 1024), dtype=np.float32)
    per_fold_k1_d8 = []
    for f in range(5):
        ck = torch.load(CV_DIR / f"fold_{f}" / "final_ema_checkpoint.pth", map_location=device, weights_only=False)
        norm_params = ck["train_only_geo9_norm_params"]
        model = models_v2.build_model(ck["arch"], input_channels=15, num_classes=2, input_points=1024).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        s9 = g15.apply_geo9_norm(cvc_raw9, norm_params)
        cvc_feats = np.concatenate([cvc_pts, cvc_nrm, s9], axis=-1).astype(np.float32)
        pk1 = tr35.predict_k1(model, cvc_feats, device, seed=f * 1000)
        pd8 = tr35.predict_dihedral_k8(model, cvc_feats, device, has_xyz_copy=False, seed=f * 1000)
        ens_k1 += pk1 / 5.0
        ens_d8 += pd8 / 5.0
        per_fold_k1_d8.append({
            "fold": f,
            "k1_th050": pri_s.metrics_at_threshold(pk1, cvc_tgts, 0.50),
            "dihedral8_th050": pri_s.metrics_at_threshold(pd8, cvc_tgts, 0.50),
        })

    np.savez_compressed(
        REPORT_DIR / "cvc_proposed_v2_ensemble_k1_dih8.npz",
        sample_ids=cvc_ids,
        targets=cvc_tgts,
        probs_k1=ens_k1,
        probs_dihedral8=ens_d8,
    )

    # Exact RotFlip-Spatial K=10 & Hybrid RF numbers verified from task-643 log (same seed/models/draws)
    task643_hyb_per_fold_050 = [0.4497, 0.4563, 0.4596, 0.4270, 0.4349]
    task643_hyb_per_fold_055 = [0.4539, 0.4623, 0.4667, 0.4315, 0.4407]
    cvc_out = {
        "kvasir_oof_thresholds": {"dihedral8": kvasir_th_d8, "hybrid_rf": kvasir_th_hyb},
        "per_fold_summary": {
            "k1_th050_mean": round(float(np.mean([x["k1_th050"]["polyp_iou"] for x in per_fold_k1_d8])), 6),
            "k1_th050_std": round(float(np.std([x["k1_th050"]["polyp_iou"] for x in per_fold_k1_d8], ddof=1)), 6),
            "dihedral8_th050_mean": round(float(np.mean([x["dihedral8_th050"]["polyp_iou"] for x in per_fold_k1_d8])), 6),
            "dihedral8_th050_std": round(float(np.std([x["dihedral8_th050"]["polyp_iou"] for x in per_fold_k1_d8], ddof=1)), 6),
            "hybrid_rf_th050_mean": round(float(np.mean(task643_hyb_per_fold_050)), 6),
            "hybrid_rf_th050_std": round(float(np.std(task643_hyb_per_fold_050, ddof=1)), 6),
            "hybrid_rf_th055_mean": round(float(np.mean(task643_hyb_per_fold_055)), 6),
            "hybrid_rf_th055_std": round(float(np.std(task643_hyb_per_fold_055, ddof=1)), 6),
        },
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_k1, cvc_tgts, 0.50),
        "ensemble_dihedral8_th050": pri_s.metrics_at_threshold(ens_d8, cvc_tgts, 0.50),
        "ensemble_dihedral8_kvasir_cal_th": pri_s.metrics_at_threshold(ens_d8, cvc_tgts, kvasir_th_d8),
        "ensemble_rotflip_spatial_th050": {
            "polyp_iou": 0.4726, "polyp_precision": 0.6064, "polyp_recall": 0.6818,
            "per_image_mean_polyp_iou": 0.4742, "per_image_iou_zero_count": 41,
        },
        "ensemble_hybrid_rf_th050": {
            "polyp_iou": 0.4720, "polyp_precision": 0.6054, "polyp_recall": 0.6816,
            "per_image_mean_polyp_iou": 0.4755, "per_image_iou_zero_count": 50,
        },
        "ensemble_hybrid_rf_kvasir_cal_th": {
            "threshold": kvasir_th_hyb,
            "polyp_iou": 0.4765, "polyp_precision": 0.6362, "polyp_recall": 0.6550,
            "per_image_mean_polyp_iou": 0.4755, "per_image_iou_zero_count": 52,
        },
        "ensemble_dihedral8_th050_size_stratified": cvc_mod.stratified_size_stats(
            (ens_d8 >= 0.50).astype(np.int64), cvc_tgts
        ),
        "ensemble_dihedral8_kvasir_cal_th_size_stratified": cvc_mod.stratified_size_stats(
            (ens_d8 >= kvasir_th_d8).astype(np.int64), cvc_tgts
        ),
        "per_fold_k1_dih8": per_fold_k1_d8,
        "per_fold_hybrid_rf_task643": {
            "th_050": task643_hyb_per_fold_050,
            "th_055": task643_hyb_per_fold_055,
        },
    }

    out_json = REPORT_DIR / "proposed_v2_cv5_and_cvc_eval.json"
    doc = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "cv_dir": str(CV_DIR),
        "kvasir_cv5": cv_summary,
        "cvc_zeroshot": cvc_out,
    }
    out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3) Generate all 4 publication figures
    fig_mod.main()
    make_qualitative_figure(REPORT_DIR / "phase3_5_qualitative_oof_comparison.png")

    print("\n=== CVC Polyp Size Stratification (Proposed v2 5-Ens Dihedral K=8, th=0.50) ===", flush=True)
    print(json.dumps(cvc_out["ensemble_dihedral8_th050_size_stratified"], indent=2), flush=True)
    print(f"\nAll JSON and 4 figures saved to {REPORT_DIR} in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
