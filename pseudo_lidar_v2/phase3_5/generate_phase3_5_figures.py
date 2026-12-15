#!/usr/bin/env python3
"""Generate publication-ready Phase 3.5 figures comparing Phase 1, 2, 3, and 3.5 (Proposed v2)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
P35_ROOT = V2_ROOT / "phase3_5"
REPORT_DIR = P35_ROOT / "final_report"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def make_geo15_separation_figure(out_path: Path) -> None:
    manifest = load_json(P35_ROOT / "datasets" / "geo15_manifest.json")
    sep = manifest["train_feature_separation"]
    labels_map = {
        "log_var_r1": "Normal Var (r=1px)\n[Phase 2]",
        "log_var_r4": "Normal Var (r=4/8px)\n[Phase 2]",
        "signed_curv": "Signed Mean Curv\n[Phase 2]",
        "view_incidence": "View-Normal Incidence\n[Phase 3.5]",
        "log_curvedness": "Curvedness (log C)\n[Phase 3.5]",
        "elev_s05": "3D Elevation (5%)\n[Phase 3.5]",
        "shape_index": "Shape Index (S)\n[Phase 3.5]",
        "elev_s15": "3D Elevation (15%)\n[Phase 3.5]",
        "elev_s30": "3D Elevation (30%)\n[Phase 3.5]",
    }
    order = [
        "log_var_r1", "log_var_r4", "signed_curv",
        "view_incidence", "log_curvedness", "elev_s05",
        "shape_index", "elev_s15", "elev_s30",
    ]
    vals = [sep[k]["cohen_d"] for k in order]
    lbls = [labels_map[k] for k in order]
    colors = ["#7f8c8d" if i < 3 else ("#e67e22" if k == "shape_index" else "#1f77b4") for i, k in enumerate(order)]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    y = np.arange(len(order))
    bars = ax.barh(y, vals, color=colors, edgecolor="#2c3e50", linewidth=0.8, height=0.68)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9.5)
    ax.set_xlabel("Polyp vs. Background Effect Size (Cohen's d, Kvasir Train N=800)", fontsize=10.5, fontweight="bold")
    ax.set_title("Pure 3D Pseudo-LiDAR Geometric Feature Separability (Zero RGB Color)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(-0.35, 1.20)
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    for b, v in zip(bars, vals):
        offset = 0.025 if v >= 0 else -0.025
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_ablation_figure(out_path: Path) -> None:
    runs_dir = P35_ROOT / "runs"
    s_a1 = load_json(runs_dir / "a1_fp1_perimg_softw_100ep" / "summary.json")
    s_a2 = load_json(runs_dir / "a2_geo15_fp1_perimg_softw_100ep" / "summary.json")
    s_b1 = load_json(runs_dir / "b1_geo15_grid_augv2_100ep" / "summary.json")
    s_b2 = load_json(runs_dir / "b2_geo15_ssg_grid_augv2_180ep" / "summary.json")
    s_c1 = load_json(runs_dir / "c1_geo15_msg_fp1_100ep" / "summary.json")
    s_d1 = load_json(runs_dir / "d1_proposed_v2_msg_grid_augv2_180ep" / "summary.json")

    labels = [
        "Old E\n(bs=1)",
        "Old E\n(bs=8)",
        "Baseline\nE_new",
        "Phase 2\nProp. 12ch",
        "P3.5 A1\n+fp1,Dice",
        "P3.5 A2\n+geo15",
        "P3.5 B2\n+Grid,180e",
        "P3.5 C1\n+MSG",
        "Proposed v2\n(MSG+All)",
    ]
    kvasir_k1 = [
        42.58,
        51.58,
        53.05,
        61.13,
        s_a1["eval_final_ema"]["k1_th050"]["polyp_iou"] * 100,
        s_a2["eval_final_ema"]["k1_th050"]["polyp_iou"] * 100,
        s_b2["eval_final"]["k1_th050"]["polyp_iou"] * 100,
        s_c1["eval_final_ema"]["k1_th050"]["polyp_iou"] * 100,
        s_d1["eval_final"]["k1_th050"]["polyp_iou"] * 100,
    ]
    kvasir_img = [
        40.80,
        50.20,
        53.79,
        60.98,
        s_a1["eval_final_ema"]["k1_th050"]["per_image_mean_polyp_iou"] * 100,
        s_a2["eval_final_ema"]["k1_th050"]["per_image_mean_polyp_iou"] * 100,
        s_b2["eval_final"]["k1_th050"]["per_image_mean_polyp_iou"] * 100,
        s_c1["eval_final_ema"]["k1_th050"]["per_image_mean_polyp_iou"] * 100,
        s_d1["eval_final"]["k1_th050"]["per_image_mean_polyp_iou"] * 100,
    ]
    cvc_d8 = [
        30.27,  # historical 200ep
        29.22,
        31.90,
        41.48,  # Hybrid K5 fixed split
        38.75,
        40.70,
        41.18,
        45.89,
        45.70,
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.8), dpi=220, sharex=True)
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, kvasir_k1, width=w, color="#2980b9", edgecolor="#1a252f", label="Kvasir Fixed Split: Pooled Polyp IoU (K=1, th=0.50)")
    b2 = ax1.bar(x + w / 2, kvasir_img, width=w, color="#27ae60", edgecolor="#1a252f", label="Kvasir Fixed Split: Per-Image Mean Polyp IoU (K=1)")
    ax1.axhline(74.22, color="#c0392b", linestyle="--", linewidth=1.3, label="2D RGB PraNet Reference (74.22%)")
    ax1.set_ylabel("Kvasir-SEG Polyp IoU (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Phase 1 -> Phase 3.5 Controlled Progression on Kvasir-SEG & External CVC-ClinicDB (Single Model)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylim(35, 79)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b4f72")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, color="#145a32")

    b3 = ax2.bar(x, cvc_d8, width=0.52, color=["#95a5a6"] * 3 + ["#5dade2", "#7fb3d5", "#2e86c1", "#2874a6", "#d35400", "#c0392b"], edgecolor="#1a252f", label="External CVC-ClinicDB Zero-Shot Polyp IoU (th=0.50)")
    ax2.axhline(65.91, color="#c0392b", linestyle="--", linewidth=1.3, label="2D RGB PraNet Reference (65.91%)")
    ax2.set_ylabel("CVC-ClinicDB Zero-Shot IoU (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(22, 70)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    for rect in b3:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_cv5_and_cvc_figure(v2_eval_json: Path, out_path: Path) -> None:
    v2_data = load_json(v2_eval_json)
    pri_s = load_json(P35_ROOT / "step1_priority_s" / "priority_s_results.json")

    kv_v2 = v2_data["kvasir_cv5"]
    cvc_v2 = v2_data["cvc_zeroshot"]

    # Kvasir 5-Fold CV means & SDs
    kv_names = [
        "Old E\n(Phase 3)",
        "Baseline\nE_new",
        "Prop. 12ch\n(Phase 3)",
        "Prop. 12ch\n(+Pri S)",
        "Proposed v2\n(K=1)",
        "Proposed v2\n(HybRF)",
    ]
    kv_means = [
        50.74,
        55.73,
        61.11,
        pri_s["part3_cv5_rotflip_tta_and_calibration"]["hybrid_dihedral8_rotflip_spatial10"]["nested_calibrated_fold_agg"]["polyp_iou_mean"] * 100,
        kv_v2["probs_k1"]["th_050_fold_agg"]["polyp_iou_mean"] * 100,
        kv_v2["probs_hybrid_rf"]["th_050_fold_agg"]["polyp_iou_mean"] * 100,
    ]
    kv_stds = [
        1.03,
        2.50,
        0.91,
        pri_s["part3_cv5_rotflip_tta_and_calibration"]["hybrid_dihedral8_rotflip_spatial10"]["nested_calibrated_fold_agg"]["polyp_iou_std"] * 100,
        kv_v2["probs_k1"]["th_050_fold_agg"]["polyp_iou_std"] * 100,
        kv_v2["probs_hybrid_rf"]["th_050_fold_agg"]["polyp_iou_std"] * 100,
    ]

    # CVC-ClinicDB 5-Model Ensemble
    cvc_names = [
        "Old E\n(5-Ens)",
        "Baseline\nE_new",
        "Prop. 12ch\n(th=0.50)",
        "Prop. 12ch\n(+Pri S)",
        "Proposed v2\n(K=1)",
        "Proposed v2\n(HybRF)",
    ]
    cvc_vals = [
        33.69,
        34.71,
        37.29,
        pri_s["part4_cvc_zeroshot_rotflip_and_calibration"]["ensemble_dihedral_k8_kvasir_cal_th"]["polyp_iou"] * 100,
        cvc_v2["ensemble_k1_th050"]["polyp_iou"] * 100,
        cvc_v2["ensemble_hybrid_rf_th050"]["polyp_iou"] * 100,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    colors = ["#95a5a6", "#7f8c8d", "#3498db", "#2980b9", "#e67e22", "#c0392b"]

    x1 = np.arange(len(kv_names))
    b1 = ax1.bar(x1, kv_means, yerr=kv_stds, capsize=4, color=colors, edgecolor="#1a252f", width=0.58)
    ax1.axhline(74.22, color="#2c3e50", linestyle="--", linewidth=1.3, label="2D RGB PraNet (74.22%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(kv_names, fontsize=8.3)
    ax1.set_ylabel("Polyp IoU (%, Mean ± SD across 5 Folds)", fontsize=10, fontweight="bold")
    ax1.set_title("Kvasir-SEG Leak-Free 5-Fold CV (N=1,000 OOF)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(42, 78)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.5)
    for rect, m, s in zip(b1, kv_means, kv_stds):
        ax1.text(rect.get_x() + rect.get_width() / 2, m + s + 0.6, f"{m:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    x2 = np.arange(len(cvc_names))
    b2 = ax2.bar(x2, cvc_vals, color=colors, edgecolor="#1a252f", width=0.58)
    ax2.axhline(65.91, color="#2c3e50", linestyle="--", linewidth=1.3, label="2D RGB PraNet (65.91%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cvc_names, fontsize=8.3)
    ax2.set_ylabel("Zero-Shot Polyp IoU (%, 5-Model Ensemble)", fontsize=10, fontweight="bold")
    ax2.set_title("External CVC-ClinicDB Zero-Shot (N=612 Images)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(25, 70)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.5)
    for rect, v in zip(b2, cvc_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    make_geo15_separation_figure(REPORT_DIR / "phase3_5_geo15_feature_separation.png")
    make_ablation_figure(REPORT_DIR / "phase3_5_ablation_progression.png")
    v2_eval_json = REPORT_DIR / "proposed_v2_cv5_and_cvc_eval.json"
    if v2_eval_json.is_file():
        make_cv5_and_cvc_figure(v2_eval_json, REPORT_DIR / "phase3_5_cv5_and_cvc_comparison.png")
    print(f"Figures saved cleanly to {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
