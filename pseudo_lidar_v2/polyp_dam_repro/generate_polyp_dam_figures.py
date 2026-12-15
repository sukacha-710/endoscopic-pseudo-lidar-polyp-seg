#!/usr/bin/env python3
"""Generate publication-quality (300 DPI) comparison figures for Polyp-DAM re-implementation vs 3D Phase 4C."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
EVAL_JSON = ROOT / "eval_results/polyp_dam_cv5_full_eval.json"


def main() -> None:
    d = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    c = d["conditions"]
    p4 = d["phase4c_3d_reference_a03_th050"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
    })

    # =========================================================================
    # Figure 1: Main 3-Panel Comparison (Benchmarks + Size-Bin Mechanism + ETIS Domain Stability)
    # =========================================================================
    fig = plt.figure(figsize=(16.5, 5.6), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.15, 0.95], wspace=0.28)

    # --- Panel A: Pooled Polyp IoU (1,024-pt, unified th=0.50) across 5 evaluation axes ---
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ["Kvasir All\n(N=1,000)", "Kvasir\nNon-Sessile\n(n=804)", "Kvasir\nSessile\n(n=196)", "Ext. CVC\n5-Ens\n(N=612)", "Ext. ETIS\n5-Ens\n(N=196)"]
    vals_3d = [
        p4["kvasir_oof"]["1024pt_all"]["pooled_polyp_iou"] * 100,
        p4["kvasir_oof"]["1024pt_non_sessile"]["pooled_polyp_iou"] * 100,
        p4["kvasir_oof"]["1024pt_sessile"]["pooled_polyp_iou"] * 100,
        p4["cvc_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        p4["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
    ]
    vals_dep = [
        c["depth_only"]["kvasir_oof"]["1024pt_all"]["pooled_polyp_iou"] * 100,
        c["depth_only"]["kvasir_oof"]["1024pt_non_sessile"]["pooled_polyp_iou"] * 100,
        c["depth_only"]["kvasir_oof"]["1024pt_sessile"]["pooled_polyp_iou"] * 100,
        c["depth_only"]["cvc_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        c["depth_only"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
    ]
    vals_rgbd = [
        c["rgb_depth"]["kvasir_oof"]["1024pt_all"]["pooled_polyp_iou"] * 100,
        c["rgb_depth"]["kvasir_oof"]["1024pt_non_sessile"]["pooled_polyp_iou"] * 100,
        c["rgb_depth"]["kvasir_oof"]["1024pt_sessile"]["pooled_polyp_iou"] * 100,
        c["rgb_depth"]["cvc_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        c["rgb_depth"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
    ]
    vals_rgb = [
        c["rgb_only"]["kvasir_oof"]["1024pt_all"]["pooled_polyp_iou"] * 100,
        c["rgb_only"]["kvasir_oof"]["1024pt_non_sessile"]["pooled_polyp_iou"] * 100,
        c["rgb_only"]["kvasir_oof"]["1024pt_sessile"]["pooled_polyp_iou"] * 100,
        c["rgb_only"]["cvc_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        c["rgb_only"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.19
    b1 = ax1.bar(x - 1.5 * w, vals_3d, w, label="3D Proposed v2 + Stage2 (Pure 3D)", color="#c0392b", edgecolor="#222222", linewidth=0.7)
    b2 = ax1.bar(x - 0.5 * w, vals_dep, w, label="2D Polyp-DAM [Depth-only]", color="#2980b9", edgecolor="#222222", linewidth=0.7)
    b3 = ax1.bar(x + 0.5 * w, vals_rgbd, w, label="2D Polyp-DAM [RGB+Depth]", color="#27ae60", edgecolor="#222222", linewidth=0.7)
    b4 = ax1.bar(x + 1.5 * w, vals_rgb, w, label="2D Polyp-DAM [RGB-only]", color="#95a5a6", edgecolor="#222222", linewidth=0.7)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Pooled Polyp IoU (%) [1,024-pt, th=0.50]")
    ax1.set_ylim(0, 88)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_title("(a) Leak-Zero 5-Fold CV & Zero-Shot Comparison", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.8)

    # --- Panel B: 3D Pure Geometry minus 2D Depth-only across Lesion Size Bins ---
    ax2 = fig.add_subplot(gs[0, 1])
    bins = ["1_31_pts", "32_63_pts", "64_127_pts", "128_plus_pts"]
    bin_labels = ["Tiny\n(1-31 pts)", "Small\n(32-63 pts)", "Medium\n(64-127 pts)", "Large\n(128+ pts)"]
    xb = np.arange(len(bins))

    for ds_label, ds_key, col, marker in [
        ("Kvasir OOF (N=1,000)", "kvasir_oof", "#2c3e50", "o"),
        ("Ext. ETIS (N=196)", "etis_external", "#c0392b", "s"),
        ("Ext. CVC (N=612)", "cvc_external", "#e67e22", "^"),
    ]:
        deltas = []
        for b in bins:
            v3 = p4[ds_key]["1024pt_size_bins"][b]["pooled_polyp_iou"] * 100
            v2 = c["depth_only"][ds_key]["1024pt_size_bins"][b]["pooled_polyp_iou"] * 100
            deltas.append(v3 - v2)
        ax2.plot(xb, deltas, marker=marker, linewidth=2.2, markersize=6.8, color=col, label=ds_label)
        for i, dv in enumerate(deltas):
            if ds_key == "cvc_external" and i == 3:
                va, off = "bottom", 0.7
            elif ds_key == "etis_external" and i == 1:
                va, off = "top", -0.9
            elif ds_key == "kvasir_oof" and i == 1:
                va, off = "bottom", 0.7
            else:
                va = "bottom" if dv >= 0 else "top"
                off = 0.8 if dv >= 0 else -1.1
            ax2.text(xb[i], dv + off, f"{dv:+.1f}", ha="center", va=va, fontsize=8.0, color=col, fontweight="bold")

    ax2.axhline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    ax2.axhspan(0, 6, color="#d5f5e3", alpha=0.30)
    ax2.axhspan(-16, 0, color="#fadbd8", alpha=0.22)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bin_labels, fontsize=8.8)
    ax2.set_ylabel("Delta Pooled IoU (3D - 2D Depth-only, pt)")
    ax2.set_ylim(-15.5, 5.5)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_title("(b) 3D vs 2D Depth-only by Lesion Size", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=8.2)

    # --- Panel C: External ETIS Zero-Shot Single-Fold Stability & Depth Prior Effect ---
    ax3 = fig.add_subplot(gs[0, 2])
    cond_names = ["2D\nRGB-only", "2D\nRGB+Depth", "2D\nDepth-only", "3D Pure\n(P4C)"]
    sf_means = [
        c["rgb_only"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["mean"] * 100,
        c["rgb_depth"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["mean"] * 100,
        c["depth_only"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["mean"] * 100,
        None,
    ]
    sf_sds = [
        c["rgb_only"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["sd"] * 100,
        c["rgb_depth"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["sd"] * 100,
        c["depth_only"]["etis_external"]["single_fold_mean_sd"]["1024pt_pooled_iou"]["sd"] * 100,
        None,
    ]
    ens_vals = [
        c["rgb_only"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        c["rgb_depth"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        c["depth_only"]["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        p4["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
    ]

    xc = np.arange(len(cond_names))
    w3 = 0.34
    # Single-fold bars (for 2D conditions)
    ax3.bar(
        xc[:3] - w3 / 2,
        sf_means[:3],
        w3,
        yerr=sf_sds[:3],
        capsize=4,
        color="#aed6f1",
        edgecolor="#222222",
        linewidth=0.7,
        label="Single-Fold Mean ± SD",
    )
    # 5-Model Ensemble bars
    colors_ens = ["#7f8c8d", "#27ae60", "#2980b9", "#c0392b"]
    ens_x = np.array([0 + w3 / 2, 1 + w3 / 2, 2 + w3 / 2, 3.0])
    bars_e = ax3.bar(ens_x, ens_vals, w3, color=colors_ens, edgecolor="#222222", linewidth=0.7, label="5-Model Ensemble (th=0.50)")
    for xi, (m, sd) in enumerate(zip(sf_means[:3], sf_sds[:3])):
        ax3.text(xi - w3 / 2, m + sd + 1.0, f"{m:.1f}\n±{sd:.1f}", ha="center", va="bottom", fontsize=7.2, color="#1b4f72")
    for bar in bars_e:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax3.set_xticks(xc)
    ax3.set_xticklabels(cond_names, fontsize=8.6)
    ax3.set_ylabel("External ETIS Pooled IoU (%) [1,024-pt]")
    ax3.set_ylim(0, 62)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.set_title("(c) ETIS Zero-Shot & Fold Stability", fontweight="bold", pad=8)
    ax3.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("Polyp-DAM (M²ixNet, 0.47M) Re-implementation vs. 3D Pseudo-LiDAR Proposed Method (Identical Leak-Zero Splits)", fontsize=12.5, fontweight="bold", y=1.01)
    out1 = ROOT / "polyp_dam_vs_3d_comparison.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out1}")

    # =========================================================================
    # Figure 2: 2D Full-Pixel vs 1,024-Point Evaluation Parity & Complete-Miss (IoU=0) Comparison
    # =========================================================================
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=300, gridspec_kw={"wspace": 0.28})

    pts_2d, pts_1024, tags = [], [], []
    mode_colors = {"rgb_depth": "#27ae60", "depth_only": "#2980b9", "rgb_only": "#7f8c8d"}
    ds_markers = {"kvasir": "o", "cvc": "^", "etis": "s"}
    for m in ["rgb_depth", "depth_only", "rgb_only"]:
        for ds_k, ds_short, k2, k1 in [
            ("kvasir_oof", "kvasir", "2d_all", "1024pt_all"),
            ("cvc_external", "cvc", "2d_5ens", "1024pt_5ens"),
            ("etis_external", "etis", "2d_5ens", "1024pt_5ens"),
        ]:
            v2d = c[m][ds_k][k2]["pooled_polyp_iou"] * 100
            v1k = c[m][ds_k][k1]["pooled_polyp_iou"] * 100
            pts_2d.append(v2d)
            pts_1024.append(v1k)
            tags.append((m, ds_short))
            ax_l.scatter(v2d, v1k, color=mode_colors[m], marker=ds_markers[ds_short], s=75, edgecolor="#111111", linewidth=0.7, zorder=4)

    r_val = float(np.corrcoef(pts_2d, pts_1024)[0, 1])
    max_diff = float(np.max(np.abs(np.array(pts_2d) - np.array(pts_1024))))
    ax_l.plot([40, 76], [40, 76], "k--", linewidth=1.1, alpha=0.6, label="y = x (exact parity)")
    # Legend proxies
    for m, lbl in [("rgb_depth", "RGB+Depth"), ("depth_only", "Depth-only"), ("rgb_only", "RGB-only")]:
        ax_l.scatter([], [], color=mode_colors[m], marker="o", s=55, label=lbl)
    for ds_s, mk, lbl in [("kvasir", "o", "Kvasir"), ("cvc", "^", "CVC"), ("etis", "s", "ETIS")]:
        ax_l.scatter([], [], color="#ffffff", edgecolor="#222222", marker=mk, s=55, label=lbl)

    ax_l.set_xlabel("2D Full-Pixel Pooled Polyp IoU (%)")
    ax_l.set_ylabel("1,024-Point Pooled Polyp IoU (%)")
    ax_l.set_xlim(42, 75)
    ax_l.set_ylim(42, 75)
    ax_l.grid(True, linestyle="--", alpha=0.4)
    ax_l.set_title(f"(a) 2D vs. 1,024-Point Parity (r={r_val:.4f}, max |diff|={max_diff:.2f} pt)", fontsize=10.5, fontweight="bold")
    ax_l.legend(loc="lower right", ncol=2, fontsize=8.0)

    # Right panel: Complete Misses (IoU = 0 among GT-positive images, 1,024-pt)
    ds_labels = ["Kvasir All\n(N=1,000)", "Kvasir Sessile\n(n=196)", "Ext. CVC\n(N=612)", "Ext. ETIS\n(N=194 GT+)"]
    xz = np.arange(len(ds_labels))
    wz = 0.20
    z_3d = [
        p4["kvasir_oof"]["1024pt_all"]["iou_zero_pos_gt"],
        p4["kvasir_oof"]["1024pt_sessile"]["iou_zero_pos_gt"],
        p4["cvc_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
        p4["etis_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
    ]
    z_dep = [
        c["depth_only"]["kvasir_oof"]["1024pt_all"]["iou_zero_pos_gt"],
        c["depth_only"]["kvasir_oof"]["1024pt_sessile"]["iou_zero_pos_gt"],
        c["depth_only"]["cvc_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
        c["depth_only"]["etis_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
    ]
    z_rgbd = [
        c["rgb_depth"]["kvasir_oof"]["1024pt_all"]["iou_zero_pos_gt"],
        c["rgb_depth"]["kvasir_oof"]["1024pt_sessile"]["iou_zero_pos_gt"],
        c["rgb_depth"]["cvc_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
        c["rgb_depth"]["etis_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
    ]
    z_rgb = [
        c["rgb_only"]["kvasir_oof"]["1024pt_all"]["iou_zero_pos_gt"],
        c["rgb_only"]["kvasir_oof"]["1024pt_sessile"]["iou_zero_pos_gt"],
        c["rgb_only"]["cvc_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
        c["rgb_only"]["etis_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
    ]

    for off, vals, col, lbl in [
        (-1.5 * wz, z_3d, "#c0392b", "3D Proposed (P4C)"),
        (-0.5 * wz, z_dep, "#2980b9", "2D Depth-only"),
        (0.5 * wz, z_rgbd, "#27ae60", "2D RGB+Depth"),
        (1.5 * wz, z_rgb, "#95a5a6", "2D RGB-only"),
    ]:
        bars = ax_r.bar(xz + off, vals, wz, color=col, edgecolor="#222222", linewidth=0.7, label=lbl)
        for bar in bars:
            h = int(bar.get_height())
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h}", ha="center", va="bottom", fontsize=7.8)

    ax_r.set_xticks(xz)
    ax_r.set_xticklabels(ds_labels, fontsize=8.8)
    ax_r.set_ylabel("Complete-Miss Image Count (IoU = 0, lower is better)")
    ax_r.set_ylim(0, 64)
    ax_r.grid(axis="y", linestyle="--", alpha=0.4)
    ax_r.set_title("(b) Complete-Miss Cases (IoU=0 on 1,024-pt, th=0.50)", fontsize=10.5, fontweight="bold")
    ax_r.legend(loc="upper left", fontsize=8.0)

    fig2.tight_layout()
    out2 = ROOT / "polyp_dam_2d_vs_1024pt_parity.png"
    fig2.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
