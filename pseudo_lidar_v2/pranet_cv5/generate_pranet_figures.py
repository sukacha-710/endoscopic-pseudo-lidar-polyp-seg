#!/usr/bin/env python3
"""Generate publication-quality (300 DPI) unified comparison figures including PraNet 5-Fold CV."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PRANET_JSON = ROOT / "eval_results/pranet_cv5_full_eval.json"
POLYPDAM_JSON = Path("/home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/eval_results/polyp_dam_cv5_full_eval.json")


def main() -> None:
    pr = json.loads(PRANET_JSON.read_text(encoding="utf-8"))
    pd = json.loads(POLYPDAM_JSON.read_text(encoding="utf-8"))
    c = pd["conditions"]
    p4 = pd["phase4c_3d_reference_a03_th050"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
    })

    # =========================================================================
    # Figure 1: Unified 5-Method Leak-Zero 5-Fold CV Master Comparison (3 panels)
    # =========================================================================
    fig = plt.figure(figsize=(17.5, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.0, 1.05], wspace=0.26)

    # --- Panel (a): 5 Methods across 5 Benchmarks ---
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [
        "Kvasir All\n(N=1,000)",
        "Kvasir\nNon-Sessile\n(n=804)",
        "Kvasir\nSessile\n(n=196)",
        "Ext. CVC\n5-Ens\n(N=612)",
        "Ext. ETIS\n5-Ens\n(N=196)",
    ]

    def get_5vals(obj: dict) -> list:
        return [
            obj["kvasir_oof"]["1024pt_all"]["pooled_polyp_iou"] * 100,
            obj["kvasir_oof"]["1024pt_non_sessile"]["pooled_polyp_iou"] * 100,
            obj["kvasir_oof"]["1024pt_sessile"]["pooled_polyp_iou"] * 100,
            obj["cvc_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
            obj["etis_external"]["1024pt_5ens"]["pooled_polyp_iou"] * 100,
        ]

    v_3d = get_5vals(p4)
    v_dep = get_5vals(c["depth_only"])
    v_rgbd = get_5vals(c["rgb_depth"])
    v_rgb = get_5vals(c["rgb_only"])
    v_pra = get_5vals(pr)

    x = np.arange(len(labels))
    w = 0.155
    series = [
        (-2 * w, v_3d, "#c0392b", "3D Proposed (P4C, Pure 3D)"),
        (-1 * w, v_dep, "#2980b9", "2D Polyp-DAM [Depth] (0.47M)"),
        (0 * w, v_rgbd, "#27ae60", "2D Polyp-DAM [RGB+D] (0.47M)"),
        (1 * w, v_rgb, "#95a5a6", "2D Polyp-DAM [RGB] (0.47M)"),
        (2 * w, v_pra, "#8e44ad", "2D PraNet [RGB, Pretrained 32.5M]"),
    ]
    for off, vals, col, lbl in series:
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#222222", linewidth=0.65)
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.9,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.7,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("Pooled Polyp IoU (%) [1,024-pt, th=0.50]")
    ax1.set_ylim(0, 102)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_title("(a) Leak-Zero 5-Fold CV & Zero-Shot (All 5 Methods)", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.2, ncol=1)

    # --- Panel (b): Kvasir 5-Fold Stability & External ETIS Single-Fold Stability ---
    ax2 = fig.add_subplot(gs[0, 1])
    m_names = ["3D\nProposed\n(P4C)", "Polyp-DAM\nDepth", "Polyp-DAM\nRGB+D", "Polyp-DAM\nRGB", "PraNet\nRGB\n(Pretr.)"]
    kv_pool = [v_3d[0], v_dep[0], v_rgbd[0], v_rgb[0], v_pra[0]]
    cvc_pool = [v_3d[3], v_dep[3], v_rgbd[3], v_rgb[3], v_pra[3]]
    etis_pool = [v_3d[4], v_dep[4], v_rgbd[4], v_rgb[4], v_pra[4]]

    xm = np.arange(len(m_names))
    ax2.plot(xm, kv_pool, marker="o", linewidth=2.2, markersize=6.8, color="#2c3e50", label="Kvasir OOF (In-Domain)")
    ax2.plot(xm, cvc_pool, marker="^", linewidth=2.2, markersize=6.8, color="#e67e22", label="Ext. CVC (Zero-Shot)")
    ax2.plot(xm, etis_pool, marker="s", linewidth=2.2, markersize=6.8, color="#c0392b", label="Ext. ETIS (Zero-Shot)")

    for i in range(len(m_names)):
        ax2.text(xm[i], kv_pool[i] + 1.8, f"{kv_pool[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#2c3e50", fontweight="bold")
        ax2.text(xm[i], cvc_pool[i] + 1.6, f"{cvc_pool[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#d35400")
        ax2.text(xm[i], etis_pool[i] - 3.6, f"{etis_pool[i]:.1f}", ha="center", va="top", fontsize=7.6, color="#c0392b", fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=8.0)
    ax2.set_ylabel("Pooled Polyp IoU (%) [1,024-pt]")
    ax2.set_ylim(28, 96)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_title("(b) In-Domain vs. Zero-Shot Trajectory", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=7.6)

    # --- Panel (c): Size-Bin Comparison on Kvasir & External ETIS (3D vs 2D Depth vs PraNet) ---
    ax3 = fig.add_subplot(gs[0, 2])
    bins = ["1_31_pts", "32_63_pts", "64_127_pts", "128_plus_pts"]
    bin_labels = ["Tiny\n1-31", "Small\n32-63", "Med\n64-127", "Large\n128+"]
    xb = np.arange(len(bins))

    for ds_key, ls, lbl_sfx in [("kvasir_oof", "-", "Kvasir"), ("etis_external", "--", "ETIS")]:
        y_pra = [pr[ds_key]["1024pt_size_bins"][b]["pooled_polyp_iou"] * 100 for b in bins]
        y_3d = [p4[ds_key]["1024pt_size_bins"][b]["pooled_polyp_iou"] * 100 for b in bins]
        y_dep = [c["depth_only"][ds_key]["1024pt_size_bins"][b]["pooled_polyp_iou"] * 100 for b in bins]
        ax3.plot(xb, y_pra, linestyle=ls, marker="D", linewidth=2.0, markersize=5.5, color="#8e44ad", label=f"PraNet ({lbl_sfx})")
        ax3.plot(xb, y_3d, linestyle=ls, marker="o", linewidth=2.0, markersize=5.5, color="#c0392b", label=f"3D P4C ({lbl_sfx})")
        ax3.plot(xb, y_dep, linestyle=ls, marker="s", linewidth=1.7, markersize=5.0, color="#2980b9", alpha=0.85, label=f"2D Depth ({lbl_sfx})")

    ax3.set_xticks(xb)
    ax3.set_xticklabels(bin_labels, fontsize=8.5)
    ax3.set_ylabel("Pooled Polyp IoU (%) [1,024-pt]")
    ax3.set_ylim(0, 100)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.set_title("(c) Size-Bin Profile: Kvasir (solid) & ETIS (dash)", fontweight="bold", pad=8)
    ax3.legend(loc="lower right", fontsize=7.0, ncol=2)

    fig.suptitle(
        "Unified 5-Fold CV & Zero-Shot Benchmark: 3D Pseudo-LiDAR vs. Polyp-DAM (0.47M) vs. PraNet (32.55M Pretrained)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    out1 = ROOT / "all_methods_cv5_comparison.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out1}")

    # =========================================================================
    # Figure 2: 2D vs 1,024-pt Parity (All 4 2D Models) + Complete-Miss (All 5 Models)
    # =========================================================================
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300, gridspec_kw={"wspace": 0.28})

    pts_2d, pts_1024 = [], []
    all_2d_entries = [
        ("PraNet [RGB]", pr, "#8e44ad"),
        ("Polyp-DAM [RGB+D]", c["rgb_depth"], "#27ae60"),
        ("Polyp-DAM [Depth]", c["depth_only"], "#2980b9"),
        ("Polyp-DAM [RGB]", c["rgb_only"], "#7f8c8d"),
    ]
    ds_markers = {"kvasir": "o", "cvc": "^", "etis": "s"}
    for lbl, obj, col in all_2d_entries:
        for ds_k, ds_s, k2, k1 in [
            ("kvasir_oof", "kvasir", "2d_all", "1024pt_all"),
            ("cvc_external", "cvc", "2d_5ens", "1024pt_5ens"),
            ("etis_external", "etis", "2d_5ens", "1024pt_5ens"),
        ]:
            v2d = obj[ds_k][k2]["pooled_polyp_iou"] * 100
            v1k = obj[ds_k][k1]["pooled_polyp_iou"] * 100
            pts_2d.append(v2d)
            pts_1024.append(v1k)
            ax_l.scatter(v2d, v1k, color=col, marker=ds_markers[ds_s], s=78, edgecolor="#111111", linewidth=0.7, zorder=4)

    r_val = float(np.corrcoef(pts_2d, pts_1024)[0, 1])
    max_diff = float(np.max(np.abs(np.array(pts_2d) - np.array(pts_1024))))
    lo = min(min(pts_2d), min(pts_1024)) - 3.0
    hi = max(max(pts_2d), max(pts_1024)) + 3.0
    ax_l.plot([lo, hi], [lo, hi], "k--", linewidth=1.1, alpha=0.6, label="y = x (exact parity)")
    for lbl, _, col in all_2d_entries:
        ax_l.scatter([], [], color=col, marker="o", s=55, label=lbl)
    for ds_s, mk, lbl in [("kvasir", "o", "Kvasir"), ("cvc", "^", "CVC"), ("etis", "s", "ETIS")]:
        ax_l.scatter([], [], color="#ffffff", edgecolor="#222222", marker=mk, s=55, label=lbl)

    ax_l.set_xlabel("2D Full-Pixel Pooled Polyp IoU (%)")
    ax_l.set_ylabel("1,024-Point Pooled Polyp IoU (%)")
    ax_l.set_xlim(lo, hi)
    ax_l.set_ylim(lo, hi)
    ax_l.grid(True, linestyle="--", alpha=0.4)
    ax_l.set_title(f"(a) 2D vs. 1,024-pt Parity (12 pts: r={r_val:.4f}, max |diff|={max_diff:.2f} pt)", fontsize=10.3, fontweight="bold")
    ax_l.legend(loc="lower right", ncol=2, fontsize=7.6)

    # Right panel: Complete Misses (IoU=0) across all 5 methods
    ds_labels = ["Kvasir All\n(N=1,000)", "Kvasir Sessile\n(n=196)", "Ext. CVC\n(N=612)", "Ext. ETIS\n(N=194 GT+)"]
    xz = np.arange(len(ds_labels))
    wz = 0.16

    def get_z(obj: dict) -> list:
        return [
            obj["kvasir_oof"]["1024pt_all"]["iou_zero_pos_gt"],
            obj["kvasir_oof"]["1024pt_sessile"]["iou_zero_pos_gt"],
            obj["cvc_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
            obj["etis_external"]["1024pt_5ens"]["iou_zero_pos_gt"],
        ]

    z_series = [
        (-2 * wz, get_z(p4), "#c0392b", "3D Proposed (P4C)"),
        (-1 * wz, get_z(c["depth_only"]), "#2980b9", "Polyp-DAM [Depth]"),
        (0 * wz, get_z(c["rgb_depth"]), "#27ae60", "Polyp-DAM [RGB+D]"),
        (1 * wz, get_z(c["rgb_only"]), "#95a5a6", "Polyp-DAM [RGB]"),
        (2 * wz, get_z(pr), "#8e44ad", "PraNet [RGB, Pretr.]"),
    ]
    for off, vals, col, lbl in z_series:
        bars = ax_r.bar(xz + off, vals, wz, color=col, edgecolor="#222222", linewidth=0.65, label=lbl)
        for bar in bars:
            h = int(bar.get_height())
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, h + 0.7, f"{h}", ha="center", va="bottom", fontsize=7.3)

    ax_r.set_xticks(xz)
    ax_r.set_xticklabels(ds_labels, fontsize=8.6)
    ax_r.set_ylabel("Complete-Miss Image Count (IoU = 0, lower is better)")
    ax_r.set_ylim(0, 64)
    ax_r.grid(axis="y", linestyle="--", alpha=0.4)
    ax_r.set_title("(b) Complete-Miss Cases (IoU=0 on 1,024-pt, th=0.50)", fontsize=10.3, fontweight="bold")
    ax_r.legend(loc="upper left", fontsize=7.8)

    fig2.tight_layout()
    out2 = ROOT / "pranet_2d_vs_1024pt_and_misses.png"
    fig2.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
