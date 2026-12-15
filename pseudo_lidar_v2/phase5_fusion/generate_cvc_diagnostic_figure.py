#!/usr/bin/env python3
"""Generate 300 DPI 3-panel causal decomposition figure for CVC-ClinicDB small-lesion gap (D1-D4)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion")


def main() -> None:
    d = json.loads((OUT_DIR / "cvc_density_diagnostic.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=300)
    plt.rcParams["font.size"] = 9.2

    # --- Panel (a): D1 Point Density (N) & D2 Spatial Multi-Sampling (K) Saturation ---
    ax = axes[0]
    ns = [512, 1024, 2048, 4096]
    d1_ov = [d["D1_inference_point_density_sweep"][f"N_{n}"]["overall"]["pooled_iou"] for n in ns]
    d1_s = [d["D1_inference_point_density_sweep"][f"N_{n}"]["size_bins"]["32_63_pts"]["pooled_iou"] for n in ns]
    d1_t = [d["D1_inference_point_density_sweep"][f"N_{n}"]["size_bins"]["1_31_pts"]["pooled_iou"] for n in ns]

    x_pos = np.arange(len(ns))
    ax.plot(x_pos, d1_ov, "o-", color="#1B7F5C", lw=2.3, ms=7, label="D1 Overall (N pts, K=1)")
    ax.plot(x_pos, d1_s, "s--", color="#2E86C1", lw=1.9, ms=6, label="D1 Small 32–63 pts")
    ax.plot(x_pos, d1_t, "^:", color="#E67E22", lw=1.9, ms=6, label="D1 Tiny 1–31 pts")

    # Overlay D2 K=20 saturation reference + 2D Depth-only reference
    k20_ov = d["D2_multisampling_spatial_tta_sweep"]["K_20"]["overall"]["pooled_iou"]
    d2_ref = d["D3_oracle_roi_stage2_decomposition"]["ref_2d_polypdam_depth_only"]["overall"]["pooled_iou"]
    ax.axhline(k20_ov, color="#145A32", ls="-.", lw=1.3, alpha=0.8, label=f"D2 Spatial TTA K=20 ({k20_ov:.2f}%)")
    ax.axhline(d2_ref, color="#C0392B", ls="--", lw=1.5, alpha=0.85, label=f"2D Polyp-DAM [Depth] ({d2_ref:.2f}%)")

    for i, val in enumerate(d1_ov):
        ax.text(x_pos[i], val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#145A32")
    for i, val in enumerate(d1_t):
        ax.text(x_pos[i], val + 1.1, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#935116")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N={n}" for n in ns], fontsize=8.8)
    ax.set_ylabel("CVC Pooled Polyp IoU (%)  ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) D1/D2: Density Scaling Saturates at ~48%", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(0, 76)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, ncol=1)

    # --- Panel (b): D4 Feature S/N (Cohen's d) on Tiny (1-31 pts) vs Large (128+ pts) ---
    ax = axes[1]
    d4 = d["D4_geo15_feature_separability_cohen_d"]
    feats = [("shape_index", "Shape Index"), ("elev_s05", "Elev s05"), ("elev_s15", "Elev s15"), ("elev_s30", "Elev s30")]
    x2 = np.arange(len(feats))
    w2 = 0.25
    kv_t = [d4["kvasir_1000"]["tiny_1_31"][k] for k, _ in feats]
    cv_t = [d4["cvc_612"]["tiny_1_31"][k] for k, _ in feats]
    et_t = [d4["etis_196"]["tiny_1_31"][k] for k, _ in feats]

    ax.bar(x2 - w2, kv_t, w2, label="Kvasir Tiny (n=58)", color="#2E86C1", alpha=0.88)
    ax.bar(x2, cv_t, w2, label="CVC Tiny 384×288 (n=77)", color="#C0392B", alpha=0.90)
    ax.bar(x2 + w2, et_t, w2, label="ETIS Tiny 1225×966 (n=118)", color="#1B7F5C", alpha=0.90)
    for i in range(len(feats)):
        ax.text(x2[i] - w2, kv_t[i] + 0.015, f"{kv_t[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#1B4F72")
        ax.text(x2[i], cv_t[i] + 0.015, f"{cv_t[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#78281F")
        ax.text(x2[i] + w2, et_t[i] + 0.015, f"{et_t[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#145A32")

    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in feats], fontsize=8.8)
    ax.set_ylabel("3D Feature Separability (Cohen's d)  ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("(b) D4: Tiny-Polyp (1–31 pts) 3D Depth S/N Drop on CVC", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # --- Panel (c): D3 Oracle Tight-ROI Decomposition by Size Bin ---
    ax = axes[2]
    d3 = d["D3_oracle_roi_stage2_decomposition"]
    bins = [("1_31_pts", "Tiny\n1–31"), ("32_63_pts", "Small\n32–63"), ("64_127_pts", "Med\n64–127"), ("128_plus_pts", "Large\n128+")]
    v_p4c = [d3["phase4c_pred_roi_a03"]["size_bins"][k]["pooled_iou"] for k, _ in bins]
    v_2dd = [d3["ref_2d_polypdam_depth_only"]["size_bins"][k]["pooled_iou"] for k, _ in bins]
    v_ob = [d3["oracle_roi_stage2_blend05"]["size_bins"][k]["pooled_iou"] for k, _ in bins]
    v_op = [d3["oracle_roi_stage2_pure"]["size_bins"][k]["pooled_iou"] for k, _ in bins]

    x3 = np.arange(len(bins))
    w3 = 0.20
    ax.bar(x3 - 1.5 * w3, v_p4c, w3, label="Phase 4C Pred-ROI (3D)", color="#7F8C8D", alpha=0.88)
    ax.bar(x3 - 0.5 * w3, v_ob, w3, label="Oracle ROI + St1 Outside (3D)", color="#E67E22", alpha=0.85)
    ax.bar(x3 + 0.5 * w3, v_2dd, w3, label="2D Polyp-DAM [Depth-only]", color="#C0392B", alpha=0.85)
    ax.bar(x3 + 1.5 * w3, v_op, w3, label="Oracle Tight-ROI Pure 3D", color="#1B7F5C", alpha=0.95)

    for i in range(len(bins)):
        ax.text(x3[i] - 1.5 * w3, v_p4c[i] + 0.9, f"{v_p4c[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#424949")
        ax.text(x3[i] + 0.5 * w3, v_2dd[i] + 0.9, f"{v_2dd[i]:.1f}", ha="center", va="bottom", fontsize=7.1, color="#78281F")
        ax.text(x3[i] + 1.5 * w3, v_op[i] + 0.9, f"{v_op[i]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#145A32")

    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in bins], fontsize=8.8)
    ax.set_ylabel("CVC Pooled Polyp IoU (%)  ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("(c) D3: Local 3D Beats 2D Depth Once Global FPs Removed", fontsize=9.9, fontweight="bold", pad=8)
    ax.set_ylim(0, 86)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True)

    fig.suptitle("Phase 5B: Causal Decomposition of External CVC-ClinicDB Small-Lesion Gap (3D vs 2D Depth-only)", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig_phase5_cvc_causal_decomposition.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
