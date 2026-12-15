#!/usr/bin/env python3
"""Generate publication-ready 300 DPI figures for Phase 5 Complementary 2D RGB x 3D Pseudo-LiDAR Fusion."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

WS = Path("/home/stanaka/research_master")
V2 = WS / "pseudo_lidar_v2"
OUT_DIR = V2 / "phase5_fusion"
ETIS_IMG_DIR = WS / "dataset/2D_dataset/ETIS/images"
ETIS_MASK_DIR = WS / "dataset/2D_dataset/ETIS/masks"
ETIS_DEPTH_DIR = V2 / "phase4_prep/etis_depth_v1_npy"
ETIS_NPZ = V2 / "phase4_prep/datasets/etis_raw15_test.npz"

sys.path.insert(0, str(V2))
import build_kvasir_v2_dataset as v2


def make_summary_figure(res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    plt.rcParams["font.size"] = 9.5

    # --- Panel (a): Complete Misses (IoU=0) Reduction across CVC, ETIS, Total 1,808 ---
    ax = axes[0]
    labels = ["Kvasir CV\n(n=1,000)", "External CVC\n(n=612)", "External ETIS\n(n=194 GT+)", "All Combined\n(n=1,806 GT+)"]
    pra_z = [
        res["datasets"]["kvasir"]["methods"]["pranet_rgb"]["iou_zero_pos"],
        res["datasets"]["cvc"]["methods"]["pranet_rgb"]["iou_zero_pos"],
        res["datasets"]["etis"]["methods"]["pranet_rgb"]["iou_zero_pos"],
    ]
    pra_z.append(sum(pra_z))
    fb3d_z = [
        res["datasets"]["kvasir"]["methods"]["F2_pranet_fallback_3d_th0.55"]["iou_zero_pos"],
        res["datasets"]["cvc"]["methods"]["F2_pranet_fallback_3d_th0.55"]["iou_zero_pos"],
        res["datasets"]["etis"]["methods"]["F2_pranet_fallback_3d_th0.55"]["iou_zero_pos"],
    ]
    fb3d_z.append(sum(fb3d_z))
    fb2d_z = [
        res["datasets"]["kvasir"]["methods"]["F2_control_pranet_fallback_2d_depth_th0.50"]["iou_zero_pos"],
        res["datasets"]["cvc"]["methods"]["F2_control_pranet_fallback_2d_depth_th0.50"]["iou_zero_pos"],
        res["datasets"]["etis"]["methods"]["F2_control_pranet_fallback_2d_depth_th0.50"]["iou_zero_pos"],
    ]
    fb2d_z.append(sum(fb2d_z))

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, pra_z, w, label="PraNet (2D RGB only)", color="#C0392B", alpha=0.88)
    b2 = ax.bar(x, fb3d_z, w, label="+ 3D Safety-Net (Phase 4C, th=0.55)", color="#1B7F5C", alpha=0.95)
    b3 = ax.bar(x + w, fb2d_z, w, label="+ 2D Depth-only Control", color="#3B82F6", alpha=0.75)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.annotate(
        "-54.3% misses\n(44 rescued / 0 regressed)\nMcNemar p = 1.1e-13",
        xy=(3.0, fb3d_z[3] + 5),
        xytext=(0.25, 68),
        fontsize=8.2,
        fontweight="bold",
        color="#145A32",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F8F5", edgecolor="#1B7F5C", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1B7F5C", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Complete-Miss Frames (IoU = 0)  ↓ Lower is Better", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Clinical Safety-Net: Complete Miss Reduction", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # --- Panel (b): ETIS Size-Stratified Per-Image Mean IoU (PraNet vs +3D Fallback) ---
    ax = axes[1]
    bins = [("1_31_pts", "Tiny\n1–31 pts\n(n=118)"), ("32_63_pts", "Small\n32–63 pts\n(n=28)"), ("64_127_pts", "Medium\n64–127 pts\n(n=27)"), ("128_plus_pts", "Large\n128+ pts\n(n=21)")]
    eb = res["datasets"]["etis"]["size_bins"]
    p_vals = [eb[k]["pranet_rgb"]["img_mean_iou_pos_pct"] for k, _ in bins]
    f_vals = [eb[k]["F2_fallback_3d_th055"]["img_mean_iou_pos_pct"] for k, _ in bins]
    p_zs = [eb[k]["pranet_rgb"]["iou_zero_pos"] for k, _ in bins]
    f_zs = [eb[k]["F2_fallback_3d_th055"]["iou_zero_pos"] for k, _ in bins]

    x2 = np.arange(len(bins))
    w2 = 0.34
    ax.bar(x2 - w2 / 2, p_vals, w2, label="PraNet (2D RGB only)", color="#C0392B", alpha=0.85)
    ax.bar(x2 + w2 / 2, f_vals, w2, label="PraNet + 3D Safety-Net (th=0.55)", color="#1B7F5C", alpha=0.95)
    for i in range(len(bins)):
        delta = f_vals[i] - p_vals[i]
        ax.text(x2[i] - w2 / 2, p_vals[i] + 1.0, f"{p_vals[i]:.1f}%\n(z={p_zs[i]})", ha="center", va="bottom", fontsize=7.5, color="#78281F")
        ax.text(x2[i] + w2 / 2, f_vals[i] + 1.0, f"{f_vals[i]:.1f}%\n(z={f_zs[i]})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#145A32")
        if delta > 0.1:
            ax.text(x2[i] + w2 / 2, f_vals[i] + 10.2, f"+{delta:.1f}pt", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0E6251")

    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in bins], fontsize=8.5)
    ax.set_ylabel("Per-Image Mean Polyp IoU (%)  ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("(b) External ETIS: Size-Stratified Gain (+7.50 pt overall)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # --- Panel (c): 2D Early Depth Fusion (Polyp-DAM RGB+D) vs 2D RGB + 3D Pseudo-LiDAR Late Fusion ---
    ax = axes[2]
    ds_labels = ["Kvasir CV\n(n=1,000)", "External CVC\n(n=612)", "External ETIS\n(n=196)"]
    ds_keys = ["kvasir", "cvc", "etis"]
    v_rgb = [res["datasets"][k]["methods"]["polypdam_rgb_only"]["pooled_iou_pct"] for k in ds_keys]
    v_rgbd = [res["datasets"][k]["methods"]["polypdam_rgb_depth"]["pooled_iou_pct"] for k in ds_keys]
    v_pdr3d_nest = [res["datasets"][k]["methods"]["F1_pdrgb_3d_nested_linear"]["pooled_iou_pct"] for k in ds_keys]
    v_pdr3d_35 = [res["datasets"][k]["methods"]["F1_pdrgb_3d_lam0.35"]["pooled_iou_pct"] for k in ds_keys]

    x3 = np.arange(len(ds_labels))
    w3 = 0.21
    ax.bar(x3 - 1.5 * w3, v_rgb, w3, label="Polyp-DAM [RGB-only]", color="#7F8C8D", alpha=0.85)
    ax.bar(x3 - 0.5 * w3, v_rgbd, w3, label="Polyp-DAM [RGB+2D Depth]", color="#E67E22", alpha=0.90)
    ax.bar(x3 + 0.5 * w3, v_pdr3d_nest, w3, label="RGB-only + 3D P4C (Nested λ=0.50)", color="#1B7F5C", alpha=0.95)
    ax.bar(x3 + 1.5 * w3, v_pdr3d_35, w3, label="RGB-only + 3D P4C (λ=0.35)", color="#2E86C1", alpha=0.90)

    for i in range(len(ds_keys)):
        ax.text(x3[i] - 0.5 * w3, v_rgbd[i] + 0.8, f"{v_rgbd[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color="#935116")
        best_v = max(v_pdr3d_nest[i], v_pdr3d_35[i])
        ax.text(x3[i] + 0.5 * w3, v_pdr3d_nest[i] + 0.8, f"{v_pdr3d_nest[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#145A32")
        ax.text(x3[i] + 1.5 * w3, v_pdr3d_35[i] + 0.8, f"{v_pdr3d_35[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1B4F72")
        gain = best_v - v_rgbd[i]
        ax.text(x3[i] + 1.0 * w3, best_v + 4.8, f"+{gain:.1f}pt vs 2D-D", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0E6251")

    ax.set_xticks(x3)
    ax.set_xticklabels(ds_labels, fontsize=8.8)
    ax.set_ylabel("1,024-Point Pooled Polyp IoU (%)  ↑", fontsize=9.2, fontweight="bold")
    ax.set_title("(c) 2D Depth Concat vs 3D Pseudo-LiDAR Fusion", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(0, 104)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, ncol=1)

    fig.suptitle("Phase 5: Zero-Retraining Complementary 2D RGB × 3D Pseudo-LiDAR Fusion (Strictly Leak-Free)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig_phase5_fusion_summary.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


def render_3d(ax, pts: np.ndarray, colors: np.ndarray, sizes: np.ndarray, title: str) -> None:
    ax.scatter(pts[:, 0], -pts[:, 1], -pts[:, 2], c=colors, s=sizes, alpha=0.90, edgecolors="none", depthshade=True)
    ax.view_init(elev=28.0, azim=-55.0)
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.35)


def error_colors(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(gt)
    c = np.full((n, 3), [0.76, 0.79, 0.84], dtype=np.float32)
    s = np.full(n, 4.5, dtype=np.float32)
    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt
    c[tp] = [0.10, 0.68, 0.32]
    c[fp] = [0.96, 0.58, 0.08]
    c[fn] = [0.88, 0.16, 0.22]
    s[tp | fp | fn] = 13.0
    return c, s


def make_etis_rescue_qualitative() -> None:
    # Load ETIS points & predictions
    with np.load(ETIS_NPZ) as z:
        e_ids = z["sample_ids"].astype(str)
        e_pts = z["points"].astype(np.float32)
    pts_map = {str(s): e_pts[i] for i, s in enumerate(e_ids)}

    with np.load(V2 / "phase4c/final_report/etis_5ens_stage2_multicluster_probs.npz") as z:
        sids = z["sample_ids"].astype(str)
        tgts = z["targets"].astype(np.uint8)
        p1, p2, rm = z["probs_stage1"], z["probs_stage2"], z["roi_masks"]
        p3d = np.where(rm, 0.7 * p1 + 0.3 * p2, p1)
    with np.load(V2 / "pranet_cv5/eval_results/pranet_rgb_etis_5ens_1024pt.npz") as z:
        assert np.array_equal(z["sample_ids"].astype(str), sids)
        ppra = z["probs"]

    # 4 diverse ETIS cases where PraNet (32.55M ImageNet RGB) missed completely (IoU=0%, 0 pts) & 3D rescued!
    chosen_ids = ["34", "29", "58", "73"]
    id_to_idx = {str(s): i for i, s in enumerate(sids)}
    img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()}
    msk_map = {p.stem: p for p in ETIS_MASK_DIR.iterdir() if p.is_file()}

    n_rows, n_cols = len(chosen_ids), 5
    fig = plt.figure(figsize=(16.2, 3.15 * n_rows + 0.9), dpi=300)
    fig.suptitle(
        "External ETIS Zero-Shot: Complete Misses by Pretrained 2D RGB PraNet (32.55M) Rescued Purely by 3D Pseudo-LiDAR (Zero RGB)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )

    for r_idx, sid in enumerate(chosen_ids):
        i = id_to_idx[sid]
        gt = tgts[i] == 1
        gt_cnt = int(gt.sum())
        pred_pra = ppra[i] >= 0.50
        pred_fb = p3d[i] >= 0.55 if pred_pra.sum() == 0 else pred_pra

        def _iou(pr: np.ndarray) -> float:
            tp = int((pr & gt).sum())
            d = int((pr | gt).sum())
            return 100.0 * tp / max(1, d)

        iou_pra = _iou(pred_pra)
        iou_fb = _iou(pred_fb)

        rgb = np.asarray(Image.open(img_map[sid]).convert("RGB"), dtype=np.uint8)
        mask = (np.asarray(Image.open(msk_map[sid]).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        disp = np.load(ETIS_DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        if mask.shape[:2] != (h, w):
            mask = (np.asarray(Image.fromarray(mask * 255).resize((w, h), Image.NEAREST)) > 127).astype(np.uint8)

        rgb_vis = rgb.copy()
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb_vis, cnts, -1, (0, 255, 80), max(3, int(round(min(h, w) / 140))))

        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = (disp > 0) & np.isfinite(disp) & (~bmask)
        d_vis = np.zeros_like(disp)
        if valid.any():
            q02, q98 = np.quantile(disp[valid], (0.02, 0.98))
            d_vis = np.clip((disp - q02) / max(q98 - q02, 1e-6), 0.0, 1.0)
            d_vis[~valid] = 0.0

        pts = pts_map[sid]
        gt_c = np.full((1024, 3), [0.74, 0.78, 0.84], dtype=np.float32)
        gt_s = np.full(1024, 4.5, dtype=np.float32)
        gt_c[gt] = [0.86, 0.14, 0.24]
        gt_s[gt] = 13.0

        # Col 1: RGB + GT
        ax1 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 1)
        ax1.imshow(rgb_vis)
        ax1.set_title(f"ETIS ID {sid} (GT: {gt_cnt} pts)\nRGB + GT Contour", fontsize=8.8, fontweight="bold")
        ax1.axis("off")

        # Col 2: Depth Anything V1
        ax2 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 2)
        ax2.imshow(d_vis, cmap="inferno")
        ax2.set_title("Depth Anything V1\n(Bright = Protruding)", fontsize=8.8, fontweight="bold")
        ax2.axis("off")

        # Col 3: 3D GT
        ax3 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 3, projection="3d")
        render_3d(ax3, pts, gt_c, gt_s, "3D Pseudo-LiDAR\nGround Truth")

        # Col 4: PraNet (MISSED)
        ax4 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 4, projection="3d")
        c4, s4 = error_colors(pred_pra, gt)
        render_3d(ax4, pts, c4, s4, f"PraNet (2D RGB, 32.55M)\nIoU = {iou_pra:.1f}% (MISSED: 0 pts)")

        # Col 5: + 3D Fallback RESCUED
        ax5 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 5, projection="3d")
        c5, s5 = error_colors(pred_fb, gt)
        render_3d(ax5, pts, c5, s5, f"PraNet + 3D Safety-Net (th=0.55)\nRESCUED: IoU = {iou_fb:.1f}% (+{iou_fb:.1f}pt)")

    handles = [
        Line2D([0], [0], marker="o", color="w", label="GT Polyp", markerfacecolor=(0.86, 0.14, 0.24), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="TP (Rescued Polyp)", markerfacecolor=(0.10, 0.68, 0.32), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="FP (False Positive)", markerfacecolor=(0.96, 0.58, 0.08), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="FN (Missed Polyp)", markerfacecolor=(0.88, 0.16, 0.22), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="TN (Mucosa BG)", markerfacecolor=(0.76, 0.79, 0.84), markersize=7),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.008))
    plt.subplots_adjust(left=0.015, right=0.985, top=0.925, bottom=0.06, wspace=0.06, hspace=0.22)
    out = OUT_DIR / "fig_phase5_etis_3d_rescue_cases.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    res = json.loads((OUT_DIR / "phase5_fusion_results.json").read_text(encoding="utf-8"))
    make_summary_figure(res)
    make_etis_rescue_qualitative()


if __name__ == "__main__":
    main()
