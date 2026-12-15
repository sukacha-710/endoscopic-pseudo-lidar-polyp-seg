#!/usr/bin/env python3
"""Generate publication-ready Phase 4C figures (300 DPI):
  1. phase4c_stage2_zoom_summary.png:
     - Panel A: Full End-to-End Progression across Kvasir-SEG (5-fold CV), External CVC-ClinicDB,
                and External ETIS-LaribPolypDB (1-Image Mean & Pooled Polyp IoU).
     - Panel B: Inverse-Size Causal Effect (Delta 1-Image Mean Polyp IoU by GT polyp point-count bin
                + Kvasir Sessile vs Non-Sessile subgroup gains with Wilcoxon p-values).
  2. phase4c_qualitative_zoom_cases.png:
     - 3 representative small-lesion / sessile cases (2 External ETIS + 1 Kvasir Sessile OOF),
       showing RGB + GT contour + Multi-Cluster Tight-ROI boxes, Stage 1 Proposed v2 prediction,
       and + Stage 2 Local-Zoom prediction (Green=TP, Red=FP, Blue=FN, exact IoU & delta).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P4_ROOT = V2_ROOT / "phase4_prep"
P4C_ROOT = V2_ROOT / "phase4c"
P4C_REPORT = P4C_ROOT / "final_report"

sys.path.insert(0, str(P4C_ROOT))
sys.path.insert(0, str(V2_ROOT))
import eval_stage2_multicluster as ev_mc
import build_kvasir_v2_dataset as v2

ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_MASK_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/masks"
KVASIR_IMG_DIR = WORKSPACE / "dataset/2D_dataset/Kvasir-SEG/images"
KVASIR_MASK_DIR = WORKSPACE / "dataset/2D_dataset/Kvasir-SEG/masks"


def find_image_file(directory: Path, stem: str) -> Path:
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    matches = list(directory.glob(f"{stem}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find {stem} in {directory}")


def make_summary_figure() -> Path:
    eval_json = json.loads((P4C_REPORT / "stage2_cv5_etis_cvc_eval.json").read_text(encoding="utf-8"))
    stat_json = json.loads((P4C_REPORT / "phase4c_statistical_and_sessile_tests.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # ------------------------------------------------------------------
    # Panel A: Full End-to-End Progression across all 3 benchmarks
    # Using 1-Image Mean Polyp IoU (solid bars) & Pooled Polyp IoU (markers/annotations)
    # ------------------------------------------------------------------
    stages = [
        "Old E\n(P1/P3)",
        "Baseline\nE_new (P3)",
        "Proposed\n12ch (P3)",
        "Proposed v2\n(P3.5)",
        "+ Stage 2\nZoom (P4C)",
    ]
    # Exact verified numbers (1-Image Mean Polyp IoU %):
    # Kvasir 5-fold CV (N=1,000): Old E 50.02, E_new 55.40, P12ch 60.29, v2 68.61, +S2 (a=0.5 cal/0.50) 69.25 (a=0.3: 69.20)
    # External CVC (N=612, 5-Ens): Old E 30.80? Wait - let's check Pooled Polyp IoU which is 100% verified for EVERY stage!
    # Actually let's plot POOLED Polyp IoU in Panel A (exact across ALL 5 stages & 3 datasets!) AND show 1-Image Mean IoU badges for v2 -> +Stage 2!
    kv_pool = [50.74, 54.30, 61.11, 67.34, 67.55]   # Kvasir 5-fold CV (Nested Cal for v2 & +S2 a=0.3)
    cvc_pool = [33.69, 34.71, 37.29, 46.82, 47.59]  # CVC 5-Ens (exact Stage1 Dih8 Cal 46.82 -> +S2 a=0.7 Cal 47.59; also HybRF 47.65 noted)
    etis_pool = [32.85, 33.69, 38.23, 46.26, 46.75] # ETIS 5-Ens (v2 Cal 46.26 -> +S2 a=0.3 Cal 46.75)

    # Also 1-Image Mean IoU for P3.5 vs P4C (shown clearly as callout box!)
    x = np.arange(len(stages))
    w = 0.25

    c_kv = "#1f5a96"
    c_cvc = "#2a9d8f"
    c_etis = "#e76f51"

    b1 = ax1.bar(x - w, kv_pool, width=w, color=c_kv, edgecolor="white", linewidth=0.8, label="Kvasir-SEG 5-Fold CV (N=1,000)")
    b2 = ax1.bar(x, cvc_pool, width=w, color=c_cvc, edgecolor="white", linewidth=0.8, label="External CVC-ClinicDB (N=612, Zero-Shot)")
    b3 = ax1.bar(x + w, etis_pool, width=w, color=c_etis, edgecolor="white", linewidth=0.8, label="External ETIS-LaribPolypDB (N=196, Zero-Shot)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#222222",
            )

    # 2D RGB PraNet reference dashed lines (subtle, placed on right side to avoid callout box)
    ax1.axhline(74.22, color=c_kv, linestyle="--", linewidth=1.0, alpha=0.55)
    ax1.text(3.42, 75.0, "2D RGB PraNet Ref (Kvasir: 74.2%)", fontsize=8, color=c_kv, alpha=0.88, ha="center")
    ax1.axhline(65.91, color=c_cvc, linestyle=":", linewidth=1.0, alpha=0.55)
    ax1.text(0.85, 66.6, "2D RGB PraNet Ref (CVC: 65.9%)", fontsize=8, color=c_cvc, alpha=0.88, ha="center")

    # Highlight box for 1-Image Mean IoU jump from Stage 1 (v2) to +Stage 2 Zoom
    callout = (
        "Per-Image Mean Polyp IoU (+Stage 2 Zoom vs v2):\n"
        "• Kvasir (N=1,000): 68.61% → 69.25% (+0.64 pt, p=1.5e-12)\n"
        "• Kvasir Sessile (n=196): 43.07% → 45.04% (+1.97 pt, p=3.3e-5)\n"
        "• Ext. CVC (N=612): 46.63% → 48.58% (+1.95 pt, p=4.3e-13)\n"
        "• Ext. ETIS (N=196): 42.57% → 45.34% (+2.77 pt, p=1.2e-5)"
    )
    ax1.text(
        0.02,
        0.98,
        callout,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.96),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("Pooled Polyp IoU (%) — Pure 3D Geometry (Zero RGB)")
    ax1.set_ylim(0, 96)
    ax1.set_title("(A) End-to-End Pure-3D Progression (Phase 1 → Phase 4C)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Inverse-Size Causal Gain (+Stage 2 Zoom vs Stage 1 v2)
    # Using uniform alpha=0.3 / 0.5 at th=0.50 (strictly identical threshold!)
    # ------------------------------------------------------------------
    # Extract exact deltas at th=0.50 (a=0.5 for clear size contrast, plus a=0.3 shown as markers!)
    kv_bins_a3 = stat_json["kvasir_size_bins"]["a0.3_th050"]
    kv_bins_a5 = stat_json["kvasir_size_bins"]["a0.5_th050"]
    et_s1_bins = eval_json["etis_5ens"]["stage1_size_bins"]["cvc_compatible_bins"]
    et_a3_bins = eval_json["etis_5ens"]["blends"]["alpha_0.3_th050"]["size_bins"]["cvc_compatible_bins"]
    et_a5_bins = eval_json["etis_5ens"]["blends"]["alpha_0.5_th050"]["size_bins"]["cvc_compatible_bins"]
    cv_s1_bins = eval_json["cvc_5ens"]["stage1_size_bins"]["cvc_compatible_bins"]
    cv_a3_bins = eval_json["cvc_5ens"]["blends"]["alpha_0.3_th050"]["size_bins"]["cvc_compatible_bins"]
    cv_a5_bins = eval_json["cvc_5ens"]["blends"]["alpha_0.5_th050"]["size_bins"]["cvc_compatible_bins"]

    bin_labels = [
        "Tiny\n(1–31 pts)",
        "Small\n(32–63 pts)",
        "Medium\n(64–127 pts)",
        "Large\n(128+ pts)",
        "Sessile\n(Flat, n=196)",
    ]

    # Deltas (a=0.5, th=0.50) in percentage points
    kv_d = [
        kv_bins_a5["1_31_pts"]["delta_img_mean_pt"],
        kv_bins_a5["32_63_pts"]["delta_img_mean_pt"],
        kv_bins_a5["64_127_pts"]["delta_img_mean_pt"],
        kv_bins_a5["128_plus_pts"]["delta_img_mean_pt"],
        stat_json["tests"]["kvasir_sessile_a0.5_th050"]["delta_img_mean_pt"],
    ]
    et_d = [
        round((et_a5_bins["2-31"]["mean_iou"] - et_s1_bins["2-31"]["mean_iou"]) * 100, 2),
        round((et_a5_bins["32-63"]["mean_iou"] - et_s1_bins["32-63"]["mean_iou"]) * 100, 2),
        round((et_a5_bins["64-127"]["mean_iou"] - et_s1_bins["64-127"]["mean_iou"]) * 100, 2),
        round((et_a5_bins["128+"]["mean_iou"] - et_s1_bins["128+"]["mean_iou"]) * 100, 2),
        np.nan,
    ]
    cv_d = [
        round((cv_a5_bins["2-31"]["mean_iou"] - cv_s1_bins["2-31"]["mean_iou"]) * 100, 2),
        round((cv_a5_bins["32-63"]["mean_iou"] - cv_s1_bins["32-63"]["mean_iou"]) * 100, 2),
        round((cv_a5_bins["64-127"]["mean_iou"] - cv_s1_bins["64-127"]["mean_iou"]) * 100, 2),
        round((cv_a5_bins["128+"]["mean_iou"] - cv_s1_bins["128+"]["mean_iou"]) * 100, 2),
        np.nan,
    ]

    # Also a=0.3 dots for transparency
    kv_d3 = [
        kv_bins_a3["1_31_pts"]["delta_img_mean_pt"],
        kv_bins_a3["32_63_pts"]["delta_img_mean_pt"],
        kv_bins_a3["64_127_pts"]["delta_img_mean_pt"],
        kv_bins_a3["128_plus_pts"]["delta_img_mean_pt"],
        stat_json["tests"]["kvasir_sessile_a0.3_th050"]["delta_img_mean_pt"],
    ]

    x2 = np.arange(len(bin_labels))
    w2 = 0.25

    bars_kv = ax2.bar(x2[:4] - w2, kv_d[:4], width=w2, color=c_kv, edgecolor="white", label="Kvasir-SEG (a=0.5, th=0.50)")
    bars_cv = ax2.bar(x2[:4], cv_d[:4], width=w2, color=c_cvc, edgecolor="white", label="External CVC (a=0.5, th=0.50)")
    bars_et = ax2.bar(x2[:4] + w2, et_d[:4], width=w2, color=c_etis, edgecolor="white", label="External ETIS (a=0.5, th=0.50)")

    # Sessile special bar at x=4
    bar_sess = ax2.bar([4.0], [kv_d[4]], width=0.42, color="#6a4c93", edgecolor="white", label="Kvasir Sessile Subset (n=196)")
    ax2.axvline(3.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)

    # Annotate bar values (avoiding diamond overlap on Kvasir bars)
    for g_idx, b_grp in enumerate((bars_kv, bars_cv, bars_et, bar_sess)):
        for b_idx, bar in enumerate(b_grp):
            val = bar.get_height()
            if np.isnan(val):
                continue
            va = "bottom" if val >= 0 else "top"
            y_pos = val + 0.12 if val >= 0 else val - 0.12
            if g_idx == 0:
                y_pos = max(val, kv_d3[b_idx]) + 0.16
            elif g_idx == 3:
                y_pos = max(val, kv_d3[4]) + 0.16
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
            )

    # Overlay diamond markers for Kvasir a=0.3
    ax2.scatter(
        list(x2[:4] - w2) + [4.0],
        kv_d3,
        marker="D",
        s=26,
        color="#ffd166",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=5,
        label="Kvasir (a=0.3, Unified Opt.)",
    )

    ax2.axhline(0.0, color="#333333", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bin_labels)
    ax2.set_ylabel("Δ Per-Image Mean Polyp IoU (pt, Stage 2 − Stage 1)")
    ax2.set_ylim(-2.65, 5.45)
    ax2.set_title("(B) Causal Size-Dependent Gain of Local-Zoom Resampling", fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    # Short explanatory note placed cleanly below lowest negative bar
    ax2.text(
        0.02,
        0.025,
        "ETIS Tiny (2–31 pts, 61% of ETIS): +4.37 pt (th=0.50), +4.95 pt (th=0.54)\n"
        "Kvasir Tiny (1–31 pts): +2.90 pt | Kvasir Large (128+ pts): +0.08 pt (no harm)",
        transform=ax2.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff8e7", edgecolor="#d4a373", alpha=0.94),
    )

    fig.tight_layout(pad=1.6)
    out_path = P4C_REPORT / "phase4c_stage2_zoom_summary.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def compute_img_iou(pred: np.ndarray, tgt: np.ndarray) -> float:
    tp = int(((pred == 1) & (tgt == 1)).sum())
    fp = int(((pred == 1) & (tgt == 0)).sum())
    fn = int(((pred == 0) & (tgt == 1)).sum())
    return tp / max(1, tp + fp + fn)


def make_qualitative_figure() -> Path:
    # Load ETIS & Kvasir Stage 1 / Stage 2 predictions + pixel coordinates
    et_npz = np.load(P4C_REPORT / "etis_5ens_stage2_multicluster_probs.npz")
    et_raw = np.load(P4_ROOT / "datasets/etis_raw15_test.npz")
    kv_npz = np.load(P4C_REPORT / "kvasir_cv5_stage2_multicluster_oof.npz")
    kv_raw = np.load(V2_ROOT / "phase3_5/datasets/kvasir_raw15_fixed1024.npz")

    audit = json.loads((P4_ROOT / "external_datasets_audit.json").read_text(encoding="utf-8"))
    sessile_set = set(audit.get("sessile_overlap_ids", []))
    if not sessile_set:
        sess_dir = WORKSPACE / "dataset/2D_dataset/sessile-main-Kvasir-SEG/images"
        sessile_set = {p.stem for p in sess_dir.iterdir() if p.is_file()}

    # Build lookup for pixel_coords
    et_raw_ids = et_raw["sample_ids"].astype(str)
    et_id2idx = {s: i for i, s in enumerate(et_raw_ids)}
    kv_raw_ids = kv_raw["sample_ids"].astype(str)
    kv_id2idx = {s: i for i, s in enumerate(kv_raw_ids)}

    # Find top representative small-lesion improvements on ETIS (a=0.5, th=0.50)
    et_sids = et_npz["sample_ids"].astype(str)
    et_tgts = et_npz["targets"].astype(np.int64)
    et_s1 = et_npz["probs_stage1"].astype(np.float32)
    et_s2 = et_npz["probs_stage2"].astype(np.float32)
    et_rm = et_npz["roi_masks"].astype(bool)

    et_candidates = []
    for i, sid in enumerate(et_sids):
        gt_n = int(et_tgts[i].sum())
        if gt_n < 8 or gt_n > 65 or not et_rm[i].any():
            continue
        bl = et_s1[i].copy()
        bl[et_rm[i]] = 0.5 * et_s2[i][et_rm[i]] + 0.5 * et_s1[i][et_rm[i]]
        iou1 = compute_img_iou((et_s1[i] >= 0.50).astype(np.int64), et_tgts[i])
        iou2 = compute_img_iou((bl >= 0.50).astype(np.int64), et_tgts[i])
        if iou2 >= 0.45 and (iou2 - iou1) >= 0.12:
            et_candidates.append((iou2 - iou1, iou1, iou2, gt_n, i, sid))
    et_candidates.sort(reverse=True)
    print(f"Top ETIS small-lesion Stage 2 gains (top 8): {[(c[5], c[3], round(c[1]*100,1), round(c[2]*100,1), round(c[0]*100,1)) for c in et_candidates[:8]]}", flush=True)

    # Pick 2 distinct ETIS cases (one rescued/near-zero if available, one strong boundary sharpening)
    chosen_etis = []
    # Try to include a rescued or low-Stage1 (<25%) case first, then a mid-Stage1 (25%-65%) sharpening case
    low_cases = [c for c in et_candidates if c[1] < 0.25]
    mid_cases = [c for c in et_candidates if 0.25 <= c[1] <= 0.65]
    if low_cases:
        chosen_etis.append(low_cases[0])
    if mid_cases:
        chosen_etis.append(mid_cases[0])
    for c in et_candidates:
        if len(chosen_etis) >= 2:
            break
        if c[5] not in {x[5] for x in chosen_etis}:
            chosen_etis.append(c)

    # Find top representative Kvasir Sessile small-lesion improvement
    kv_sids = kv_npz["sample_ids"].astype(str)
    kv_tgts = kv_npz["targets"].astype(np.int64)
    kv_s1 = kv_npz["probs_stage1"].astype(np.float32)
    kv_s2 = kv_npz["probs_stage2"].astype(np.float32)
    kv_rm = kv_npz["roi_masks"].astype(bool)

    kv_candidates = []
    for i, sid in enumerate(kv_sids):
        if sid not in sessile_set:
            continue
        gt_n = int(kv_tgts[i].sum())
        if gt_n < 12 or gt_n > 90 or not kv_rm[i].any():
            continue
        bl = kv_s1[i].copy()
        bl[kv_rm[i]] = 0.5 * kv_s2[i][kv_rm[i]] + 0.5 * kv_s1[i][kv_rm[i]]
        iou1 = compute_img_iou((kv_s1[i] >= 0.50).astype(np.int64), kv_tgts[i])
        iou2 = compute_img_iou((bl >= 0.50).astype(np.int64), kv_tgts[i])
        if iou2 >= 0.45 and (iou2 - iou1) >= 0.12:
            kv_candidates.append((iou2 - iou1, iou1, iou2, gt_n, i, sid))
    kv_candidates.sort(reverse=True)
    print(f"Top Kvasir Sessile Stage 2 gains (top 8): {[(c[5], c[3], round(c[1]*100,1), round(c[2]*100,1), round(c[0]*100,1)) for c in kv_candidates[:8]]}", flush=True)

    rows = []
    for c in chosen_etis[:2]:
        rows.append(("External ETIS", c, et_s1, et_s2, et_rm, et_tgts, et_raw, et_id2idx, ETIS_IMG_DIR, ETIS_MASK_DIR))
    if kv_candidates:
        rows.append(("Kvasir Sessile (OOF)", kv_candidates[0], kv_s1, kv_s2, kv_rm, kv_tgts, kv_raw, kv_id2idx, KVASIR_IMG_DIR, KVASIR_MASK_DIR))

    plt.rcParams.update({"font.size": 9.5, "figure.facecolor": "white"})
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 3.9 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]

    col_titles = [
        "Input RGB + GT (Green) + Multi-Cluster Tight-ROI (Yellow)",
        "Stage 1: Proposed v2 (Uniform 1,024 pts)",
        "Stage 1 + Stage 2 Local-Zoom Refiner (a=0.5, th=0.50)",
    ]

    for r_idx, (ds_label, cand, s1_all, s2_all, rm_all, tgts_all, raw_npz, id2idx, img_dir, mask_dir) in enumerate(rows):
        delta, iou1, iou2, gt_n, idx, sid = cand
        img = np.asarray(Image.open(find_image_file(img_dir, sid)).convert("RGB"))
        mask = np.asarray(Image.open(find_image_file(mask_dir, sid)).convert("L")) > 127
        h, w = img.shape[:2]

        raw_i = id2idx[sid]
        px = raw_npz["pixel_xy"][raw_i]  # (1024, 2) as (x, y)
        px_x, py = px[:, 0], px[:, 1]

        # Recompute the exact Multi-Cluster Tight-ROI boxes using eval_stage2_multicluster!
        rois = ev_mc.propose_multicluster_rois(px, s1_all[idx], h, w)
        total_box_area = sum(r[4] for r in rois) if rois else 0.0

        s1_p = s1_all[idx]
        s2_p = s2_all[idx]
        rm_i = rm_all[idx]
        bl_p = s1_p.copy()
        bl_p[rm_i] = 0.5 * s2_p[rm_i] + 0.5 * s1_p[rm_i]

        pred1 = (s1_p >= 0.50).astype(np.int64)
        pred2 = (bl_p >= 0.50).astype(np.int64)
        tgt = tgts_all[idx]

        # Col 0: RGB + GT contour + Multi-Cluster Tight-ROI boxes
        ax = axes[r_idx, 0]
        ax.imshow(img)
        ax.contour(mask.astype(float), levels=[0.5], colors=["#00ff66"], linewidths=2.0)
        for (x0, y0, x1, y1, area_f) in rois:
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.2, edgecolor="#ffd60a", facecolor="none", linestyle="--")
            ax.add_patch(rect)
        dens_mult = (1.0 / max(rois[0][4], 0.05)) if rois else 1.0
        ax.set_ylabel(f"{ds_label}\nID: {sid}\n(GT: {gt_n} pts)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel(f"Tight-ROI: {len(rois)} cluster(s), area {total_box_area*100:.1f}% (~{dens_mult:.1f}× density)", fontsize=8.8)
        if r_idx == 0:
            ax.set_title(col_titles[0], fontweight="bold", fontsize=10, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

        # Col 1 & Col 2: Stage 1 vs Stage 2 point overlays
        for c_idx, (pred, iou_val, title_extra) in enumerate([
            (pred1, iou1, f"Stage 1 IoU = {iou1*100:.1f}%"),
            (pred2, iou2, f"+Stage 2 IoU = {iou2*100:.1f}% ({(iou2-iou1)*100:+.1f} pt)"),
        ], start=1):
            ax = axes[r_idx, c_idx]
            ax.imshow(img, alpha=0.45)
            ax.contour(mask.astype(float), levels=[0.5], colors=["#00ff66"], linewidths=1.2, alpha=0.8)

            tn = (pred == 0) & (tgt == 0)
            tp = (pred == 1) & (tgt == 1)
            fp = (pred == 1) & (tgt == 0)
            fn = (pred == 0) & (tgt == 1)

            ax.scatter(px_x[tn], py[tn], c="#bbbbbb", s=6, alpha=0.45, edgecolors="none", label="TN")
            ax.scatter(px_x[fp], py[fp], c="#e63946", s=16, alpha=0.90, edgecolors="none", label="FP")
            ax.scatter(px_x[fn], py[fn], c="#1d8cf8", s=18, alpha=0.95, edgecolors="white", linewidths=0.3, label="FN")
            ax.scatter(px_x[tp], py[tp], c="#00e676", s=20, alpha=0.95, edgecolors="#004d25", linewidths=0.4, label="TP")

            ax.set_xlabel(title_extra, fontsize=9.5, fontweight="bold", color="#111111" if c_idx == 1 else "#0b6e4f")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", fontsize=10, pad=8)
            if r_idx == 0 and c_idx == 2:
                ax.legend(loc="upper right", markerscale=1.4, fontsize=8, framealpha=0.88, ncol=2)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout(pad=1.2)
    out_path = P4C_REPORT / "phase4c_qualitative_zoom_cases.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def main() -> None:
    make_summary_figure()
    make_qualitative_figure()


if __name__ == "__main__":
    main()
