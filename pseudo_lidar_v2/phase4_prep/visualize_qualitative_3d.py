#!/usr/bin/env python3
"""Publication-ready 3D Pseudo-LiDAR qualitative visualization & canonical case selector (CPU-only).

Generates high-resolution (300 DPI) multi-panel comparison figures showing:
  [1] Endoscopic RGB + GT contour
  [2] Estimated Depth Map (Depth Anything V1, valid FOV)
  [3] 3D Pseudo-LiDAR Point Cloud — Ground Truth (Polyp vs Mucosa)
  [4] 3D Pseudo-LiDAR Point Cloud — Baseline E_new (TP/FP/FN error map + IoU)
  [5] 3D Pseudo-LiDAR Point Cloud — Proposed (TP/FP/FN error map + IoU & gain)
  (and optional [6] Proposed v2 / v3 column when `--extra-cv` is provided!)

Also exports `qualitative_case_index.json` with fixed representative sample IDs across:
  - Group A: Protruding polyp dramatic improvements
  - Group B: Flat / Sessile polyp improvements (`sessile-main-Kvasir-SEG`)
  - Group C: Challenging failure cases (small lesions / flat / fold confusion) for error analysis

Usage:
  # Run on Phase 3 OOF right now:
  /usr/bin/python3 /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/visualize_qualitative_3d.py

  # Re-render the EXACT SAME cases with Phase 3.5 Proposed v2 added as Column 6:
  /usr/bin/python3 /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/visualize_qualitative_3d.py \
      --extra-cv "Proposed v2 (MSG+geo15)=/home/stanaka/research_master/pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15:probs_hybrid_rf" \
      --use-case-index /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/figures/qualitative_case_index.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P3_CV = V2_ROOT / "phase3_cv_runs"
P4_ROOT = V2_ROOT / "phase4_prep"
BASE_NPZ = V2_ROOT / "datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz"
SESSILE_IDS_JSON = P4_ROOT / "sessile_kvasir_ids.json"

sys.path.insert(0, str(V2_ROOT))
import build_kvasir_v2_dataset as v2


def load_5fold_oof(cv_dir: Path, prob_key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f in range(5):
        with np.load(cv_dir / f"fold_{f}" / "oof_predictions.npz") as z:
            sids = z["sample_ids"].astype(str)
            tgts = z["targets"].astype(np.uint8)
            probs = z[prob_key].astype(np.float32)
            for i, sid in enumerate(sids):
                out[str(sid)] = (probs[i], tgts[i])
    return out


def img_iou(probs: np.ndarray, tgts: np.ndarray, th: float = 0.50) -> float:
    pred = probs >= th
    gt = tgts == 1
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    d = tp + fp + fn
    return (tp / d) if d > 0 else 1.0


def select_canonical_cases(
    sids: np.ndarray,
    base_map: dict[str, tuple[np.ndarray, np.ndarray]],
    prop_map: dict[str, tuple[np.ndarray, np.ndarray]],
    sessile_set: set[str],
    n_per_group: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    records = []
    for sid in sids:
        s = str(sid)
        p_b, t_b = base_map[s]
        p_p, t_p = prop_map[s]
        polyp_pts = int((t_p == 1).sum())
        if polyp_pts < 8:
            continue
        iou_b = img_iou(p_b, t_b, 0.50)
        iou_p = img_iou(p_p, t_p, 0.50)
        records.append({
            "sample_id": s,
            "is_sessile": s in sessile_set,
            "polyp_pts": polyp_pts,
            "iou_baseline": round(iou_b * 100.0, 2),
            "iou_proposed12": round(iou_p * 100.0, 2),
            "delta_pt": round((iou_p - iou_b) * 100.0, 2),
        })

    # Group A: Protruding polyps with strong improvement and high final accuracy
    grp_a_cand = [
        r for r in records
        if (not r["is_sessile"]) and r["iou_proposed12"] >= 82.0 and r["iou_baseline"] <= 55.0 and r["polyp_pts"] >= 60
    ]
    grp_a_cand.sort(key=lambda r: (-r["delta_pt"], -r["iou_proposed12"]))
    grp_a = grp_a_cand[:n_per_group]

    # Group B: Sessile (flat) polyps rescued / clearly improved by Proposed 12ch
    grp_b_cand = [
        r for r in records
        if r["is_sessile"] and r["iou_proposed12"] >= 55.0 and r["delta_pt"] >= 20.0
    ]
    grp_b_cand.sort(key=lambda r: (-r["delta_pt"], -r["iou_proposed12"]))
    grp_b = grp_b_cand[:n_per_group]

    # Group C: Hard failure cases (mix of small/sessile/protruding low-IoU cases for Chapter 6 discussion)
    fail_small = [r for r in records if r["polyp_pts"] <= 45 and r["iou_proposed12"] <= 10.0]
    fail_small.sort(key=lambda r: (r["iou_proposed12"], -r["polyp_pts"]))
    fail_sessile = [r for r in records if r["is_sessile"] and r["polyp_pts"] >= 50 and r["iou_proposed12"] <= 15.0]
    fail_sessile.sort(key=lambda r: (r["iou_proposed12"], -r["polyp_pts"]))
    fail_non_sess = [r for r in records if (not r["is_sessile"]) and r["polyp_pts"] >= 60 and r["iou_proposed12"] <= 20.0]
    fail_non_sess.sort(key=lambda r: (r["iou_proposed12"], -r["polyp_pts"]))

    grp_c: list[dict[str, Any]] = []
    used = {r["sample_id"] for r in grp_a + grp_b}
    for bucket in (fail_small, fail_sessile, fail_non_sess):
        for r in bucket:
            if r["sample_id"] not in used:
                grp_c.append(r)
                used.add(r["sample_id"])
                break
    return {
        "group_a_protruding_success": grp_a,
        "group_b_sessile_improvement": grp_b,
        "group_c_hard_failures": grp_c,
    }


def render_3d_scatter(
    ax,
    pts: np.ndarray,
    colors: np.ndarray,
    sizes: np.ndarray,
    title: str,
    elev: float = 28.0,
    azim: float = -55.0,
) -> None:
    """Plot 3D pseudo-LiDAR point cloud with protruding polyp oriented clearly upward/toward viewer."""
    # Reorient so X=right, Y=depth-protrusion (-Z so closer to camera rises upward!), Z_plot=-Y_img
    # Actually: X = x_img, Y_horiz = -y_img, Z_up = -z_cam (higher Z_up = protruding toward camera!)
    px = pts[:, 0]
    py = -pts[:, 1]
    pz = -pts[:, 2]

    # Plot background points first, foreground/error points on top for visual clarity
    ax.scatter(px, py, pz, c=colors, s=sizes, alpha=0.88, edgecolors="none", depthshade=True)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("X", fontsize=7, labelpad=-10)
    ax.set_ylabel("Y", fontsize=7, labelpad=-10)
    ax.set_zlabel("Protrusion (-Z)", fontsize=7, labelpad=-10)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.4)


def make_error_colors(probs: np.ndarray, tgts: np.ndarray, th: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
    """Color points by TP (green), FP (orange), FN (red), TN (light gray)."""
    pred = probs >= th
    gt = tgts == 1
    n = len(tgts)
    colors = np.full((n, 3), [0.76, 0.79, 0.84], dtype=np.float32)  # TN: cool light gray
    sizes = np.full(n, 4.5, dtype=np.float32)

    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt
    colors[tp] = [0.10, 0.68, 0.32]   # TP: vivid green
    colors[fp] = [0.96, 0.58, 0.08]   # FP: vivid orange
    colors[fn] = [0.88, 0.16, 0.22]   # FN: vivid red
    sizes[tp | fp | fn] = 11.0
    return colors, sizes


def make_gt_colors(tgts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gt = tgts == 1
    n = len(tgts)
    colors = np.full((n, 3), [0.74, 0.78, 0.84], dtype=np.float32)
    sizes = np.full(n, 4.5, dtype=np.float32)
    colors[gt] = [0.86, 0.14, 0.24]   # Polyp GT: crimson
    sizes[gt] = 11.5
    return colors, sizes


def render_group_figure(
    group_title: str,
    cases: list[dict[str, Any]],
    pts_by_sid: dict[str, np.ndarray],
    model_cols: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]], float]],
    out_png: Path,
) -> None:
    n_rows = len(cases)
    n_cols = 3 + len(model_cols)  # RGB, Depth, 3D GT, + model columns
    fig = plt.figure(figsize=(3.35 * n_cols, 3.25 * n_rows + 0.85), dpi=300)
    fig.suptitle(group_title, fontsize=13, fontweight="bold", y=0.985)

    for r_idx, case in enumerate(cases):
        sid = case["sample_id"]
        img_path, mask_path = v2.find_image_and_mask(sid)
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = (np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        disp = np.load(v2.DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        if mask.shape[:2] != (h, w):
            mask = (np.asarray(Image.fromarray(mask * 255).resize((w, h), Image.NEAREST)) > 127).astype(np.uint8)

        # Overlay GT green contour on RGB
        rgb_vis = rgb.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb_vis, contours, -1, (0, 255, 80), max(2, int(round(min(h, w) / 140))))

        # Valid depth visualization (bright/warm = closer to camera = protruding)
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = (disp > 0) & np.isfinite(disp) & (~bmask)
        d_vis = np.zeros_like(disp)
        if valid.any():
            q02, q98 = np.quantile(disp[valid], (0.02, 0.98))
            d_vis = np.clip((disp - q02) / max(q98 - q02, 1e-6), 0.0, 1.0)
            d_vis[~valid] = 0.0

        pts = pts_by_sid[sid]
        tag = "Sessile" if case["is_sessile"] else "Non-Sessile"

        # Col 1: RGB + GT contour
        ax1 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 1)
        ax1.imshow(rgb_vis)
        ax1.set_title(f"RGB + GT Contour\n({sid[:10]}… | {tag}, {case['polyp_pts']} pts)", fontsize=8.5, fontweight="bold")
        ax1.axis("off")

        # Col 2: Depth Anything V1
        ax2 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 2)
        ax2.imshow(d_vis, cmap="inferno")
        ax2.set_title("Depth Anything V1\n(Bright = Protruding)", fontsize=8.5, fontweight="bold")
        ax2.axis("off")

        # Col 3: 3D GT Point Cloud
        _, gt_ref = model_cols[0][1][sid]
        ax3 = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 3, projection="3d")
        gt_c, gt_s = make_gt_colors(gt_ref)
        render_3d_scatter(ax3, pts, gt_c, gt_s, "3D Pseudo-LiDAR\nGround Truth")

        # Model columns
        base_iou_ref = None
        for m_i, (m_label, m_map, th) in enumerate(model_cols):
            probs, tgts = m_map[sid]
            iou_pct = img_iou(probs, tgts, th) * 100.0
            if m_i == 0:
                base_iou_ref = iou_pct
                t_str = f"{m_label}\nIoU = {iou_pct:.1f}%"
            else:
                delta = iou_pct - base_iou_ref
                t_str = f"{m_label}\nIoU = {iou_pct:.1f}% ({delta:+.1f}pt)"
            axm = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + 4 + m_i, projection="3d")
            ec, es = make_error_colors(probs, tgts, th)
            render_3d_scatter(axm, pts, ec, es, t_str)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="GT Polyp", markerfacecolor=(0.86, 0.14, 0.24), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="TP (Correct Polyp)", markerfacecolor=(0.10, 0.68, 0.32), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="FP (False Positive)", markerfacecolor=(0.96, 0.58, 0.08), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="FN (Missed Polyp)", markerfacecolor=(0.88, 0.16, 0.22), markersize=7),
        Line2D([0], [0], marker="o", color="w", label="TN (Mucosa BG)", markerfacecolor=(0.76, 0.79, 0.84), markersize=7),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.008))
    plt.subplots_adjust(left=0.015, right=0.985, top=0.915, bottom=0.07, wspace=0.06, hspace=0.22)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--extra-cv",
        action="append",
        default=[],
        help="Optional extra 5-fold CV model column as LABEL=PATH:PROB_KEY (e.g. 'Proposed v2=/path/to/cv:probs_hybrid_rf')",
    )
    ap.add_argument("--use-case-index", type=Path, default=None, help="Reuse fixed sample IDs from an existing JSON index")
    ap.add_argument("--out-dir", type=Path, default=P4_ROOT / "figures")
    args = ap.parse_args()

    # Load canonical 3D normalized coordinates from Kvasir v2 dataset
    with np.load(BASE_NPZ) as z:
        all_sids = z["sample_ids"].astype(str)
        all_pts = z["features_e"][:, :, :3].astype(np.float32)
    pts_by_sid = {str(s): all_pts[i] for i, s in enumerate(all_sids)}

    base_map = load_5fold_oof(P3_CV / "baseline_E_new", "probs_k1")
    prop_map = load_5fold_oof(P3_CV / "proposed_12ch", "probs_k5_hybrid")
    sessile_set = set(json.loads(SESSILE_IDS_JSON.read_text(encoding="utf-8")))

    model_cols: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]], float]] = [
        ("Baseline E_new (6ch)", base_map, 0.50),
        ("Proposed 12ch (Phase 3)", prop_map, 0.50),
    ]
    for spec in args.extra_cv:
        label, rest = spec.split("=", 1)
        path_str, pkey = rest.rsplit(":", 1)
        model_cols.append((label, load_5fold_oof(Path(path_str), pkey), 0.50))

    if args.use_case_index is not None and args.use_case_index.is_file():
        selected = json.loads(args.use_case_index.read_text(encoding="utf-8"))
    else:
        selected = select_canonical_cases(all_sids, base_map, prop_map, sessile_set, n_per_group=3)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        idx_path = args.out_dir / "qualitative_case_index.json"
        idx_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved case index: {idx_path}")

    group_specs = [
        ("group_a_protruding_success", "Group A: Protruding Polyps — Strong Improvement by 3D Geometric Features", "fig_qual_groupA_protruding_success.png"),
        ("group_b_sessile_improvement", "Group B: Flat / Sessile Polyps (sessile-main-Kvasir-SEG) — Improvement Cases", "fig_qual_groupB_sessile_improvement.png"),
        ("group_c_hard_failures", "Group C: Challenging Failure Cases (Small / Flat / Fold Confusion — Error Analysis)", "fig_qual_groupC_hard_failures.png"),
    ]
    for gkey, gtitle, fname in group_specs:
        render_group_figure(gtitle, selected[gkey], pts_by_sid, model_cols, args.out_dir / fname)


if __name__ == "__main__":
    main()
