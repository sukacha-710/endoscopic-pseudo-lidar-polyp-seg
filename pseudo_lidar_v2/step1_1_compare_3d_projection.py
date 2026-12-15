#!/usr/bin/env python3
"""Step 1-1 (Part 2): Compare old (raw disparity) vs new (inverse depth + square-pixel FOV) 3D projections.

Read-only with respect to existing Kvasir images/masks/depth maps.
Outputs:
  - Qualitative multi-view 3D comparison PNGs for 6 representative validation images
  - Side-by-side overview grid comparing Old vs New (R in {3,5,10} x FOV in {60,90,120})
  - PLY point clouds (RGB + polyp highlight) for external 3D viewers (Open3D / CloudCompare)
  - Quantitative diagnostics across all 200 validation images:
      * polyp vs background depth ordering (sanity check: polyp should be closer -> smaller Z)
      * invalid/zero normal rate
      * normalized XYZ standard deviation
      * PointNet++ ball-query neighbor counts at r = 0.1, 0.2, 0.4, 0.8
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
IMAGE_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/Kvasir-SEG/images"
MASK_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/Kvasir-SEG/masks"
DEPTH_DIR = WORKSPACE_ROOT / "program/2D_method/polyp_DAM/Depth-Anything/output/Kvasir-SEG/depth_npy"
SPLIT_CSV = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch/log/sem_seg/kvasir_pointnet2_semseg_200epochs/data_split.csv"

OUT_DIR = WORKSPACE_ROOT / "pseudo_lidar_v2/step1_1_3d_comparison"

REPRESENTATIVE_IDS = [
    ("cju7amjna1ly40871ugiokehb", "Clear protrusion (PN++ 92.0%)"),
    ("cju2y26c588bo07993ksd8eoz", "High IoU both (PN++ 90.7%)"),
    ("cju2xbk0080y80801eghyddi2", "PN++ missed / PraNet 96.1%"),
    ("cju2i03ptvkiu0799xbbd4det", "PN++ high FP (20.2%)"),
    ("cju7eotqi2qea0871y8yc7tqh", "Large lesion / high FN (7.4%)"),
    ("cju2uy8ox62jo0801g88hh42z", "Small/hard lesion (5.1%)"),
]

NORMAL_DEPTH_JUMP_FRACTION = 0.05
BALL_RADII = (0.1, 0.2, 0.4, 0.8)


def find_image_and_mask(sample_id: str) -> tuple[Path, Path]:
    for ext in (".jpg", ".png"):
        img = IMAGE_DIR / f"{sample_id}{ext}"
        msk = MASK_DIR / f"{sample_id}{ext}"
        if img.is_file() and msk.is_file():
            return img, msk
    raise FileNotFoundError(f"Image/mask not found for {sample_id}")


def load_sample(sample_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_path, mask_path = find_image_and_mask(sample_id)
    depth_path = DEPTH_DIR / f"{sample_id}_depth.npy"
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    depth = np.load(depth_path).astype(np.float32)
    mask_img = Image.open(mask_path).convert("L")
    if mask_img.size != (depth.shape[1], depth.shape[0]):
        mask_img = mask_img.resize((depth.shape[1], depth.shape[0]), Image.NEAREST)
    mask = np.asarray(mask_img, dtype=np.uint8) > 127
    if rgb.shape[:2] != depth.shape:
        rgb = np.asarray(Image.fromarray(rgb).resize((depth.shape[1], depth.shape[0])), dtype=np.uint8)
    return rgb, mask, depth


def build_depth_and_intrinsics(
    raw_disparity: np.ndarray,
    mode: str,
    depth_ratio: float | None = None,
    fov_deg: float = 120.0,
) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
    """Return (z_map, intrinsics, valid_mask)."""
    h, w = raw_disparity.shape
    valid = (raw_disparity > 0) & np.isfinite(raw_disparity)

    if mode == "old_raw_disparity":
        # Exact reproduction of old pseudo_lidar_pointnetpp_pipeline.py
        fx = (w / 2.0) / np.tan(np.deg2rad(60.0 / 2.0))
        fy = (h / 2.0) / np.tan(np.deg2rad(60.0 / 2.0))
        intr = {"fx": float(fx), "fy": float(fy), "cx": w / 2.0, "cy": h / 2.0}
        z_map = np.where(valid, raw_disparity, 0.0).astype(np.float32)
        return z_map, intr, valid

    if mode == "new_inverse_depth":
        assert depth_ratio is not None and depth_ratio > 1.0
        diag = float(np.hypot(w, h))
        f = (diag / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
        intr = {"fx": float(f), "fy": float(f), "cx": w / 2.0, "cy": h / 2.0}

        valid_vals = raw_disparity[valid]
        q01, q99 = np.quantile(valid_vals, (0.01, 0.99))
        span = float(q99 - q01)
        if span <= 1e-8:
            d_norm = np.full_like(raw_disparity, 0.5, dtype=np.float32)
        else:
            d_norm = np.clip((raw_disparity - q01) / span, 0.0, 1.0).astype(np.float32)

        inv_r = 1.0 / float(depth_ratio)
        z_map = np.zeros_like(raw_disparity, dtype=np.float32)
        z_map[valid] = 1.0 / (d_norm[valid] * (1.0 - inv_r) + inv_r)
        return z_map, intr, valid

    raise ValueError(f"Unknown mode: {mode}")


def project_xyz_and_normals(
    z_map: np.ndarray,
    intrinsics: dict[str, float],
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense XYZ (H, W, 3), camera-facing normals (H, W, 3), and usable_normal mask."""
    h, w = z_map.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    x = (xx - np.float32(intrinsics["cx"])) * z_map / np.float32(intrinsics["fx"])
    y = (yy - np.float32(intrinsics["cy"])) * z_map / np.float32(intrinsics["fy"])
    xyz = np.stack((x, y, z_map), axis=-1)

    valid_z = z_map[valid]
    q01, q99 = np.quantile(valid_z, (0.01, 0.99))
    edge_threshold = max(
        float((q99 - q01) * NORMAL_DEPTH_JUMP_FRACTION),
        float(np.finfo(np.float32).eps),
    )

    padded_xyz = np.pad(xyz, ((1, 1), (1, 1), (0, 0)), mode="edge")
    padded_valid = np.pad(valid, ((1, 1), (1, 1)), mode="constant")
    center = padded_xyz[1:-1, 1:-1]
    center_z = center[..., 2]

    left, right = padded_xyz[1:-1, :-2], padded_xyz[1:-1, 2:]
    up, down = padded_xyz[:-2, 1:-1], padded_xyz[2:, 1:-1]
    center_ok = padded_valid[1:-1, 1:-1]
    left_ok = padded_valid[1:-1, :-2] & (np.abs(left[..., 2] - center_z) <= edge_threshold)
    right_ok = padded_valid[1:-1, 2:] & (np.abs(right[..., 2] - center_z) <= edge_threshold)
    up_ok = padded_valid[:-2, 1:-1] & (np.abs(up[..., 2] - center_z) <= edge_threshold)
    down_ok = padded_valid[2:, 1:-1] & (np.abs(down[..., 2] - center_z) <= edge_threshold)

    tangent_x = np.zeros_like(xyz)
    tangent_y = np.zeros_like(xyz)
    both_x = left_ok & right_ok
    tangent_x[both_x] = right[both_x] - left[both_x]
    only_right = right_ok & ~left_ok
    tangent_x[only_right] = right[only_right] - center[only_right]
    only_left = left_ok & ~right_ok
    tangent_x[only_left] = center[only_left] - left[only_left]

    both_y = up_ok & down_ok
    tangent_y[both_y] = down[both_y] - up[both_y]
    only_down = down_ok & ~up_ok
    tangent_y[only_down] = down[only_down] - center[only_down]
    only_up = up_ok & ~down_ok
    tangent_y[only_up] = center[only_up] - up[only_up]

    normals = np.cross(tangent_x, tangent_y)
    lengths = np.linalg.norm(normals, axis=-1)
    usable = center_ok & (left_ok | right_ok) & (up_ok | down_ok) & (lengths > 1e-12)
    normals[usable] /= lengths[usable, None]
    normals[~usable] = 0.0

    # Orient normals toward camera at origin (0, 0, 0)
    points_away = np.einsum("...i,...i->...", normals, center) > 0
    normals[points_away] *= -1.0
    normals[~np.isfinite(normals).all(axis=-1)] = 0.0
    return xyz, normals.astype(np.float32), usable


def normalize_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype(np.float32, copy=True)
    centroid = pts.mean(axis=0, keepdims=True)
    pts -= centroid
    max_norm = float(np.linalg.norm(pts, axis=1).max())
    if max_norm > 0:
        pts /= max_norm
    return pts


def write_ply_ascii(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def plot_single_cloud(ax, pts: np.ndarray, labels: np.ndarray, title: str, elev: float, azim: float) -> None:
    # For intuitive viewing: plot X (horizontal), Z (depth away from camera), -Y (up)
    bg = labels == 0
    fg = labels == 1
    ax.scatter(pts[bg, 0], pts[bg, 2], -pts[bg, 1], c="#7a8b99", s=2.2, alpha=0.35, linewidths=0)
    ax.scatter(pts[fg, 0], pts[fg, 2], -pts[fg, 1], c="#e63946", s=6.5, alpha=0.9, linewidths=0)
    ax.set_title(title, fontsize=8.5, pad=2)
    ax.set_xlabel("X", fontsize=7, labelpad=-6)
    ax.set_ylabel("Z (depth)", fontsize=7, labelpad=-6)
    ax.set_zlabel("-Y", fontsize=7, labelpad=-6)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(-1.0, 1.0)
    ax.tick_params(labelsize=6, pad=-2)
    ax.view_init(elev=elev, azim=azim)


def render_representative_comparisons(configs: list[dict[str, Any]]) -> None:
    vis_dir = OUT_DIR / "visualizations"
    ply_dir = OUT_DIR / "ply_examples"
    vis_dir.mkdir(parents=True, exist_ok=True)
    ply_dir.mkdir(parents=True, exist_ok=True)

    # 1) Detailed per-image figure: RGB+Mask, Depth, Old vs New (R=3, 5, 10 at FOV=120) from oblique & side views
    key_configs = [
        c for c in configs
        if c["name"] in ("old_raw_fov60", "new_R3_fov120", "new_R5_fov120", "new_R10_fov120")
    ]
    for sample_id, desc in REPRESENTATIVE_IDS:
        rgb, mask, raw_disp = load_sample(sample_id)
        fig = plt.figure(figsize=(18, 8.2), dpi=160)
        fig.suptitle(f"{sample_id}  |  {desc}  (Red = Polyp GT, Gray = Background)", fontsize=12, fontweight="bold")

        # Top-left: RGB with mask overlay
        ax_rgb = fig.add_subplot(2, 5, 1)
        overlay = rgb.copy()
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([255, 40, 40])).astype(np.uint8)
        ax_rgb.imshow(overlay)
        ax_rgb.set_title(f"RGB + GT Mask\n({rgb.shape[1]}x{rgb.shape[0]})", fontsize=9)
        ax_rgb.axis("off")

        # Bottom-left: Raw DAM disparity
        ax_d = fig.add_subplot(2, 5, 6)
        im = ax_d.imshow(raw_disp, cmap="inferno")
        ax_d.set_title("DAM V1 Raw Disparity\n(Bright = Closer)", fontsize=9)
        ax_d.axis("off")
        plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)

        rng = np.random.default_rng(0)
        valid_indices = np.flatnonzero((raw_disp > 0) & np.isfinite(raw_disp))
        sample_flat = rng.choice(valid_indices, size=2048, replace=len(valid_indices) < 2048)

        for col_idx, cfg in enumerate(key_configs, start=2):
            z_map, intr, valid = build_depth_and_intrinsics(
                raw_disp, cfg["mode"], cfg["depth_ratio"], cfg["fov_deg"]
            )
            xyz, normals, usable = project_xyz_and_normals(z_map, intr, valid)
            pts_all = xyz.reshape(-1, 3)[valid.reshape(-1)]
            pts_norm_all = normalize_points(pts_all)

            # Map sampled flat pixels into valid-array indices
            valid_pos = np.full(raw_disp.size, -1, dtype=np.int64)
            valid_pos[valid.reshape(-1)] = np.arange(pts_all.shape[0])
            sel = valid_pos[sample_flat]
            pts_vis = pts_norm_all[sel]
            lbl_vis = mask.reshape(-1)[sample_flat].astype(np.int64)

            polyp_z = float(np.median(pts_vis[lbl_vis == 1, 2])) if np.any(lbl_vis == 1) else float("nan")
            bg_z = float(np.median(pts_vis[lbl_vis == 0, 2])) if np.any(lbl_vis == 0) else float("nan")

            # Row 1: Oblique 3D view
            ax_top = fig.add_subplot(2, 5, col_idx, projection="3d")
            plot_single_cloud(
                ax_top,
                pts_vis,
                lbl_vis,
                f"{cfg['label']}\nOblique | med Z: P={polyp_z:+.2f}, BG={bg_z:+.2f}",
                elev=22,
                azim=-60,
            )

            # Row 2: Side profile view (looking along X axis -> clearly shows Z protrusion!)
            ax_bot = fig.add_subplot(2, 5, col_idx + 5, projection="3d")
            plot_single_cloud(
                ax_bot,
                pts_vis,
                lbl_vis,
                f"{cfg['label']}\nSide view (Camera at -Z)",
                elev=8,
                azim=0,
            )

            # Save PLY for the first two images so user can inspect in Open3D / CloudCompare
            if sample_id in (REPRESENTATIVE_IDS[0][0], REPRESENTATIVE_IDS[2][0]):
                colors = np.where(
                    lbl_vis[:, None] == 1,
                    np.array([[230, 57, 70]], dtype=np.uint8),
                    np.array([[130, 145, 160]], dtype=np.uint8),
                )
                write_ply_ascii(ply_dir / f"{sample_id}_{cfg['name']}.ply", pts_vis, colors)

        plt.tight_layout(rect=(0, 0, 1, 0.95))
        plt.savefig(vis_dir / f"{sample_id}_comparison.png")
        plt.close(fig)

    # 2) FOV sensitivity figure on the clear protrusion image (R=5 across FOV 60, 90, 120)
    fov_configs = [
        c for c in configs
        if c["name"] in ("old_raw_fov60", "new_R5_fov60", "new_R5_fov90", "new_R5_fov120")
    ]
    sample_id, desc = REPRESENTATIVE_IDS[0]
    rgb, mask, raw_disp = load_sample(sample_id)
    rng = np.random.default_rng(0)
    valid_indices = np.flatnonzero((raw_disp > 0) & np.isfinite(raw_disp))
    sample_flat = rng.choice(valid_indices, size=2048, replace=len(valid_indices) < 2048)

    fig = plt.figure(figsize=(16, 7.6), dpi=160)
    fig.suptitle(f"FOV Sensitivity Comparison (R=5) on {sample_id}  |  {desc}", fontsize=12, fontweight="bold")
    for idx, cfg in enumerate(fov_configs, start=1):
        z_map, intr, valid = build_depth_and_intrinsics(
            raw_disp, cfg["mode"], cfg["depth_ratio"], cfg["fov_deg"]
        )
        xyz, _, _ = project_xyz_and_normals(z_map, intr, valid)
        pts_all = xyz.reshape(-1, 3)[valid.reshape(-1)]
        pts_norm_all = normalize_points(pts_all)
        valid_pos = np.full(raw_disp.size, -1, dtype=np.int64)
        valid_pos[valid.reshape(-1)] = np.arange(pts_all.shape[0])
        sel = valid_pos[sample_flat]
        pts_vis = pts_norm_all[sel]
        lbl_vis = mask.reshape(-1)[sample_flat].astype(np.int64)

        ax1 = fig.add_subplot(2, 4, idx, projection="3d")
        plot_single_cloud(ax1, pts_vis, lbl_vis, f"{cfg['label']}\nOblique", elev=22, azim=-60)
        ax2 = fig.add_subplot(2, 4, idx + 4, projection="3d")
        plot_single_cloud(ax2, pts_vis, lbl_vis, f"{cfg['label']}\nSide (Camera at -Z)", elev=8, azim=0)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(vis_dir / "fov_sensitivity_R5.png")
    plt.close(fig)


def evaluate_all_validation_images(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        val_ids = [row["sample_id"] for row in csv.DictReader(f) if row["split"] == "validation"]

    # Preload 200 validation images once so 10 configs run fast
    loaded = [load_sample(sid) for sid in val_ids]
    summary_rows: list[dict[str, Any]] = []

    for cfg in configs:
        rng = np.random.default_rng(0)
        polyp_closer_count = 0
        polyp_z_diffs: list[float] = []
        invalid_normal_rates: list[float] = []
        xyz_stds: list[np.ndarray] = []
        neighbor_means = {r: [] for r in BALL_RADII}
        isolated_rates = {r: [] for r in BALL_RADII}  # fraction of points with <= 1 neighbor (only self)
        same_class_r01: list[float] = []

        for _, mask, raw_disp in loaded:
            z_map, intr, valid = build_depth_and_intrinsics(
                raw_disp, cfg["mode"], cfg["depth_ratio"], cfg["fov_deg"]
            )
            xyz, normals, usable = project_xyz_and_normals(z_map, intr, valid)

            valid_flat = np.flatnonzero(valid.reshape(-1))
            pts_all = xyz.reshape(-1, 3)[valid_flat]
            pts_norm = normalize_points(pts_all)
            lbl_all = mask.reshape(-1)[valid_flat].astype(np.int64)
            usable_all = usable.reshape(-1)[valid_flat]

            # Sample 1024 points uniformly without replacement (same as training)
            idx = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
            pts = pts_norm[idx]
            lbl = lbl_all[idx]
            us = usable_all[idx]

            invalid_normal_rates.append(float(1.0 - us.mean()))
            xyz_stds.append(pts.std(axis=0))

            if np.any(lbl == 1) and np.any(lbl == 0):
                p_med = float(np.median(pts[lbl == 1, 2]))
                b_med = float(np.median(pts[lbl == 0, 2]))
                polyp_z_diffs.append(p_med - b_med)
                if p_med < b_med:
                    polyp_closer_count += 1

            # Pairwise distances for 1024 points
            diff = pts[:, None, :] - pts[None, :, :]
            sq_dist = np.einsum("ijk,ijk->ij", diff, diff)
            for r in BALL_RADII:
                within = sq_dist <= (r * r)
                counts = within.sum(axis=1)
                neighbor_means[r].append(float(counts.mean()))
                isolated_rates[r].append(float((counts <= 1).mean()))
                if r == 0.1 and np.any(lbl == 1):
                    # Among polyp points, fraction of r=0.1 neighbors that are also polyp
                    p_within = within[lbl == 1]
                    same_frac = (p_within & (lbl[None, :] == 1)).sum(axis=1) / np.maximum(p_within.sum(axis=1), 1)
                    same_class_r01.append(float(same_frac.mean()))

        std_mean = np.mean(xyz_stds, axis=0)
        row = {
            "name": cfg["name"],
            "label": cfg["label"],
            "mode": cfg["mode"],
            "depth_ratio": cfg["depth_ratio"],
            "fov_deg": cfg["fov_deg"],
            "val_images": len(val_ids),
            "polyp_closer_than_bg_pct": round(100.0 * polyp_closer_count / max(1, len(polyp_z_diffs)), 2),
            "median_z_diff_polyp_minus_bg": round(float(np.median(polyp_z_diffs)), 4),
            "invalid_normal_pct": round(100.0 * float(np.mean(invalid_normal_rates)), 4),
            "xyz_std_x": round(float(std_mean[0]), 4),
            "xyz_std_y": round(float(std_mean[1]), 4),
            "xyz_std_z": round(float(std_mean[2]), 4),
            "avg_neighbors_r01": round(float(np.mean(neighbor_means[0.1])), 2),
            "avg_neighbors_r02": round(float(np.mean(neighbor_means[0.2])), 2),
            "avg_neighbors_r04": round(float(np.mean(neighbor_means[0.4])), 2),
            "avg_neighbors_r08": round(float(np.mean(neighbor_means[0.8])), 2),
            "isolated_pct_r01": round(100.0 * float(np.mean(isolated_rates[0.1])), 3),
            "polyp_local_purity_r01_pct": round(100.0 * float(np.mean(same_class_r01)), 2),
        }
        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    return summary_rows


def write_report(summary_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Step 1-1 (Part 2): 旧変換 vs 新変換（逆数変換＋正方形画素 FOV）比較レポート",
        "",
        "作成日: 2026-12-12  ",
        "評価対象: Kvasir-SEG 固定 validation 200画像（各1024点）＋代表6画像のマルチビュー 3D 可視化",
        "",
        "## 1. 全200検証画像での定量診断（点群形状・法線・Ball Query 整合性）",
        "",
        "| 条件 | ポリープが手前 (Z小) 率 | Z中央値差 (Polyp−BG) | 欠損法線率 | 正規化XYZ標準偏差 (X / Y / Z) | 平均近傍点数 r=0.1 / 0.2 / 0.4 / 0.8 | r=0.1 孤立点率 | ポリープ近傍同クラス率 (r=0.1) |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['label']} | {r['polyp_closer_than_bg_pct']:.1f}% | {r['median_z_diff_polyp_minus_bg']:+.4f} "
            f"| {r['invalid_normal_pct']:.3f}% | {r['xyz_std_x']:.3f} / {r['xyz_std_y']:.3f} / {r['xyz_std_z']:.3f} "
            f"| {r['avg_neighbors_r01']:.1f} / {r['avg_neighbors_r02']:.1f} / {r['avg_neighbors_r04']:.1f} / {r['avg_neighbors_r08']:.1f} "
            f"| {r['isolated_pct_r01']:.2f}% | {r['polyp_local_purity_r01_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 2. 生成した可視化・3D 点群ファイル",
        "",
        "- FOV 感度比較（R=5, FOV 60°/90°/120°）: `visualizations/fov_sensitivity_R5.png`",
    ])
    for sid, desc in REPRESENTATIVE_IDS:
        lines.append(f"- `{sid}` ({desc}): `visualizations/{sid}_comparison.png`")
    lines.append("- Open3D / CloudCompare 確認用 PLY: `ply_examples/`")

    (OUT_DIR / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configs = [
        {"name": "old_raw_fov60", "label": "Old (raw disp, FOV 60)", "mode": "old_raw_disparity", "depth_ratio": None, "fov_deg": 60.0},
    ]
    for depth_ratio in (3.0, 5.0, 10.0):
        for fov_deg in (60.0, 90.0, 120.0):
            configs.append({
                "name": f"new_R{int(depth_ratio)}_fov{int(fov_deg)}",
                "label": f"New (R={int(depth_ratio)}, FOV={int(fov_deg)})",
                "mode": "new_inverse_depth",
                "depth_ratio": depth_ratio,
                "fov_deg": fov_deg,
            })

    print("Rendering representative 3D comparisons...", flush=True)
    render_representative_comparisons(configs)
    print("Evaluating all 200 validation images across 10 projection configs...", flush=True)
    summary_rows = evaluate_all_validation_images(configs)
    (OUT_DIR / "diagnostics_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(summary_rows)
    print(f"Done. Results saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
