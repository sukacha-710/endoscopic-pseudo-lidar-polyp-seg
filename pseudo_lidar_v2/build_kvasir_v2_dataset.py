#!/usr/bin/env python3
"""Build Kvasir-SEG Pseudo-LiDAR v2 PointNet++ datasets (inverse depth + square-pixel FOV + border mask fix).

Read-only with respect to existing Kvasir images, masks, depth maps, and splits.
Saves a self-contained NPZ compatible with train_unified_baseline.py plus prepare_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
IMAGE_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/Kvasir-SEG/images"
MASK_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/Kvasir-SEG/masks"
DEPTH_DIR = WORKSPACE_ROOT / "program/2D_method/polyp_DAM/Depth-Anything/output/Kvasir-SEG/depth_npy"
SPLIT_CSV = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch/log/sem_seg/kvasir_pointnet2_semseg_200epochs/data_split.csv"

NORMAL_DEPTH_JUMP_FRACTION = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth-ratio", type=float, required=True, help="Z_max / Z_min ratio R > 1 (e.g., 3.0 or 2.5)")
    p.add_argument("--fov-deg", type=float, required=True, help="Diagonal FOV in degrees (e.g., 120.0 or 90.0)")
    p.add_argument("--num-points", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--border-dark-thresh", type=int, default=15)
    p.add_argument("--border-dilate-kernel", type=int, default=7)
    p.add_argument("--no-border-fix", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def find_image_and_mask(sample_id: str) -> tuple[Path, Path]:
    for ext in (".jpg", ".png"):
        img = IMAGE_DIR / f"{sample_id}{ext}"
        msk = MASK_DIR / f"{sample_id}{ext}"
        if img.is_file() and msk.is_file():
            return img, msk
    raise FileNotFoundError(f"Missing image/mask for {sample_id}")


def detect_endoscope_border_mask(rgb: np.ndarray, dark_thresh: int, dilate_kernel: int) -> np.ndarray:
    """Detect black endoscope frame / corner boxes connected to image borders."""
    dark = (rgb.max(axis=-1) <= dark_thresh).astype(np.uint8)
    _, labels_cc = cv2.connectedComponents(dark, connectivity=8)
    border_ids = set(
        np.concatenate([labels_cc[0, :], labels_cc[-1, :], labels_cc[:, 0], labels_cc[:, -1]])
    ) - {0}
    if not border_ids:
        return np.zeros(rgb.shape[:2], dtype=bool)
    bmask = np.isin(labels_cc, list(border_ids)).astype(np.uint8)
    if dilate_kernel > 1:
        kernel = np.ones((dilate_kernel, dilate_kernel), np.uint8)
        bmask = cv2.dilate(bmask, kernel, iterations=1)
    return bmask.astype(bool)


def convert_disparity_to_depth(
    raw_disparity: np.ndarray,
    valid: np.ndarray,
    depth_ratio: float,
) -> np.ndarray:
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
    return z_map


def project_and_compute_normals(
    z_map: np.ndarray,
    fov_deg: float,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    h, w = z_map.shape
    diag = float(np.hypot(w, h))
    f = (diag / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    cx, cy = w / 2.0, h / 2.0
    intr = {"fx": float(f), "fy": float(f), "cx": float(cx), "cy": float(cy)}

    yy, xx = np.indices((h, w), dtype=np.float32)
    x = (xx - np.float32(cx)) * z_map / np.float32(f)
    y = (yy - np.float32(cy)) * z_map / np.float32(f)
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
    return xyz, normals.astype(np.float32), usable, intr


def normalize_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype(np.float32, copy=True)
    pts -= pts.mean(axis=0, keepdims=True)
    max_norm = float(np.linalg.norm(pts, axis=1).max())
    if max_norm > 0:
        pts /= max_norm
    return pts


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["dataset_index"]))
    if len(rows) != 1000:
        raise ValueError(f"Expected 1000 rows in split CSV, got {len(rows)}")

    sample_ids = np.array([r["sample_id"] for r in rows])
    splits = np.array([r["split"] for r in rows])

    rng = np.random.default_rng(args.seed)
    all_points = np.zeros((1000, args.num_points, 3), dtype=np.float32)
    all_normals = np.zeros((1000, args.num_points, 3), dtype=np.float32)
    all_features = np.zeros((1000, args.num_points, 9), dtype=np.float32)
    all_labels = np.zeros((1000, args.num_points), dtype=np.uint8)
    all_pixel_xy = np.zeros((1000, args.num_points, 2), dtype=np.int32)

    border_removed_fracs: list[float] = []
    polyp_overlap_total = 0
    polyp_pixels_total = 0
    invalid_normal_fracs: list[float] = []
    fallback_count = 0

    for i, sid in enumerate(sample_ids):
        img_path, mask_path = find_image_and_mask(str(sid))
        depth_path = DEPTH_DIR / f"{sid}_depth.npy"

        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != (w, h):
            mask_img = mask_img.resize((w, h), Image.NEAREST)
        mask = np.asarray(mask_img, dtype=np.uint8) > 127

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        if args.no_border_fix:
            valid = base_valid
            bmask = np.zeros((h, w), dtype=bool)
        else:
            bmask = detect_endoscope_border_mask(rgb, args.border_dark_thresh, args.border_dilate_kernel)
            valid = base_valid & (~bmask)
            if int(valid.sum()) < args.num_points:
                valid = base_valid
                bmask = np.zeros((h, w), dtype=bool)
                fallback_count += 1

        border_removed_fracs.append(float(bmask.mean()))
        polyp_overlap_total += int((bmask & mask).sum())
        polyp_pixels_total += int(mask.sum())

        z_map = convert_disparity_to_depth(raw_disp, valid, args.depth_ratio)
        xyz, normals, usable, _ = project_and_compute_normals(z_map, args.fov_deg, valid)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        lbl_valid = mask.reshape(-1)[vflat].astype(np.uint8)
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]
        usable_valid = usable.reshape(-1)[vflat]

        sel = rng.choice(len(pts_norm), size=args.num_points, replace=len(pts_norm) < args.num_points)
        pts_s = pts_norm[sel]
        nrm_s = nrm_valid[sel]
        lbl_s = lbl_valid[sel]
        px_s = np.stack([px_x[sel], px_y[sel]], axis=-1)
        invalid_normal_fracs.append(float(1.0 - usable_valid[sel].mean()))

        all_points[i] = pts_s
        all_normals[i] = nrm_s
        all_features[i] = np.concatenate([pts_s, nrm_s, pts_s], axis=-1)
        all_labels[i] = lbl_s
        all_pixel_xy[i] = px_s

        if (i + 1) % 200 == 0:
            print(f"Processed {i + 1}/1000 images ({time.perf_counter() - started:.1f}s)", flush=True)

    npz_path = out_dir / "kvasir_v2_dataset.npz"
    np.savez_compressed(
        npz_path,
        sample_ids=sample_ids,
        split=splits,
        points=all_points,
        normals=all_normals,
        features_e=all_features,
        point_labels=all_labels,
        pixel_xy=all_pixel_xy,
    )

    train_mask = splits == "train"
    val_mask = splits == "validation"
    train_counts = np.bincount(all_labels[train_mask].ravel(), minlength=2).tolist()
    val_counts = np.bincount(all_labels[val_mask].ravel(), minlength=2).tolist()
    train_weights = [
        float(sum(train_counts) / (2.0 * max(1, c))) for c in train_counts
    ]

    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(npz_path),
        "dataset_sha256": sha256_file(npz_path),
        "split_csv_path": str(SPLIT_CSV),
        "split_csv_sha256": sha256_file(SPLIT_CSV),
        "depth_ratio": args.depth_ratio,
        "fov_deg": args.fov_deg,
        "border_fix": not args.no_border_fix,
        "border_dark_thresh": args.border_dark_thresh,
        "border_dilate_kernel": args.border_dilate_kernel,
        "border_fallback_images": fallback_count,
        "mean_border_removed_pct": round(100.0 * float(np.mean(border_removed_fracs)), 4),
        "polyp_overlap_with_border_pct": round(100.0 * polyp_overlap_total / max(1, polyp_pixels_total), 4),
        "mean_invalid_normal_pct": round(100.0 * float(np.mean(invalid_normal_fracs)), 4),
        "num_points": args.num_points,
        "seed": args.seed,
        "channel_order": ["XYZ", "normals", "XYZ"],
        "train_label_counts_bg_polyp": train_counts,
        "val_label_counts_bg_polyp": val_counts,
        "train_class_weights_bg_polyp": train_weights,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    manifest_path = out_dir / "prepare_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
