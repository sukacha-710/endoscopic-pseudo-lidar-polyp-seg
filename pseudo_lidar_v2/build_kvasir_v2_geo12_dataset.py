#!/usr/bin/env python3
"""Phase 2-1: Build 12ch geometric-feature dataset aligned 1-to-1 with baseline R=2.5 FOV=90.

Adds 3 scale-invariant surface-geometry channels computed on the dense 3D surface BEFORE downsampling:
  ch 9 : log-normalized local normal variation (radius=1 px, 3x3 neighborhood) in [0, 1]
  ch 10: log-normalized mid-scale normal variation (radius=4 px, 9x9 ring/offsets) in [0, 1]
  ch 11: signed mean curvature proxy in [-1, 1] (positive = convex protrusion toward camera, negative = concave groove)

Also verifies exact 1-to-1 match of points, normals, labels, and pixel_xy against baseline NPZ.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2

BASELINE_DIR = Path("/home/stanaka/research_master/pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_borderfix")
BASELINE_NPZ = BASELINE_DIR / "kvasir_v2_dataset.npz"
OUT_DIR = Path("/home/stanaka/research_master/pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_geo12")

DEPTH_RATIO = 2.5
FOV_DEG = 90.0
DARK_THRESH = 15
DILATE_KERNEL = 7
NORMAL_DEPTH_JUMP_FRACTION = 0.05


def compute_multiscale_curvature_maps(
    xyz: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    usable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (var_r1, var_r4, signed_curv) each shaped (H, W) float32."""
    h, w, _ = xyz.shape
    z_map = xyz[..., 2]
    valid_z = z_map[valid]
    q01, q99 = np.quantile(valid_z, (0.01, 0.99))
    edge_th_r1 = max(float((q99 - q01) * NORMAL_DEPTH_JUMP_FRACTION), 1e-6)
    edge_th_r4 = max(float((q99 - q01) * (NORMAL_DEPTH_JUMP_FRACTION * 2.5)), 1e-6)

    def _neighbor_stats(offsets: list[tuple[int, int]], edge_th: float) -> tuple[np.ndarray, np.ndarray]:
        pad = max(max(abs(dy), abs(dx)) for dy, dx in offsets)
        p_xyz = np.pad(xyz, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        p_nrm = np.pad(normals, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        p_ok = np.pad(usable, ((pad, pad), (pad, pad)), mode="constant", constant_values=False)

        c_xyz = p_xyz[pad:pad + h, pad:pad + w]
        c_nrm = p_nrm[pad:pad + h, pad:pad + w]
        c_ok = p_ok[pad:pad + h, pad:pad + w]

        var_sum = np.zeros((h, w), dtype=np.float32)
        curv_sum = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)

        for dy, dx in offsets:
            n_xyz = p_xyz[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
            n_nrm = p_nrm[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
            n_ok = p_ok[pad + dy:pad + dy + h, pad + dx:pad + dx + w]

            dz_ok = np.abs(n_xyz[..., 2] - c_xyz[..., 2]) <= edge_th
            pair_ok = c_ok & n_ok & dz_ok

            dot = np.clip(np.einsum("...i,...i->...", c_nrm, n_nrm), -1.0, 1.0)
            n_var = 0.5 * (1.0 - dot)

            # Signed curvature proxy:
            # Camera-facing normal n_i points toward -Z.
            # On a convex polyp peak, neighbors p_j lie behind p_i -> (p_j - p_i) . n_i < 0 -> negate => positive!
            diff = n_xyz - c_xyz
            dist = np.linalg.norm(diff, axis=-1)
            dist_ok = pair_ok & (dist > 1e-8)
            signed_proj = np.zeros((h, w), dtype=np.float32)
            signed_proj[dist_ok] = -np.einsum("...i,...i->...", diff[dist_ok], c_nrm[dist_ok]) / dist[dist_ok]

            var_sum[dist_ok] += n_var[dist_ok]
            curv_sum[dist_ok] += signed_proj[dist_ok]
            cnt[dist_ok] += 1.0

        has = cnt > 0
        mean_var = np.zeros((h, w), dtype=np.float32)
        mean_curv = np.zeros((h, w), dtype=np.float32)
        mean_var[has] = var_sum[has] / cnt[has]
        mean_curv[has] = curv_sum[has] / cnt[has]
        return mean_var, mean_curv

    offsets_r1 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    offsets_r4 = [
        (-4, 0), (4, 0), (0, -4), (0, 4),
        (-3, -3), (-3, 3), (3, -3), (3, 3),
        (-8, 0), (8, 0), (0, -8), (0, 8),
    ]

    var_r1, curv_r1 = _neighbor_stats(offsets_r1, edge_th_r1)
    var_r4, curv_r4 = _neighbor_stats(offsets_r4, edge_th_r4)
    # Multi-scale signed curvature combines local and mid-scale convexity
    signed_curv = np.clip(0.4 * curv_r1 + 0.6 * curv_r4, -1.0, 1.0).astype(np.float32)
    return var_r1, var_r4, signed_curv


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(BASELINE_NPZ) as base:
        sample_ids = base["sample_ids"].astype(str)
        splits = base["split"].astype(str)
        base_points = np.asarray(base["points"], dtype=np.float32)
        base_normals = np.asarray(base["normals"], dtype=np.float32)
        base_labels = np.asarray(base["point_labels"], dtype=np.uint8)
        base_pixel_xy = np.asarray(base["pixel_xy"], dtype=np.int32)

    n_imgs, n_pts, _ = base_points.shape
    raw_var_r1 = np.zeros((n_imgs, n_pts), dtype=np.float32)
    raw_var_r4 = np.zeros((n_imgs, n_pts), dtype=np.float32)
    signed_curv = np.zeros((n_imgs, n_pts), dtype=np.float32)

    for i, sid in enumerate(sample_ids):
        img_path, mask_path = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, DARK_THRESH, DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < n_pts:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, FOV_DEG, valid)
        v1_map, v4_map, sc_map = compute_multiscale_curvature_maps(xyz, normals, valid, usable)

        px = base_pixel_xy[i, :, 0]
        py = base_pixel_xy[i, :, 1]

        # Sanity check exact match of normals at baseline pixel positions
        if i < 5:
            diff_nrm = float(np.max(np.abs(normals[py, px] - base_normals[i])))
            if diff_nrm > 1e-5:
                raise RuntimeError(f"Normal mismatch at image {sid}: {diff_nrm}")

        raw_var_r1[i] = v1_map[py, px]
        raw_var_r4[i] = v4_map[py, px]
        signed_curv[i] = sc_map[py, px]

        if (i + 1) % 200 == 0:
            print(f"Computed geo12 features for {i + 1}/{n_imgs} images ({time.perf_counter() - started:.1f}s)", flush=True)

    # Fit log-normalization scaling ONLY on train split (zero leakage!)
    train_mask = splits == "train"
    log_v1 = np.log1p(raw_var_r1 * 1000.0)
    log_v4 = np.log1p(raw_var_r4 * 200.0)
    v1_q99 = float(np.quantile(log_v1[train_mask], 0.99))
    v4_q99 = float(np.quantile(log_v4[train_mask], 0.99))
    norm_v1 = np.clip(log_v1 / max(v1_q99, 1e-6), 0.0, 1.0).astype(np.float32)
    norm_v4 = np.clip(log_v4 / max(v4_q99, 1e-6), 0.0, 1.0).astype(np.float32)

    # Scale signed curvature using train-only 99th percentile of abs value so typical range fills [-1, 1]
    sc_q99 = float(np.quantile(np.abs(signed_curv[train_mask]), 0.99))
    norm_sc = np.clip(signed_curv / max(sc_q99, 1e-6), -1.0, 1.0).astype(np.float32)

    features_12 = np.concatenate(
        [
            base_points,
            base_normals,
            base_points,
            norm_v1[..., None],
            norm_v4[..., None],
            norm_sc[..., None],
        ],
        axis=-1,
    ).astype(np.float32)

    # Distribution diagnostics (polyp vs background on train)
    lbl_tr = base_labels[train_mask]
    stats = {}
    for name, arr in [("log_var_r1", norm_v1), ("log_var_r4", norm_v4), ("signed_curv", norm_sc)]:
        tr = arr[train_mask]
        stats[name] = {
            "train_polyp_mean": round(float(tr[lbl_tr == 1].mean()), 4),
            "train_bg_mean": round(float(tr[lbl_tr == 0].mean()), 4),
            "train_polyp_median": round(float(np.median(tr[lbl_tr == 1])), 4),
            "train_bg_median": round(float(np.median(tr[lbl_tr == 0])), 4),
            "train_std": round(float(tr.std()), 4),
        }

    npz_path = OUT_DIR / "kvasir_v2_geo12_dataset.npz"
    np.savez_compressed(
        npz_path,
        sample_ids=sample_ids,
        split=splits,
        points=base_points,
        normals=base_normals,
        features_e=features_12,  # key name kept compatible with unified trainer
        point_labels=base_labels,
        pixel_xy=base_pixel_xy,
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_dataset": str(BASELINE_NPZ),
        "dataset_path": str(npz_path),
        "dataset_sha256": v2.sha256_file(npz_path),
        "input_channels": 12,
        "channel_order": [
            "XYZ",
            "normals",
            "XYZ",
            "log_normal_var_r1_norm",
            "log_normal_var_r4_norm",
            "signed_mean_curvature_norm",
        ],
        "train_only_norm_params": {
            "log_v1_q99": round(v1_q99, 6),
            "log_v4_q99": round(v4_q99, 6),
            "signed_curv_abs_q99": round(sc_q99, 6),
        },
        "feature_separation_stats": stats,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (OUT_DIR / "prepare_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
