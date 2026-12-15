#!/usr/bin/env python3
"""Phase 2-2b: Build spatially uniform 2D-grid-stratified 1024-point dataset (R=2.5, FOV=90).

Instead of pure uniform random sampling (which creates spatial gaps and can under-sample small polyps),
divides the valid FOV bounding box into an adaptive grid and picks 1 valid pixel per cell (with deterministic
jitter), topping up remaining slots from unpicked valid pixels evenly across cells.
Validation points can be kept either spatially uniform or cross-checked against baseline.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2

OUT_DIR = Path("/home/stanaka/research_master/pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_uniform_grid")
NUM_POINTS = 1024
DEPTH_RATIO = 2.5
FOV_DEG = 90.0


def sample_spatially_uniform_indices(
    valid: np.ndarray,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return flat indices of `num_points` spatially uniform pixels inside `valid` mask."""
    ys, xs = np.nonzero(valid)
    n_valid = len(ys)
    if n_valid <= num_points:
        vflat = np.flatnonzero(valid.reshape(-1))
        return rng.choice(vflat, size=num_points, replace=True)

    h, w = valid.shape
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    bh = max(1, y_max - y_min + 1)
    bw = max(1, x_max - x_min + 1)

    # Choose grid resolution slightly finer than sqrt(num_points / fill_ratio) so occupied cells >= num_points
    fill_ratio = n_valid / float(bh * bw)
    aspect = bw / float(bh)
    gy = max(8, int(np.ceil(np.sqrt((num_points / max(fill_ratio, 0.2)) / max(aspect, 0.3)))))
    gx = max(8, int(np.ceil(gy * aspect)))

    cell_y = np.minimum(((ys - y_min) * gy) // bh, gy - 1)
    cell_x = np.minimum(((xs - x_min) * gx) // bw, gx - 1)
    cell_id = cell_y * gx + cell_x

    # Shuffle valid pixels first so picking the first per cell selects a random point inside each cell
    perm = rng.permutation(n_valid)
    ys_p, xs_p, cid_p = ys[perm], xs[perm], cell_id[perm]

    # Group by cell_id using stable sort
    order = np.argsort(cid_p, kind="stable")
    cid_sorted = cid_p[order]
    uniq_cells, first_idx = np.unique(cid_sorted, return_index=True)

    # Round 1: pick 1 point from each occupied cell
    chosen_perm_idx = order[first_idx]
    if len(chosen_perm_idx) >= num_points:
        # Subsample occupied cells uniformly in spatial order (stride) to preserve spatial uniformity
        pick = np.linspace(0, len(chosen_perm_idx) - 1, num_points, dtype=np.int64)
        chosen_perm_idx = chosen_perm_idx[pick]
    else:
        # Round 2: top up remaining slots from unchosen valid pixels uniformly
        mask_used = np.zeros(n_valid, dtype=bool)
        mask_used[chosen_perm_idx] = True
        remaining = np.flatnonzero(~mask_used)
        need = num_points - len(chosen_perm_idx)
        extra = rng.choice(remaining, size=need, replace=len(remaining) < need)
        chosen_perm_idx = np.concatenate([chosen_perm_idx, extra])

    sel_y = ys_p[chosen_perm_idx]
    sel_x = xs_p[chosen_perm_idx]
    # Shuffle final point order
    final_perm = rng.permutation(num_points)
    return (sel_y[final_perm] * w + sel_x[final_perm]).astype(np.int64)


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with v2.SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["dataset_index"]))
    sample_ids = np.array([r["sample_id"] for r in rows])
    splits = np.array([r["split"] for r in rows])

    rng = np.random.default_rng(0)
    all_points = np.zeros((1000, NUM_POINTS, 3), dtype=np.float32)
    all_normals = np.zeros((1000, NUM_POINTS, 3), dtype=np.float32)
    all_features = np.zeros((1000, NUM_POINTS, 9), dtype=np.float32)
    all_labels = np.zeros((1000, NUM_POINTS), dtype=np.uint8)
    all_pixel_xy = np.zeros((1000, NUM_POINTS, 2), dtype=np.int32)
    min_polyp_pts_per_img = 1024

    for i, sid in enumerate(sample_ids):
        img_path, mask_path = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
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
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < NUM_POINTS:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, DEPTH_RATIO)
        xyz, normals, _, _ = v2.project_and_compute_normals(z_map, FOV_DEG, valid)

        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm_valid = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        valid_pos = np.full(h * w, -1, dtype=np.int64)
        valid_pos[vflat] = np.arange(len(vflat))

        sel_flat = sample_spatially_uniform_indices(valid, NUM_POINTS, rng)
        sel_pos = valid_pos[sel_flat]

        pts_s = pts_norm_valid[sel_pos]
        nrm_s = normals.reshape(-1, 3)[sel_flat]
        lbl_s = mask.reshape(-1)[sel_flat].astype(np.uint8)
        px_y, px_x = np.divmod(sel_flat, w)
        px_s = np.stack([px_x, px_y], axis=-1).astype(np.int32)

        min_polyp_pts_per_img = min(min_polyp_pts_per_img, int(lbl_s.sum()))
        all_points[i] = pts_s
        all_normals[i] = nrm_s
        all_features[i] = np.concatenate([pts_s, nrm_s, pts_s], axis=-1)
        all_labels[i] = lbl_s
        all_pixel_xy[i] = px_s

        if (i + 1) % 200 == 0:
            print(f"Built uniform-grid dataset {i + 1}/1000 ({time.perf_counter() - started:.1f}s)", flush=True)

    npz_path = OUT_DIR / "kvasir_v2_uniform_grid_dataset.npz"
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
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(npz_path),
        "dataset_sha256": v2.sha256_file(npz_path),
        "sampling": "2D stratified uniform grid inside valid endoscope FOV",
        "min_polyp_points_per_image": min_polyp_pts_per_img,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (OUT_DIR / "prepare_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
