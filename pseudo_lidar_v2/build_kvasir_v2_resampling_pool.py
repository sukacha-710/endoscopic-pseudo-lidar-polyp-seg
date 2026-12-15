#!/usr/bin/env python3
"""Phase 2-2a: Build 16,384-point per-image training resampling pool (float16) for R=2.5 FOV=90.

Supports both 9ch (XYZ+normals+XYZ) and 12ch (+multiscale log normal var & signed curvature).
Enables fast, reproducible per-epoch uniform resampling of 1024 points per training image
while keeping disk usage compact (~230-310 MB) and validation fixed identically to baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12

BASELINE_NPZ = Path("/home/stanaka/research_master/pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz")
GEO12_MANIFEST = Path("/home/stanaka/research_master/pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_geo12/prepare_manifest.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels", type=int, choices=(9, 12), default=9)
    p.add_argument("--pool-size", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-npz", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    with np.load(BASELINE_NPZ) as base:
        sample_ids = base["sample_ids"].astype(str)
        splits = base["split"].astype(str)

    train_idx = np.flatnonzero(splits == "train")
    train_ids = sample_ids[train_idx]

    norm_params = None
    if args.channels == 12:
        norm_params = json.loads(GEO12_MANIFEST.read_text(encoding="utf-8"))["train_only_norm_params"]

    pool_feats = np.zeros((len(train_ids), args.pool_size, args.channels), dtype=np.float16)
    pool_labels = np.zeros((len(train_ids), args.pool_size), dtype=np.uint8)
    rng = np.random.default_rng(args.seed)

    for i, sid in enumerate(train_ids):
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
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)

        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        lbl_valid = mask.reshape(-1)[vflat].astype(np.uint8)

        sel = rng.choice(len(pts_norm), size=args.pool_size, replace=len(pts_norm) < args.pool_size)
        ps = pts_norm[sel]
        ns = nrm_valid[sel]
        if args.channels == 9:
            feat = np.concatenate([ps, ns, ps], axis=-1)
        else:
            v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)
            lv1 = np.clip(np.log1p(v1_map.reshape(-1)[vflat][sel] * 1000.0) / max(norm_params["log_v1_q99"], 1e-6), 0.0, 1.0)
            lv4 = np.clip(np.log1p(v4_map.reshape(-1)[vflat][sel] * 200.0) / max(norm_params["log_v4_q99"], 1e-6), 0.0, 1.0)
            nsc = np.clip(sc_map.reshape(-1)[vflat][sel] / max(norm_params["signed_curv_abs_q99"], 1e-6), -1.0, 1.0)
            feat = np.concatenate([ps, ns, ps, lv1[:, None], lv4[:, None], nsc[:, None]], axis=-1)

        pool_feats[i] = feat.astype(np.float16)
        pool_labels[i] = lbl_valid[sel]

        if (i + 1) % 200 == 0:
            print(f"Built resampling pool ({args.channels}ch) for {i + 1}/{len(train_ids)} images ({time.perf_counter() - started:.1f}s)", flush=True)

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        train_sample_ids=train_ids,
        train_pool_features=pool_feats,
        train_pool_labels=pool_labels,
    )
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output_npz": str(args.output_npz.resolve()),
        "channels": args.channels,
        "pool_size": args.pool_size,
        "train_images": len(train_ids),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    args.output_npz.with_suffix(".manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
