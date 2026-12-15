#!/usr/bin/env python3
"""Phase 4B: Build 16ch pure-3D geometric datasets (geo16 = geo15 - view_incidence + elev_s45 + iso_dome_s15).

Reuses the EXACT canonical 1024 points, normals, first 8 raw_geo channels, labels, and 16k pool pixel_xy
from Phase 3.5 geo15 & Phase 4A ETIS raw15 datasets, computing ONLY the 2 new scale-invariant channels
on unit-sphere normalized Z (z_norm):
  ch 0..2  : Normalized 3D coordinates (X, Y, Z)
  ch 3..5  : Camera-facing dense surface normals (nx, ny, nz)
  ch 6..13 : log_var_r1, log_var_r4, signed_curv, shape_index, log_curvedness, elev_s05, elev_s15, elev_s30
  ch 14    : elev_s45     — ultra-wide 3D local relative elevation (sigma = 45% min(H, W)) on z_norm
  ch 15    : iso_dome_s15 — 8-direction 25th-pct isotropic dome protrusion (r = 12% min(H, W)) on z_norm
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
OUT_DIR = V2_ROOT / "phase4b" / "datasets"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15

CVC_IMG_DIR = WORKSPACE / "dataset/2D_dataset/CVC-ClinicDB/img"
CVC_DEPTH_DIR = WORKSPACE / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"
ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_DEPTH_DIR = P4_ROOT / "etis_depth_v1_npy"


def compute_extra2_on_znorm(xyz: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute scale-invariant (elev_s45, iso_dome_s15) on unit-sphere normalized Z (exact match with geo15)."""
    h, w, _ = xyz.shape
    min_dim = float(min(h, w))

    valid_pts = xyz[valid]
    centroid = valid_pts.mean(axis=0, dtype=np.float64).astype(np.float32)
    shifted = xyz - centroid[None, None, :]
    max_r = max(float(np.max(np.linalg.norm(shifted[valid], axis=-1))), 1e-6)
    z_norm = (shifted[..., 2] / max_r).astype(np.float32)
    valid_f = valid.astype(np.float32)

    # 1) elev_s45: ultra-wide relative elevation (sigma = 45% min(H, W))
    z_s45 = g15._masked_gaussian_blur(z_norm, valid_f, sigma=max(5.0, 0.45 * min_dim))
    elev_s45 = np.where(valid, z_s45 - z_norm, 0.0).astype(np.float32)

    # 2) iso_dome_s15: 8-direction 25th-percentile radial protrusion at r = 12% min(H, W)
    rad = max(4, int(round(0.12 * min_dim)))
    rad_d = max(3, int(round(rad / np.sqrt(2.0))))
    offsets = [
        (-rad, 0), (rad, 0), (0, -rad), (0, rad),
        (-rad_d, -rad_d), (-rad_d, rad_d), (rad_d, -rad_d), (rad_d, rad_d),
    ]
    z_pad = np.pad(z_norm, ((rad, rad), (rad, rad)), mode="edge")
    v_pad = np.pad(valid, ((rad, rad), (rad, rad)), mode="constant", constant_values=False)

    dir_diffs = []
    valid_cnt = np.zeros((h, w), dtype=np.int32)
    for dy, dx in offsets:
        zn = z_pad[rad + dy:rad + dy + h, rad + dx:rad + dx + w]
        vn = v_pad[rad + dy:rad + dy + h, rad + dx:rad + dx + w]
        ok = valid & vn
        valid_cnt += ok.astype(np.int32)
        dir_diffs.append(np.where(ok, zn - z_norm, np.float32(np.inf)).astype(np.float32))
    stack = np.sort(np.stack(dir_diffs, axis=0), axis=0)
    k_idx = np.clip((valid_cnt - 1) // 4, 0, 7)
    iso_dome = np.take_along_axis(stack, k_idx[None, :, :], axis=0)[0]
    iso_dome = np.where(valid & (valid_cnt >= 3) & np.isfinite(iso_dome), iso_dome, 0.0).astype(np.float32)
    return elev_s45, iso_dome


def compute_geo10_maps(
    xyz: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    usable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Full dense geo10 map generator (for spatial TTA / CV eval on geo16 models)."""
    xyz_norm, raw9 = g15.compute_geo9_maps(xyz, normals, valid, usable)
    e45, dome = compute_extra2_on_znorm(xyz, valid)
    # Drop raw9[..., 8] (view_incidence), append (elev_s45, iso_dome_s15) -> 10 scalar channels
    raw10 = np.concatenate([raw9[..., :8], e45[..., None], dome[..., None]], axis=-1).astype(np.float32)
    return xyz_norm, raw10


def fit_geo10_norm_params(raw_geo10_train: np.ndarray) -> dict[str, float]:
    """Compute strictly train-only quantile scaling params for raw_geo10 (shape [..., 10])."""
    flat = raw_geo10_train.reshape(-1, 10)
    return {
        "log_v1_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 0], 0.0) * 1000.0), 0.99)),
        "log_v4_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 1], 0.0) * 200.0), 0.99)),
        "signed_curv_abs_q99": float(np.quantile(np.abs(flat[:, 2]), 0.99)),
        "log_curvedness_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 4], 0.0)), 0.99)),
        "elev_s05_abs_q99": float(np.quantile(np.abs(flat[:, 5]), 0.99)),
        "elev_s15_abs_q99": float(np.quantile(np.abs(flat[:, 6]), 0.99)),
        "elev_s30_abs_q99": float(np.quantile(np.abs(flat[:, 7]), 0.99)),
        "elev_s45_abs_q99": float(np.quantile(np.abs(flat[:, 8]), 0.99)),
        "iso_dome_s15_abs_q99": float(np.quantile(np.abs(flat[:, 9]), 0.99)),
    }


def apply_geo10_norm(raw_geo10: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Scale raw_geo10 (..., 10) into normalized float32 (..., 10) using train-only params."""
    out = np.empty_like(raw_geo10, dtype=np.float32)
    out[..., 0] = np.clip(np.log1p(np.maximum(raw_geo10[..., 0], 0.0) * 1000.0) / max(params["log_v1_q99"], 1e-6), 0.0, 1.0)
    out[..., 1] = np.clip(np.log1p(np.maximum(raw_geo10[..., 1], 0.0) * 200.0) / max(params["log_v4_q99"], 1e-6), 0.0, 1.0)
    out[..., 2] = np.clip(raw_geo10[..., 2] / max(params["signed_curv_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 3] = np.clip(raw_geo10[..., 3], -1.0, 1.0)
    out[..., 4] = np.clip(np.log1p(np.maximum(raw_geo10[..., 4], 0.0)) / max(params["log_curvedness_q99"], 1e-6), 0.0, 1.0)
    out[..., 5] = np.clip(raw_geo10[..., 5] / max(params["elev_s05_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 6] = np.clip(raw_geo10[..., 6] / max(params["elev_s15_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 7] = np.clip(raw_geo10[..., 7] / max(params["elev_s30_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 8] = np.clip(raw_geo10[..., 8] / max(params["elev_s45_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 9] = np.clip(raw_geo10[..., 9] / max(params["iso_dome_s15_abs_q99"], 1e-6), -1.0, 1.0)
    return out


def _project_xyz_only(z_map: np.ndarray, fov_deg: float) -> np.ndarray:
    """Fast pinhole back-projection without normal recomputation."""
    h, w = z_map.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    f = (max(h, w) / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    x = (xx - (w / 2.0)) * z_map / np.float32(f)
    y = (yy - (h / 2.0)) * z_map / np.float32(f)
    return np.stack([x, y, z_map], axis=-1).astype(np.float32)


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Kvasir-SEG (1,000 images): reuse exact fixed1024 + pool16k from Phase 3.5
    print("Building Kvasir geo16 (fixed1024 + pool16k)...", flush=True)
    with np.load(P35_ROOT / "datasets/kvasir_raw15_fixed1024.npz") as fz:
        sids = fz["sample_ids"].astype(str)
        splits = fz["split"].astype(str)
        f_pts = np.asarray(fz["points"], dtype=np.float32)
        f_nrm = np.asarray(fz["normals"], dtype=np.float32)
        f_raw9 = np.asarray(fz["raw_geo9"], dtype=np.float32)
        f_lbl = np.asarray(fz["point_labels"], dtype=np.uint8)
        f_px = np.asarray(fz["pixel_xy"], dtype=np.int32)

    with np.load(P35_ROOT / "datasets/kvasir_raw15_cv_pool16k.npz") as pz:
        p_pts = np.asarray(pz["points"])
        p_nrm = np.asarray(pz["normals"])
        p_raw9 = np.asarray(pz["raw_geo9"])
        p_lbl = np.asarray(pz["point_labels"])
        p_px = np.asarray(pz["pixel_xy"])

    n_imgs = len(sids)
    f_raw10 = np.zeros((n_imgs, 1024, 10), dtype=np.float32)
    f_raw10[..., :8] = f_raw9[..., :8]
    p_raw10 = np.zeros((n_imgs, p_pts.shape[1], 10), dtype=np.float16)
    p_raw10[..., :8] = p_raw9[..., :8]

    for i, sid in enumerate(sids):
        img_path, _ = v2.find_image_and_mask(str(sid))
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(v2.DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz = _project_xyz_only(z_map, g15.FOV_DEG)
        e45, dome = compute_extra2_on_znorm(xyz, valid)

        f_raw10[i, :, 8] = e45[f_px[i, :, 1], f_px[i, :, 0]]
        f_raw10[i, :, 9] = dome[f_px[i, :, 1], f_px[i, :, 0]]
        p_raw10[i, :, 8] = e45[p_px[i, :, 1], p_px[i, :, 0]].astype(np.float16)
        p_raw10[i, :, 9] = dome[p_px[i, :, 1], p_px[i, :, 0]].astype(np.float16)

        if (i + 1) % 250 == 0:
            print(f"  Kvasir geo16 {i+1}/{n_imgs} ({time.perf_counter()-started:.1f}s)", flush=True)

    np.savez_compressed(
        OUT_DIR / "kvasir_raw16_fixed1024.npz",
        sample_ids=sids, split=splits, points=f_pts, normals=f_nrm,
        raw_geo10=f_raw10, point_labels=f_lbl, pixel_xy=f_px,
    )
    np.savez_compressed(
        OUT_DIR / "kvasir_raw16_cv_pool16k.npz",
        sample_ids=sids, split=splits, points=p_pts, normals=p_nrm,
        raw_geo10=p_raw10, point_labels=p_lbl, pixel_xy=p_px,
    )

    tr_mask = splits == "train"
    tr_idx = np.flatnonzero(tr_mask)
    norm_params = fit_geo10_norm_params(f_raw10[tr_mask])
    scaled_f10 = apply_geo10_norm(f_raw10, norm_params)
    fixed_feats16 = np.concatenate([f_pts, f_nrm, scaled_f10], axis=-1).astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "kvasir_geo16_fixed_split.npz",
        sample_ids=sids, split=splits, features_e=fixed_feats16,
        point_labels=f_lbl, pixel_xy=f_px,
    )

    tr_s10 = apply_geo10_norm(p_raw10[tr_idx].astype(np.float32), norm_params)
    tr_pool16 = np.concatenate(
        [p_pts[tr_idx].astype(np.float32), p_nrm[tr_idx].astype(np.float32), tr_s10], axis=-1
    ).astype(np.float16)
    np.savez_compressed(
        OUT_DIR / "kvasir_geo16_fixed_pool16k.npz",
        train_sample_ids=sids[tr_idx],
        train_pool_features=tr_pool16,
        train_pool_labels=p_lbl[tr_idx],
        train_pool_pixel_xy=p_px[tr_idx],
    )

    # Full 800-train Cohen's d check on all 10 geo channels
    ch_names = [
        "log_var_r1", "log_var_r4", "signed_curv", "shape_index", "log_curvedness",
        "elev_s05", "elev_s15", "elev_s30", "elev_s45", "iso_dome_s15",
    ]
    tr_g = scaled_f10[tr_mask].reshape(-1, 10)
    tr_y = f_lbl[tr_mask].reshape(-1)
    sep_stats = {}
    print("\n=== Kvasir Train (800 imgs) geo16 3D Feature Separation ===", flush=True)
    for ci, cname in enumerate(ch_names):
        pv, bv = tr_g[tr_y == 1, ci], tr_g[tr_y == 0, ci]
        mp, mb = float(pv.mean()), float(bv.mean())
        d = (mp - mb) / (float(np.sqrt(0.5 * (pv.var() + bv.var()))) + 1e-8)
        sep_stats[cname] = {"polyp_mean": round(mp, 4), "bg_mean": round(mb, 4), "cohen_d": round(d, 4)}
        print(f"  ch {ci+6:2d} {cname:16s}: polyp={mp:+.4f} vs bg={mb:+.4f} | Cohen's d = {d:+.3f}", flush=True)

    # 2) CVC-ClinicDB (612 images) raw16
    print("\nBuilding CVC-ClinicDB (612 images) raw16 test set...", flush=True)
    with np.load(P35_ROOT / "datasets/cvc_raw15_test.npz") as cz:
        c_ids = cz["sample_ids"].astype(str)
        c_pts = np.asarray(cz["points"], dtype=np.float32)
        c_nrm = np.asarray(cz["normals"], dtype=np.float32)
        c_raw9 = np.asarray(cz["raw_geo9"], dtype=np.float32)
        c_lbl = np.asarray(cz["point_labels"], dtype=np.uint8)
        c_px = np.asarray(cz["pixel_xy"], dtype=np.int32)

    c_raw10 = np.zeros((len(c_ids), 1024, 10), dtype=np.float32)
    c_raw10[..., :8] = c_raw9[..., :8]
    for i, sid in enumerate(c_ids):
        rgb = np.asarray(Image.open(CVC_IMG_DIR / f"{sid}.png").convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(CVC_DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz = _project_xyz_only(z_map, g15.FOV_DEG)
        e45, dome = compute_extra2_on_znorm(xyz, valid)
        c_raw10[i, :, 8] = e45[c_px[i, :, 1], c_px[i, :, 0]]
        c_raw10[i, :, 9] = dome[c_px[i, :, 1], c_px[i, :, 0]]

    np.savez_compressed(
        OUT_DIR / "cvc_raw16_test.npz",
        sample_ids=c_ids, points=c_pts, normals=c_nrm,
        raw_geo10=c_raw10, point_labels=c_lbl, pixel_xy=c_px,
    )

    # 3) ETIS-LaribPolypDB (196 images) raw16
    print("Building ETIS-LaribPolypDB (196 images) raw16 test set...", flush=True)
    with np.load(P4_ROOT / "datasets/etis_raw15_test.npz") as ez:
        e_ids = ez["sample_ids"].astype(str)
        e_pts = np.asarray(ez["points"], dtype=np.float32)
        e_nrm = np.asarray(ez["normals"], dtype=np.float32)
        e_raw9 = np.asarray(ez["raw_geo9"], dtype=np.float32)
        e_lbl = np.asarray(ez["point_labels"], dtype=np.uint8)
        e_px = np.asarray(ez["pixel_xy"], dtype=np.int32)

    etis_img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()}
    e_raw10 = np.zeros((len(e_ids), 1024, 10), dtype=np.float32)
    e_raw10[..., :8] = e_raw9[..., :8]
    for i, sid in enumerate(e_ids):
        rgb = np.asarray(Image.open(etis_img_map[str(sid)]).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(ETIS_DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz = _project_xyz_only(z_map, g15.FOV_DEG)
        e45, dome = compute_extra2_on_znorm(xyz, valid)
        e_raw10[i, :, 8] = e45[e_px[i, :, 1], e_px[i, :, 0]]
        e_raw10[i, :, 9] = dome[e_px[i, :, 1], e_px[i, :, 0]]

    np.savez_compressed(
        OUT_DIR / "etis_raw16_test.npz",
        sample_ids=e_ids, points=e_pts, normals=e_nrm,
        raw_geo10=e_raw10, point_labels=e_lbl, pixel_xy=e_px,
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "channels": ["X", "Y", "Z", "nx", "ny", "nz"] + ch_names,
        "fixed_split_train_only_norm_params": norm_params,
        "train_feature_separation": sep_stats,
    }
    (OUT_DIR / "geo16_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll geo16 datasets built cleanly in {manifest['elapsed_seconds']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
