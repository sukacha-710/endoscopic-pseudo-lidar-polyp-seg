#!/usr/bin/env python3
"""Phase 3.5 — Priority A2: Build pure 3D Endoscopic Geometry (15ch, non-redundant) datasets.

Channel layout (15ch, NO redundant XYZ copy; all ch 6..14 are pure 3D rotation/flip invariants):
  ch 0..2 : Normalized 3D coordinates (X, Y, Z)
  ch 3..5 : Camera-facing dense surface normals (nx, ny, nz)
  ch 6    : log_var_r1      — fine-scale normal variation (r=1 px) in [0, 1]
  ch 7    : log_var_r4      — mid-scale normal variation (r=4/8 px) in [0, 1]
  ch 8    : signed_curv     — multi-scale signed mean curvature proxy in [-1, 1]
  ch 9    : shape_index     — Koenderink & van Doorn (1992) / Yoshida & Nappi (IEEE TMI 2001)
                              principal-curvature Shape Index S in [-1, 1] (+1=polyp dome, +0.5=fold ridge)
  ch 10   : log_curvedness  — log-normalized Curvedness C = sqrt((k1^2 + k2^2)/2) in [0, 1]
  ch 11   : elev_s05        — 3D local relative elevation (Z_smooth - Z) at sigma = 5% min(H,W) in [-1, 1]
  ch 12   : elev_s15        — 3D local relative elevation (Z_smooth - Z) at sigma = 15% min(H,W) in [-1, 1]
  ch 13   : elev_s30        — 3D local relative elevation (Z_smooth - Z) at sigma = 30% min(H,W) in [-1, 1]
  ch 14   : view_incidence  — camera ray vs normal incidence dot(n, -v) in [0, 1] (0 at silhouette rim)

Outputs (all under pseudo_lidar_v2/phase3_5/datasets/):
  1) kvasir_raw15_fixed1024.npz      : all 1,000 Kvasir canonical 1024-pt samples with raw 9 scalar geo channels
  2) kvasir_geo15_fixed_split.npz    : scaled 15ch fixed-split (800/200) dataset (train-only q99!)
  3) kvasir_geo15_fixed_pool16k.npz  : scaled 15ch 800-train 16,384-pt pool WITH pixel_xy (for jittered grid!)
  4) kvasir_raw15_cv_pool16k.npz     : raw 15ch 1,000-image 16,384-pt pool WITH pixel_xy (for leak-free 5-fold CV!)
  5) cvc_raw15_test.npz              : raw 15ch 612-image CVC-ClinicDB external test set
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
sys.path.insert(0, str(V2_ROOT))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12

OUT_DIR = V2_ROOT / "phase3_5" / "datasets"
BASELINE_NPZ = V2_ROOT / "datasets" / "kvasir_R2p5_fov90_borderfix" / "kvasir_v2_dataset.npz"
CVC_NEW_NPZ = V2_ROOT / "datasets" / "cvc_R2p5_fov90_raw12_test.npz"
CVC_IMG_DIR = Path("/home/stanaka/research_master/dataset/2D_dataset/CVC-ClinicDB/img")
CVC_MASK_DIR = Path("/home/stanaka/research_master/dataset/2D_dataset/CVC-ClinicDB/mask")
CVC_DEPTH_DIR = Path("/home/stanaka/research_master/program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy")

DEPTH_RATIO = 2.5
FOV_DEG = 90.0
DARK_THRESH = 15
DILATE_KERNEL = 7
POOL_SIZE = 16384


def _masked_gaussian_blur(arr: np.ndarray, valid_f: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution Gaussian blur so invalid border pixels never leak into the estimate."""
    h, w = valid_f.shape
    if sigma >= 12.0:
        # Downsample 4x for large sigma (fast & smooth)
        ds = 4
        sh, sw = max(8, h // ds), max(8, w // ds)
        s_small = max(1.0, sigma / float(ds))
        vf_s = cv2.resize(valid_f, (sw, sh), interpolation=cv2.INTER_AREA)
        if arr.ndim == 2:
            num_s = cv2.resize(arr * valid_f, (sw, sh), interpolation=cv2.INTER_AREA)
            num_b = cv2.GaussianBlur(num_s, (0, 0), sigmaX=s_small, sigmaY=s_small, borderType=cv2.BORDER_REPLICATE)
            den_b = cv2.GaussianBlur(vf_s, (0, 0), sigmaX=s_small, sigmaY=s_small, borderType=cv2.BORDER_REPLICATE)
            out_s = num_b / np.maximum(den_b, 1e-6)
            return cv2.resize(out_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            out_ch = []
            den_b = cv2.GaussianBlur(vf_s, (0, 0), sigmaX=s_small, sigmaY=s_small, borderType=cv2.BORDER_REPLICATE)
            for c in range(arr.shape[2]):
                num_s = cv2.resize(arr[..., c] * valid_f, (sw, sh), interpolation=cv2.INTER_AREA)
                num_b = cv2.GaussianBlur(num_s, (0, 0), sigmaX=s_small, sigmaY=s_small, borderType=cv2.BORDER_REPLICATE)
                out_s = num_b / np.maximum(den_b, 1e-6)
                out_ch.append(cv2.resize(out_s, (w, h), interpolation=cv2.INTER_LINEAR))
            return np.stack(out_ch, axis=-1).astype(np.float32)

    den_b = cv2.GaussianBlur(valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    if arr.ndim == 2:
        num_b = cv2.GaussianBlur(arr * valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        return (num_b / np.maximum(den_b, 1e-6)).astype(np.float32)
    out_ch = []
    for c in range(arr.shape[2]):
        num_b = cv2.GaussianBlur(arr[..., c] * valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        out_ch.append(num_b / np.maximum(den_b, 1e-6))
    return np.stack(out_ch, axis=-1).astype(np.float32)


def compute_geo9_maps(
    xyz: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    usable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (xyz_norm_map [H,W,3], raw_geo9 [H,W,9]) purely from dense 3D Pseudo-LiDAR surface.

    raw_geo9 channels:
      0: var_r1          (raw, >=0)
      1: var_r4          (raw, >=0)
      2: signed_curv     (raw, in [-1, 1])
      3: shape_index     (already scale-invariant in [-1, 1]; +1=dome, +0.5=fold ridge, 0=saddle, -1=cup)
      4: curvedness      (raw >=0, computed on unit-sphere normalized 3D surface)
      5: elev_s05        (raw Z_smooth - Z at sigma=5% min(H,W) on unit-sphere Z)
      6: elev_s15        (raw Z_smooth - Z at sigma=15% min(H,W) on unit-sphere Z)
      7: elev_s30        (raw Z_smooth - Z at sigma=30% min(H,W) on unit-sphere Z)
      8: view_incidence  (already in [0, 1], dot(n, -v_ray))
    """
    h, w, _ = xyz.shape
    min_dim = float(min(h, w))

    # Unit-sphere normalization matching v2.normalize_points
    valid_pts = xyz[valid]
    centroid = valid_pts.mean(axis=0, dtype=np.float64).astype(np.float32)
    shifted = xyz - centroid[None, None, :]
    max_r = float(np.max(np.linalg.norm(shifted[valid], axis=-1)))
    max_r = max(max_r, 1e-6)
    xyz_norm = (shifted / max_r).astype(np.float32)

    # 1) Existing Phase 2 proven 3ch curvature features
    v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)

    # 2) Principal-curvature Shape Index & Curvedness via Weingarten (I, II) on smoothed 3D surface
    valid_f = valid.astype(np.float32)
    usable_f = usable.astype(np.float32)
    sigma_curv = max(2.0, 0.008 * min_dim)
    p_sm = _masked_gaussian_blur(xyz_norm, valid_f, sigma=sigma_curv)
    n_sm = _masked_gaussian_blur(normals, usable_f, sigma=sigma_curv)
    n_norm = np.linalg.norm(n_sm, axis=-1, keepdims=True)
    n_sm = np.where(n_norm > 1e-6, n_sm / np.maximum(n_norm, 1e-6), normals)

    step = max(2, int(round(0.006 * min_dim)))
    p_pad = np.pad(p_sm, ((step, step), (step, step), (0, 0)), mode="edge")
    n_pad = np.pad(n_sm, ((step, step), (step, step), (0, 0)), mode="edge")
    ok_pad = np.pad(usable, ((step, step), (step, step)), mode="constant", constant_values=False)

    # Finite differences along u (col/x) and v (row/y)
    p_r = p_pad[step:step + h, 2 * step:2 * step + w]
    p_l = p_pad[step:step + h, 0:w]
    p_d = p_pad[2 * step:2 * step + h, step:step + w]
    p_u_nb = p_pad[0:h, step:step + w]

    n_r = n_pad[step:step + h, 2 * step:2 * step + w]
    n_l = n_pad[step:step + h, 0:w]
    n_d = n_pad[2 * step:2 * step + h, step:step + w]
    n_u_nb = n_pad[0:h, step:step + w]

    ok_all = (
        usable
        & ok_pad[step:step + h, 2 * step:2 * step + w]
        & ok_pad[step:step + h, 0:w]
        & ok_pad[2 * step:2 * step + h, step:step + w]
        & ok_pad[0:h, step:step + w]
    )

    # Depth-jump protection on normalized Z
    z_norm = xyz_norm[..., 2]
    zq01, zq99 = np.quantile(z_norm[valid], (0.01, 0.99))
    dz_th = max(float((zq99 - zq01) * 0.12), 1e-4)
    z_c = p_sm[..., 2]
    dz_ok = (
        (np.abs(p_r[..., 2] - z_c) <= dz_th)
        & (np.abs(p_l[..., 2] - z_c) <= dz_th)
        & (np.abs(p_d[..., 2] - z_c) <= dz_th)
        & (np.abs(p_u_nb[..., 2] - z_c) <= dz_th)
    )

    pu = (p_r - p_l) * 0.5
    pv = (p_d - p_u_nb) * 0.5
    nu = (n_r - n_l) * 0.5
    nv = (n_d - n_u_nb) * 0.5

    E = np.einsum("...i,...i->...", pu, pu)
    F = np.einsum("...i,...i->...", pu, pv)
    G = np.einsum("...i,...i->...", pv, pv)
    det1 = E * G - F * F

    # Camera-facing normal: convex protrusion toward camera gives nu.pu > 0 and nv.pv > 0
    L = np.einsum("...i,...i->...", nu, pu)
    M = 0.5 * (np.einsum("...i,...i->...", nu, pv) + np.einsum("...i,...i->...", nv, pu))
    N = np.einsum("...i,...i->...", nv, pv)

    w_ok = ok_all & dz_ok & (det1 > 1e-10)
    shape_index = np.zeros((h, w), dtype=np.float32)
    curvedness = np.zeros((h, w), dtype=np.float32)
    if np.any(w_ok):
        d1 = det1[w_ok]
        H_val = (E[w_ok] * N[w_ok] - 2.0 * F[w_ok] * M[w_ok] + G[w_ok] * L[w_ok]) / (2.0 * d1)
        K_val = (L[w_ok] * N[w_ok] - M[w_ok] * M[w_ok]) / d1
        disc = np.sqrt(np.maximum(H_val * H_val - K_val, 0.0))
        # S = (2/pi) * atan2(H, disc) in [-1, 1]
        # Suppress noisy shape index where surface is nearly flat (curvedness tiny)
        C_val = np.sqrt(H_val * H_val + disc * disc)
        S_val = (2.0 / np.pi) * np.arctan2(H_val, disc)
        # Soft confidence damping for near-planar points (C < 0.05) so planar noise doesn't jump between -1 and +1
        conf = C_val / (C_val + 0.05)
        shape_index[w_ok] = (S_val * conf).astype(np.float32)
        curvedness[w_ok] = C_val.astype(np.float32)

    # 3) Multi-scale 3D Local Relative Elevation: Z_smooth - Z (positive = protruding closer to camera)
    elev_maps = []
    for frac in (0.05, 0.15, 0.30):
        sig = max(3.0, frac * min_dim)
        z_sm = _masked_gaussian_blur(z_norm, valid_f, sigma=sig)
        elev = np.where(valid, z_sm - z_norm, 0.0).astype(np.float32)
        elev_maps.append(elev)

    # 4) View-Normal Incidence Angle: dot(n, -v_ray) in [0, 1]
    ray_norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    v_ray = xyz / np.maximum(ray_norm, 1e-8)
    view_inc = np.clip(np.einsum("...i,...i->...", normals, -v_ray), 0.0, 1.0).astype(np.float32)
    view_inc = np.where(usable, view_inc, 0.0).astype(np.float32)

    raw_geo9 = np.stack(
        [
            v1_map,
            v4_map,
            sc_map,
            shape_index,
            curvedness,
            elev_maps[0],
            elev_maps[1],
            elev_maps[2],
            view_inc,
        ],
        axis=-1,
    ).astype(np.float32)
    return xyz_norm, raw_geo9


def fit_geo9_norm_params(raw_geo9_train: np.ndarray) -> dict[str, float]:
    """Compute strictly train-only quantile scaling parameters for raw_geo9 (shape [..., 9])."""
    flat = raw_geo9_train.reshape(-1, 9)
    return {
        "log_v1_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 0], 0.0) * 1000.0), 0.99)),
        "log_v4_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 1], 0.0) * 200.0), 0.99)),
        "signed_curv_abs_q99": float(np.quantile(np.abs(flat[:, 2]), 0.99)),
        "log_curvedness_q99": float(np.quantile(np.log1p(np.maximum(flat[:, 4], 0.0)), 0.99)),
        "elev_s05_abs_q99": float(np.quantile(np.abs(flat[:, 5]), 0.99)),
        "elev_s15_abs_q99": float(np.quantile(np.abs(flat[:, 6]), 0.99)),
        "elev_s30_abs_q99": float(np.quantile(np.abs(flat[:, 7]), 0.99)),
    }


def apply_geo9_norm(raw_geo9: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Scale raw_geo9 (..., 9) into normalized float32 (..., 9) using train-only params."""
    out = np.empty_like(raw_geo9, dtype=np.float32)
    out[..., 0] = np.clip(np.log1p(np.maximum(raw_geo9[..., 0], 0.0) * 1000.0) / max(params["log_v1_q99"], 1e-6), 0.0, 1.0)
    out[..., 1] = np.clip(np.log1p(np.maximum(raw_geo9[..., 1], 0.0) * 200.0) / max(params["log_v4_q99"], 1e-6), 0.0, 1.0)
    out[..., 2] = np.clip(raw_geo9[..., 2] / max(params["signed_curv_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 3] = np.clip(raw_geo9[..., 3], -1.0, 1.0)  # Shape Index already in [-1, 1]
    out[..., 4] = np.clip(np.log1p(np.maximum(raw_geo9[..., 4], 0.0)) / max(params["log_curvedness_q99"], 1e-6), 0.0, 1.0)
    out[..., 5] = np.clip(raw_geo9[..., 5] / max(params["elev_s05_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 6] = np.clip(raw_geo9[..., 6] / max(params["elev_s15_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 7] = np.clip(raw_geo9[..., 7] / max(params["elev_s30_abs_q99"], 1e-6), -1.0, 1.0)
    out[..., 8] = np.clip(raw_geo9[..., 8], 0.0, 1.0)  # View incidence already in [0, 1]
    return out


def _unit_test_synthetic_shapes() -> None:
    """Verify Shape Index sign & values on synthetic convex hemisphere (+1.0) and convex cylinder (+0.5)."""
    h, w = 128, 128
    yy, xx = np.mgrid[-1:1:128j, -1:1:128j].astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    # 1) Convex hemisphere protruding toward camera (z = 3 - sqrt(2.25 - x^2 - y^2))
    r2 = 2.25
    z_sph = 3.0 - np.sqrt(np.maximum(r2 - xx * xx - yy * yy, 0.01))
    xyz_sph = np.stack([xx, yy, z_sph], axis=-1)
    n_sph = np.stack([xx, yy, -(z_sph - 3.0) * -1.0], axis=-1)  # Wait: outward toward camera has z < 0!
    n_sph = np.stack([xx, yy, -np.sqrt(np.maximum(r2 - xx * xx - yy * yy, 0.01))], axis=-1)
    n_sph /= np.linalg.norm(n_sph, axis=-1, keepdims=True)
    _, g_sph = compute_geo9_maps(xyz_sph, n_sph, valid, valid)
    si_sph = float(g_sph[64, 64, 3])
    el_sph = float(g_sph[64, 64, 6])

    # 2) Convex horizontal cylinder ridge along y (z = 3 - sqrt(2.25 - x^2))
    z_cyl = 3.0 - np.sqrt(np.maximum(r2 - xx * xx, 0.01))
    xyz_cyl = np.stack([xx, yy, z_cyl], axis=-1)
    n_cyl = np.stack([xx, np.zeros_like(yy), -np.sqrt(np.maximum(r2 - xx * xx, 0.01))], axis=-1)
    n_cyl /= np.linalg.norm(n_cyl, axis=-1, keepdims=True)
    _, g_cyl = compute_geo9_maps(xyz_cyl, n_cyl, valid, valid)
    si_cyl = float(g_cyl[64, 64, 3])

    print(
        f"[Unit Test] Convex Sphere peak ShapeIndex={si_sph:.3f} (expect ~+0.95..1.0), elev_s15={el_sph:.4f} (>0) | "
        f"Convex Cylinder ridge ShapeIndex={si_cyl:.3f} (expect ~+0.48..0.52)",
        flush=True,
    )
    assert si_sph > 0.85, f"Sphere Shape Index wrong: {si_sph}"
    assert 0.38 < si_cyl < 0.62, f"Cylinder Shape Index wrong: {si_cyl}"
    assert el_sph > 0.0, f"Sphere elevation sign wrong: {el_sph}"


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _unit_test_synthetic_shapes()

    # =========================================================================
    # 1) Build Kvasir 1,000-image raw15 fixed1024 + raw15 pool16k (with pixel_xy)
    # =========================================================================
    with np.load(BASELINE_NPZ) as base:
        sample_ids = base["sample_ids"].astype(str)
        splits = base["split"].astype(str)
        base_points = np.asarray(base["points"], dtype=np.float32)
        base_normals = np.asarray(base["normals"], dtype=np.float32)
        base_labels = np.asarray(base["point_labels"], dtype=np.uint8)
        base_pixel_xy = np.asarray(base["pixel_xy"], dtype=np.int32)

    n_imgs, n_pts, _ = base_points.shape
    fixed_raw9 = np.zeros((n_imgs, n_pts, 9), dtype=np.float32)
    pool_pts = np.zeros((n_imgs, POOL_SIZE, 3), dtype=np.float16)
    pool_nrm = np.zeros((n_imgs, POOL_SIZE, 3), dtype=np.float16)
    pool_raw9 = np.zeros((n_imgs, POOL_SIZE, 9), dtype=np.float16)
    pool_lbl = np.zeros((n_imgs, POOL_SIZE), dtype=np.uint8)
    pool_px = np.zeros((n_imgs, POOL_SIZE, 2), dtype=np.int16)

    rng = np.random.default_rng(2026)
    print(f"Building Kvasir geo15 fixed1024 & 16,384-pt pool for {n_imgs} images...", flush=True)
    for i, sid in enumerate(sample_ids):
        img_path, mask_path = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        if mask.shape[:2] != (h, w):
            mask = np.asarray(Image.fromarray(mask).resize((w, h), resample=Image.NEAREST), dtype=np.uint8)
        bin_mask = (mask >= 128).astype(np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, DARK_THRESH, DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < n_pts:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, FOV_DEG, valid)
        xyz_norm, raw9_map = compute_geo9_maps(xyz, normals, valid, usable)

        # Canonical 1024 points (1-to-1 aligned with baseline!)
        px = base_pixel_xy[i, :, 0]
        py = base_pixel_xy[i, :, 1]
        if i < 5:
            diff_nrm = float(np.max(np.abs(normals[py, px] - base_normals[i])))
            if diff_nrm > 1e-5:
                raise RuntimeError(f"Normal alignment mismatch on {sid}: {diff_nrm}")
        fixed_raw9[i] = raw9_map[py, px]

        # Dense 16,384-pt pool from valid FOV (with pixel_xy for jittered 2D grid resampling)
        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        sel = rng.choice(len(vflat), size=POOL_SIZE, replace=len(vflat) < POOL_SIZE)
        chosen = vflat[sel]
        pool_pts[i] = xyz_norm.reshape(-1, 3)[chosen].astype(np.float16)
        pool_nrm[i] = normals.reshape(-1, 3)[chosen].astype(np.float16)
        pool_raw9[i] = raw9_map.reshape(-1, 9)[chosen].astype(np.float16)
        pool_lbl[i] = bin_mask.reshape(-1)[chosen]
        pool_px[i, :, 0] = xx.reshape(-1)[chosen].astype(np.int16)
        pool_px[i, :, 1] = yy.reshape(-1)[chosen].astype(np.int16)

        if (i + 1) % 200 == 0:
            print(f"  Kvasir processed {i+1}/{n_imgs} ({time.perf_counter()-started:.1f}s)", flush=True)

    # Save raw15 fixed1024 and raw15 cv pool (for leak-free 5-fold CV later!)
    np.savez_compressed(
        OUT_DIR / "kvasir_raw15_fixed1024.npz",
        sample_ids=sample_ids,
        split=splits,
        points=base_points,
        normals=base_normals,
        raw_geo9=fixed_raw9,
        point_labels=base_labels,
        pixel_xy=base_pixel_xy,
    )
    np.savez_compressed(
        OUT_DIR / "kvasir_raw15_cv_pool16k.npz",
        sample_ids=sample_ids,
        split=splits,
        points=pool_pts,
        normals=pool_nrm,
        raw_geo9=pool_raw9,
        point_labels=pool_lbl,
        pixel_xy=pool_px,
    )

    # Build fixed-split (800 train / 200 val) train-only scaled datasets
    train_mask = splits == "train"
    norm_params = fit_geo9_norm_params(fixed_raw9[train_mask])
    scaled_fixed9 = apply_geo9_norm(fixed_raw9, norm_params)
    fixed_feats15 = np.concatenate([base_points, base_normals, scaled_fixed9], axis=-1).astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "kvasir_geo15_fixed_split.npz",
        sample_ids=sample_ids,
        split=splits,
        features_e=fixed_feats15,
        point_labels=base_labels,
        pixel_xy=base_pixel_xy,
    )

    # Train-only scaled 16k pool for fixed-split screening
    tr_idx = np.flatnonzero(train_mask)
    tr_scaled9 = apply_geo9_norm(pool_raw9[tr_idx].astype(np.float32), norm_params)
    tr_pool15 = np.concatenate(
        [pool_pts[tr_idx].astype(np.float32), pool_nrm[tr_idx].astype(np.float32), tr_scaled9], axis=-1
    ).astype(np.float16)
    np.savez_compressed(
        OUT_DIR / "kvasir_geo15_fixed_pool16k.npz",
        train_sample_ids=sample_ids[tr_idx],
        train_pool_features=tr_pool15,
        train_pool_labels=pool_lbl[tr_idx],
        train_pool_pixel_xy=pool_px[tr_idx],
    )

    # Feature separation diagnostics on 800 train images (polyp vs background mean & Cohen's d)
    ch_names = [
        "log_var_r1", "log_var_r4", "signed_curv",
        "shape_index", "log_curvedness",
        "elev_s05", "elev_s15", "elev_s30", "view_incidence",
    ]
    tr_g = scaled_fixed9[train_mask].reshape(-1, 9)
    tr_y = base_labels[train_mask].reshape(-1)
    sep_stats = {}
    print("\n=== Kvasir Train (800 imgs) Polyp vs Background 3D Feature Separation ===", flush=True)
    for ci, cname in enumerate(ch_names):
        p_vals = tr_g[tr_y == 1, ci]
        b_vals = tr_g[tr_y == 0, ci]
        mp, mb = float(p_vals.mean()), float(b_vals.mean())
        sp = float(np.sqrt(0.5 * (p_vals.var() + b_vals.var()))) + 1e-8
        cohen_d = (mp - mb) / sp
        sep_stats[cname] = {
            "polyp_mean": round(mp, 4),
            "bg_mean": round(mb, 4),
            "cohen_d": round(cohen_d, 4),
        }
        print(f"  ch {ci+6:2d} {cname:16s}: polyp={mp:+.4f} vs bg={mb:+.4f} | Cohen's d = {cohen_d:+.3f}", flush=True)

    # =========================================================================
    # 2) Build External CVC-ClinicDB (612 images) raw15 test set
    # =========================================================================
    print("\nBuilding CVC-ClinicDB (612 images) raw15 test set...", flush=True)
    with np.load(CVC_NEW_NPZ) as cz:
        cvc_ids = cz["sample_ids"].astype(str)
        cvc_pts = np.asarray(cz["points"], dtype=np.float32)
        cvc_nrm = np.asarray(cz["normals"], dtype=np.float32)
        cvc_lbl = np.asarray(cz["point_labels"], dtype=np.uint8)
        cvc_px = np.asarray(cz["pixel_xy"], dtype=np.int32)

    cvc_raw9 = np.zeros((len(cvc_ids), 1024, 9), dtype=np.float32)
    for i, sid in enumerate(cvc_ids):
        img_path = CVC_IMG_DIR / f"{sid}.png"
        depth_path = CVC_DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, DARK_THRESH, DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, FOV_DEG, valid)
        _, raw9_map = compute_geo9_maps(xyz, normals, valid, usable)
        cvc_raw9[i] = raw9_map[cvc_px[i, :, 1], cvc_px[i, :, 0]]
        if (i + 1) % 200 == 0:
            print(f"  CVC processed {i+1}/{len(cvc_ids)} ({time.perf_counter()-started:.1f}s)", flush=True)

    np.savez_compressed(
        OUT_DIR / "cvc_raw15_test.npz",
        sample_ids=cvc_ids,
        points=cvc_pts,
        normals=cvc_nrm,
        raw_geo9=cvc_raw9,
        point_labels=cvc_lbl,
        pixel_xy=cvc_px,
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "channels": ["X", "Y", "Z", "nx", "ny", "nz"] + ch_names,
        "fixed_split_train_only_norm_params": norm_params,
        "train_feature_separation": sep_stats,
    }
    (OUT_DIR / "geo15_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll geo15 datasets built cleanly in {manifest['elapsed_seconds']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
