#!/usr/bin/env python3
"""Phase 4A Prep (Option 1): 2nd-generation pure-3D geometric features (geo18) + Cohen's d diagnostic.

Motivated directly by Phase 3.5 geo15 feature separation diagnostics:
  - elev_s05 (d=0.59) -> elev_s15 (d=0.90) -> elev_s30 (d=1.01) increased monotonically with scale
  - shape_index (d=0.83) strongly separated polyp domes from colonic folds
  - view_incidence (d=-0.023) showed near-zero discriminative power

Changes from geo15 -> geo18 (18ch total, all ch 6..17 are rotation/flip invariants):
  - DROPPED: view_incidence (ch 14 in geo15)
  - KEPT   : XYZ (0..2), normals (3..5), log_var_r1 (6), log_var_r4 (7), signed_curv (8),
             shape_index (9), log_curvedness (10), elev_s05 (11), elev_s15 (12), elev_s30 (13)
  - ADDED  :
      ch 14: elev_s45       — ultra-wide local relative elevation (sigma = 45% min(H,W))
      ch 15: iso_dome_s15   — 8-direction minimum radial protrusion at r = 12% min(H,W)
                              (positive ONLY for 360-deg protruding domes, suppresses linear folds!)
      ch 16: pca_planarity  — local 3D covariance planarity (l2 - l3) / l1 (Weinmann et al. 2015)
      ch 17: pca_surf_var   — local 3D surface variation l3 / (l1 + l2 + l3) (Weinmann et al. 2015)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15


def compute_extra4_maps(
    xyz: np.ndarray,
    valid: np.ndarray,
    sample_py: np.ndarray | None = None,
    sample_px: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (elev_s45, iso_dome_s15, pca_planarity, pca_surf_var).

    If sample_py/sample_px are provided (1D int arrays of length N), returns 1D arrays
    of length N evaluated exactly at those pixels (avoids eigvalsh on ~1M unsampled pixels).
    Otherwise returns dense (H, W) float32 maps.
    """
    h, w, _ = xyz.shape
    z_map = xyz[..., 2].astype(np.float32)
    valid_f = valid.astype(np.float32)
    min_dim = float(min(h, w))

    # 1) Ultra-wide relative elevation (sigma = 45% of min(H, W))
    #    Downsample 4x for ultra-wide blur (sigma ~ 200-500px -> virtually identical & 16x faster)
    scale_ds = 4 if min_dim >= 256 else 1
    if scale_ds > 1:
        dh, dw = max(16, h // scale_ds), max(16, w // scale_ds)
        z_ds = cv2.resize(z_map * valid_f, (dw, dh), interpolation=cv2.INTER_AREA)
        v_ds = cv2.resize(valid_f, (dw, dh), interpolation=cv2.INTER_AREA)
        sig_ds = max(2.0, (0.45 * min_dim) / scale_ds)
        num_ds = cv2.GaussianBlur(z_ds, (0, 0), sigmaX=sig_ds, sigmaY=sig_ds, borderType=cv2.BORDER_REPLICATE)
        den_ds = cv2.GaussianBlur(v_ds, (0, 0), sigmaX=sig_ds, sigmaY=sig_ds, borderType=cv2.BORDER_REPLICATE)
        z_s45_ds = num_ds / np.maximum(den_ds, 1e-6)
        z_s45 = cv2.resize(z_s45_ds, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        z_s45 = g15._masked_gaussian_blur(z_map, valid_f, max(5.0, 0.45 * min_dim))
    elev_s45 = np.where(valid, z_s45 - z_map, 0.0).astype(np.float32)

    # 2) 8-direction isotropic dome protrusion at r = 12% of min(H, W)
    #    For a linear ridge/fold, depth stays shallow along the ridge axis (min diff ~ 0);
    #    for a domed polyp, depth is deeper in ALL 8 surrounding directions (min diff > 0).
    rad = max(4, int(round(0.12 * min_dim)))
    rad_d = max(3, int(round(rad / np.sqrt(2.0))))
    offsets = [
        (-rad, 0), (rad, 0), (0, -rad), (0, rad),
        (-rad_d, -rad_d), (-rad_d, rad_d), (rad_d, -rad_d), (rad_d, rad_d),
    ]
    z_pad = np.pad(z_map, ((rad, rad), (rad, rad)), mode="edge")
    v_pad = np.pad(valid, ((rad, rad), (rad, rad)), mode="constant", constant_values=False)

    # Collect per-direction protrusion (z_neighbor - z_center); replace invalid with +inf so sort puts them at end
    dir_diffs = []
    valid_cnt = np.zeros((h, w), dtype=np.int32)
    for dy, dx in offsets:
        zn = z_pad[rad + dy:rad + dy + h, rad + dx:rad + dx + w]
        vn = v_pad[rad + dy:rad + dy + h, rad + dx:rad + dx + w]
        ok = valid & vn
        valid_cnt += ok.astype(np.int32)
        diff = np.where(ok, zn - z_map, np.float32(np.inf)).astype(np.float32)
        dir_diffs.append(diff)
    stack = np.sort(np.stack(dir_diffs, axis=0), axis=0)  # (8, H, W), ascending
    # Pick 25th-percentile order statistic among valid directions (robust to 1 noisy neighbor while rejecting linear ridges)
    k_idx = np.clip((valid_cnt - 1) // 4, 0, 7)
    iso_dome = np.take_along_axis(stack, k_idx[None, :, :], axis=0)[0]
    iso_dome = np.where(valid & (valid_cnt >= 3) & np.isfinite(iso_dome), iso_dome, 0.0).astype(np.float32)

    # 3) Local 3D PCA covariance eigenvalue features (Weinmann et al., ISPRS 2015)
    sig_pca = max(2.0, 0.03 * min_dim)
    x = xyz[..., 0].astype(np.float32)
    y = xyz[..., 1].astype(np.float32)
    z = z_map

    mx = g15._masked_gaussian_blur(x, valid_f, sig_pca)
    my = g15._masked_gaussian_blur(y, valid_f, sig_pca)
    mz = g15._masked_gaussian_blur(z, valid_f, sig_pca)

    cxx = g15._masked_gaussian_blur(x * x, valid_f, sig_pca) - mx * mx
    cyy = g15._masked_gaussian_blur(y * y, valid_f, sig_pca) - my * my
    czz = g15._masked_gaussian_blur(z * z, valid_f, sig_pca) - mz * mz
    cxy = g15._masked_gaussian_blur(x * y, valid_f, sig_pca) - mx * my
    cxz = g15._masked_gaussian_blur(x * z, valid_f, sig_pca) - mx * mz
    cyz = g15._masked_gaussian_blur(y * z, valid_f, sig_pca) - my * mz

    if sample_py is not None and sample_px is not None:
        n_pts = len(sample_py)
        cov = np.zeros((n_pts, 3, 3), dtype=np.float32)
        cov[:, 0, 0] = cxx[sample_py, sample_px]
        cov[:, 1, 1] = cyy[sample_py, sample_px]
        cov[:, 2, 2] = czz[sample_py, sample_px]
        cov[:, 0, 1] = cov[:, 1, 0] = cxy[sample_py, sample_px]
        cov[:, 0, 2] = cov[:, 2, 0] = cxz[sample_py, sample_px]
        cov[:, 1, 2] = cov[:, 2, 1] = cyz[sample_py, sample_px]
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        l3, l2, l1 = eigvals[:, 0], eigvals[:, 1], eigvals[:, 2]
        plan = np.clip((l2 - l3) / np.maximum(l1, 1e-8), 0.0, 1.0).astype(np.float32)
        svar = np.clip((l3 / np.maximum(l1 + l2 + l3, 1e-8)) * 3.0, 0.0, 1.0).astype(np.float32)
        return elev_s45[sample_py, sample_px], iso_dome[sample_py, sample_px], plan, svar

    # Dense path: compute symmetric 3x3 eigenvalues on valid pixels
    v_idx = np.flatnonzero(valid.reshape(-1))
    cov = np.zeros((len(v_idx), 3, 3), dtype=np.float32)
    cov[:, 0, 0] = cxx.reshape(-1)[v_idx]
    cov[:, 1, 1] = cyy.reshape(-1)[v_idx]
    cov[:, 2, 2] = czz.reshape(-1)[v_idx]
    cov[:, 0, 1] = cov[:, 1, 0] = cxy.reshape(-1)[v_idx]
    cov[:, 0, 2] = cov[:, 2, 0] = cxz.reshape(-1)[v_idx]
    cov[:, 1, 2] = cov[:, 2, 1] = cyz.reshape(-1)[v_idx]

    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    l3, l2, l1 = eigvals[:, 0], eigvals[:, 1], eigvals[:, 2]
    planarity_v = (l2 - l3) / np.maximum(l1, 1e-8)
    surf_var_v = l3 / np.maximum(l1 + l2 + l3, 1e-8)

    pca_planarity = np.zeros(h * w, dtype=np.float32)
    pca_surf_var = np.zeros(h * w, dtype=np.float32)
    pca_planarity[v_idx] = np.clip(planarity_v, 0.0, 1.0)
    pca_surf_var[v_idx] = np.clip(surf_var_v * 3.0, 0.0, 1.0)
    return (
        elev_s45,
        iso_dome,
        pca_planarity.reshape(h, w),
        pca_surf_var.reshape(h, w),
    )


def run_diagnostic_sample(limit: int = 200) -> None:
    """Fast CPU-only Cohen's d check on Kvasir train subset to validate geo18 feature signal."""
    base_npz = V2_ROOT / "datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz"
    with np.load(base_npz) as z:
        sids = z["sample_ids"].astype(str)
        splits = z["split"].astype(str)
        px_all = z["pixel_xy"].astype(np.int32)
        labels_all = z["point_labels"].astype(np.uint8)

    train_idx = np.flatnonzero(splits == "train")[:limit]
    vals = {k: [] for k in ("elev_s45", "iso_dome_s15", "pca_planarity", "pca_surf_var")}
    lbls = []
    t0 = time.perf_counter()

    for idx in train_idx:
        sid = str(sids[idx])
        img_path, _ = v2.find_image_and_mask(sid)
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
        xyz, _, _, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        px = px_all[idx, :, 0]
        py = px_all[idx, :, 1]
        e45, dome, plan, svar = compute_extra4_maps(xyz, valid, sample_py=py, sample_px=px)
        vals["elev_s45"].append(e45)
        vals["iso_dome_s15"].append(dome)
        vals["pca_planarity"].append(plan)
        vals["pca_surf_var"].append(svar)
        lbls.append(labels_all[idx])

    y = np.concatenate(lbls) == 1
    report = {"sample_train_images": int(len(train_idx)), "elapsed_sec": round(time.perf_counter() - t0, 2), "features": {}}
    for k, arr_list in vals.items():
        a = np.concatenate(arr_list).astype(np.float64)
        p_m, p_s = float(a[y].mean()), float(a[y].std())
        b_m, b_s = float(a[~y].mean()), float(a[~y].std())
        pooled_s = np.sqrt(0.5 * (p_s ** 2 + b_s ** 2))
        d = (p_m - b_m) / max(pooled_s, 1e-8)
        report["features"][k] = {
            "polyp_mean": round(p_m, 4),
            "bg_mean": round(b_m, 4),
            "cohen_d": round(float(d), 4),
            "abs_q99": round(float(np.quantile(np.abs(a), 0.99)), 4),
        }
    (P4_ROOT / "geo18_feature_diagnostic.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_diagnostic_sample(limit=200)
