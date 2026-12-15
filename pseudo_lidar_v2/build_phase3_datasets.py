#!/usr/bin/env python3
"""Build Phase 3 datasets:
1) Kvasir-SEG 1000-image leak-free CV raw-12ch fixed1024 + 16384-pt resampling pool (R=2.5, FOV=90, BorderFix)
   - Stores UN-NORMALIZED raw (var_r1, var_r4, signed_curv) so each CV fold fits its own train-only q99!
2) CVC-ClinicDB 612-image external test sets:
   - cvc_old_E_test.npz (Old raw disparity + FOV 60 + normals, 1024 pts)
   - cvc_R2p5_fov90_raw12_test.npz (New inverse depth R=2.5 + square FOV 90 + BorderFix + normals + raw 3ch curv, 1024 pts)
"""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
OUT_DATASETS = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets"
BASE_KVASIR_NPZ = OUT_DATASETS / "kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz"

CVC_IMG_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/CVC-ClinicDB/img"
CVC_ANN_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/CVC-ClinicDB/ann"
CVC_DEPTH_DIR = WORKSPACE_ROOT / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"


def decode_cvc_mask(ann_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Exact copy of audited annotation_mask decoder from test_pointnet2_cvc_clinicdb.py."""
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    width, height = image_size
    if ann["size"] != {"height": height, "width": width}:
        raise ValueError(f"Annotation size mismatch: {ann_path}")
    mask = Image.new("L", image_size, 0)
    for obj in ann["objects"]:
        if obj.get("classTitle") != "polyp":
            raise ValueError(f"Unexpected class in {ann_path}: {obj.get('classTitle')!r}")
        encoded = base64.b64decode(obj["bitmap"]["data"], validate=True)
        bitmap = Image.open(io.BytesIO(zlib.decompress(encoded))).convert("L")
        x, y = obj["bitmap"]["origin"]
        mask.paste(bitmap, (x, y), bitmap)
    return np.asarray(mask, dtype=np.uint8) > 0


def build_kvasir_cv_raw12() -> None:
    started = time.perf_counter()
    with np.load(BASE_KVASIR_NPZ) as base:
        sample_ids = base["sample_ids"].astype(str)
        base_points = np.asarray(base["points"], dtype=np.float32)
        base_normals = np.asarray(base["normals"], dtype=np.float32)
        base_labels = np.asarray(base["point_labels"], dtype=np.uint8)
        base_px = np.asarray(base["pixel_xy"], dtype=np.int32)

    n_imgs = len(sample_ids)
    pool_size = 16384
    fixed_raw3 = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    pool_feats = np.zeros((n_imgs, pool_size, 12), dtype=np.float16)
    pool_labels = np.zeros((n_imgs, pool_size), dtype=np.uint8)
    rng = np.random.default_rng(12345)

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
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)
        v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)

        # Extract exact fixed-1024 raw3 aligned with baseline pixel_xy
        px, py = base_px[i, :, 0], base_px[i, :, 1]
        fixed_raw3[i, :, 0] = v1_map[py, px]
        fixed_raw3[i, :, 1] = v4_map[py, px]
        fixed_raw3[i, :, 2] = sc_map[py, px]

        # Extract 16384-pt pool (store log1p-transformed var1/var4 in float16 to avoid float16 underflow, raw signed_curv)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        lbl_valid = mask.reshape(-1)[vflat].astype(np.uint8)
        sel = rng.choice(len(pts_norm), size=pool_size, replace=len(pts_norm) < pool_size)
        ps = pts_norm[sel]
        ns = nrm_valid[sel]
        lv1 = np.log1p(v1_map.reshape(-1)[vflat][sel] * 1000.0)
        lv4 = np.log1p(v4_map.reshape(-1)[vflat][sel] * 200.0)
        sc = sc_map.reshape(-1)[vflat][sel]
        pool_feats[i] = np.concatenate([ps, ns, ps, lv1[:, None], lv4[:, None], sc[:, None]], axis=-1).astype(np.float16)
        pool_labels[i] = lbl_valid[sel]

        if (i + 1) % 200 == 0:
            print(f"[Kvasir CV raw12] {i + 1}/{n_imgs} ({time.perf_counter() - started:.1f}s)", flush=True)

    # Also store log1p-transformed var1/var4 for fixed1024 so scaling is just dividing by train-fold q99
    fixed_log_raw3 = np.stack([
        np.log1p(fixed_raw3[:, :, 0] * 1000.0),
        np.log1p(fixed_raw3[:, :, 1] * 200.0),
        fixed_raw3[:, :, 2],
    ], axis=-1).astype(np.float32)

    fixed_path = OUT_DATASETS / "cv_kvasir_R2p5_fov90_raw12_fixed1024.npz"
    np.savez_compressed(
        fixed_path,
        sample_ids=sample_ids,
        points=base_points,
        normals=base_normals,
        raw_geo3=fixed_log_raw3,
        point_labels=base_labels,
        pixel_xy=base_px,
    )
    pool_path = OUT_DATASETS / "cv_kvasir_R2p5_fov90_raw12_pool.npz"
    np.savez_compressed(
        pool_path,
        sample_ids=sample_ids,
        pool_features=pool_feats,
        pool_labels=pool_labels,
    )
    print(f"Saved Kvasir CV raw12 datasets in {time.perf_counter() - started:.1f}s", flush=True)


def build_cvc_external_datasets() -> None:
    started = time.perf_counter()
    img_paths = sorted(CVC_IMG_DIR.glob("*.png"), key=lambda p: int(p.stem))
    n_imgs = len(img_paths)
    if n_imgs != 612:
        raise ValueError(f"Expected 612 CVC images, got {n_imgs}")

    sample_ids = np.array([p.stem for p in img_paths])
    old_pts = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    old_nrm = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    old_lbl = np.zeros((n_imgs, 1024), dtype=np.uint8)
    old_px = np.zeros((n_imgs, 1024, 2), dtype=np.int32)

    new_pts = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    new_nrm = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    new_raw3 = np.zeros((n_imgs, 1024, 3), dtype=np.float32)
    new_lbl = np.zeros((n_imgs, 1024), dtype=np.uint8)
    new_px = np.zeros((n_imgs, 1024, 2), dtype=np.int32)

    rng_old = np.random.default_rng(0)
    rng_new = np.random.default_rng(0)
    border_removed_fracs: list[float] = []
    polyp_overlap = 0
    polyp_total = 0
    fallback_count = 0

    for i, img_path in enumerate(img_paths):
        sid = img_path.stem
        ann_path = CVC_ANN_DIR / f"{sid}.png.json"
        depth_path = CVC_DEPTH_DIR / f"{sid}_depth.npy"

        pil_img = Image.open(img_path).convert("RGB")
        w_img, h_img = pil_img.size
        rgb = np.asarray(pil_img, dtype=np.uint8)
        mask = decode_cvc_mask(ann_path, (w_img, h_img))
        raw_disp = np.load(depth_path).astype(np.float32)
        if raw_disp.shape != (h_img, w_img):
            raise ValueError(f"Depth shape {raw_disp.shape} != image shape {(h_img, w_img)} for CVC {sid}")

        yy, xx = np.indices((h_img, w_img), dtype=np.int32)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)

        # 1) Old E conversion (raw disparity, FOV 60, no border fix)
        fx_old = (w_img / 2.0) / np.tan(np.deg2rad(30.0))
        fy_old = (h_img / 2.0) / np.tan(np.deg2rad(30.0))
        x_old = (xx.astype(np.float32) - np.float32(w_img / 2.0)) * raw_disp / np.float32(fx_old)
        y_old = (yy.astype(np.float32) - np.float32(h_img / 2.0)) * raw_disp / np.float32(fy_old)
        xyz_old = np.stack((x_old, y_old, raw_disp), axis=-1)
        # Compute normals on old xyz using same edge gating
        valid_z_old = raw_disp[base_valid]
        q01_o, q99_o = np.quantile(valid_z_old, (0.01, 0.99))
        eth_o = max(float((q99_o - q01_o) * 0.05), 1e-6)
        px_pad = np.pad(xyz_old, ((1, 1), (1, 1), (0, 0)), mode="edge")
        pv_pad = np.pad(base_valid, ((1, 1), (1, 1)), mode="constant")
        c_o = px_pad[1:-1, 1:-1]
        cz_o = c_o[..., 2]
        l_o, r_o = px_pad[1:-1, :-2], px_pad[1:-1, 2:]
        u_o, d_o = px_pad[:-2, 1:-1], px_pad[2:, 1:-1]
        lok = pv_pad[1:-1, :-2] & (np.abs(l_o[..., 2] - cz_o) <= eth_o)
        rok = pv_pad[1:-1, 2:] & (np.abs(r_o[..., 2] - cz_o) <= eth_o)
        uok = pv_pad[:-2, 1:-1] & (np.abs(u_o[..., 2] - cz_o) <= eth_o)
        dok = pv_pad[2:, 1:-1] & (np.abs(d_o[..., 2] - cz_o) <= eth_o)
        tx = np.zeros_like(xyz_old)
        ty = np.zeros_like(xyz_old)
        tx[lok & rok] = r_o[lok & rok] - l_o[lok & rok]
        tx[rok & ~lok] = r_o[rok & ~lok] - c_o[rok & ~lok]
        tx[lok & ~rok] = c_o[lok & ~rok] - l_o[lok & ~rok]
        ty[uok & dok] = d_o[uok & dok] - u_o[uok & dok]
        ty[dok & ~uok] = d_o[dok & ~uok] - c_o[dok & ~uok]
        ty[uok & ~dok] = c_o[uok & ~dok] - u_o[uok & ~dok]
        nrm_old = np.cross(tx, ty)
        len_o = np.linalg.norm(nrm_old, axis=-1)
        us_o = base_valid & (lok | rok) & (uok | dok) & (len_o > 1e-12)
        nrm_old[us_o] /= len_o[us_o, None]
        nrm_old[~us_o] = 0.0
        nrm_old[np.einsum("...i,...i->...", nrm_old, c_o) > 0] *= -1.0

        vflat_o = np.flatnonzero(base_valid.reshape(-1))
        pts_o_norm = v2.normalize_points(xyz_old.reshape(-1, 3)[vflat_o])
        sel_o = rng_old.choice(len(pts_o_norm), size=1024, replace=len(pts_o_norm) < 1024)
        old_pts[i] = pts_o_norm[sel_o]
        old_nrm[i] = nrm_old.reshape(-1, 3)[vflat_o][sel_o]
        old_lbl[i] = mask.reshape(-1)[vflat_o][sel_o].astype(np.uint8)
        old_px[i] = np.stack([xx.reshape(-1)[vflat_o][sel_o], yy.reshape(-1)[vflat_o][sel_o]], axis=-1)

        # 2) New conversion (R=2.5, FOV=90, BorderFix + raw12)
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid_n = base_valid & (~bmask)
        if int(valid_n.sum()) < 1024:
            valid_n = base_valid
            bmask = np.zeros((h_img, w_img), dtype=bool)
            fallback_count += 1
        border_removed_fracs.append(float(bmask.mean()))
        polyp_overlap += int((bmask & mask).sum())
        polyp_total += int(mask.sum())

        z_n = v2.convert_disparity_to_depth(raw_disp, valid_n, 2.5)
        xyz_n, nrm_n, us_n, _ = v2.project_and_compute_normals(z_n, 90.0, valid_n)
        v1_n, v4_n, sc_n = geo12.compute_multiscale_curvature_maps(xyz_n, nrm_n, valid_n, us_n)

        vflat_n = np.flatnonzero(valid_n.reshape(-1))
        pts_n_norm = v2.normalize_points(xyz_n.reshape(-1, 3)[vflat_n])
        sel_n = rng_new.choice(len(pts_n_norm), size=1024, replace=len(pts_n_norm) < 1024)
        new_pts[i] = pts_n_norm[sel_n]
        new_nrm[i] = nrm_n.reshape(-1, 3)[vflat_n][sel_n]
        new_lbl[i] = mask.reshape(-1)[vflat_n][sel_n].astype(np.uint8)
        new_px[i] = np.stack([xx.reshape(-1)[vflat_n][sel_n], yy.reshape(-1)[vflat_n][sel_n]], axis=-1)
        new_raw3[i, :, 0] = np.log1p(v1_n.reshape(-1)[vflat_n][sel_n] * 1000.0)
        new_raw3[i, :, 1] = np.log1p(v4_n.reshape(-1)[vflat_n][sel_n] * 200.0)
        new_raw3[i, :, 2] = sc_n.reshape(-1)[vflat_n][sel_n]

        if (i + 1) % 150 == 0 or (i + 1) == n_imgs:
            print(f"[CVC external] {i + 1}/{n_imgs} ({time.perf_counter() - started:.1f}s)", flush=True)

    old_feats = np.concatenate([old_pts, old_nrm, old_pts], axis=-1).astype(np.float32)
    old_path = OUT_DATASETS / "cvc_old_E_test.npz"
    np.savez_compressed(
        old_path,
        sample_ids=sample_ids,
        points=old_pts,
        normals=old_nrm,
        features_e=old_feats,
        point_labels=old_lbl,
        pixel_xy=old_px,
    )

    new_feats9 = np.concatenate([new_pts, new_nrm, new_pts], axis=-1).astype(np.float32)
    new_path = OUT_DATASETS / "cvc_R2p5_fov90_raw12_test.npz"
    np.savez_compressed(
        new_path,
        sample_ids=sample_ids,
        points=new_pts,
        normals=new_nrm,
        features_e=new_feats9,
        raw_geo3=new_raw3,
        point_labels=new_lbl,
        pixel_xy=new_px,
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cvc_images": n_imgs,
        "old_path": str(old_path),
        "old_sha256": v2.sha256_file(old_path),
        "new_path": str(new_path),
        "new_sha256": v2.sha256_file(new_path),
        "mean_border_removed_pct": round(100.0 * float(np.mean(border_removed_fracs)), 4),
        "polyp_overlap_with_border_pct": round(100.0 * polyp_overlap / max(1, polyp_total), 4),
        "border_fallback_images": fallback_count,
        "old_label_counts_bg_polyp": np.bincount(old_lbl.ravel(), minlength=2).tolist(),
        "new_label_counts_bg_polyp": np.bincount(new_lbl.ravel(), minlength=2).tolist(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (OUT_DATASETS / "cvc_external_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    OUT_DATASETS.mkdir(parents=True, exist_ok=True)
    build_kvasir_cv_raw12()
    build_cvc_external_datasets()


if __name__ == "__main__":
    main()
