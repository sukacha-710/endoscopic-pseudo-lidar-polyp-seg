#!/usr/bin/env python3
"""Phase 4 Prep (Option 5): Run Depth Anything V1 on ETIS (196 images) & build raw15 external test NPZ.

Uses the exact same Depth Anything V1 model (LiheYoung/depth_anything_vitl14) and preprocessing
as Kvasir-SEG and CVC-ClinicDB so zero-shot external evaluation is 100% consistent.
Designed to run once a GPU is free (~1-2 min on A100).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
DEPTH_ANYTHING_DIR = WORKSPACE / "program/2D_method/polyp_DAM/Depth-Anything"

ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_MASK_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/masks"
ETIS_DEPTH_OUT = P4_ROOT / "etis_depth_v1_npy"
ETIS_OUT_DIR = P4_ROOT / "datasets"

DEPTH_MODEL_ID = "LiheYoung/depth_anything_vitl14"
DEPTH_MODEL_REVISION = "973948530e4e4f4afd6d1913f670d9f96071dcaa"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_for_depth(image_rgb_float01: np.ndarray) -> np.ndarray:
    h, w = image_rgb_float01.shape[:2]
    scale = max(518.0 / h, 518.0 / w)
    rh = max(518, int(np.round(scale * h / 14.0) * 14))
    rw = max(518, int(np.round(scale * w / 14.0) * 14))
    img = cv2.resize(image_rgb_float01, (rw, rh), interpolation=cv2.INTER_CUBIC)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return ((img - mean) / std).transpose(2, 0, 1).astype(np.float32)


def load_depth_model(device: torch.device):
    sys.path.insert(0, str(DEPTH_ANYTHING_DIR))
    mod = importlib.import_module("depth_anything.dpt")
    prev = Path.cwd()
    try:
        os.chdir(DEPTH_ANYTHING_DIR)
        model = mod.DepthAnything.from_pretrained(
            DEPTH_MODEL_ID,
            revision=DEPTH_MODEL_REVISION,
            local_files_only=True,
        ).to(device).eval()
    finally:
        os.chdir(prev)
    return model


def infer_etis_depths(device: torch.device) -> list[Path]:
    ETIS_DEPTH_OUT.mkdir(parents=True, exist_ok=True)
    img_paths = sorted(
        [p for p in ETIS_IMG_DIR.iterdir() if p.is_file()],
        key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.stem),
    )
    missing = [p for p in img_paths if not (ETIS_DEPTH_OUT / f"{p.stem}_depth.npy").is_file()]
    if not missing:
        print(f"All {len(img_paths)} ETIS depth maps already exist in {ETIS_DEPTH_OUT}.")
        return img_paths

    print(f"Running Depth Anything V1 on {len(missing)}/{len(img_paths)} ETIS images using {device}...")
    model = load_depth_model(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, img_path in enumerate(missing, 1):
            rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            h, w = rgb.shape[:2]
            inp = torch.from_numpy(resize_for_depth(rgb)).unsqueeze(0).to(device)
            pred = model(inp)
            depth = F.interpolate(pred[None], (h, w), mode="bilinear", align_corners=False)[0, 0]
            np.save(ETIS_DEPTH_OUT / f"{img_path.stem}_depth.npy", depth.cpu().numpy().astype(np.float32))
            if idx % 50 == 0 or idx == len(missing):
                print(f"  Depth inferred {idx}/{len(missing)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return img_paths


def build_etis_raw15(img_paths: list[Path]) -> None:
    ETIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_map = {p.stem: p for p in ETIS_MASK_DIR.iterdir() if p.is_file()}

    n_imgs = len(img_paths)
    n_pts = 1024
    sample_ids = []
    points_all = np.zeros((n_imgs, n_pts, 3), dtype=np.float32)
    normals_all = np.zeros((n_imgs, n_pts, 3), dtype=np.float32)
    raw9_all = np.zeros((n_imgs, n_pts, 9), dtype=np.float32)
    labels_all = np.zeros((n_imgs, n_pts), dtype=np.uint8)
    px_all = np.zeros((n_imgs, n_pts, 2), dtype=np.int32)
    border_pcts = []

    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for i, img_path in enumerate(img_paths):
        sid = img_path.stem
        sample_ids.append(sid)
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_map[sid]).convert("L"), dtype=np.uint8) > 127
        raw_disp = np.load(ETIS_DEPTH_OUT / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        if mask.shape[:2] != (h, w):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < n_pts:
            valid = base_valid
        border_pcts.append(float(bmask.mean()))

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        xyz_norm, raw9_maps = g15.compute_geo9_maps(xyz, normals, valid, usable)  # (H, W, 3), (H, W, 9)

        vflat = np.flatnonzero(valid.reshape(-1))
        sel = rng.choice(vflat, size=n_pts, replace=len(vflat) < n_pts)
        py = sel // w
        px = sel % w

        points_all[i] = xyz_norm[py, px]
        normals_all[i] = normals[py, px]
        raw9_all[i] = raw9_maps[py, px]
        labels_all[i] = mask[py, px].astype(np.uint8)
        px_all[i] = np.stack([px, py], axis=-1).astype(np.int32)

        if (i + 1) % 50 == 0 or (i + 1) == n_imgs:
            print(f"  Built ETIS raw15 {i + 1}/{n_imgs} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_npz = ETIS_OUT_DIR / "etis_raw15_test.npz"
    np.savez_compressed(
        out_npz,
        sample_ids=np.array(sample_ids),
        points=points_all,
        normals=normals_all,
        raw_geo9=raw9_all,
        point_labels=labels_all,
        pixel_xy=px_all,
    )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "ETIS",
        "num_images": n_imgs,
        "depth_model": f"{DEPTH_MODEL_ID}@{DEPTH_MODEL_REVISION}",
        "output_npz": str(out_npz),
        "sha256": sha256_file(out_npz),
        "mean_border_removed_pct": round(100 * float(np.mean(border_pcts)), 2),
        "label_counts_bg_polyp": [int((labels_all == 0).sum()), int((labels_all == 1).sum())],
        "polyp_point_fraction_pct": round(100 * float((labels_all == 1).mean()), 2),
    }
    (ETIS_OUT_DIR / "etis_raw15_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_paths = infer_etis_depths(device)
    build_etis_raw15(img_paths)


if __name__ == "__main__":
    main()
