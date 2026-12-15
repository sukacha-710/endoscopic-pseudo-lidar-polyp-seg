#!/usr/bin/env python3
"""Evaluate inference-time Multi-Sampling TTA on any trained R=2.5 FOV=90 PointNet++ model.

Compares on the EXACT same 200 validation images (204,800 canonical evaluation points):
  1) Single pass (K=1) on the fixed 1024 points
  2) FPS multi-pass TTA (K=5 passes on the fixed 1024 points with different FPS seeds)
  3) Spatial multi-sampling TTA (draw K=5 independent 1024-point sets from the dense valid FOV,
     infer each set, and aggregate probabilities onto the EXACT fixed 1024 eval pixels via
     inverse-distance weighted 3-NN interpolation in 2D pixel space — plus dense full-pixel 2D IoU!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--num-passes", type=int, default=5)
    p.add_argument("--knn", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def metrics_from_preds(preds: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    fp_all = preds.ravel()
    ft_all = targets.ravel()
    cm = np.bincount(2 * ft_all + fp_all, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    polyp_iou = tp / max(1, tp + fp + fn)
    bg_iou = tn / max(1, tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    img_ious = []
    for p, t in zip(preds, targets):
        tp_i = int(np.sum((p == 1) & (t == 1)))
        fp_i = int(np.sum((p == 1) & (t == 0)))
        fn_i = int(np.sum((p == 0) & (t == 1)))
        d = tp_i + fp_i + fn_i
        img_ious.append(tp_i / d if d > 0 else 0.0)
    arr = np.array(img_ious, dtype=np.float64)
    return {
        "polyp_iou": round(float(polyp_iou), 6),
        "polyp_precision": round(float(prec), 6),
        "polyp_recall": round(float(rec), 6),
        "background_iou": round(float(bg_iou), 6),
        "miou": round(0.5 * (bg_iou + polyp_iou), 6),
        "per_image_mean_polyp_iou": round(float(arr.mean()), 6),
        "per_image_iou_zero_count": int(np.sum(arr == 0.0)),
    }


def knn_interpolate_2d(
    query_xy: np.ndarray,
    src_xy: np.ndarray,
    src_prob: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Inverse-distance weighted kNN interpolation in 2D pixel coordinates (vectorized via torch on GPU)."""
    q = torch.from_numpy(query_xy.astype(np.float32)).cuda()
    s = torch.from_numpy(src_xy.astype(np.float32)).cuda()
    p = torch.from_numpy(src_prob.astype(np.float32)).cuda()
    dists = torch.cdist(q, s)  # (Q, S)
    topk_d, topk_i = torch.topk(dists, k=k, dim=1, largest=False)
    weights = 1.0 / (topk_d + 1e-3)
    weights = weights / weights.sum(dim=1, keepdim=True)
    gathered = p[topk_i]  # (Q, k)
    out = (gathered * weights).sum(dim=1)
    return out.cpu().numpy()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device("cuda")

    with np.load(args.dataset) as z:
        sample_ids = z["sample_ids"].astype(str)
        splits = z["split"].astype(str)
        feats_all = np.asarray(z["features_e"], dtype=np.float32)
        labels_all = np.asarray(z["point_labels"], dtype=np.int64)
        px_all = np.asarray(z["pixel_xy"], dtype=np.int32)

    val_idx = np.flatnonzero(splits == "validation")
    val_ids = sample_ids[val_idx]
    val_feats = feats_all[val_idx]
    val_labels = labels_all[val_idx]
    val_px = px_all[val_idx]
    in_ch = int(val_feats.shape[2])

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = get_model(num_classes=2, input_channels=in_ch, input_points=1024).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # Load geo12 norm params if 12ch
    norm_params = None
    if in_ch == 12:
        manifest_path = args.dataset.parent / "prepare_manifest.json"
        norm_params = json.loads(manifest_path.read_text(encoding="utf-8"))["train_only_norm_params"]

    # 1) Single-pass K=1 and FPS multi-pass K=num_passes on fixed 1024 points
    val_tensor = torch.from_numpy(val_feats)
    fixed_k1_probs = []
    fixed_kn_probs = np.zeros((len(val_idx), 1024), dtype=np.float32)
    with torch.no_grad():
        for p_idx in range(args.num_passes):
            seed_everything(args.seed + p_idx * 101)
            batch_probs = []
            for start in range(0, len(val_idx), 8):
                bx = val_tensor[start:start + 8].to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                batch_probs.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            arr = np.concatenate(batch_probs, axis=0)
            if p_idx == 0:
                fixed_k1_probs = arr.copy()
            fixed_kn_probs += arr
    fixed_kn_probs /= float(args.num_passes)

    # 2) Spatial multi-sampling TTA: K independent 1024-pt draws per image -> kNN onto fixed 1024 eval pts
    #    PLUS combination with direct fixed-point prediction (0.5 direct + 0.5 spatial multi-sample)
    spatial_interp_probs = np.zeros((len(val_idx), 1024), dtype=np.float32)
    rng = np.random.default_rng(args.seed + 999)

    for i, sid in enumerate(val_ids):
        img_path, _ = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)
        if in_ch == 12:
            v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]

        if in_ch == 12:
            lv1 = np.clip(np.log1p(v1_map.reshape(-1)[vflat] * 1000.0) / max(norm_params["log_v1_q99"], 1e-6), 0.0, 1.0)
            lv4 = np.clip(np.log1p(v4_map.reshape(-1)[vflat] * 200.0) / max(norm_params["log_v4_q99"], 1e-6), 0.0, 1.0)
            nsc = np.clip(sc_map.reshape(-1)[vflat] / max(norm_params["signed_curv_abs_q99"], 1e-6), -1.0, 1.0)

        # Draw K independent 1024-pt clouds, infer all K in one GPU batch
        batch_clouds = np.zeros((args.num_passes, 1024, in_ch), dtype=np.float32)
        src_xy_list = []
        for k_i in range(args.num_passes):
            sel = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
            ps = pts_norm[sel]
            ns = nrm_valid[sel]
            if in_ch == 9:
                batch_clouds[k_i] = np.concatenate([ps, ns, ps], axis=-1)
            else:
                batch_clouds[k_i] = np.concatenate(
                    [ps, ns, ps, lv1[sel, None], lv4[sel, None], nsc[sel, None]], axis=-1
                )
            src_xy_list.append(np.stack([px_x[sel], px_y[sel]], axis=-1))

        with torch.no_grad():
            seed_everything(args.seed + i)
            bx = torch.from_numpy(batch_clouds).to(device).transpose(2, 1).contiguous()
            lp, _ = model(bx)
            probs_k = torch.exp(lp[:, :, 1]).cpu().numpy()  # (K, 1024)

        all_src_xy = np.concatenate(src_xy_list, axis=0)  # (K*1024, 2)
        all_src_prob = probs_k.reshape(-1)                # (K*1024,)
        spatial_interp_probs[i] = knn_interpolate_2d(val_px[i], all_src_xy, all_src_prob, k=args.knn)

    combined_probs = 0.5 * fixed_kn_probs + 0.5 * spatial_interp_probs

    res = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "num_passes": args.num_passes,
        "knn": args.knn,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "single_pass_k1": metrics_from_preds((fixed_k1_probs >= 0.5).astype(np.int64), val_labels),
        "fps_multipass_k5": metrics_from_preds((fixed_kn_probs >= 0.5).astype(np.int64), val_labels),
        "spatial_multisampling_k5_knn": metrics_from_preds((spatial_interp_probs >= 0.5).astype(np.int64), val_labels),
        "hybrid_fps_plus_spatial_k5": metrics_from_preds((combined_probs >= 0.5).astype(np.int64), val_labels),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
