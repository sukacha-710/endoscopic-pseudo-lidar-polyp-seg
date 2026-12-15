#!/usr/bin/env python3
"""Evaluate trained models (fixed-split & 5-fold CV) on external CVC-ClinicDB (612 images).

Supports:
  - Old E models on cvc_old_E_test.npz (9ch)
  - Baseline E_new models on cvc_R2p5_fov90_raw12_test.npz (9ch)
  - Proposed 12ch models on cvc_R2p5_fov90_raw12_test.npz (12ch, scaled with model's train-only q99!)
  - Single-pass K=1, FPS K=5, and Spatial Multi-Sampling TTA K=5 (kNN onto canonical 1024 test pixels)
  - Per-image IoU stratification by polyp point count (matching 2_2cvc_failure_analysis_report.txt)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12
import eval_multisampling_tta as tta_mod

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import seed_everything

CVC_IMG_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/CVC-ClinicDB/img"
CVC_DEPTH_DIR = WORKSPACE_ROOT / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"
CVC_OLD_NPZ = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets/cvc_old_E_test.npz"
CVC_NEW_NPZ = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets/cvc_R2p5_fov90_raw12_test.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--mode", choices=("old_E", "baseline_E_new", "proposed_12ch"), required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="One or more checkpoints (e.g. 1 fixed-split or 5 CV folds)")
    p.add_argument("--q99-json", type=Path, default=None, help="Fallback manifest for train_only_norm_params if checkpoint lacks train_only_q99_params")
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--run-spatial-tta", action="store_true")
    p.add_argument("--num-passes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def stratified_size_stats(preds: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    bins = [(0, 31, "2-31"), (32, 63, "32-63"), (64, 127, "64-127"), (128, 1024, "128+")]
    out = {}
    for lo, hi, label in bins:
        ious = []
        recalls = []
        for p, t in zip(preds, targets):
            cnt = int(t.sum())
            if lo <= cnt <= hi:
                tp = int(np.sum((p == 1) & (t == 1)))
                fp = int(np.sum((p == 1) & (t == 0)))
                fn = int(np.sum((p == 0) & (t == 1)))
                ious.append(tp / max(1, tp + fp + fn))
                recalls.append(tp / max(1, tp + fn))
        arr_i = np.array(ious, dtype=np.float64)
        arr_r = np.array(recalls, dtype=np.float64)
        out[label] = {
            "count": int(len(ious)),
            "mean_iou": round(float(arr_i.mean()), 4) if len(ious) else None,
            "iou_ge_050_pct": round(100.0 * float((arr_i >= 0.50).mean()), 2) if len(ious) else None,
            "recall_le_010_pct": round(100.0 * float((arr_r <= 0.10).mean()), 2) if len(ious) else None,
        }
    return out


def eval_single_ckpt_on_cvc(
    ckpt_path: Path,
    mode: str,
    q99_fallback: tuple[float, float, float] | None,
    device: torch.device,
    run_spatial_tta: bool,
    num_passes: int,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    in_ch = 12 if mode == "proposed_12ch" else 9
    model = get_model(num_classes=2, input_channels=in_ch, input_points=1024).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    q99: tuple[float, float, float] | None = None
    if mode == "old_E":
        with np.load(CVC_OLD_NPZ) as z:
            sample_ids = z["sample_ids"].astype(str)
            feats = np.asarray(z["features_e"], dtype=np.float32)
            labels = np.asarray(z["point_labels"], dtype=np.int64)
            px_all = np.asarray(z["pixel_xy"], dtype=np.int32)
    else:
        with np.load(CVC_NEW_NPZ) as z:
            sample_ids = z["sample_ids"].astype(str)
            pts = np.asarray(z["points"], dtype=np.float32)
            nrm = np.asarray(z["normals"], dtype=np.float32)
            raw3 = np.asarray(z["raw_geo3"], dtype=np.float32)
            labels = np.asarray(z["point_labels"], dtype=np.int64)
            px_all = np.asarray(z["pixel_xy"], dtype=np.int32)
        if mode == "baseline_E_new":
            feats = np.concatenate([pts, nrm, pts], axis=-1).astype(np.float32)
        else:
            ckpt_q = ckpt.get("train_only_q99_params")
            if ckpt_q is not None:
                q99 = (float(ckpt_q[0]), float(ckpt_q[1]), float(ckpt_q[2]))
            elif q99_fallback is not None:
                q99 = q99_fallback
            else:
                raise ValueError(f"Missing q99 params for {ckpt_path}")
            v1 = np.clip(raw3[:, :, 0] / max(q99[0], 1e-6), 0.0, 1.0)
            v4 = np.clip(raw3[:, :, 1] / max(q99[1], 1e-6), 0.0, 1.0)
            sc = np.clip(raw3[:, :, 2] / max(q99[2], 1e-6), -1.0, 1.0)
            feats = np.concatenate([pts, nrm, pts, v1[..., None], v4[..., None], sc[..., None]], axis=-1).astype(np.float32)

    loader = DataLoader(TensorDataset(torch.from_numpy(feats), torch.from_numpy(labels)), batch_size=8, shuffle=False)
    # K=1 and K=5 FPS
    prob_k1 = None
    prob_k5 = np.zeros((len(sample_ids), 1024), dtype=np.float32)
    with torch.no_grad():
        for p_idx in range(num_passes):
            seed_everything(seed + p_idx * 101)
            plist = []
            for bx, _ in loader:
                lp, _ = model(bx.to(device).transpose(2, 1).contiguous())
                plist.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            arr = np.concatenate(plist, axis=0)
            if p_idx == 0:
                prob_k1 = arr.copy()
            prob_k5 += arr
    prob_k5 /= float(num_passes)

    prob_hyb = None
    sp_metrics = None
    hyb_metrics = None
    if run_spatial_tta and mode in ("baseline_E_new", "proposed_12ch"):
        prob_sp = np.zeros((len(sample_ids), 1024), dtype=np.float32)
        rng = np.random.default_rng(seed + 999)
        for i, sid in enumerate(sample_ids):
            img_path = CVC_IMG_DIR / f"{sid}.png"
            depth_path = CVC_DEPTH_DIR / f"{sid}_depth.npy"
            rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            raw_disp = np.load(depth_path).astype(np.float32)
            h, w = raw_disp.shape
            base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
            bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
            valid = base_valid & (~bmask)
            if int(valid.sum()) < 1024:
                valid = base_valid
            z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
            xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)
            if in_ch == 12:
                assert q99 is not None
                v1_m, v4_m, sc_m = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)
            yy, xx = np.indices((h, w), dtype=np.int32)
            vflat = np.flatnonzero(valid.reshape(-1))
            pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
            nrm_v = normals.reshape(-1, 3)[vflat]
            px_x, px_y = xx.reshape(-1)[vflat], yy.reshape(-1)[vflat]
            if in_ch == 12:
                lv1 = np.clip(np.log1p(v1_m.reshape(-1)[vflat] * 1000.0) / max(q99[0], 1e-6), 0.0, 1.0)
                lv4 = np.clip(np.log1p(v4_m.reshape(-1)[vflat] * 200.0) / max(q99[1], 1e-6), 0.0, 1.0)
                nsc = np.clip(sc_m.reshape(-1)[vflat] / max(q99[2], 1e-6), -1.0, 1.0)
            bclouds = np.zeros((num_passes, 1024, in_ch), dtype=np.float32)
            sxy_list = []
            for k_i in range(num_passes):
                sel = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
                ps, ns = pts_norm[sel], nrm_v[sel]
                if in_ch == 9:
                    bclouds[k_i] = np.concatenate([ps, ns, ps], axis=-1)
                else:
                    bclouds[k_i] = np.concatenate([ps, ns, ps, lv1[sel, None], lv4[sel, None], nsc[sel, None]], axis=-1)
                sxy_list.append(np.stack([px_x[sel], px_y[sel]], axis=-1))
            with torch.no_grad():
                seed_everything(seed + i)
                lp, _ = model(torch.from_numpy(bclouds).to(device).transpose(2, 1).contiguous())
                pk = torch.exp(lp[:, :, 1]).cpu().numpy()
            prob_sp[i] = tta_mod.knn_interpolate_2d(px_all[i], np.concatenate(sxy_list, axis=0), pk.reshape(-1), k=5)
        prob_hyb = 0.5 * prob_k5 + 0.5 * prob_sp
        sp_metrics = tta_mod.metrics_from_preds((prob_sp >= 0.5).astype(np.int64), labels)
        hyb_metrics = tta_mod.metrics_from_preds((prob_hyb >= 0.5).astype(np.int64), labels)

    m_k1 = tta_mod.metrics_from_preds((prob_k1 >= 0.5).astype(np.int64), labels)
    m_k5 = tta_mod.metrics_from_preds((prob_k5 >= 0.5).astype(np.int64), labels)
    res = {
        "checkpoint": str(ckpt_path.resolve()),
        "k1": m_k1,
        "k1_size_stratified": stratified_size_stats((prob_k1 >= 0.5).astype(np.int64), labels),
        "k5_fps": m_k5,
        "k5_spatial": sp_metrics,
        "k5_hybrid": hyb_metrics,
        "k5_hybrid_size_stratified": stratified_size_stats((prob_hyb >= 0.5).astype(np.int64), labels) if prob_hyb is not None else None,
    }
    return res, labels, prob_k1, prob_hyb


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device("cuda")

    q99_fb = None
    if args.q99_json is not None and args.q99_json.is_file():
        np_dict = json.loads(args.q99_json.read_text(encoding="utf-8"))["train_only_norm_params"]
        q99_fb = (float(np_dict["log_v1_q99"]), float(np_dict["log_v4_q99"]), float(np_dict["signed_curv_abs_q99"]))

    per_ckpt = []
    ens_k1_sum = None
    ens_hyb_sum = None
    labels_ref = None
    for ckpt_p in args.checkpoints:
        r, lbls, pk1, phyb = eval_single_ckpt_on_cvc(
            ckpt_p, args.mode, q99_fb, device, args.run_spatial_tta, args.num_passes, args.seed
        )
        per_ckpt.append(r)
        labels_ref = lbls
        ens_k1_sum = pk1.copy() if ens_k1_sum is None else ens_k1_sum + pk1
        if phyb is not None:
            ens_hyb_sum = phyb.copy() if ens_hyb_sum is None else ens_hyb_sum + phyb

    out: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "mode": args.mode,
        "num_checkpoints": len(args.checkpoints),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "per_checkpoint": per_ckpt,
    }
    if len(args.checkpoints) > 1 and labels_ref is not None:
        k1_ious = [r["k1"]["polyp_iou"] for r in per_ckpt]
        out["mean_k1_polyp_iou"] = round(float(np.mean(k1_ious)), 6)
        out["std_k1_polyp_iou"] = round(float(np.std(k1_ious, ddof=1)), 6)
        out["ensemble_k1"] = tta_mod.metrics_from_preds(((ens_k1_sum / len(args.checkpoints)) >= 0.5).astype(np.int64), labels_ref)
        if ens_hyb_sum is not None:
            h_ious = [r["k5_hybrid"]["polyp_iou"] for r in per_ckpt]
            out["mean_hybrid_polyp_iou"] = round(float(np.mean(h_ious)), 6)
            out["std_hybrid_polyp_iou"] = round(float(np.std(h_ious, ddof=1)), 6)
            out["ensemble_hybrid"] = tta_mod.metrics_from_preds(((ens_hyb_sum / len(args.checkpoints)) >= 0.5).astype(np.int64), labels_ref)
            out["ensemble_hybrid_size_stratified"] = stratified_size_stats(
                ((ens_hyb_sum / len(args.checkpoints)) >= 0.5).astype(np.int64), labels_ref
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
