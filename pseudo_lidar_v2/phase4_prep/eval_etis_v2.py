#!/usr/bin/env python3
"""Evaluate Phase 3.5 Proposed v2 (geo15) 5-fold CV checkpoints zero-shot on external ETIS-LaribPolypDB (196 images).

100% aligned with `phase3_5/eval_cvc_v2.py` so CVC-ClinicDB and ETIS-LaribPolypDB numbers are directly comparable:
  - Strict zero-leakage external protocol (0/196 overlap with Kvasir-SEG verified by audit_external_datasets.py)
  - Per-fold & 5-Model Ensemble: K=1, Dihedral K=8, RotFlip-Spatial K=10, and Hybrid (0.5 Dih8 + 0.5 RFSp10)
  - Evaluated at native th=0.50 AND at Kvasir 5-fold OOF calibrated threshold (zero leakage to ETIS!)
  - Lesion-size stratified evaluation (1-31, 32-63, 64-127, 128+ polyp points)
  - Also supports optional `--single-ckpt` mode for quick fixed-split screening on ETIS.

Usage (after `infer_etis_depth_v1.py` generates `etis_depth_v1_npy/` and `datasets/etis_raw15_test.npz`):
  /usr/bin/python3 /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/eval_etis_v2.py \
      --cv-dir /home/stanaka/research_master/pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15 \
      --output-json /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/etis_proposed_v2_eval.json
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

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE_ROOT / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import eval_multisampling_tta as tta_mod
import eval_external_cvc as cvc_mod
import build_geo15_dataset as g15
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
from modality_ablation.runner_common import seed_everything

ETIS_IMG_DIR = WORKSPACE_ROOT / "dataset/2D_dataset/ETIS/images"
ETIS_DEPTH_DIR = P4_ROOT / "etis_depth_v1_npy"
ETIS_RAW15_NPZ = P4_ROOT / "datasets/etis_raw15_test.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--cv-dir", type=Path, help="5-fold CV directory containing fold_0..fold_4/")
    grp.add_argument("--single-ckpt", type=Path, help="Single checkpoint (.pth) for fixed-split ETIS screening")
    p.add_argument("--output-json", type=Path, required=True, help="Output evaluation JSON path")
    p.add_argument("--spatial-passes", type=int, default=10, help="Number of dense spatial TTA draws (default: 10)")
    p.add_argument("--etis-npz", type=Path, default=ETIS_RAW15_NPZ)
    p.add_argument("--etis-depth-dir", type=Path, default=ETIS_DEPTH_DIR)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def precompute_etis_spatial_draws(
    etis_ids: np.ndarray,
    depth_dir: Path,
    k_sp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute K dense spatial draws ONCE for ETIS (196 images) so all 5 folds share identical draws."""
    n = len(etis_ids)
    draws_pts = np.zeros((n, k_sp, 1024, 3), dtype=np.float32)
    draws_nrm = np.zeros((n, k_sp, 1024, 3), dtype=np.float32)
    draws_raw9 = np.zeros((n, k_sp, 1024, 9), dtype=np.float32)
    draws_xy = np.zeros((n, k_sp, 1024, 2), dtype=np.int32)
    rng = np.random.default_rng(7777)

    img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()}
    t0 = time.perf_counter()
    for i, sid in enumerate(etis_ids):
        img_path = img_map[str(sid)]
        depth_path = depth_dir / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        xyz_norm, raw9_map = g15.compute_geo9_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_v = xyz_norm.reshape(-1, 3)[vflat]
        nrm_v = normals.reshape(-1, 3)[vflat]
        r9_v = raw9_map.reshape(-1, 9)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]
        for k_i in range(k_sp):
            sel = rng.choice(len(pts_v), size=1024, replace=len(pts_v) < 1024)
            draws_pts[i, k_i] = pts_v[sel]
            draws_nrm[i, k_i] = nrm_v[sel]
            draws_raw9[i, k_i] = r9_v[sel]
            draws_xy[i, k_i, :, 0] = px_x[sel]
            draws_xy[i, k_i, :, 1] = px_y[sel]
    print(f"  Precomputed {n} ETIS spatial draws (K={k_sp}) in {time.perf_counter() - t0:.1f}s.", flush=True)
    return draws_pts, draws_nrm, draws_raw9, draws_xy


def infer_one_checkpoint(
    ckpt_path: Path,
    etis_pts: np.ndarray,
    etis_nrm: np.ndarray,
    etis_raw9: np.ndarray,
    etis_px: np.ndarray,
    draws_pts: np.ndarray,
    draws_nrm: np.ndarray,
    draws_raw9: np.ndarray,
    draws_xy: np.ndarray,
    device: torch.device,
    seed_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    norm_params = ckpt["train_only_geo9_norm_params"]
    in_ch = int(ckpt.get("input_channels", 15))
    model = models_v2.build_model(arch, input_channels=in_ch, num_classes=2, input_points=1024).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    s9 = g15.apply_geo9_norm(etis_raw9, norm_params)
    etis_feats = np.concatenate([etis_pts, etis_nrm, s9], axis=-1).astype(np.float32)

    p_k1 = tr35.predict_k1(model, etis_feats, device, seed=seed_offset)
    p_d8 = tr35.predict_dihedral_k8(model, etis_feats, device, has_xyz_copy=False, seed=seed_offset)

    n_imgs, k_sp = draws_pts.shape[:2]
    p_sp = np.zeros((n_imgs, 1024), dtype=np.float32)
    for i in range(n_imgs):
        ds9 = g15.apply_geo9_norm(draws_raw9[i], norm_params)
        b_clouds = np.concatenate([draws_pts[i], draws_nrm[i], ds9], axis=-1).astype(np.float32)
        for k_i in range(k_sp):
            b_clouds[k_i] = tr35.transform_pc_general(
                b_clouds[k_i], 2.0 * np.pi * (k_i / float(k_sp)), flip_x=(k_i % 2 == 1), has_xyz_copy=False
            )
        with torch.no_grad():
            seed_everything(seed_offset + i)
            pl = []
            for st in range(0, k_sp, 4):
                bx = torch.from_numpy(b_clouds[st:st + 4]).to(device).transpose(2, 1).contiguous()
                lp, _ = model(bx)
                pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
            pk = np.concatenate(pl, axis=0)
        p_sp[i] = tta_mod.knn_interpolate_2d(etis_px[i], draws_xy[i].reshape(-1, 2), pk.reshape(-1), k=5)

    return p_k1, p_d8, p_sp


def stratified_etis_size_stats(pred: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    """Stratify ETIS by sampled polyp point count (includes 0-pt misses for ultra-small lesions)."""
    counts = (targets == 1).sum(axis=1)
    bins = [
        ("0_pts_unsampled", 0, 0),
        ("1_31_pts", 1, 31),
        ("32_63_pts", 32, 63),
        ("64_127_pts", 64, 127),
        ("128_plus_pts", 128, 1024),
    ]
    out: dict[str, Any] = {}
    for name, lo, hi in bins:
        m = (counts >= lo) & (counts <= hi)
        n_bin = int(m.sum())
        if n_bin == 0:
            continue
        p_sub, t_sub = pred[m], targets[m]
        tp = int(((p_sub == 1) & (t_sub == 1)).sum())
        fp = int(((p_sub == 1) & (t_sub == 0)).sum())
        fn = int(((p_sub == 0) & (t_sub == 1)).sum())
        iou = tp / max(1, tp + fp + fn)
        out[name] = {
            "count": n_bin,
            "pooled_polyp_iou": round(iou * 100.0, 2),
            "precision": round((tp / max(1, tp + fp)) * 100.0, 2),
            "recall": round((tp / max(1, tp + fn)) * 100.0, 2),
            "fp_points_when_gt_empty": int(fp) if hi == 0 else None,
        }
    out["cvc_compatible_bins"] = cvc_mod.stratified_size_stats(pred, targets)
    return out


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if not args.etis_npz.is_file():
        raise FileNotFoundError(
            f"Missing {args.etis_npz}. Run infer_etis_depth_v1.py first once a GPU is free."
        )

    with np.load(args.etis_npz) as ez:
        etis_ids = ez["sample_ids"].astype(str)
        etis_pts = np.asarray(ez["points"], dtype=np.float32)
        etis_nrm = np.asarray(ez["normals"], dtype=np.float32)
        etis_raw9 = np.asarray(ez["raw_geo9"], dtype=np.float32)
        etis_tgts = np.asarray(ez["point_labels"], dtype=np.int64)
        etis_px = np.asarray(ez["pixel_xy"], dtype=np.int32)

    n_etis = len(etis_ids)
    print(f"=== Zero-Shot External ETIS-LaribPolypDB ({n_etis} images) ===", flush=True)
    draws_pts, draws_nrm, draws_raw9, draws_xy = precompute_etis_spatial_draws(
        etis_ids, args.etis_depth_dir, args.spatial_passes
    )

    if args.single_ckpt is not None:
        p_k1, p_d8, p_sp = infer_one_checkpoint(
            args.single_ckpt, etis_pts, etis_nrm, etis_raw9, etis_px,
            draws_pts, draws_nrm, draws_raw9, draws_xy, device, seed_offset=0,
        )
        p_hyb = 0.5 * p_d8 + 0.5 * p_sp
        doc = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "mode": "single_checkpoint",
            "checkpoint": str(args.single_ckpt),
            "k1_th050": pri_s.metrics_at_threshold(p_k1, etis_tgts, 0.50),
            "dihedral8_th050": pri_s.metrics_at_threshold(p_d8, etis_tgts, 0.50),
            "rotflip_spatial_th050": pri_s.metrics_at_threshold(p_sp, etis_tgts, 0.50),
            "hybrid_rf_th050": pri_s.metrics_at_threshold(p_hyb, etis_tgts, 0.50),
            "hybrid_rf_th050_size_stratified": stratified_etis_size_stats((p_hyb >= 0.50).astype(np.int64), etis_tgts),
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved single-checkpoint ETIS eval to {args.output_json}", flush=True)
        return

    # 5-fold CV Ensemble mode: compute Kvasir OOF calibrated thresholds (zero leakage to ETIS!)
    folds_oof = [np.load(args.cv_dir / f"fold_{f}" / "oof_predictions.npz") for f in range(5)]
    tgts_list = [np.asarray(z["targets"], dtype=np.int64) for z in folds_oof]
    kvasir_ths: dict[str, float] = {}
    for pk, short in (("probs_k1", "k1"), ("probs_dihedral8", "dihedral8"), ("probs_hybrid_rf", "hybrid_rf")):
        ps = [np.asarray(z[pk], dtype=np.float32) for z in folds_oof]
        cal = pri_s.nested_cv_threshold_calibration(ps, tgts_list)
        kvasir_ths[short] = float(cal["global_5fold_oof_optimal_th"])
    th_hyb = kvasir_ths["hybrid_rf"]
    print(f"  Using leak-free Kvasir 5-fold OOF thresholds: {kvasir_ths}", flush=True)

    ens_k1 = np.zeros((n_etis, 1024), dtype=np.float32)
    ens_d8 = np.zeros((n_etis, 1024), dtype=np.float32)
    ens_sp = np.zeros((n_etis, 1024), dtype=np.float32)
    per_fold_etis = []

    for f in range(5):
        t_f = time.perf_counter()
        p_k1, p_d8, p_sp = infer_one_checkpoint(
            args.cv_dir / f"fold_{f}" / "final_ema_checkpoint.pth",
            etis_pts, etis_nrm, etis_raw9, etis_px,
            draws_pts, draws_nrm, draws_raw9, draws_xy,
            device, seed_offset=f * 1000,
        )
        p_hyb = 0.5 * p_d8 + 0.5 * p_sp
        ens_k1 += p_k1 / 5.0
        ens_d8 += p_d8 / 5.0
        ens_sp += p_sp / 5.0
        f_res = {
            "fold": f,
            "k1_th050": pri_s.metrics_at_threshold(p_k1, etis_tgts, 0.50),
            "dihedral8_th050": pri_s.metrics_at_threshold(p_d8, etis_tgts, 0.50),
            "rotflip_spatial_th050": pri_s.metrics_at_threshold(p_sp, etis_tgts, 0.50),
            "hybrid_rf_th050": pri_s.metrics_at_threshold(p_hyb, etis_tgts, 0.50),
            "hybrid_rf_kvasir_cal_th": pri_s.metrics_at_threshold(p_hyb, etis_tgts, th_hyb),
        }
        per_fold_etis.append(f_res)
        print(
            f"  [ETIS fold {f}] K1={f_res['k1_th050']['polyp_iou']*100:.2f}% | "
            f"Dih8={f_res['dihedral8_th050']['polyp_iou']*100:.2f}% | "
            f"HybRF(0.50)={f_res['hybrid_rf_th050']['polyp_iou']*100:.2f}% | "
            f"HybRF({th_hyb:.2f})={f_res['hybrid_rf_kvasir_cal_th']['polyp_iou']*100:.2f}% "
            f"({time.perf_counter()-t_f:.1f}s)",
            flush=True,
        )

    ens_hyb = 0.5 * ens_d8 + 0.5 * ens_sp

    def _agg(key: str) -> dict[str, Any]:
        vals = [x[key]["polyp_iou"] for x in per_fold_etis]
        imgs = [x[key]["per_image_mean_polyp_iou"] for x in per_fold_etis]
        return {
            "polyp_iou_mean": round(float(np.mean(vals)), 6),
            "polyp_iou_std": round(float(np.std(vals, ddof=1)), 6),
            "per_image_mean_polyp_iou_mean": round(float(np.mean(imgs)), 6),
            "per_image_mean_polyp_iou_std": round(float(np.std(imgs, ddof=1)), 6),
        }

    etis_out = {
        "kvasir_oof_thresholds": kvasir_ths,
        "per_fold_summary": {
            "k1_th050": _agg("k1_th050"),
            "dihedral8_th050": _agg("dihedral8_th050"),
            "hybrid_rf_th050": _agg("hybrid_rf_th050"),
            "hybrid_rf_kvasir_cal_th": _agg("hybrid_rf_kvasir_cal_th"),
        },
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_k1, etis_tgts, 0.50),
        "ensemble_dihedral8_th050": pri_s.metrics_at_threshold(ens_d8, etis_tgts, 0.50),
        "ensemble_rotflip_spatial_th050": pri_s.metrics_at_threshold(ens_sp, etis_tgts, 0.50),
        "ensemble_hybrid_rf_th050": pri_s.metrics_at_threshold(ens_hyb, etis_tgts, 0.50),
        "ensemble_hybrid_rf_kvasir_cal_th": pri_s.metrics_at_threshold(ens_hyb, etis_tgts, th_hyb),
        "ensemble_hybrid_rf_th050_size_stratified": stratified_etis_size_stats(
            (ens_hyb >= 0.50).astype(np.int64), etis_tgts
        ),
        "ensemble_hybrid_rf_kvasir_cal_th_size_stratified": stratified_etis_size_stats(
            (ens_hyb >= th_hyb).astype(np.int64), etis_tgts
        ),
        "per_fold_details": per_fold_etis,
    }

    for k in (
        "ensemble_k1_th050",
        "ensemble_dihedral8_th050",
        "ensemble_rotflip_spatial_th050",
        "ensemble_hybrid_rf_th050",
        "ensemble_hybrid_rf_kvasir_cal_th",
    ):
        v = etis_out[k]
        print(
            f"  [ETIS Ens] {k:34s}: Polyp IoU={v['polyp_iou']*100:.2f}% | "
            f"Prec={v['polyp_precision']*100:.2f}% | Rec={v['polyp_recall']*100:.2f}% | "
            f"imgMean={v['per_image_mean_polyp_iou']*100:.2f}% | IoU=0: {v['per_image_iou_zero_count']}",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_json.parent / "etis_proposed_v2_ensemble_probs.npz",
        sample_ids=etis_ids,
        targets=etis_tgts,
        probs_k1=ens_k1,
        probs_dihedral8=ens_d8,
        probs_rotflip_spatial=ens_sp,
        probs_hybrid_rf=ens_hyb,
    )
    final_doc = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "mode": "5fold_cv_ensemble",
        "cv_dir": str(args.cv_dir),
        "etis_zeroshot": etis_out,
    }
    args.output_json.write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete ETIS zero-shot evaluation to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
