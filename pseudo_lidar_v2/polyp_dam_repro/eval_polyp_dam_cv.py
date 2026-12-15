#!/usr/bin/env python3
"""Comprehensive Step 3 evaluator for Polyp-DAM (M^2ixNet) 5-fold CV re-implementation.

Evaluates all 3 conditions (`rgb_depth`, `depth_only`, `rgb_only`) using strictly leak-zero
`final_checkpoint.pth` (epoch 150) across:
  - Kvasir-SEG 5-Fold CV OOF (N=1,000) + Sessile (n=196) vs Non-Sessile (n=804) + size bins
  - External CVC-ClinicDB (N=612, 5-Model Ensemble Zero-Shot) + size bins + single-fold mean±SD
  - External ETIS-LaribPolypDB (N=196, 5-Model Ensemble Zero-Shot) + size bins + single-fold mean±SD

Computes BOTH:
  (1) 2D full-pixel metrics at exact original image resolution (mDice, mIoU, Pooled IoU, MAE, IoU=0)
  (2) Exact 1,024-point metrics matching Phase 4C 3D evaluation (`pixel_xy`, `point_labels`)

Runs exact paired statistical tests (Two-Sided Wilcoxon, Paired Bootstrap 95% CI, Exact McNemar)
against Phase 4C `Proposed v2 + Stage 2 Zoom (alpha=0.3, th=0.50)` and across Polyp-DAM ablations.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path("/home/stanaka/research_master")
P4_PREP = WORKSPACE / "pseudo_lidar_v2/phase4_prep"
P4C_REPORT = WORKSPACE / "pseudo_lidar_v2/phase4c/final_report"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P4_PREP))

from models.m2ixnet import M2ixNet
from data.polyp_dataset import (
    SampleRecord,
    build_cvc_records,
    build_etis_records,
    build_kvasir_records,
    load_1024_eval_metadata,
    load_cv_folds,
    SESSILE_IDS_JSON,
)
from metrics import compute_2d_metrics_from_probs, predict_prob_maps
import stat_tests_oof as st_mod


def load_fold_model(ckpt_path: Path, input_mode: str, device: torch.device) -> M2ixNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = M2ixNet(
        input_mode=input_mode,
        interp_size=cfg.get("interp_size", 64),
        local_mid_channels=cfg.get("local_mid_channels", 28),
        internal_scale=cfg.get("internal_scale", 0.5),
        use_checkpoint=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def extract_1024pt_probs_and_targets(
    sample_ids: List[str],
    prob_maps: List[np.ndarray],
    dataset_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample predicted probability maps at exact 3D 1,024-point `pixel_xy` coordinates."""
    meta = load_1024_eval_metadata(dataset_name)
    n = len(sample_ids)
    probs_1024 = np.zeros((n, 1024), dtype=np.float32)
    targets_1024 = np.zeros((n, 1024), dtype=np.int64)
    for i, (sid, pmap) in enumerate(zip(sample_ids, prob_maps)):
        pxy, plab = meta[sid]
        h, w = pmap.shape
        xs = np.clip(pxy[:, 0], 0, w - 1)
        ys = np.clip(pxy[:, 1], 0, h - 1)
        probs_1024[i] = pmap[ys, xs]
        targets_1024[i] = plab.astype(np.int64)
    return probs_1024, targets_1024


def per_image_ious_1024(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    tp = ((preds == 1) & (targets == 1)).sum(axis=1).astype(np.float64)
    fp = ((preds == 1) & (targets == 0)).sum(axis=1).astype(np.float64)
    fn = ((preds == 0) & (targets == 1)).sum(axis=1).astype(np.float64)
    denom = tp + fp + fn
    return np.where(denom > 0, tp / np.maximum(denom, 1.0), 1.0)


def summarize_1024_subset(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, th: float = 0.50) -> dict:
    pr = (probs[mask] >= th).astype(np.int64)
    tg = targets[mask]
    tp = int(((pr == 1) & (tg == 1)).sum())
    fp = int(((pr == 1) & (tg == 0)).sum())
    fn = int(((pr == 0) & (tg == 1)).sum())
    pool_iou = tp / max(1, tp + fp + fn)
    pool_dice = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)

    ious = per_image_ious_1024(pr, tg)
    has_gt = (tg == 1).sum(axis=1) > 0
    iou_zero_pos = int(np.sum((ious == 0.0) & has_gt))
    iou_zero_all = int(np.sum(ious == 0.0))
    return {
        "n_images": int(mask.sum()),
        "n_with_gt_pts": int(has_gt.sum()),
        "pooled_polyp_iou": float(pool_iou),
        "pooled_polyp_dice": float(pool_dice),
        "mean_image_iou_all": float(ious.mean()) if len(ious) else 0.0,
        "mean_image_iou_pos_gt": float(ious[has_gt].mean()) if has_gt.any() else 0.0,
        "precision": float(prec),
        "recall": float(rec),
        "iou_zero_pos_gt": iou_zero_pos,
        "iou_zero_all": iou_zero_all,
    }


def summarize_size_bins_1024(probs: np.ndarray, targets: np.ndarray, th: float = 0.50) -> dict:
    gt_counts = (targets == 1).sum(axis=1)
    bins = [
        ("0_pts", gt_counts == 0),
        ("1_31_pts", (gt_counts >= 1) & (gt_counts <= 31)),
        ("32_63_pts", (gt_counts >= 32) & (gt_counts <= 63)),
        ("64_127_pts", (gt_counts >= 64) & (gt_counts <= 127)),
        ("128_plus_pts", gt_counts >= 128),
    ]
    out = {}
    for label, m in bins:
        if int(m.sum()) > 0:
            out[label] = summarize_1024_subset(probs, targets, m, th=th)
    return out


def paired_test_1024(name: str, p_a: np.ndarray, p_b: np.ndarray, tgts: np.ndarray, n_boot: int = 2000) -> dict:
    """Paired statistical test of method A minus method B (positive = A outperforms B)."""
    iou_a = per_image_ious_1024(p_a, tgts)
    iou_b = per_image_ious_1024(p_b, tgts)
    diff = iou_a - iou_b

    _, _, p_wilcox = st_mod.wilcoxon_signed_rank_two_sided(diff)

    has_gt = (tgts == 1).sum(axis=1) > 0
    z_a = (iou_a == 0.0) & has_gt
    z_b = (iou_b == 0.0) & has_gt
    a_rescues_b = int(np.sum(z_b & (~z_a)))  # B missed, A caught
    b_rescues_a = int(np.sum((~z_b) & z_a))  # A missed, B caught
    p_mcnemar = st_mod.mcnemar_exact_two_sided(a_rescues_b, b_rescues_a)

    tp_a = ((p_a == 1) & (tgts == 1)).sum(axis=1)
    fp_a = ((p_a == 1) & (tgts == 0)).sum(axis=1)
    fn_a = ((p_a == 0) & (tgts == 1)).sum(axis=1)
    tp_b = ((p_b == 1) & (tgts == 1)).sum(axis=1)
    fp_b = ((p_b == 1) & (tgts == 0)).sum(axis=1)
    fn_b = ((p_b == 0) & (tgts == 1)).sum(axis=1)

    pool_a = float(tp_a.sum() / max(1, (tp_a + fp_a + fn_a).sum()))
    pool_b = float(tp_b.sum() / max(1, (tp_b + fp_b + fn_b).sum()))

    rng = np.random.default_rng(2026)
    n = len(tgts)
    boot_img = np.empty(n_boot, dtype=np.float64)
    boot_pool = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_img[k] = diff[idx].mean()
        ia = tp_a[idx].sum() / max(1, (tp_a[idx] + fp_a[idx] + fn_a[idx]).sum())
        ib = tp_b[idx].sum() / max(1, (tp_b[idx] + fp_b[idx] + fn_b[idx]).sum())
        boot_pool[k] = ia - ib

    return {
        "comparison": name,
        "n_images": int(n),
        "a_pooled_pct": round(pool_a * 100.0, 2),
        "b_pooled_pct": round(pool_b * 100.0, 2),
        "delta_pooled_pt": round((pool_a - pool_b) * 100.0, 2),
        "delta_pooled_ci95": [
            round(float(np.quantile(boot_pool, 0.025)) * 100.0, 2),
            round(float(np.quantile(boot_pool, 0.975)) * 100.0, 2),
        ],
        "a_img_mean_pct": round(float(iou_a.mean()) * 100.0, 2),
        "b_img_mean_pct": round(float(iou_b.mean()) * 100.0, 2),
        "delta_img_mean_pt": round(float(diff.mean()) * 100.0, 2),
        "delta_img_ci95": [
            round(float(np.quantile(boot_img, 0.025)) * 100.0, 2),
            round(float(np.quantile(boot_img, 0.975)) * 100.0, 2),
        ],
        "wilcoxon_p": float(p_wilcox),
        "a_wins_ties_losses": [
            int(np.sum(diff > 1e-9)),
            int(np.sum(np.abs(diff) <= 1e-9)),
            int(np.sum(diff < -1e-9)),
        ],
        "iou_zero_a": int(z_a.sum()),
        "iou_zero_b": int(z_b.sum()),
        "mcnemar_a_catches_b_catches": [a_rescues_b, b_rescues_a],
        "mcnemar_p": float(p_mcnemar),
    }


def load_phase4c_probs_aligned(dataset_name: str, target_sids: List[str], alpha: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """Load Phase 4C `Proposed v2 + Stage 2 Zoom` 1,024-pt probs aligned to `target_sids`."""
    fn_map = {
        "kvasir": P4C_REPORT / "kvasir_cv5_stage2_multicluster_oof.npz",
        "cvc": P4C_REPORT / "cvc_5ens_stage2_multicluster_probs.npz",
        "etis": P4C_REPORT / "etis_5ens_stage2_multicluster_probs.npz",
    }
    z = np.load(fn_map[dataset_name], allow_pickle=True)
    sids = [str(s) for s in z["sample_ids"]]
    idx_map = {s: i for i, s in enumerate(sids)}
    order = [idx_map[s] for s in target_sids]

    s1 = z["probs_stage1"][order].astype(np.float32)
    s2 = z["probs_stage2"][order].astype(np.float32)
    rm = z["roi_masks"][order].astype(bool)
    tg = z["targets"][order].astype(np.int64)

    bl = s1.copy()
    bl[rm] = alpha * s2[rm] + (1.0 - alpha) * s1[rm]
    return bl, tg


def evaluate_condition(
    input_mode: str,
    device: torch.device,
    out_dir: Path,
    ckpt_name: str = "final_checkpoint.pth",
) -> dict:
    print(f"\n================ Evaluating {input_mode} ({ckpt_name}) ================", flush=True)
    cv_dir = ROOT / "runs" / f"cv5_{input_mode}"
    folds_map = load_cv_folds()
    sessile_set = set(json.loads(SESSILE_IDS_JSON.read_text(encoding="utf-8")))

    kvasir_recs = build_kvasir_records()
    cvc_recs = build_cvc_records()
    etis_recs = build_etis_records()

    models: List[M2ixNet] = []
    for f in range(5):
        p = cv_dir / f"fold_{f}" / ckpt_name
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        models.append(load_fold_model(p, input_mode=input_mode, device=device))

    # 1) Kvasir-SEG 5-Fold CV OOF (N=1,000)
    oof_probs_by_sid: Dict[str, np.ndarray] = {}
    oof_gts_by_sid: Dict[str, np.ndarray] = {}
    fold_summaries = []

    for f in range(5):
        f_recs = [r for r in kvasir_recs if folds_map[r.sample_id] == f]
        f_sids, f_probs, f_gts = predict_prob_maps(
            models=[models[f]],
            records=f_recs,
            input_mode=input_mode,
            device=device,
            img_size=352,
            use_amp=False,
        )
        for s, pr, gt in zip(f_sids, f_probs, f_gts):
            oof_probs_by_sid[s] = pr
            oof_gts_by_sid[s] = gt
        m2_f = compute_2d_metrics_from_probs(f_probs, f_gts, threshold=0.50)
        p1024_f, t1024_f = extract_1024pt_probs_and_targets(f_sids, f_probs, "kvasir")
        m1_f = summarize_1024_subset(p1024_f, t1024_f, np.ones(len(f_sids), dtype=bool), th=0.50)
        fold_summaries.append({
            "fold": f,
            "2d_mDice": m2_f["mDice"],
            "2d_mIoU": m2_f["mIoU"],
            "2d_pooled_iou": m2_f["pooled_polyp_iou"],
            "2d_mae": m2_f["mae"],
            "1024pt_pooled_iou": m1_f["pooled_polyp_iou"],
            "1024pt_mean_img_iou": m1_f["mean_image_iou_all"],
            "1024pt_iou_zero": m1_f["iou_zero_pos_gt"],
        })

    kv_sids = [r.sample_id for r in kvasir_recs]
    kv_probs = [oof_probs_by_sid[s] for s in kv_sids]
    kv_gts = [oof_gts_by_sid[s] for s in kv_sids]
    kv_is_sess = np.array([s in sessile_set for s in kv_sids], dtype=bool)

    kv_2d_all = compute_2d_metrics_from_probs(kv_probs, kv_gts, threshold=0.50)
    kv_2d_sess = compute_2d_metrics_from_probs(
        [p for p, fl in zip(kv_probs, kv_is_sess) if fl],
        [g for g, fl in zip(kv_gts, kv_is_sess) if fl],
        threshold=0.50,
    )
    kv_2d_nonsess = compute_2d_metrics_from_probs(
        [p for p, fl in zip(kv_probs, kv_is_sess) if not fl],
        [g for g, fl in zip(kv_gts, kv_is_sess) if not fl],
        threshold=0.50,
    )

    kv_p1024, kv_t1024 = extract_1024pt_probs_and_targets(kv_sids, kv_probs, "kvasir")
    np.savez_compressed(
        out_dir / f"{input_mode}_kvasir_oof_1024pt.npz",
        sample_ids=np.array(kv_sids),
        probs=kv_p1024,
        targets=kv_t1024,
    )

    kv_fold_stats = {}
    for k in ["2d_mDice", "2d_mIoU", "2d_pooled_iou", "2d_mae", "1024pt_pooled_iou", "1024pt_mean_img_iou"]:
        vals = [fs[k] for fs in fold_summaries]
        kv_fold_stats[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}

    print(
        f"  [Kvasir OOF N=1000] 2D mDice={kv_2d_all['mDice']*100:.2f}% mIoU={kv_2d_all['mIoU']*100:.2f}% "
        f"pool2D={kv_2d_all['pooled_polyp_iou']*100:.2f}% MAE={kv_2d_all['mae']:.4f} | "
        f"1024pt pool={summarize_1024_subset(kv_p1024, kv_t1024, np.ones(1000, bool))['pooled_polyp_iou']*100:.2f}% "
        f"(fold mean±SD {kv_fold_stats['1024pt_pooled_iou']['mean']*100:.2f}±{kv_fold_stats['1024pt_pooled_iou']['sd']*100:.2f}%)",
        flush=True,
    )

    # 2) External CVC-ClinicDB (N=612, 5-Model Ensemble + Single-fold mean±SD)
    cvc_sids, cvc_probs_ens, cvc_gts = predict_prob_maps(
        models=models,
        records=cvc_recs,
        input_mode=input_mode,
        device=device,
        img_size=352,
        use_amp=False,
    )
    cvc_2d_ens = compute_2d_metrics_from_probs(cvc_probs_ens, cvc_gts, threshold=0.50)
    cvc_p1024_ens, cvc_t1024 = extract_1024pt_probs_and_targets(cvc_sids, cvc_probs_ens, "cvc")
    np.savez_compressed(
        out_dir / f"{input_mode}_cvc_5ens_1024pt.npz",
        sample_ids=np.array(cvc_sids),
        probs=cvc_p1024_ens,
        targets=cvc_t1024,
    )

    cvc_single_folds = []
    for f in range(5):
        _, fp_list, _ = predict_prob_maps([models[f]], cvc_recs, input_mode, device, img_size=352, use_amp=False)
        m2_sf = compute_2d_metrics_from_probs(fp_list, cvc_gts, threshold=0.50)
        p1_sf, t1_sf = extract_1024pt_probs_and_targets(cvc_sids, fp_list, "cvc")
        s1_sf = summarize_1024_subset(p1_sf, t1_sf, np.ones(len(cvc_sids), bool))
        cvc_single_folds.append({
            "fold": f,
            "2d_mDice": m2_sf["mDice"],
            "2d_mIoU": m2_sf["mIoU"],
            "1024pt_pooled_iou": s1_sf["pooled_polyp_iou"],
            "1024pt_mean_img_iou": s1_sf["mean_image_iou_all"],
        })

    print(
        f"  [External CVC N=612 5-Ens] 2D mDice={cvc_2d_ens['mDice']*100:.2f}% mIoU={cvc_2d_ens['mIoU']*100:.2f}% "
        f"pool2D={cvc_2d_ens['pooled_polyp_iou']*100:.2f}% MAE={cvc_2d_ens['mae']:.4f} | "
        f"1024pt pool={summarize_1024_subset(cvc_p1024_ens, cvc_t1024, np.ones(612, bool))['pooled_polyp_iou']*100:.2f}%",
        flush=True,
    )

    # 3) External ETIS-LaribPolypDB (N=196, 5-Model Ensemble + Single-fold mean±SD)
    etis_sids, etis_probs_ens, etis_gts = predict_prob_maps(
        models=models,
        records=etis_recs,
        input_mode=input_mode,
        device=device,
        img_size=352,
        use_amp=False,
    )
    etis_2d_ens = compute_2d_metrics_from_probs(etis_probs_ens, etis_gts, threshold=0.50)
    etis_p1024_ens, etis_t1024 = extract_1024pt_probs_and_targets(etis_sids, etis_probs_ens, "etis")
    np.savez_compressed(
        out_dir / f"{input_mode}_etis_5ens_1024pt.npz",
        sample_ids=np.array(etis_sids),
        probs=etis_p1024_ens,
        targets=etis_t1024,
    )

    etis_single_folds = []
    for f in range(5):
        _, fp_list, _ = predict_prob_maps([models[f]], etis_recs, input_mode, device, img_size=352, use_amp=False)
        m2_sf = compute_2d_metrics_from_probs(fp_list, etis_gts, threshold=0.50)
        p1_sf, t1_sf = extract_1024pt_probs_and_targets(etis_sids, fp_list, "etis")
        s1_sf = summarize_1024_subset(p1_sf, t1_sf, np.ones(len(etis_sids), bool))
        etis_single_folds.append({
            "fold": f,
            "2d_mDice": m2_sf["mDice"],
            "2d_mIoU": m2_sf["mIoU"],
            "1024pt_pooled_iou": s1_sf["pooled_polyp_iou"],
            "1024pt_mean_img_iou": s1_sf["mean_image_iou_all"],
        })

    print(
        f"  [External ETIS N=196 5-Ens] 2D mDice={etis_2d_ens['mDice']*100:.2f}% mIoU={etis_2d_ens['mIoU']*100:.2f}% "
        f"pool2D={etis_2d_ens['pooled_polyp_iou']*100:.2f}% MAE={etis_2d_ens['mae']:.4f} | "
        f"1024pt pool={summarize_1024_subset(etis_p1024_ens, etis_t1024, np.ones(196, bool))['pooled_polyp_iou']*100:.2f}%",
        flush=True,
    )

    def strip_per_img(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("per_image_")}

    def agg_sf(sf_list: List[dict]) -> dict:
        return {
            k: {"mean": float(np.mean([x[k] for x in sf_list])), "sd": float(np.std([x[k] for x in sf_list], ddof=1))}
            for k in ["2d_mDice", "2d_mIoU", "1024pt_pooled_iou", "1024pt_mean_img_iou"]
        }

    return {
        "input_mode": input_mode,
        "checkpoint": ckpt_name,
        "kvasir_oof": {
            "2d_all": strip_per_img(kv_2d_all),
            "2d_sessile": strip_per_img(kv_2d_sess),
            "2d_non_sessile": strip_per_img(kv_2d_nonsess),
            "1024pt_all": summarize_1024_subset(kv_p1024, kv_t1024, np.ones(len(kv_sids), bool)),
            "1024pt_sessile": summarize_1024_subset(kv_p1024, kv_t1024, kv_is_sess),
            "1024pt_non_sessile": summarize_1024_subset(kv_p1024, kv_t1024, ~kv_is_sess),
            "1024pt_size_bins": summarize_size_bins_1024(kv_p1024, kv_t1024),
            "per_fold": fold_summaries,
            "fold_mean_sd": kv_fold_stats,
        },
        "cvc_external": {
            "2d_5ens": strip_per_img(cvc_2d_ens),
            "1024pt_5ens": summarize_1024_subset(cvc_p1024_ens, cvc_t1024, np.ones(len(cvc_sids), bool)),
            "1024pt_size_bins": summarize_size_bins_1024(cvc_p1024_ens, cvc_t1024),
            "single_fold_per_fold": cvc_single_folds,
            "single_fold_mean_sd": agg_sf(cvc_single_folds),
        },
        "etis_external": {
            "2d_5ens": strip_per_img(etis_2d_ens),
            "1024pt_5ens": summarize_1024_subset(etis_p1024_ens, etis_t1024, np.ones(len(etis_sids), bool)),
            "1024pt_size_bins": summarize_size_bins_1024(etis_p1024_ens, etis_t1024),
            "single_fold_per_fold": etis_single_folds,
            "single_fold_mean_sd": agg_sf(etis_single_folds),
        },
        "_arrays": {
            "kv_sids": kv_sids, "kv_p": kv_p1024, "kv_t": kv_t1024, "kv_sess": kv_is_sess,
            "cvc_sids": cvc_sids, "cvc_p": cvc_p1024_ens, "cvc_t": cvc_t1024,
            "etis_sids": etis_sids, "etis_p": etis_p1024_ens, "etis_t": etis_t1024,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ckpt_name", type=str, default="final_checkpoint.pth")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    out_dir = ROOT / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = ["rgb_depth", "depth_only", "rgb_only"]
    raw_results = {}
    for mode in modes:
        raw_results[mode] = evaluate_condition(mode, device=device, out_dir=out_dir, ckpt_name=args.ckpt_name)

    # Load Phase 4C 3D Proposed v2 + Stage 2 Zoom (alpha=0.3, th=0.50) aligned to exact sample_ids
    kv_sids = raw_results["rgb_depth"]["_arrays"]["kv_sids"]
    kv_sess = raw_results["rgb_depth"]["_arrays"]["kv_sess"]
    cvc_sids = raw_results["rgb_depth"]["_arrays"]["cvc_sids"]
    etis_sids = raw_results["rgb_depth"]["_arrays"]["etis_sids"]

    p4c_kv_p, p4c_kv_t = load_phase4c_probs_aligned("kvasir", kv_sids, alpha=0.3)
    p4c_cvc_p, p4c_cvc_t = load_phase4c_probs_aligned("cvc", cvc_sids, alpha=0.3)
    p4c_etis_p, p4c_etis_t = load_phase4c_probs_aligned("etis", etis_sids, alpha=0.3)

    # Sanity-check exact target alignment with our 1,024-pt NPZ targets
    assert np.array_equal(p4c_kv_t, raw_results["depth_only"]["_arrays"]["kv_t"]), "Kvasir target mismatch!"
    assert np.array_equal(p4c_cvc_t, raw_results["depth_only"]["_arrays"]["cvc_t"]), "CVC target mismatch!"
    assert np.array_equal(p4c_etis_t, raw_results["depth_only"]["_arrays"]["etis_t"]), "ETIS target mismatch!"
    print("\n[OK] 100.0% exact target alignment verified against Phase 4C 3D NPZ across all 1,808 images!", flush=True)

    # Paired statistical tests (at unified th=0.50)
    print("\n================ Paired Statistical Tests (1,024-pt, th=0.50) ================", flush=True)
    stat_tests = {}
    pairs = [
        ("3D_Phase4C_vs_2D_DepthOnly", "p4c", "depth_only"),
        ("2D_RGBDepth_vs_2D_RGBOnly", "rgb_depth", "rgb_only"),
        ("2D_RGBDepth_vs_2D_DepthOnly", "rgb_depth", "depth_only"),
        ("3D_Phase4C_vs_2D_RGBDepth", "p4c", "rgb_depth"),
        ("3D_Phase4C_vs_2D_RGBOnly", "p4c", "rgb_only"),
    ]

    def get_pred(tag: str, ds: str) -> Tuple[np.ndarray, np.ndarray]:
        if tag == "p4c":
            if ds == "kvasir":
                return (p4c_kv_p >= 0.50).astype(np.int64), p4c_kv_t
            elif ds == "cvc":
                return (p4c_cvc_p >= 0.50).astype(np.int64), p4c_cvc_t
            else:
                return (p4c_etis_p >= 0.50).astype(np.int64), p4c_etis_t
        arr = raw_results[tag]["_arrays"]
        if ds == "kvasir":
            return (arr["kv_p"] >= 0.50).astype(np.int64), arr["kv_t"]
        elif ds == "cvc":
            return (arr["cvc_p"] >= 0.50).astype(np.int64), arr["cvc_t"]
        else:
            return (arr["etis_p"] >= 0.50).astype(np.int64), arr["etis_t"]

    for pname, tag_a, tag_b in pairs:
        stat_tests[pname] = {}
        pa_kv, tg_kv = get_pred(tag_a, "kvasir")
        pb_kv, _ = get_pred(tag_b, "kvasir")
        stat_tests[pname]["kvasir_all"] = paired_test_1024(f"{pname} | Kvasir All", pa_kv, pb_kv, tg_kv)
        stat_tests[pname]["kvasir_sessile"] = paired_test_1024(f"{pname} | Kvasir Sessile", pa_kv[kv_sess], pb_kv[kv_sess], tg_kv[kv_sess])
        stat_tests[pname]["kvasir_non_sessile"] = paired_test_1024(f"{pname} | Kvasir Non-Sessile", pa_kv[~kv_sess], pb_kv[~kv_sess], tg_kv[~kv_sess])

        pa_cvc, tg_cvc = get_pred(tag_a, "cvc")
        pb_cvc, _ = get_pred(tag_b, "cvc")
        stat_tests[pname]["cvc_external"] = paired_test_1024(f"{pname} | CVC External", pa_cvc, pb_cvc, tg_cvc)

        pa_etis, tg_etis = get_pred(tag_a, "etis")
        pb_etis, _ = get_pred(tag_b, "etis")
        stat_tests[pname]["etis_external"] = paired_test_1024(f"{pname} | ETIS External", pa_etis, pb_etis, tg_etis)

        for k_sub, t in stat_tests[pname].items():
            print(
                f"  [{t['comparison']:46s}] A={t['a_pooled_pct']:5.2f}% vs B={t['b_pooled_pct']:5.2f}% "
                f"(dPool={t['delta_pooled_pt']:+6.2f}pt {t['delta_pooled_ci95']}) | "
                f"dImg={t['delta_img_mean_pt']:+6.2f}pt p={t['wilcoxon_p']:.2e}",
                flush=True,
            )

    # Phase 4C reference summaries (computed identically on the exact same arrays)
    p4c_ref = {
        "kvasir_oof": {
            "1024pt_all": summarize_1024_subset(p4c_kv_p, p4c_kv_t, np.ones(len(kv_sids), bool)),
            "1024pt_sessile": summarize_1024_subset(p4c_kv_p, p4c_kv_t, kv_sess),
            "1024pt_non_sessile": summarize_1024_subset(p4c_kv_p, p4c_kv_t, ~kv_sess),
            "1024pt_size_bins": summarize_size_bins_1024(p4c_kv_p, p4c_kv_t),
        },
        "cvc_external": {
            "1024pt_5ens": summarize_1024_subset(p4c_cvc_p, p4c_cvc_t, np.ones(len(cvc_sids), bool)),
            "1024pt_size_bins": summarize_size_bins_1024(p4c_cvc_p, p4c_cvc_t),
        },
        "etis_external": {
            "1024pt_5ens": summarize_1024_subset(p4c_etis_p, p4c_etis_t, np.ones(len(etis_sids), bool)),
            "1024pt_size_bins": summarize_size_bins_1024(p4c_etis_p, p4c_etis_t),
        },
    }

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_evaluated": args.ckpt_name,
        "conditions": {m: {k: v for k, v in raw_results[m].items() if k != "_arrays"} for m in modes},
        "phase4c_3d_reference_a03_th050": p4c_ref,
        "paired_statistical_tests_th050": stat_tests,
    }
    out_json = out_dir / "polyp_dam_cv5_full_eval.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete Step 3 evaluation JSON to {out_json}", flush=True)


if __name__ == "__main__":
    main()
