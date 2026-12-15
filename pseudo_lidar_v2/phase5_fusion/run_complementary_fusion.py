#!/usr/bin/env python3
"""Phase 5 (Zero-Retraining Complementary Fusion): 2D RGB (PraNet / Polyp-DAM) x 3D Pseudo-LiDAR (Phase 4C).

Strictly leak-free evaluation across all 1,808 images (Kvasir 1,000 OOF + CVC 612 + ETIS 196)
on the identical 1,024 canonical evaluation points:
  1. Verifies 100% sample_id and point_label target alignment across all saved probability NPZs.
  2. Evaluates three transparent, zero-retraining fusion mechanisms:
       (F1) Linear Probability Blend: p = (1 - lam) * p_2d + lam * p_3d
            (Nested OOF lam* tuned ONLY on Kvasir 4 train folds + full transparent sweep)
       (F2) Clinical Frame-Level 3D Safety-Net Fallback Gate:
            When 2D RGB detector predicts NO polyp points in a frame (sum(p_2d >= 0.50) == 0,
            or max(p_2d) < 0.50), activate 3D Pseudo-LiDAR (at threshold tau_3d, e.g. 0.50 or Kvasir-cal 0.55)
            as a zero-overhead geometric fallback safety net!
            * Leaves all frames already detected by 2D RGB 100% untouched.
            * Directly tests whether pure-3D geometry rescues 2D RGB complete misses under domain shift!
       (F3) Control comparison: identical Fallback Gate & Linear Blend using 2D Polyp-DAM [Depth-only]
            instead of 3D Phase 4C, plus Scratch 2D RGB (Polyp-DAM RGB-only) + 3D Phase 4C!
  3. Computes full Paired Bootstrap (B=2000) 95% CIs, two-sided Wilcoxon signed-rank p-values,
     and exact McNemar p-values for complete-miss (IoU == 0) reduction across all datasets & subsets
     (Kvasir All, Non-Sessile, Sessile, CVC 612, ETIS 196, and size bins).
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

WS = Path("/home/stanaka/research_master")
V2 = WS / "pseudo_lidar_v2"
OUT_DIR = V2 / "phase5_fusion"

CV_CSV = WS / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"
SESSILE_JSON = V2 / "phase4_prep/sessile_kvasir_ids.json"


def wilcoxon_two_sided(diff: np.ndarray) -> tuple[float, float]:
    d = diff[np.abs(diff) > 1e-12]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    abs_d = np.abs(d)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        t = j - i
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0.0:
        return min(w_plus, w_minus), 1.0
    z = max((abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w), 0.0)
    return min(w_plus, w_minus), float(min(max(math.erfc(z / math.sqrt(2.0)), 0.0), 1.0))


def mcnemar_exact(n10: int, n01: int) -> float:
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    p = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return float(min(1.0, 2.0 * p))


def load_aligned_dataset(ds: str) -> dict[str, Any]:
    """Load and strictly align all model probability arrays by sample_id for dataset ds."""
    if ds == "kvasir":
        f_3d = V2 / "phase4c/final_report/kvasir_cv5_stage2_multicluster_oof.npz"
        f_pra = V2 / "pranet_cv5/eval_results/pranet_rgb_kvasir_oof_1024pt.npz"
        f_pd_d = V2 / "polyp_dam_repro/eval_results/depth_only_kvasir_oof_1024pt.npz"
        f_pd_rd = V2 / "polyp_dam_repro/eval_results/rgb_depth_kvasir_oof_1024pt.npz"
        f_pd_r = V2 / "polyp_dam_repro/eval_results/rgb_only_kvasir_oof_1024pt.npz"
    elif ds == "cvc":
        f_3d = V2 / "phase4c/final_report/cvc_5ens_stage2_multicluster_probs.npz"
        f_pra = V2 / "pranet_cv5/eval_results/pranet_rgb_cvc_5ens_1024pt.npz"
        f_pd_d = V2 / "polyp_dam_repro/eval_results/depth_only_cvc_5ens_1024pt.npz"
        f_pd_rd = V2 / "polyp_dam_repro/eval_results/rgb_depth_cvc_5ens_1024pt.npz"
        f_pd_r = V2 / "polyp_dam_repro/eval_results/rgb_only_cvc_5ens_1024pt.npz"
    elif ds == "etis":
        f_3d = V2 / "phase4c/final_report/etis_5ens_stage2_multicluster_probs.npz"
        f_pra = V2 / "pranet_cv5/eval_results/pranet_rgb_etis_5ens_1024pt.npz"
        f_pd_d = V2 / "polyp_dam_repro/eval_results/depth_only_etis_5ens_1024pt.npz"
        f_pd_rd = V2 / "polyp_dam_repro/eval_results/rgb_depth_etis_5ens_1024pt.npz"
        f_pd_r = V2 / "polyp_dam_repro/eval_results/rgb_only_etis_5ens_1024pt.npz"
    else:
        raise ValueError(ds)

    with np.load(f_3d) as z:
        sids = z["sample_ids"].astype(str)
        tgts = z["targets"].astype(np.uint8)
        p1 = z["probs_stage1"].astype(np.float32)
        p2 = z["probs_stage2"].astype(np.float32)
        rm = z["roi_masks"].astype(bool)
        p3d_a03 = np.where(rm, 0.7 * p1 + 0.3 * p2, p1).astype(np.float32)

    def _align_npz(path: Path) -> np.ndarray:
        with np.load(path) as z:
            ids = z["sample_ids"].astype(str)
            t = z["targets"].astype(np.uint8)
            p = z["probs"].astype(np.float32)
        idx = {s: i for i, s in enumerate(ids)}
        order = np.array([idx[s] for s in sids], dtype=np.int64)
        assert np.array_equal(t[order], tgts), f"Target mismatch in {path}"
        return p[order]

    out = {
        "sample_ids": sids,
        "targets": tgts,
        "p_3d": p3d_a03,
        "p_pranet": _align_npz(f_pra),
        "p_pd_depth": _align_npz(f_pd_d),
        "p_pd_rgbd": _align_npz(f_pd_rd),
        "p_pd_rgb": _align_npz(f_pd_r),
    }
    if ds == "kvasir":
        with CV_CSV.open("r", encoding="utf-8", newline="") as f:
            fmap = {r["sample_id"]: int(r["fold"]) for r in csv.DictReader(f)}
        out["fold_ids"] = np.array([fmap[s] for s in sids], dtype=np.int32)
        sessile_set = set(json.loads(SESSILE_JSON.read_text(encoding="utf-8")))
        out["is_sessile"] = np.array([s in sessile_set for s in sids], dtype=bool)
    return out


def eval_binary_preds(pred: np.ndarray, tgts: np.ndarray) -> dict[str, Any]:
    gt = tgts == 1
    tp = (pred & gt).sum(axis=1).astype(np.int64)
    fp = (pred & ~gt).sum(axis=1).astype(np.int64)
    fn = (~pred & gt).sum(axis=1).astype(np.int64)
    gt_pos = gt.sum(axis=1) > 0

    tot_tp, tot_fp, tot_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    pooled_iou = tot_tp / max(1, tot_tp + tot_fp + tot_fn)
    pooled_dice = (2 * tot_tp) / max(1, 2 * tot_tp + tot_fp + tot_fn)
    prec = tot_tp / max(1, tot_tp + tot_fp)
    rec = tot_tp / max(1, tot_tp + tot_fn)

    denom = tp + fp + fn
    img_iou = np.where(denom > 0, tp / np.maximum(denom, 1), 1.0).astype(np.float64)
    img_iou_pos = img_iou[gt_pos]
    iou_zero_pos = int(((tp == 0) & gt_pos).sum())
    empty_pred_frames = int((pred.sum(axis=1) == 0).sum())
    fp_on_empty_gt = int(fp[~gt_pos].sum()) if (~gt_pos).any() else 0

    return {
        "n_images": int(len(tgts)),
        "n_gt_pos": int(gt_pos.sum()),
        "pooled_iou_pct": round(pooled_iou * 100.0, 2),
        "pooled_dice_pct": round(pooled_dice * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "img_mean_iou_pos_pct": round(float(img_iou_pos.mean()) * 100.0, 2),
        "img_mean_iou_all_pct": round(float(img_iou.mean()) * 100.0, 2),
        "img_median_pos_pct": round(float(np.median(img_iou_pos)) * 100.0, 2),
        "iou_zero_pos": iou_zero_pos,
        "iou_zero_rate_pct": round(100.0 * iou_zero_pos / max(1, int(gt_pos.sum())), 2),
        "empty_pred_frames": empty_pred_frames,
        "fp_points_on_gt_empty": fp_on_empty_gt,
        "_tp": tp,
        "_fp": fp,
        "_fn": fn,
        "_img_iou": img_iou,
        "_gt_pos": gt_pos,
    }


def strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def paired_compare(res_new: dict[str, Any], res_base: dict[str, Any], seed: int = 42, n_boot: int = 2000) -> dict[str, Any]:
    tp_a, fp_a, fn_a, iou_a, gt_pos = res_base["_tp"], res_base["_fp"], res_base["_fn"], res_base["_img_iou"], res_base["_gt_pos"]
    tp_b, fp_b, fn_b, iou_b = res_new["_tp"], res_new["_fp"], res_new["_fn"], res_new["_img_iou"]

    den_a = tp_a + fp_a + fn_a
    den_b = tp_b + fp_b + fn_b
    d_pooled = float(tp_b.sum() / max(1, den_b.sum()) - tp_a.sum() / max(1, den_a.sum()))

    rng = np.random.default_rng(seed)
    n = len(tp_a)
    bidx = rng.integers(0, n, size=(n_boot, n))
    bp_a = tp_a[bidx].sum(axis=1) / np.maximum(den_a[bidx].sum(axis=1), 1)
    bp_b = tp_b[bidx].sum(axis=1) / np.maximum(den_b[bidx].sum(axis=1), 1)
    p_lo, p_hi = np.percentile(bp_b - bp_a, [2.5, 97.5])

    # Per-image comparison strictly on GT+ images
    diff_pos = iou_b[gt_pos] - iou_a[gt_pos]
    n_pos = len(diff_pos)
    bidx_pos = rng.integers(0, n_pos, size=(n_boot, n_pos))
    di_lo, di_hi = np.percentile(diff_pos[bidx_pos].mean(axis=1), [2.5, 97.5])
    _, w_p = wilcoxon_two_sided(diff_pos)

    fail_a = (tp_a == 0) & gt_pos
    fail_b = (tp_b == 0) & gt_pos
    n10 = int((fail_a & ~fail_b).sum())  # rescued by new
    n01 = int((~fail_a & fail_b).sum())  # newly missed by new
    mc_p = mcnemar_exact(n10, n01)

    return {
        "delta_pooled_iou_pt": round(d_pooled * 100.0, 2),
        "delta_pooled_ci95_pt": [round(float(p_lo) * 100.0, 2), round(float(p_hi) * 100.0, 2)],
        "delta_img_mean_pos_pt": round(float(diff_pos.mean()) * 100.0, 2),
        "delta_img_mean_ci95_pt": [round(float(di_lo) * 100.0, 2), round(float(di_hi) * 100.0, 2)],
        "wilcoxon_p": w_p,
        "wins_ties_losses_pos": [
            int((diff_pos > 1e-9).sum()),
            int((np.abs(diff_pos) <= 1e-9).sum()),
            int((diff_pos < -1e-9).sum()),
        ],
        "iou_zero_base": int(fail_a.sum()),
        "iou_zero_new": int(fail_b.sum()),
        "mcnemar_rescued_vs_regressed": [n10, n01],
        "mcnemar_exact_p": mc_p,
    }


def apply_frame_fallback(
    p_primary: np.ndarray,
    p_backup: np.ndarray,
    th_primary: float = 0.50,
    th_backup: float = 0.50,
    min_primary_pts: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-level safety-net fallback: if primary predicts < min_primary_pts points, use backup >= th_backup."""
    pred_p = p_primary >= th_primary
    trigger = pred_p.sum(axis=1) < min_primary_pts
    pred_out = pred_p.copy()
    if trigger.any():
        pred_out[trigger] = p_backup[trigger] >= th_backup
    return pred_out, trigger


def apply_soft_or_gate(
    p_primary: np.ndarray,
    p_backup: np.ndarray,
    th_primary: float = 0.50,
    th_backup_high: float = 0.70,
) -> np.ndarray:
    """Point-level high-confidence backup override: primary >= 0.50 OR backup >= th_backup_high."""
    return (p_primary >= th_primary) | (p_backup >= th_backup_high)


def nested_oof_linear_lambda(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tgts: np.ndarray,
    fold_ids: np.ndarray,
    grid: list[float],
) -> tuple[dict[int, float], float, np.ndarray]:
    """Select optimal linear blend weight lam on 4 train folds (Nested OOF) + global Kvasir OOF lam."""
    gt = tgts == 1
    fold_lams: dict[int, float] = {}
    oof_pred = np.zeros_like(tgts, dtype=bool)
    for f in range(5):
        tr = fold_ids != f
        best_l, best_iou = 0.0, -1.0
        for lam in grid:
            pred_tr = ((1.0 - lam) * p_a[tr] + lam * p_b[tr]) >= 0.50
            tp = int((pred_tr & gt[tr]).sum())
            fp = int((pred_tr & ~gt[tr]).sum())
            fn = int((~pred_tr & gt[tr]).sum())
            iou = tp / max(1, tp + fp + fn)
            if iou > best_iou:
                best_iou = iou
                best_l = lam
        fold_lams[f] = best_l
        te = fold_ids == f
        oof_pred[te] = ((1.0 - best_l) * p_a[te] + best_l * p_b[te]) >= 0.50

    # Global Kvasir OOF optimal lam for zero-shot transfer to CVC / ETIS
    best_g, best_giou = 0.0, -1.0
    for lam in grid:
        pred_all = ((1.0 - lam) * p_a + lam * p_b) >= 0.50
        tp = int((pred_all & gt).sum())
        fp = int((pred_all & ~gt).sum())
        fn = int((~pred_all & gt).sum())
        iou = tp / max(1, tp + fp + fn)
        if iou > best_giou:
            best_giou = iou
            best_g = lam
    return fold_lams, best_g, oof_pred


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_aligned_dataset(name) for name in ("kvasir", "cvc", "etis")}
    lam_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]

    # 1) Nested OOF linear lambdas on Kvasir (strictly zero-leakage)
    kv = datasets["kvasir"]
    pra3d_flam, pra3d_glam, pra3d_kv_oof = nested_oof_linear_lambda(
        kv["p_pranet"], kv["p_3d"], kv["targets"], kv["fold_ids"], lam_grid
    )
    pdrgb3d_flam, pdrgb3d_glam, pdrgb3d_kv_oof = nested_oof_linear_lambda(
        kv["p_pd_rgb"], kv["p_3d"], kv["targets"], kv["fold_ids"], lam_grid
    )

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "nested_oof_lambdas_kvasir": {
            "pranet_plus_3d": {"per_fold": pra3d_flam, "global_kvasir_oof": pra3d_glam},
            "polypdam_rgbonly_plus_3d": {"per_fold": pdrgb3d_flam, "global_kvasir_oof": pdrgb3d_glam},
        },
        "datasets": {},
        "etis_rescue_case_analysis": {},
    }

    # 2) Evaluate all baselines + fusion methods across Kvasir, CVC, ETIS
    for ds_name, d in datasets.items():
        tgts = d["targets"]
        p_pra = d["p_pranet"]
        p_3d = d["p_3d"]
        p_pdd = d["p_pd_depth"]
        p_pdr = d["p_pd_rgb"]
        p_pdrd = d["p_pd_rgbd"]

        methods: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        methods["pranet_rgb"] = (p_pra >= 0.50, {})
        methods["phase4c_3d"] = (p_3d >= 0.50, {})
        methods["polypdam_depth_only"] = (p_pdd >= 0.50, {})
        methods["polypdam_rgb_only"] = (p_pdr >= 0.50, {})
        methods["polypdam_rgb_depth"] = (p_pdrd >= 0.50, {})

        # F1: Linear probability blend (Nested OOF / Kvasir-transferred global + canonical fixed lambdas)
        if ds_name == "kvasir":
            methods["F1_pranet_3d_nested_linear"] = (pra3d_kv_oof, {"lam": pra3d_flam})
            methods["F1_pdrgb_3d_nested_linear"] = (pdrgb3d_kv_oof, {"lam": pdrgb3d_flam})
        else:
            methods["F1_pranet_3d_nested_linear"] = (
                ((1.0 - pra3d_glam) * p_pra + pra3d_glam * p_3d) >= 0.50,
                {"lam": pra3d_glam},
            )
            methods["F1_pdrgb_3d_nested_linear"] = (
                ((1.0 - pdrgb3d_glam) * p_pdr + pdrgb3d_glam * p_3d) >= 0.50,
                {"lam": pdrgb3d_glam},
            )
        for lam in (0.15, 0.25, 0.35):
            methods[f"F1_pranet_3d_lam{lam:.2f}"] = (((1.0 - lam) * p_pra + lam * p_3d) >= 0.50, {"lam": lam})
            methods[f"F1_pdrgb_3d_lam{lam:.2f}"] = (((1.0 - lam) * p_pdr + lam * p_3d) >= 0.50, {"lam": lam})

        # F2: Clinical Frame-Level Safety-Net Fallback Gate (ONLY fires when PraNet predicts 0 points!)
        for th_b in (0.50, 0.55, 0.65):
            pred_fb, trig = apply_frame_fallback(p_pra, p_3d, th_primary=0.50, th_backup=th_b, min_primary_pts=1)
            methods[f"F2_pranet_fallback_3d_th{th_b:.2f}"] = (
                pred_fb,
                {"triggered_frames": int(trig.sum()), "th_backup": th_b},
            )
        # Also test tiny-alarm trigger (< 5 pts predicted by PraNet -> fallback to 3D)
        pred_fb5, trig5 = apply_frame_fallback(p_pra, p_3d, th_primary=0.50, th_backup=0.55, min_primary_pts=5)
        methods["F2_pranet_fallback5pts_3d_th0.55"] = (
            pred_fb5,
            {"triggered_frames": int(trig5.sum()), "min_primary_pts": 5, "th_backup": 0.55},
        )
        # Control F2: Identical Fallback Gate using 2D Polyp-DAM [Depth-only] instead of 3D Phase 4C
        pred_fb_pdd, trig_pdd = apply_frame_fallback(p_pra, p_pdd, th_primary=0.50, th_backup=0.50, min_primary_pts=1)
        methods["F2_control_pranet_fallback_2d_depth_th0.50"] = (
            pred_fb_pdd,
            {"triggered_frames": int(trig_pdd.sum()), "th_backup": 0.50},
        )
        # Also Frame-Level Fallback on Polyp-DAM [RGB-only] + 3D
        pred_fb_pdr, trig_pdr = apply_frame_fallback(p_pdr, p_3d, th_primary=0.50, th_backup=0.55, min_primary_pts=1)
        methods["F2_pdrgb_fallback_3d_th0.55"] = (
            pred_fb_pdr,
            {"triggered_frames": int(trig_pdr.sum()), "th_backup": 0.55},
        )

        # F3: Point-Level High-Confidence 3D Override (PraNet >= 0.50 OR 3D >= tau_hi)
        for tau_hi in (0.70, 0.80, 0.85):
            methods[f"F3_pranet_or_3d_hi{tau_hi:.2f}"] = (
                apply_soft_or_gate(p_pra, p_3d, 0.50, tau_hi),
                {"tau_hi": tau_hi},
            )

        evals_raw = {k: eval_binary_preds(pred, tgts) for k, (pred, _) in methods.items()}
        evals_clean = {k: {**strip_private(v), **methods[k][1]} for k, v in evals_raw.items()}

        # Pairwise statistical tests vs PraNet (and Polyp-DAM RGB-only / RGB+Depth)
        comparisons = {}
        for m in (
            "F1_pranet_3d_nested_linear",
            "F1_pranet_3d_lam0.25",
            "F2_pranet_fallback_3d_th0.50",
            "F2_pranet_fallback_3d_th0.55",
            "F2_pranet_fallback_3d_th0.65",
            "F2_pranet_fallback5pts_3d_th0.55",
            "F2_control_pranet_fallback_2d_depth_th0.50",
            "F3_pranet_or_3d_hi0.80",
        ):
            comparisons[f"{m}__vs__pranet_rgb"] = paired_compare(evals_raw[m], evals_raw["pranet_rgb"])

        for m in ("F1_pdrgb_3d_nested_linear", "F1_pdrgb_3d_lam0.35", "F2_pdrgb_fallback_3d_th0.55"):
            comparisons[f"{m}__vs__polypdam_rgb_only"] = paired_compare(evals_raw[m], evals_raw["polypdam_rgb_only"])
            comparisons[f"{m}__vs__polypdam_rgb_depth"] = paired_compare(evals_raw[m], evals_raw["polypdam_rgb_depth"])

        # Transparent linear sweep curve for plotting
        sweep_pranet_3d = []
        sweep_pdrgb_3d = []
        for lam in lam_grid:
            r1 = eval_binary_preds(((1.0 - lam) * p_pra + lam * p_3d) >= 0.50, tgts)
            r2 = eval_binary_preds(((1.0 - lam) * p_pdr + lam * p_3d) >= 0.50, tgts)
            sweep_pranet_3d.append({"lam": lam, "pooled_iou": r1["pooled_iou_pct"], "img_mean_pos": r1["img_mean_iou_pos_pct"], "iou_zero_pos": r1["iou_zero_pos"]})
            sweep_pdrgb_3d.append({"lam": lam, "pooled_iou": r2["pooled_iou_pct"], "img_mean_pos": r2["img_mean_iou_pos_pct"], "iou_zero_pos": r2["iou_zero_pos"]})

        ds_doc: dict[str, Any] = {
            "methods": evals_clean,
            "comparisons": comparisons,
            "linear_sweep_pranet_3d": sweep_pranet_3d,
            "linear_sweep_pdrgb_3d": sweep_pdrgb_3d,
        }

        # Stratified size bins for PraNet vs F2 Fallback 3D (th=0.55)
        gt_counts = (tgts == 1).sum(axis=1)
        size_bins = {}
        for bname, lo, hi in (("1_31_pts", 1, 31), ("32_63_pts", 32, 63), ("64_127_pts", 64, 127), ("128_plus_pts", 128, 1024)):
            bm = (gt_counts >= lo) & (gt_counts <= hi)
            if int(bm.sum()) == 0:
                continue
            size_bins[bname] = {
                "count": int(bm.sum()),
                "pranet_rgb": strip_private(eval_binary_preds(methods["pranet_rgb"][0][bm], tgts[bm])),
                "phase4c_3d": strip_private(eval_binary_preds(methods["phase4c_3d"][0][bm], tgts[bm])),
                "F2_fallback_3d_th055": strip_private(eval_binary_preds(methods["F2_pranet_fallback_3d_th0.55"][0][bm], tgts[bm])),
                "F2_fallback5pts_3d_th055": strip_private(eval_binary_preds(methods["F2_pranet_fallback5pts_3d_th0.55"][0][bm], tgts[bm])),
            }
        ds_doc["size_bins"] = size_bins

        # Kvasir Sessile / Non-Sessile breakdown
        if ds_name == "kvasir":
            is_ses = d["is_sessile"]
            ds_doc["morphology"] = {}
            for mname, mm in (("non_sessile_804", ~is_ses), ("sessile_196", is_ses)):
                ds_doc["morphology"][mname] = {
                    k: strip_private(eval_binary_preds(methods[k][0][mm], tgts[mm]))
                    for k in ("pranet_rgb", "phase4c_3d", "F1_pranet_3d_nested_linear", "F2_pranet_fallback_3d_th0.55", "F1_pdrgb_3d_nested_linear")
                }

        report["datasets"][ds_name] = ds_doc

    # 3) Detailed case-level rescue catalog on ETIS (PraNet IoU == 0 rescued by 3D Phase 4C!)
    et = datasets["etis"]
    r_pra_et = eval_binary_preds(et["p_pranet"] >= 0.50, et["targets"])
    r_3d_et = eval_binary_preds(et["p_3d"] >= 0.50, et["targets"])
    fb55_pred, fb55_trig = apply_frame_fallback(et["p_pranet"], et["p_3d"], 0.50, 0.55, 1)
    r_fb55_et = eval_binary_preds(fb55_pred, et["targets"])

    gt_pos = r_pra_et["_gt_pos"]
    pra_miss = (r_pra_et["_tp"] == 0) & gt_pos
    pra_empty = (et["p_pranet"] >= 0.50).sum(axis=1) == 0
    rescued_by_3d = pra_miss & (r_3d_et["_tp"] > 0)
    rescued_by_fb55 = pra_miss & (r_fb55_et["_tp"] > 0)

    rescue_cases = []
    for i in np.flatnonzero(rescued_by_fb55):
        rescue_cases.append({
            "index": int(i),
            "sample_id": str(et["sample_ids"][i]),
            "gt_pts": int((et["targets"][i] == 1).sum()),
            "pranet_pred_pts": int((et["p_pranet"][i] >= 0.50).sum()),
            "pranet_max_prob": round(float(et["p_pranet"][i].max()), 4),
            "pranet_iou_pct": round(float(r_pra_et["_img_iou"][i]) * 100.0, 2),
            "phase4c_3d_iou_th050_pct": round(float(r_3d_et["_img_iou"][i]) * 100.0, 2),
            "fallback_th055_iou_pct": round(float(r_fb55_et["_img_iou"][i]) * 100.0, 2),
            "fallback_pred_pts": int(fb55_pred[i].sum()),
        })
    rescue_cases.sort(key=lambda x: (-x["fallback_th055_iou_pct"], -x["gt_pts"]))

    # Also log CVC rescue cases
    cvc = datasets["cvc"]
    r_pra_cvc = eval_binary_preds(cvc["p_pranet"] >= 0.50, cvc["targets"])
    fb55_cvc, _ = apply_frame_fallback(cvc["p_pranet"], cvc["p_3d"], 0.50, 0.55, 1)
    r_fb55_cvc = eval_binary_preds(fb55_cvc, cvc["targets"])
    cvc_rescued = ((r_pra_cvc["_tp"] == 0) & r_pra_cvc["_gt_pos"]) & (r_fb55_cvc["_tp"] > 0)

    report["etis_rescue_case_analysis"] = {
        "etis_pranet_total_misses_gt_pos": int(pra_miss.sum()),
        "etis_pranet_completely_empty_pred_among_misses": int((pra_miss & pra_empty).sum()),
        "etis_pranet_wrong_location_fp_among_misses": int((pra_miss & ~pra_empty).sum()),
        "etis_rescued_by_raw_3d_th050": int(rescued_by_3d.sum()),
        "etis_rescued_by_fallback_th055": int(rescued_by_fb55.sum()),
        "cvc_rescued_by_fallback_th055": int(cvc_rescued.sum()),
        "top_etis_rescued_cases": rescue_cases[:15],
    }

    # Aggregate 1,808-image McNemar across Kvasir + CVC + ETIS for F2 fallback
    tot_rescued, tot_regressed = 0, 0
    for ds_name in ("kvasir", "cvc", "etis"):
        r, rg = report["datasets"][ds_name]["comparisons"]["F2_pranet_fallback_3d_th0.55__vs__pranet_rgb"]["mcnemar_rescued_vs_regressed"]
        tot_rescued += r
        tot_regressed += rg
    report["combined_1808_mcnemar_F2_th055"] = {
        "rescued": tot_rescued,
        "regressed": tot_regressed,
        "mcnemar_exact_p": mcnemar_exact(tot_rescued, tot_regressed),
    }

    out_json = OUT_DIR / "phase5_fusion_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out_json}")

    # Concise terminal summary
    print("\n=== NESTED OOF LAMBDAS (Kvasir only) ===")
    print("  PraNet + 3D :", pra3d_flam, "-> global:", pra3d_glam)
    print("  PD-RGB + 3D :", pdrgb3d_flam, "-> global:", pdrgb3d_glam)

    for ds_name in ("kvasir", "cvc", "etis"):
        print(f"\n=== {ds_name.upper()} ===")
        ms = report["datasets"][ds_name]["methods"]
        for k in (
            "pranet_rgb",
            "phase4c_3d",
            "F1_pranet_3d_nested_linear",
            "F1_pranet_3d_lam0.25",
            "F2_pranet_fallback_3d_th0.50",
            "F2_pranet_fallback_3d_th0.55",
            "F2_pranet_fallback5pts_3d_th0.55",
            "F2_control_pranet_fallback_2d_depth_th0.50",
            "F3_pranet_or_3d_hi0.80",
            "polypdam_rgb_only",
            "polypdam_rgb_depth",
            "F1_pdrgb_3d_nested_linear",
            "F1_pdrgb_3d_lam0.35",
        ):
            v = ms[k]
            print(
                f"  {k:44s}: Pool={v['pooled_iou_pct']:5.2f}% | ImgPos={v['img_mean_iou_pos_pct']:5.2f}% | "
                f"P={v['precision_pct']:5.2f}% R={v['recall_pct']:5.2f}% | IoU=0:{v['iou_zero_pos']:2d}"
            )
        print("  --- Key Pairwise Tests vs PraNet ---")
        for ck in ("F2_pranet_fallback_3d_th0.55__vs__pranet_rgb", "F2_pranet_fallback5pts_3d_th0.55__vs__pranet_rgb", "F3_pranet_or_3d_hi0.80__vs__pranet_rgb"):
            c = report["datasets"][ds_name]["comparisons"][ck]
            print(
                f"    {ck:50s}: dPool={c['delta_pooled_iou_pt']:+.2f}pt {c['delta_pooled_ci95_pt']} | "
                f"dImg={c['delta_img_mean_pos_pt']:+.2f}pt {c['delta_img_mean_ci95_pt']} | "
                f"Wilc p={c['wilcoxon_p']:.2e} | IoU=0 {c['iou_zero_base']}->{c['iou_zero_new']} "
                f"(resc/reg={c['mcnemar_rescued_vs_regressed']}, McNemar p={c['mcnemar_exact_p']:.2e})"
            )

    print("\n=== COMBINED 1,808 IMAGES McNEMAR (F2 Fallback 3D th=0.55) ===")
    print(" ", report["combined_1808_mcnemar_F2_th055"])
    print("\n=== ETIS RESCUE BREAKDOWN ===")
    era = report["etis_rescue_case_analysis"]
    for k, v in era.items():
        if k != "top_etis_rescued_cases":
            print(f"  {k}: {v}")
    print("  Top 5 ETIS rescued cases:")
    for rc in era["top_etis_rescued_cases"][:5]:
        print("   ", rc)


if __name__ == "__main__":
    main()
