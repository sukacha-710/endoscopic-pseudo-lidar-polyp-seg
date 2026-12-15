#!/usr/bin/env python3
"""Run leak-free Sessile(196)/Non-Sessile(804), size-bin OOF analysis, and paired statistical tests
(Wilcoxon signed-rank, Bootstrap 95% CI, McNemar) comparing Stage 1 Proposed v2 vs +Stage 2 Multi-Cluster Zoom.
Also computes paired statistical tests on external ETIS (196) and CVC-ClinicDB (612)!
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P4_ROOT = V2_ROOT / "phase4_prep"
P4C_REPORT = V2_ROOT / "phase4c/final_report"

sys.path.insert(0, str(P4_ROOT))
import stat_tests_oof as st_mod


def per_image_ious(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    tp = ((preds == 1) & (targets == 1)).sum(axis=1).astype(np.float64)
    fp = ((preds == 1) & (targets == 0)).sum(axis=1).astype(np.float64)
    fn = ((preds == 0) & (targets == 1)).sum(axis=1).astype(np.float64)
    denom = tp + fp + fn
    return np.where(denom > 0, tp / np.maximum(denom, 1.0), 1.0)


def pooled_iou(preds: np.ndarray, targets: np.ndarray) -> float:
    tp = int(((preds == 1) & (targets == 1)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    return tp / max(1, tp + fp + fn)


def size_bin_summary(p_new: np.ndarray, p_old: np.ndarray, tgts: np.ndarray) -> dict:
    gt_counts = (tgts == 1).sum(axis=1)
    bins = [
        ("0_pts", gt_counts == 0),
        ("1_31_pts", (gt_counts >= 1) & (gt_counts <= 31)),
        ("32_63_pts", (gt_counts >= 32) & (gt_counts <= 63)),
        ("64_127_pts", (gt_counts >= 64) & (gt_counts <= 127)),
        ("128_plus_pts", gt_counts >= 128),
    ]
    iou_new = per_image_ious(p_new, tgts)
    iou_old = per_image_ious(p_old, tgts)
    out = {}
    for label, mask in bins:
        n = int(mask.sum())
        if n == 0:
            continue
        out[label] = {
            "n_images": n,
            "old_pooled_pct": round(pooled_iou(p_old[mask], tgts[mask]) * 100, 2),
            "new_pooled_pct": round(pooled_iou(p_new[mask], tgts[mask]) * 100, 2),
            "delta_pooled_pt": round((pooled_iou(p_new[mask], tgts[mask]) - pooled_iou(p_old[mask], tgts[mask])) * 100, 2),
            "old_img_mean_pct": round(float(iou_old[mask].mean()) * 100, 2),
            "new_img_mean_pct": round(float(iou_new[mask].mean()) * 100, 2),
            "delta_img_mean_pt": round(float((iou_new[mask] - iou_old[mask]).mean()) * 100, 2),
            "iou_zero_old": int((iou_old[mask] == 0.0).sum()),
            "iou_zero_new": int((iou_new[mask] == 0.0).sum()),
        }
    return out


def paired_test(name: str, p_new: np.ndarray, p_old: np.ndarray, tgts: np.ndarray, n_boot: int = 2000) -> dict:
    iou_new = per_image_ious(p_new, tgts)
    iou_old = per_image_ious(p_old, tgts)
    diff = iou_new - iou_old

    # Wilcoxon signed-rank (using exact helper from stat_tests_oof.py)
    w_stat, z_score, p_wilcox = st_mod.wilcoxon_signed_rank_two_sided(diff)

    # McNemar on IoU==0 failures (among images with GT polyp points > 0)
    has_gt = (tgts == 1).sum(axis=1) > 0
    z_old = (iou_old == 0.0) & has_gt
    z_new = (iou_new == 0.0) & has_gt
    rescued = int(np.sum(z_old & (~z_new)))
    regressed = int(np.sum((~z_old) & z_new))
    p_mcnemar = st_mod.mcnemar_exact_two_sided(rescued, regressed)

    # Paired bootstrap 95% CI on per-image mean IoU diff & pooled IoU diff
    rng = np.random.default_rng(2026)
    n = len(tgts)
    tp_n = ((p_new == 1) & (tgts == 1)).sum(axis=1)
    fp_n = ((p_new == 1) & (tgts == 0)).sum(axis=1)
    fn_n = ((p_new == 0) & (tgts == 1)).sum(axis=1)
    tp_o = ((p_old == 1) & (tgts == 1)).sum(axis=1)
    fp_o = ((p_old == 1) & (tgts == 0)).sum(axis=1)
    fn_o = ((p_old == 0) & (tgts == 1)).sum(axis=1)

    boot_img = np.empty(n_boot, dtype=np.float64)
    boot_pool = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_img[b] = diff[idx].mean()
        in_p = tp_n[idx].sum() / max(1, (tp_n[idx] + fp_n[idx] + fn_n[idx]).sum())
        io_p = tp_o[idx].sum() / max(1, (tp_o[idx] + fp_o[idx] + fn_o[idx]).sum())
        boot_pool[b] = in_p - io_p

    out = {
        "comparison": name,
        "n_images": int(n),
        "old_pooled_pct": round(pooled_iou(p_old, tgts) * 100, 2),
        "new_pooled_pct": round(pooled_iou(p_new, tgts) * 100, 2),
        "delta_pooled_pt": round((pooled_iou(p_new, tgts) - pooled_iou(p_old, tgts)) * 100, 2),
        "delta_pooled_ci95": [round(float(np.quantile(boot_pool, 0.025)) * 100, 2), round(float(np.quantile(boot_pool, 0.975)) * 100, 2)],
        "old_img_mean_pct": round(float(iou_old.mean()) * 100, 2),
        "new_img_mean_pct": round(float(iou_new.mean()) * 100, 2),
        "delta_img_mean_pt": round(float(diff.mean()) * 100, 2),
        "delta_img_ci95": [round(float(np.quantile(boot_img, 0.025)) * 100, 2), round(float(np.quantile(boot_img, 0.975)) * 100, 2)],
        "wilcoxon_p": float(p_wilcox),
        "wins_ties_losses": [int(np.sum(diff > 1e-9)), int(np.sum(np.abs(diff) <= 1e-9)), int(np.sum(diff < -1e-9))],
        "iou_zero_old": int(z_old.sum()),
        "iou_zero_new": int(z_new.sum()),
        "mcnemar_rescued_regressed": [rescued, regressed],
        "mcnemar_p": float(p_mcnemar),
    }
    print(
        f"  [{name:34s}] dPool={out['delta_pooled_pt']:+.2f}pt {out['delta_pooled_ci95']} | "
        f"dImg={out['delta_img_mean_pt']:+.2f}pt {out['delta_img_ci95']} | "
        f"Wilcoxon p={out['wilcoxon_p']:.2e} | W/T/L={out['wins_ties_losses']} | "
        f"IoU=0: {out['iou_zero_old']}->{out['iou_zero_new']} (resc/reg={out['mcnemar_rescued_regressed']}, p={out['mcnemar_p']:.4f})",
        flush=True,
    )
    return out


def main() -> None:
    audit = json.loads((P4_ROOT / "external_datasets_audit.json").read_text(encoding="utf-8"))
    sessile_set = set(audit["sessile_overlap_ids"]) if "sessile_overlap_ids" in audit else set()
    if not sessile_set:
        sess_dir = WORKSPACE / "dataset/2D_dataset/sessile-main-Kvasir-SEG/images"
        sessile_set = {p.stem for p in sess_dir.iterdir() if p.is_file()}

    results = {"created_at": datetime.now(timezone.utc).isoformat(), "tests": {}}

    # 1) Kvasir 5-Fold CV OOF (N=1,000 + Sessile 196 + Non-Sessile 804)
    kv = np.load(P4C_REPORT / "kvasir_cv5_stage2_multicluster_oof.npz")
    sids = kv["sample_ids"].astype(str)
    tgts = kv["targets"].astype(np.int64)
    s1 = kv["probs_stage1"].astype(np.float32)
    s2 = kv["probs_stage2"].astype(np.float32)
    rm = kv["roi_masks"].astype(bool)
    is_sess = np.array([s in sessile_set for s in sids], dtype=bool)

    print("=== Kvasir-SEG 5-Fold CV (N=1,000 OOF) Paired Significance: +Stage 2 Zoom vs Stage 1 Proposed v2 ===", flush=True)
    for alpha in (0.3, 0.5):
        bl = s1.copy()
        bl[rm] = alpha * s2[rm] + (1.0 - alpha) * s1[rm]
        p_s1 = (s1 >= 0.50).astype(np.int64)
        p_bl = (bl >= 0.50).astype(np.int64)
        results["tests"][f"kvasir_all_a{alpha:.1f}_th050"] = paired_test(f"Kvasir All (a={alpha:.1f}, th=0.50)", p_bl, p_s1, tgts)
        results["tests"][f"kvasir_sessile_a{alpha:.1f}_th050"] = paired_test(f"Kvasir Sessile (n=196, a={alpha:.1f})", p_bl[is_sess], p_s1[is_sess], tgts[is_sess])
        results["tests"][f"kvasir_nonsess_a{alpha:.1f}_th050"] = paired_test(f"Kvasir Non-Sessile (n=804, a={alpha:.1f})", p_bl[~is_sess], p_s1[~is_sess], tgts[~is_sess])
        results.setdefault("kvasir_size_bins", {})[f"a{alpha:.1f}_th050"] = size_bin_summary(p_bl, p_s1, tgts)

        # Also check at global Kvasir calibrated threshold (th=0.55 for a=0.3, th=0.54 for a=0.5; vs Stage 1 cal th=0.55)
        th_cal = 0.55 if abs(alpha - 0.3) < 1e-6 else 0.54
        p_s1_cal = (s1 >= 0.55).astype(np.int64)
        p_bl_cal = (bl >= th_cal).astype(np.int64)
        results["tests"][f"kvasir_all_a{alpha:.1f}_cal"] = paired_test(f"Kvasir All (a={alpha:.1f}, cal {th_cal:.2f} vs 0.55)", p_bl_cal, p_s1_cal, tgts)
        results["tests"][f"kvasir_sessile_a{alpha:.1f}_cal"] = paired_test(f"Kvasir Sessile (a={alpha:.1f}, cal)", p_bl_cal[is_sess], p_s1_cal[is_sess], tgts[is_sess])
        results["tests"][f"kvasir_nonsess_a{alpha:.1f}_cal"] = paired_test(f"Kvasir Non-Sessile (a={alpha:.1f}, cal)", p_bl_cal[~is_sess], p_s1_cal[~is_sess], tgts[~is_sess])

    # 2) External ETIS-LaribPolypDB (N=196)
    print("\n=== External ETIS-LaribPolypDB (N=196) Paired Significance ===", flush=True)
    et = np.load(P4C_REPORT / "etis_5ens_stage2_multicluster_probs.npz")
    e_tgts, e_s1, e_s2, e_rm = et["targets"].astype(np.int64), et["probs_stage1"], et["probs_stage2"], et["roi_masks"].astype(bool)
    for alpha, th in ((0.3, 0.50), (0.3, 0.55), (0.5, 0.50), (0.5, 0.54)):
        bl = e_s1.copy()
        bl[e_rm] = alpha * e_s2[e_rm] + (1.0 - alpha) * e_s1[e_rm]
        results["tests"][f"etis_a{alpha:.1f}_th{th:.2f}"] = paired_test(
            f"ETIS (a={alpha:.1f}, th={th:.2f})", (bl >= th).astype(np.int64), (e_s1 >= th).astype(np.int64), e_tgts
        )

    # 3) External CVC-ClinicDB (N=612)
    print("\n=== External CVC-ClinicDB (N=612) Paired Significance ===", flush=True)
    cv = np.load(P4C_REPORT / "cvc_5ens_stage2_multicluster_probs.npz")
    c_tgts, c_s1, c_s2, c_rm = cv["targets"].astype(np.int64), cv["probs_stage1"], cv["probs_stage2"], cv["roi_masks"].astype(bool)
    for alpha, th in ((0.3, 0.50), (0.5, 0.50), (0.5, 0.54), (0.7, 0.55)):
        bl = c_s1.copy()
        bl[c_rm] = alpha * c_s2[c_rm] + (1.0 - alpha) * c_s1[c_rm]
        results["tests"][f"cvc_a{alpha:.1f}_th{th:.2f}"] = paired_test(
            f"CVC (a={alpha:.1f}, th={th:.2f})", (bl >= th).astype(np.int64), (c_s1 >= th).astype(np.int64), c_tgts
        )

    out_path = P4C_REPORT / "phase4c_statistical_and_sessile_tests.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Phase 4C statistical & Sessile analysis to {out_path}", flush=True)


if __name__ == "__main__":
    main()
