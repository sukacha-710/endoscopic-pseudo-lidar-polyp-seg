#!/usr/bin/env python3
"""CPU-only leak-free Sessile (196) vs Non-Sessile (804) & lesion-size OOF evaluator.

Takes any 5-fold CV directory produced by Phase 3.5 (`run_phase3_5_cv.py`), loads
`fold_0..fold_4/oof_predictions.npz`, and evaluates:
  1. Overall 1,000-image Kvasir-SEG 5-fold OOF metrics (at th=0.50 and nested-OOF calibrated th*)
  2. Strict zero-leakage morphological split:
       - Sessile / flat polyps (`sessile-main-Kvasir-SEG`, n=196, 100% subset of Kvasir-SEG)
       - Non-Sessile / protruding polyps (remaining n=804)
  3. Lesion-size stratified evaluation (2-31, 32-63, 64-127, 128+ polyp points)

Usage (CPU-only, takes <2s):
  /usr/bin/python3 /home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/eval_sessile_oof_v2.py \
      --cv-dir /home/stanaka/research_master/pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

P4_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2/phase4_prep")
SESSILE_IDS_JSON = P4_ROOT / "sessile_kvasir_ids.json"


def compute_metrics(probs: np.ndarray, targets: np.ndarray, th: float | np.ndarray) -> dict[str, Any]:
    pred = probs >= th
    gt = targets == 1
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    dice = 2 * tp / max(1, 2 * tp + fp + fn)

    per_img_ious = []
    iou_zero = 0
    for i in range(len(targets)):
        tp_i = int((pred[i] & gt[i]).sum())
        fp_i = int((pred[i] & ~gt[i]).sum())
        fn_i = int((~pred[i] & gt[i]).sum())
        d = tp_i + fp_i + fn_i
        val = (tp_i / d) if d > 0 else 1.0
        per_img_ious.append(val)
        if tp_i == 0 and int(gt[i].sum()) > 0:
            iou_zero += 1

    return {
        "count": int(len(targets)),
        "pooled_polyp_iou": round(iou * 100.0, 2),
        "dice": round(dice * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "per_image_mean_iou": round(float(np.mean(per_img_ious)) * 100.0, 2),
        "iou_zero_count": int(iou_zero),
    }


def nested_oof_thresholds(
    probs_by_fold: dict[int, np.ndarray],
    tgts_by_fold: dict[int, np.ndarray],
    grid: np.ndarray,
) -> tuple[dict[int, float], np.ndarray]:
    """For each outer fold f, pick threshold maximizing pooled Polyp IoU on the other 4 folds."""
    fold_ths: dict[int, float] = {}
    all_ths = []
    folds = sorted(probs_by_fold.keys())
    for f in folds:
        tr_p = np.concatenate([probs_by_fold[k] for k in folds if k != f], axis=0)
        tr_t = np.concatenate([tgts_by_fold[k] for k in folds if k != f], axis=0) == 1
        best_th, best_iou = 0.50, -1.0
        for th in grid:
            pred = tr_p >= th
            tp = int((pred & tr_t).sum())
            fp = int((pred & ~tr_t).sum())
            fn = int((~pred & tr_t).sum())
            iou = tp / max(1, tp + fp + fn)
            if iou > best_iou:
                best_iou = iou
                best_th = float(th)
        fold_ths[f] = round(best_th, 3)
        all_ths.append(np.full((len(probs_by_fold[f]), 1), best_th, dtype=np.float32))
    return fold_ths, np.concatenate(all_ths, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv-dir", type=Path, required=True, help="CV directory containing fold_0..fold_4/oof_predictions.npz")
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON path (defaults inside --cv-dir)")
    args = p.parse_args()

    sessile_ids = set(json.loads(SESSILE_IDS_JSON.read_text(encoding="utf-8")))
    folds = [0, 1, 2, 3, 4]
    data: dict[int, dict[str, np.ndarray]] = {}
    for f in folds:
        npz_path = args.cv_dir / f"fold_{f}" / "oof_predictions.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing {npz_path} — wait for all 5 folds to finish.")
        with np.load(npz_path) as z:
            data[f] = {k: z[k] for k in z.files}

    sample_ids = np.concatenate([data[f]["sample_ids"].astype(str) for f in folds], axis=0)
    targets = np.concatenate([data[f]["targets"].astype(np.uint8) for f in folds], axis=0)
    is_sessile = np.array([sid in sessile_ids for sid in sample_ids], dtype=bool)
    polyp_pts = (targets == 1).sum(axis=1)

    grid = np.linspace(0.30, 0.85, 56)
    report: dict[str, Any] = {
        "cv_dir": str(args.cv_dir),
        "total_images": int(len(sample_ids)),
        "sessile_count": int(is_sessile.sum()),
        "non_sessile_count": int((~is_sessile).sum()),
        "modes": {},
    }

    for key in ("probs_k1", "probs_dihedral8", "probs_rotflip_spatial", "probs_hybrid_rf"):
        if key not in data[0]:
            continue
        p_by_f = {f: data[f][key].astype(np.float32) for f in folds}
        t_by_f = {f: data[f]["targets"].astype(np.uint8) for f in folds}
        probs = np.concatenate([p_by_f[f] for f in folds], axis=0)
        fold_ths, th_vec = nested_oof_thresholds(p_by_f, t_by_f, grid)

        mode_res: dict[str, Any] = {
            "nested_fold_thresholds": fold_ths,
            "overall_th050": compute_metrics(probs, targets, 0.50),
            "overall_nested_th": compute_metrics(probs, targets, th_vec),
            "sessile_th050": compute_metrics(probs[is_sessile], targets[is_sessile], 0.50),
            "sessile_nested_th": compute_metrics(probs[is_sessile], targets[is_sessile], th_vec[is_sessile]),
            "non_sessile_th050": compute_metrics(probs[~is_sessile], targets[~is_sessile], 0.50),
            "non_sessile_nested_th": compute_metrics(probs[~is_sessile], targets[~is_sessile], th_vec[~is_sessile]),
            "size_bins_nested_th": {},
        }
        bins = [("2_31", 1, 31), ("32_63", 32, 63), ("64_127", 64, 127), ("128_plus", 128, 1024)]
        for bname, lo, hi in bins:
            m = (polyp_pts >= lo) & (polyp_pts <= hi)
            if int(m.sum()) > 0:
                mode_res["size_bins_nested_th"][bname] = compute_metrics(probs[m], targets[m], th_vec[m])
        report["modes"][key] = mode_res

    out_path = args.out_json or (args.cv_dir / "sessile_and_size_oof_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")
    for key, m in report["modes"].items():
        print(
            f"[{key}] Overall th0.50={m['overall_th050']['pooled_polyp_iou']:.2f}% | "
            f"Nested={m['overall_nested_th']['pooled_polyp_iou']:.2f}% | "
            f"Sessile(196)={m['sessile_nested_th']['pooled_polyp_iou']:.2f}% | "
            f"NonSessile(804)={m['non_sessile_nested_th']['pooled_polyp_iou']:.2f}%"
        )


if __name__ == "__main__":
    main()
