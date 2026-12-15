#!/usr/bin/env python3
"""CPU-only audit of ETIS and sessile-main-Kvasir-SEG datasets for Phase 4 preparation.

Checks:
  1) Image/mask counts, formats, resolutions, polyp area ratios, and endoscope black-border fractions
  2) Exact filename AND SHA-256 overlap with Kvasir-SEG (1,000 images) and cv_folds_candidate.csv
  3) Existing Depth Anything V1 depth_npy coverage
  4) Zero-leakage 5-fold OOF evaluation on matched sessile-main-Kvasir-SEG images using existing Phase 3 OOF NPZs!
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
sys.path.insert(0, str(V2_ROOT))
import build_kvasir_v2_dataset as v2

KVASIR_IMG = WORKSPACE / "dataset/2D_dataset/Kvasir-SEG/images"
KVASIR_DEPTH = WORKSPACE / "program/2D_method/polyp_DAM/Depth-Anything/output/Kvasir-SEG/depth_npy"
CV_SPLIT_CSV = WORKSPACE / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"
ETIS_DIR = WORKSPACE / "dataset/2D_dataset/ETIS"
SESSILE_DIR = WORKSPACE / "dataset/2D_dataset/sessile-main-Kvasir-SEG"
OUT_DIR = V2_ROOT / "phase4_prep"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_dataset(
    name: str,
    ds_dir: Path,
    kvasir_stems: set[str],
    kvasir_sha_to_stem: dict[str, str],
    stem_to_fold: dict[str, int],
) -> dict[str, Any]:
    img_dir = ds_dir / "images"
    mask_dir = ds_dir / "masks"
    imgs = sorted([p for p in img_dir.iterdir() if p.is_file()])
    masks = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}

    widths, heights, polyp_fracs, border_fracs = [], [], [], []
    stem_matches = []
    sha_matches = []
    missing_masks = []
    fold_dist: dict[int, int] = {}
    matched_sample_ids = []

    for p in imgs:
        stem = p.stem
        mp = masks.get(stem)
        if mp is None:
            missing_masks.append(p.name)
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        m = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8) > 127
        h, w = rgb.shape[:2]
        heights.append(h)
        widths.append(w)
        polyp_fracs.append(float(m.mean()))
        bmask = v2.detect_endoscope_border_mask(rgb, dark_thresh=15, dilate_kernel=7)
        border_fracs.append(float(bmask.mean()))

        if stem in kvasir_stems:
            stem_matches.append(stem)
        fhash = sha256_file(p)
        if fhash in kvasir_sha_to_stem:
            k_stem = kvasir_sha_to_stem[fhash]
            sha_matches.append((stem, k_stem))
            matched_sample_ids.append(k_stem)
            fld = stem_to_fold[k_stem]
            fold_dist[fld] = fold_dist.get(fld, 0) + 1
        elif stem in stem_to_fold:
            matched_sample_ids.append(stem)
            fld = stem_to_fold[stem]
            fold_dist[fld] = fold_dist.get(fld, 0) + 1

    depth_hits = sum(1 for sid in set(matched_sample_ids) if (KVASIR_DEPTH / f"{sid}_depth.npy").is_file())
    exts = sorted({p.suffix.lower() for p in imgs})
    return {
        "dataset_name": name,
        "num_images": len(imgs),
        "num_masks": len(masks),
        "missing_masks": missing_masks,
        "image_extensions": exts,
        "width_min_med_max": [int(np.min(widths)), int(np.median(widths)), int(np.max(widths))],
        "height_min_med_max": [int(np.min(heights)), int(np.median(heights)), int(np.max(heights))],
        "polyp_area_pct_mean_med_min_max": [
            round(100 * float(np.mean(polyp_fracs)), 2),
            round(100 * float(np.median(polyp_fracs)), 2),
            round(100 * float(np.min(polyp_fracs)), 2),
            round(100 * float(np.max(polyp_fracs)), 2),
        ],
        "mean_border_removed_pct": round(100 * float(np.mean(border_fracs)), 2),
        "kvasir_stem_overlap_count": len(stem_matches),
        "kvasir_sha256_exact_overlap_count": len(sha_matches),
        "existing_kvasir_depth_npy_hits": depth_hits,
        "fold_distribution_if_subset": {str(k): fold_dist[k] for k in sorted(fold_dist)},
        "matched_kvasir_sample_ids": sorted(set(matched_sample_ids)),
    }


def eval_oof_subset(subset_ids: set[str]) -> dict[str, Any]:
    """Evaluate existing Phase 3 5-fold OOF predictions strictly on sessile vs non-sessile Kvasir images."""
    cv_root = V2_ROOT / "phase3_cv_runs"
    out: dict[str, Any] = {}
    for cond, prob_key in [
        ("old_E", "probs_k1"),
        ("baseline_E_new", "probs_k1"),
        ("baseline_E_new", "probs_k5_hybrid"),
        ("proposed_12ch", "probs_k1"),
        ("proposed_12ch", "probs_k5_hybrid"),
    ]:
        sess_p, sess_t, non_p, non_t = [], [], [], []
        for f in range(5):
            npz_path = cv_root / cond / f"fold_{f}" / "oof_predictions.npz"
            if not npz_path.is_file():
                continue
            with np.load(npz_path) as z:
                sids = z["sample_ids"].astype(str)
                tgts = z["targets"].astype(np.int64)
                probs = z[prob_key].astype(np.float32)
            for sid, pr, tg in zip(sids, probs, tgts):
                if sid in subset_ids:
                    sess_p.append(pr)
                    sess_t.append(tg)
                else:
                    non_p.append(pr)
                    non_t.append(tg)

        def _score(ps_list, ts_list, th=0.5):
            ps = np.stack(ps_list, axis=0)
            ts = np.stack(ts_list, axis=0)
            pr_b = (ps >= th).astype(np.int64)
            tp = int(((pr_b == 1) & (ts == 1)).sum())
            fp = int(((pr_b == 1) & (ts == 0)).sum())
            fn = int(((pr_b == 0) & (ts == 1)).sum())
            iou = tp / max(1, tp + fp + fn)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            img_ious = []
            for a, b in zip(pr_b, ts):
                tpi = int(((a == 1) & (b == 1)).sum())
                fpi = int(((a == 1) & (b == 0)).sum())
                fni = int(((a == 0) & (b == 1)).sum())
                img_ious.append(tpi / (tpi + fpi + fni) if (tpi + fpi + fni) > 0 else 0.0)
            arr = np.array(img_ious)
            return {
                "count": len(img_ious),
                "pooled_polyp_iou": round(100 * iou, 2),
                "precision": round(100 * prec, 2),
                "recall": round(100 * rec, 2),
                "per_image_mean_iou": round(100 * float(arr.mean()), 2),
                "iou_zero_count": int((arr == 0.0).sum()),
            }

        key = f"{cond}__{prob_key}"
        out[key] = {
            "sessile_th050": _score(sess_p, sess_t, 0.50),
            "non_sessile_th050": _score(non_p, non_t, 0.50),
        }
        if cond == "proposed_12ch" and prob_key == "probs_k5_hybrid":
            out[key]["sessile_th070"] = _score(sess_p, sess_t, 0.70)
            out[key]["non_sessile_th070"] = _score(non_p, non_t, 0.70)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CV_SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        stem_to_fold = {r["sample_id"]: int(r["fold"]) for r in csv.DictReader(f)}

    kvasir_imgs = sorted([p for p in KVASIR_IMG.iterdir() if p.is_file()])
    kvasir_stems = {p.stem for p in kvasir_imgs}
    kvasir_sha_to_stem = {sha256_file(p): p.stem for p in kvasir_imgs}

    etis = audit_dataset("ETIS", ETIS_DIR, kvasir_stems, kvasir_sha_to_stem, stem_to_fold)
    sessile = audit_dataset("sessile-main-Kvasir-SEG", SESSILE_DIR, kvasir_stems, kvasir_sha_to_stem, stem_to_fold)

    sess_oof = {}
    if sessile["matched_kvasir_sample_ids"]:
        sess_oof = eval_oof_subset(set(sessile["matched_kvasir_sample_ids"]))

    result = {
        "etis_audit": {k: v for k, v in etis.items() if k != "matched_kvasir_sample_ids"},
        "sessile_audit": {k: v for k, v in sessile.items() if k != "matched_kvasir_sample_ids"},
        "sessile_kvasir_5fold_oof_phase3": sess_oof,
    }
    (OUT_DIR / "external_datasets_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Save exact sessile ID list for zero-leakage Phase 3.5 / Phase 4 evaluation
    (OUT_DIR / "sessile_kvasir_ids.json").write_text(
        json.dumps(sessile["matched_kvasir_sample_ids"], indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
