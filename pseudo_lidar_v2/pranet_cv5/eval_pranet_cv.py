#!/usr/bin/env python3
"""Comprehensive leak-zero 5-fold CV & external evaluator for 2D RGB PraNet.

Evaluates strictly leak-zero `final_checkpoint.pth` (epoch 50) across:
  - Kvasir-SEG 5-Fold CV OOF (N=1,000) + Sessile (n=196) vs Non-Sessile (n=804) + size bins + fold mean±SD
  - External CVC-ClinicDB (N=612, 5-Model Ensemble Zero-Shot + single-fold mean±SD + size bins)
  - External ETIS-LaribPolypDB (N=196, 5-Model Ensemble Zero-Shot + single-fold mean±SD + size bins)

Computes BOTH:
  (1) 2D full-pixel metrics at exact original resolution (mDice, mIoU, Pooled IoU, MAE, P, R, IoU=0)
  (2) Exact 1,024-point metrics matching Phase 4C 3D & Polyp-DAM (`pixel_xy`, `point_labels`)

Runs exact paired statistical tests (Two-Sided Wilcoxon, Paired Bootstrap 95% CI, Exact McNemar)
against Phase 4C 3D (`Proposed v2 + Stage 2 Zoom, a=0.3, th=0.50`) and all 3 Polyp-DAM CV conditions.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path("/home/stanaka/research_master")
POLYPDAM_DIR = WORKSPACE / "pseudo_lidar_v2/polyp_dam_repro"
POLYPDAM_EVAL = POLYPDAM_DIR / "eval_results"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(POLYPDAM_DIR))

from train_pranet_cv import build_pranet_offline, predict_pranet_prob_maps  # noqa: E402
from data.polyp_dataset import (  # noqa: E402
    SESSILE_IDS_JSON,
    build_cvc_records,
    build_etis_records,
    build_kvasir_records,
    load_cv_folds,
)
from metrics import compute_2d_metrics_from_probs  # noqa: E402
from eval_polyp_dam_cv import (  # noqa: E402
    extract_1024pt_probs_and_targets,
    load_phase4c_probs_aligned,
    paired_test_1024,
    summarize_1024_subset,
    summarize_size_bins_1024,
)


def load_fold_pranet(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_pranet_offline(pretrained=False, in_channels=3)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_npz_aligned(npz_path: Path, target_sids: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    sids = [str(s) for s in z["sample_ids"]]
    idx_map = {s: i for i, s in enumerate(sids)}
    order = [idx_map[s] for s in target_sids]
    return z["probs"][order].astype(np.float32), z["targets"][order].astype(np.int64)


def strip_per_img(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("per_image_")}


def agg_sf(sf_list: List[dict]) -> dict:
    keys = ["2d_mDice", "2d_mIoU", "2d_pooled_iou", "2d_mae", "1024pt_pooled_iou", "1024pt_mean_img_iou"]
    return {
        k: {"mean": float(np.mean([x[k] for x in sf_list])), "sd": float(np.std([x[k] for x in sf_list], ddof=1))}
        for k in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--ckpt_name", type=str, default="final_checkpoint.pth")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    runs_dir = ROOT / "runs" / "cv5_rgb_only"
    out_dir = ROOT / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_map = load_cv_folds()
    sessile_set = set(json.loads(SESSILE_IDS_JSON.read_text(encoding="utf-8")))

    kvasir_recs = build_kvasir_records()
    cvc_recs = build_cvc_records()
    etis_recs = build_etis_records()

    models = []
    for f in range(5):
        p = runs_dir / f"fold_{f}" / args.ckpt_name
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        models.append(load_fold_pranet(p, device=device))

    print(f"================ Evaluating PraNet 5-Fold CV ({args.ckpt_name}) ================", flush=True)

    # 1) Kvasir-SEG 5-Fold CV OOF (N=1,000)
    oof_probs_by_sid: Dict[str, np.ndarray] = {}
    oof_gts_by_sid: Dict[str, np.ndarray] = {}
    fold_summaries = []

    for f in range(5):
        f_recs = [r for r in kvasir_recs if folds_map[r.sample_id] == f]
        f_sids, f_probs, f_gts = predict_pranet_prob_maps([models[f]], f_recs, device=device, img_size=352)
        for s, pr, gt in zip(f_sids, f_probs, f_gts):
            oof_probs_by_sid[s] = pr
            oof_gts_by_sid[s] = gt
        m2_f = compute_2d_metrics_from_probs(f_probs, f_gts, threshold=0.50)
        p1_f, t1_f = extract_1024pt_probs_and_targets(f_sids, f_probs, "kvasir")
        s1_f = summarize_1024_subset(p1_f, t1_f, np.ones(len(f_sids), dtype=bool), th=0.50)
        fold_summaries.append({
            "fold": f,
            "2d_mDice": m2_f["mDice"],
            "2d_mIoU": m2_f["mIoU"],
            "2d_pooled_iou": m2_f["pooled_polyp_iou"],
            "2d_mae": m2_f["mae"],
            "1024pt_pooled_iou": s1_f["pooled_polyp_iou"],
            "1024pt_mean_img_iou": s1_f["mean_image_iou_all"],
            "1024pt_iou_zero": s1_f["iou_zero_pos_gt"],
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
        out_dir / "pranet_rgb_kvasir_oof_1024pt.npz",
        sample_ids=np.array(kv_sids),
        probs=kv_p1024,
        targets=kv_t1024,
    )
    kv_fold_stats = agg_sf(fold_summaries)
    kv_1024_all = summarize_1024_subset(kv_p1024, kv_t1024, np.ones(len(kv_sids), bool))

    print(
        f"  [Kvasir OOF N=1000] 2D mDice={kv_2d_all['mDice']*100:.2f}% mIoU={kv_2d_all['mIoU']*100:.2f}% "
        f"pool2D={kv_2d_all['pooled_polyp_iou']*100:.2f}% MAE={kv_2d_all['mae']:.4f} | "
        f"1024pt pool={kv_1024_all['pooled_polyp_iou']*100:.2f}% img={kv_1024_all['mean_image_iou_all']*100:.2f}% "
        f"z={kv_1024_all['iou_zero_pos_gt']} "
        f"(fold mean±SD {kv_fold_stats['1024pt_pooled_iou']['mean']*100:.2f}±{kv_fold_stats['1024pt_pooled_iou']['sd']*100:.2f}%)",
        flush=True,
    )

    # 2) External CVC-ClinicDB (N=612, 5-Ens + single-fold)
    cvc_sids, cvc_probs_ens, cvc_gts = predict_pranet_prob_maps(models, cvc_recs, device=device, img_size=352)
    cvc_2d_ens = compute_2d_metrics_from_probs(cvc_probs_ens, cvc_gts, threshold=0.50)
    cvc_p1024_ens, cvc_t1024 = extract_1024pt_probs_and_targets(cvc_sids, cvc_probs_ens, "cvc")
    np.savez_compressed(
        out_dir / "pranet_rgb_cvc_5ens_1024pt.npz",
        sample_ids=np.array(cvc_sids),
        probs=cvc_p1024_ens,
        targets=cvc_t1024,
    )

    cvc_single_folds = []
    for f in range(5):
        _, fp_list, _ = predict_pranet_prob_maps([models[f]], cvc_recs, device=device, img_size=352)
        m2_sf = compute_2d_metrics_from_probs(fp_list, cvc_gts, threshold=0.50)
        p1_sf, t1_sf = extract_1024pt_probs_and_targets(cvc_sids, fp_list, "cvc")
        s1_sf = summarize_1024_subset(p1_sf, t1_sf, np.ones(len(cvc_sids), bool))
        cvc_single_folds.append({
            "fold": f,
            "2d_mDice": m2_sf["mDice"],
            "2d_mIoU": m2_sf["mIoU"],
            "2d_pooled_iou": m2_sf["pooled_polyp_iou"],
            "2d_mae": m2_sf["mae"],
            "1024pt_pooled_iou": s1_sf["pooled_polyp_iou"],
            "1024pt_mean_img_iou": s1_sf["mean_image_iou_all"],
            "1024pt_iou_zero": s1_sf["iou_zero_pos_gt"],
        })
    cvc_1024_ens = summarize_1024_subset(cvc_p1024_ens, cvc_t1024, np.ones(len(cvc_sids), bool))
    cvc_sf_stats = agg_sf(cvc_single_folds)
    print(
        f"  [External CVC N=612 5-Ens] 2D mDice={cvc_2d_ens['mDice']*100:.2f}% mIoU={cvc_2d_ens['mIoU']*100:.2f}% "
        f"pool2D={cvc_2d_ens['pooled_polyp_iou']*100:.2f}% MAE={cvc_2d_ens['mae']:.4f} | "
        f"1024pt pool={cvc_1024_ens['pooled_polyp_iou']*100:.2f}% img={cvc_1024_ens['mean_image_iou_all']*100:.2f}% "
        f"z={cvc_1024_ens['iou_zero_pos_gt']} "
        f"(sf {cvc_sf_stats['1024pt_pooled_iou']['mean']*100:.2f}±{cvc_sf_stats['1024pt_pooled_iou']['sd']*100:.2f}%)",
        flush=True,
    )

    # 3) External ETIS-LaribPolypDB (N=196, 5-Ens + single-fold)
    etis_sids, etis_probs_ens, etis_gts = predict_pranet_prob_maps(models, etis_recs, device=device, img_size=352)
    etis_2d_ens = compute_2d_metrics_from_probs(etis_probs_ens, etis_gts, threshold=0.50)
    etis_p1024_ens, etis_t1024 = extract_1024pt_probs_and_targets(etis_sids, etis_probs_ens, "etis")
    np.savez_compressed(
        out_dir / "pranet_rgb_etis_5ens_1024pt.npz",
        sample_ids=np.array(etis_sids),
        probs=etis_p1024_ens,
        targets=etis_t1024,
    )

    etis_single_folds = []
    for f in range(5):
        _, fp_list, _ = predict_pranet_prob_maps([models[f]], etis_recs, device=device, img_size=352)
        m2_sf = compute_2d_metrics_from_probs(fp_list, etis_gts, threshold=0.50)
        p1_sf, t1_sf = extract_1024pt_probs_and_targets(etis_sids, fp_list, "etis")
        s1_sf = summarize_1024_subset(p1_sf, t1_sf, np.ones(len(etis_sids), bool))
        etis_single_folds.append({
            "fold": f,
            "2d_mDice": m2_sf["mDice"],
            "2d_mIoU": m2_sf["mIoU"],
            "2d_pooled_iou": m2_sf["pooled_polyp_iou"],
            "2d_mae": m2_sf["mae"],
            "1024pt_pooled_iou": s1_sf["pooled_polyp_iou"],
            "1024pt_mean_img_iou": s1_sf["mean_image_iou_all"],
            "1024pt_iou_zero": s1_sf["iou_zero_pos_gt"],
        })
    etis_1024_ens = summarize_1024_subset(etis_p1024_ens, etis_t1024, np.ones(len(etis_sids), bool))
    etis_sf_stats = agg_sf(etis_single_folds)
    print(
        f"  [External ETIS N=196 5-Ens] 2D mDice={etis_2d_ens['mDice']*100:.2f}% mIoU={etis_2d_ens['mIoU']*100:.2f}% "
        f"pool2D={etis_2d_ens['pooled_polyp_iou']*100:.2f}% MAE={etis_2d_ens['mae']:.4f} | "
        f"1024pt pool={etis_1024_ens['pooled_polyp_iou']*100:.2f}% img={etis_1024_ens['mean_image_iou_pos_gt']*100:.2f}% "
        f"z={etis_1024_ens['iou_zero_pos_gt']} "
        f"(sf {etis_sf_stats['1024pt_pooled_iou']['mean']*100:.2f}±{etis_sf_stats['1024pt_pooled_iou']['sd']*100:.2f}%)",
        flush=True,
    )

    # 4) Load Phase 4C 3D & all 3 Polyp-DAM CV conditions for exact paired statistical tests
    methods_probs: Dict[str, Dict[str, np.ndarray]] = {
        "pranet_rgb": {"kvasir": kv_p1024, "cvc": cvc_p1024_ens, "etis": etis_p1024_ens},
    }

    p4c_kv_p, p4c_kv_t = load_phase4c_probs_aligned("kvasir", kv_sids, alpha=0.3)
    p4c_cvc_p, p4c_cvc_t = load_phase4c_probs_aligned("cvc", cvc_sids, alpha=0.3)
    p4c_etis_p, p4c_etis_t = load_phase4c_probs_aligned("etis", etis_sids, alpha=0.3)
    assert np.array_equal(p4c_kv_t, kv_t1024), "Kvasir target mismatch vs Phase 4C!"
    assert np.array_equal(p4c_cvc_t, cvc_t1024), "CVC target mismatch vs Phase 4C!"
    assert np.array_equal(p4c_etis_t, etis_t1024), "ETIS target mismatch vs Phase 4C!"
    methods_probs["p4c_3d"] = {"kvasir": p4c_kv_p, "cvc": p4c_cvc_p, "etis": p4c_etis_p}

    for mode in ("depth_only", "rgb_depth", "rgb_only"):
        p_kv, t_kv = load_npz_aligned(POLYPDAM_EVAL / f"{mode}_kvasir_oof_1024pt.npz", kv_sids)
        p_cvc, t_cvc = load_npz_aligned(POLYPDAM_EVAL / f"{mode}_cvc_5ens_1024pt.npz", cvc_sids)
        p_etis, t_etis = load_npz_aligned(POLYPDAM_EVAL / f"{mode}_etis_5ens_1024pt.npz", etis_sids)
        assert np.array_equal(t_kv, kv_t1024) and np.array_equal(t_cvc, cvc_t1024) and np.array_equal(t_etis, etis_t1024)
        methods_probs[f"polypdam_{mode}"] = {"kvasir": p_kv, "cvc": p_cvc, "etis": p_etis}

    print("\n[OK] 100.0% exact target alignment verified across Phase 4C, Polyp-DAM (3 modes), and PraNet (1,808 images)!", flush=True)

    pairs = [
        ("3D_Phase4C_vs_2D_PraNet", "p4c_3d", "pranet_rgb"),
        ("2D_PraNet_vs_PolypDAM_RGBOnly", "pranet_rgb", "polypdam_rgb_only"),
        ("2D_PraNet_vs_PolypDAM_RGBDepth", "pranet_rgb", "polypdam_rgb_depth"),
        ("2D_PraNet_vs_PolypDAM_DepthOnly", "pranet_rgb", "polypdam_depth_only"),
    ]

    print("\n================ Paired Statistical Tests (1,024-pt, th=0.50) ================", flush=True)
    stat_tests = {}
    for pname, tag_a, tag_b in pairs:
        stat_tests[pname] = {}
        pa_kv = (methods_probs[tag_a]["kvasir"] >= 0.50).astype(np.int64)
        pb_kv = (methods_probs[tag_b]["kvasir"] >= 0.50).astype(np.int64)
        stat_tests[pname]["kvasir_all"] = paired_test_1024(f"{pname} | Kvasir All", pa_kv, pb_kv, kv_t1024)
        stat_tests[pname]["kvasir_non_sessile"] = paired_test_1024(
            f"{pname} | Kvasir Non-Sessile", pa_kv[~kv_is_sess], pb_kv[~kv_is_sess], kv_t1024[~kv_is_sess]
        )
        stat_tests[pname]["kvasir_sessile"] = paired_test_1024(
            f"{pname} | Kvasir Sessile", pa_kv[kv_is_sess], pb_kv[kv_is_sess], kv_t1024[kv_is_sess]
        )

        pa_cvc = (methods_probs[tag_a]["cvc"] >= 0.50).astype(np.int64)
        pb_cvc = (methods_probs[tag_b]["cvc"] >= 0.50).astype(np.int64)
        stat_tests[pname]["cvc_external"] = paired_test_1024(f"{pname} | CVC External", pa_cvc, pb_cvc, cvc_t1024)

        pa_etis = (methods_probs[tag_a]["etis"] >= 0.50).astype(np.int64)
        pb_etis = (methods_probs[tag_b]["etis"] >= 0.50).astype(np.int64)
        stat_tests[pname]["etis_external"] = paired_test_1024(f"{pname} | ETIS External", pa_etis, pb_etis, etis_t1024)

        for _, t in stat_tests[pname].items():
            print(
                f"  [{t['comparison']:48s}] A={t['a_pooled_pct']:5.2f}% vs B={t['b_pooled_pct']:5.2f}% "
                f"(dPool={t['delta_pooled_pt']:+6.2f}pt {t['delta_pooled_ci95']}) | "
                f"dImg={t['delta_img_mean_pt']:+6.2f}pt p={t['wilcoxon_p']:.2e} z=({t['iou_zero_a']} vs {t['iou_zero_b']})",
                flush=True,
            )

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "PraNet (Res2Net-50_v1b_26w_4s ImageNet pretrained, 32.55M params)",
        "checkpoint_evaluated": args.ckpt_name,
        "kvasir_oof": {
            "2d_all": strip_per_img(kv_2d_all),
            "2d_sessile": strip_per_img(kv_2d_sess),
            "2d_non_sessile": strip_per_img(kv_2d_nonsess),
            "1024pt_all": kv_1024_all,
            "1024pt_sessile": summarize_1024_subset(kv_p1024, kv_t1024, kv_is_sess),
            "1024pt_non_sessile": summarize_1024_subset(kv_p1024, kv_t1024, ~kv_is_sess),
            "1024pt_size_bins": summarize_size_bins_1024(kv_p1024, kv_t1024),
            "per_fold": fold_summaries,
            "fold_mean_sd": kv_fold_stats,
        },
        "cvc_external": {
            "2d_5ens": strip_per_img(cvc_2d_ens),
            "1024pt_5ens": cvc_1024_ens,
            "1024pt_size_bins": summarize_size_bins_1024(cvc_p1024_ens, cvc_t1024),
            "single_fold_per_fold": cvc_single_folds,
            "single_fold_mean_sd": cvc_sf_stats,
        },
        "etis_external": {
            "2d_5ens": strip_per_img(etis_2d_ens),
            "1024pt_5ens": etis_1024_ens,
            "1024pt_size_bins": summarize_size_bins_1024(etis_p1024_ens, etis_t1024),
            "single_fold_per_fold": etis_single_folds,
            "single_fold_mean_sd": etis_sf_stats,
        },
        "paired_statistical_tests_th050": stat_tests,
    }
    out_json = out_dir / "pranet_cv5_full_eval.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete PraNet 5-fold CV evaluation JSON to {out_json}", flush=True)


if __name__ == "__main__":
    main()
