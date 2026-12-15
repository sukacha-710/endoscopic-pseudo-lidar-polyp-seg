#!/usr/bin/env python3
"""Phase 4C — Multi-Cluster Tight-ROI Stage 2 Zoom Evaluator (Kvasir Fold / CV5, CVC-ClinicDB, ETIS).

Fixes the global min/max bbox flaw discovered in Step 1 (where a single stray FP point stretched
the ROI box to 58-69% of the image!). Instead:
  1) Clusters Stage 1 candidate points (p >= 0.35) into connected spatial components in 2D pixel space.
  2) Keeps up to top-3 spatial clusters by probability mass.
  3) Extracts a TIGHT zoomed local 3D point cloud (1,024 pts, re-normalized to local unit sphere,
     typically 10%-30% of image area -> 4x-10x higher 3D point density!) for each cluster whose box <= 60% area.
  4) Runs Stage 2 Local-Zoom PointNet++ MSG Refiner independently on each cluster:
     - Sharpens tiny polyp boundaries (high local point density)
     - Rejects stray false-positive mucosal fold blobs!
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

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
P4C_ROOT = V2_ROOT / "phase4c"
POINTNET_REPO = WORKSPACE / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(P4_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import build_geo15_dataset as g15
import eval_multisampling_tta as tta_mod
import eval_external_cvc as cvc_mod
import models_v2
import step1_priority_s_eval as pri_s
import train_phase3_5 as tr35
import eval_etis_v2 as etis_v2
from modality_ablation.runner_common import seed_everything

ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_DEPTH_DIR = P4_ROOT / "etis_depth_v1_npy"


def propose_multicluster_rois(
    eval_px: np.ndarray,
    probs: np.ndarray,
    h: int,
    w: int,
    prob_th: float = 0.35,
    link_frac: float = 0.12,
    pad_frac: float = 0.08,
    min_box_frac: float = 0.26,
    max_roi_area: float = 0.60,
    max_clusters: int = 3,
) -> list[tuple[int, int, int, int, float]]:
    """Cluster Stage 1 high-prob points into spatial blobs and return tight zoomed ROI boxes."""
    cand_idx = np.flatnonzero(probs >= prob_th)
    if len(cand_idx) < 3:
        cand_idx = np.argsort(probs)[-8:]

    pts = eval_px[cand_idx].astype(np.float32)  # (M, 2)
    p_vals = probs[cand_idx]
    m = len(cand_idx)
    link_r2 = (link_frac * float(min(h, w))) ** 2

    # Simple BFS connected components in 2D pixel space
    diff = pts[:, None, :] - pts[None, :, :]
    adj = (diff[..., 0] ** 2 + diff[..., 1] ** 2) <= link_r2
    visited = np.zeros(m, dtype=bool)
    clusters: list[tuple[float, np.ndarray]] = []
    for i in range(m):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.flatnonzero(adj[u] & (~visited))
            for nb in nbrs:
                visited[nb] = True
                stack.append(int(nb))
        comp_arr = np.array(comp, dtype=np.int64)
        mass = float(p_vals[comp_arr].sum())
        clusters.append((mass, comp_arr))

    clusters.sort(key=lambda t: t[0], reverse=True)
    # Keep top clusters (drop 1-pt noise unless it's the only cluster)
    selected = []
    for mass, comp_arr in clusters:
        if len(comp_arr) >= 2 or len(selected) == 0:
            selected.append(comp_arr)
        if len(selected) >= max_clusters:
            break

    boxes: list[tuple[int, int, int, int, float]] = []
    min_w = int(round(min_box_frac * w))
    min_h = int(round(min_box_frac * h))
    for comp_arr in selected:
        c_pts = pts[comp_arr]
        x0, x1 = int(c_pts[:, 0].min()), int(c_pts[:, 0].max())
        y0, y1 = int(c_pts[:, 1].min()), int(c_pts[:, 1].max())
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        pad_x = max(int(round(pad_frac * w)), int(round(0.35 * bw)))
        pad_y = max(int(round(pad_frac * h)), int(round(0.35 * bh)))
        x0, x1 = max(0, x0 - pad_x), min(w - 1, x1 + pad_x)
        y0, y1 = max(0, y0 - pad_y), min(h - 1, y1 + pad_y)

        if (x1 - x0) < min_w:
            cx = (x0 + x1) // 2
            x0 = max(0, cx - min_w // 2)
            x1 = min(w - 1, x0 + min_w)
            x0 = max(0, x1 - min_w)
        if (y1 - y0) < min_h:
            cy = (y0 + y1) // 2
            y0 = max(0, cy - min_h // 2)
            y1 = min(h - 1, y0 + min_h)
            y0 = max(0, y1 - min_h)

        area_frac = float((x1 - x0 + 1) * (y1 - y0 + 1)) / float(max(1, h * w))
        if area_frac <= max_roi_area:
            boxes.append((x0, y0, x1, y1, area_frac))
    return boxes


def run_multicluster_stage2(
    name: str,
    stage2_ckpts: list[Path],
    sample_ids: np.ndarray,
    eval_px: np.ndarray,
    stage1_probs: np.ndarray,
    targets: np.ndarray,
    dataset_kind: str,
    device: torch.device,
    k_passes: int = 6,
    seed: int = 0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run 1 or 5 Stage 2 models via Multi-Cluster Tight-ROI zoom; returns (metrics_dict, s2_probs, roi_mask)."""
    t0 = time.perf_counter()
    n = len(sample_ids)
    n_models = len(stage2_ckpts)

    models = []
    norms = []
    for cp in stage2_ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        m = models_v2.build_model(ck["arch"], input_channels=15, num_classes=2, input_points=1024).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        models.append(m)
        norms.append(ck["train_only_geo9_norm_params"])

    etis_img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()} if dataset_kind == "etis" else {}
    s2_probs = stage1_probs.copy()
    roi_masks = np.zeros((n, 1024), dtype=bool)
    box_areas = []
    n_boxes_total = 0
    rng = np.random.default_rng(seed + 8888)

    for i, sid in enumerate(sample_ids):
        if dataset_kind == "kvasir":
            img_path, _ = v2.find_image_and_mask(str(sid))
            depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        elif dataset_kind == "cvc":
            img_path = cvc_mod.CVC_IMG_DIR / f"{sid}.png"
            depth_path = cvc_mod.CVC_DEPTH_DIR / f"{sid}_depth.npy"
        else:
            img_path = etis_img_map[str(sid)]
            depth_path = ETIS_DEPTH_DIR / f"{sid}_depth.npy"

        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        boxes = propose_multicluster_rois(eval_px[i], stage1_probs[i], h, w)
        if not boxes:
            continue

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        _, raw9_map = g15.compute_geo9_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        xyz_flat = xyz.reshape(-1, 3)
        nrm_flat = normals.reshape(-1, 3)
        raw9_flat = raw9_map.reshape(-1, 9)
        px_x_flat = xx.reshape(-1)
        px_y_flat = yy.reshape(-1)

        acc_prob = np.zeros(1024, dtype=np.float32)
        acc_cnt = np.zeros(1024, dtype=np.float32)

        for x0, y0, x1, y1, af in boxes:
            in_eval = (
                (eval_px[i, :, 0] >= x0) & (eval_px[i, :, 0] <= x1) &
                (eval_px[i, :, 1] >= y0) & (eval_px[i, :, 1] <= y1)
            )
            if int(in_eval.sum()) < 2:
                continue
            roi_2d = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            roi_valid = np.flatnonzero((valid & roi_2d).reshape(-1))
            if len(roi_valid) < 64:
                continue

            box_areas.append(af)
            n_boxes_total += 1

            # Pre-sample K=k_passes zoomed clouds for this box (shared across ensemble members)
            draws_pts = np.zeros((k_passes, 1024, 3), dtype=np.float32)
            draws_nrm = np.zeros((k_passes, 1024, 3), dtype=np.float32)
            draws_raw9 = np.zeros((k_passes, 1024, 9), dtype=np.float32)
            xy_list = []
            for k_i in range(k_passes):
                sel = rng.choice(roi_valid, size=1024, replace=len(roi_valid) < 1024)
                draws_pts[k_i] = v2.normalize_points(xyz_flat[sel])
                draws_nrm[k_i] = nrm_flat[sel]
                draws_raw9[k_i] = raw9_flat[sel]
                xy_list.append(np.stack([px_x_flat[sel], px_y_flat[sel]], axis=-1))

            src_xy = np.concatenate(xy_list, axis=0)
            q_xy = eval_px[i, in_eval]
            box_prob_sum = np.zeros(int(in_eval.sum()), dtype=np.float32)

            for m_idx, (mdl, nrm_p) in enumerate(zip(models, norms)):
                s9_d = g15.apply_geo9_norm(draws_raw9, nrm_p)
                clouds = np.concatenate([draws_pts, draws_nrm, s9_d], axis=-1).astype(np.float32)
                for k_i in range(k_passes):
                    clouds[k_i] = tr35.transform_pc_general(
                        clouds[k_i], 2.0 * np.pi * (k_i / float(k_passes)), flip_x=(k_i % 2 == 1), has_xyz_copy=False
                    )
                with torch.no_grad():
                    seed_everything(seed + m_idx * 1000 + i)
                    pl = []
                    for st in range(0, k_passes, 3):
                        bx = torch.from_numpy(clouds[st:st + 3]).to(device).transpose(2, 1).contiguous()
                        lp, _ = mdl(bx)
                        pl.append(torch.exp(lp[:, :, 1]).cpu().numpy())
                    pk = np.concatenate(pl, axis=0)
                box_prob_sum += tta_mod.knn_interpolate_2d(q_xy, src_xy, pk.reshape(-1), k=5)

            acc_prob[in_eval] += box_prob_sum / float(n_models)
            acc_cnt[in_eval] += 1.0

        updated = acc_cnt > 0
        if np.any(updated):
            roi_masks[i] = updated
            s2_probs[i, updated] = acc_prob[updated] / acc_cnt[updated]

    res: dict[str, Any] = {
        "name": name,
        "num_images": n,
        "num_stage2_models": n_models,
        "zoomed_images_count": int(roi_masks.any(axis=1).sum()),
        "total_cluster_boxes": n_boxes_total,
        "mean_box_area_frac": round(float(np.mean(box_areas)), 4) if box_areas else 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "stage1_th050": pri_s.metrics_at_threshold(stage1_probs, targets, 0.50),
        "stage1_size_bins": etis_v2.stratified_etis_size_stats((stage1_probs >= 0.50).astype(np.int64), targets),
        "blends": {},
    }

    print(
        f"\n=== [{name}] Multi-Cluster Stage 2 Zoom ({res['zoomed_images_count']}/{n} imgs, "
        f"{n_boxes_total} boxes, mean box area={res['mean_box_area_frac']*100:.1f}%) ===",
        flush=True,
    )
    b = res["stage1_th050"]
    bs = res["stage1_size_bins"].get("1_31_pts", {})
    print(
        f"  Stage 1 (0.50) : IoU={b['polyp_iou']*100:.2f}% (P={b['polyp_precision']*100:.1f} R={b['polyp_recall']*100:.1f} img={b['per_image_mean_polyp_iou']*100:.2f}% z={b['per_image_iou_zero_count']}) | "
        f"1-31pts={bs.get('pooled_polyp_iou')}% (P={bs.get('precision')} R={bs.get('recall')})",
        flush=True,
    )
    for alpha in (0.3, 0.5, 0.7, 1.0):
        bl = stage1_probs.copy()
        bl[roi_masks] = alpha * s2_probs[roi_masks] + (1.0 - alpha) * stage1_probs[roi_masks]
        m = pri_s.metrics_at_threshold(bl, targets, 0.50)
        sb = etis_v2.stratified_etis_size_stats((bl >= 0.50).astype(np.int64), targets)
        res["blends"][f"alpha_{alpha:.1f}_th050"] = {"overall": m, "size_bins": sb}
        sm = sb.get("1_31_pts", {})
        print(
            f"  Stage 2 a={alpha:.1f}  : IoU={m['polyp_iou']*100:.2f}% (P={m['polyp_precision']*100:.1f} R={m['polyp_recall']*100:.1f} img={m['per_image_mean_polyp_iou']*100:.2f}% z={m['per_image_iou_zero_count']}) | "
            f"1-31pts={sm.get('pooled_polyp_iou')}% (P={sm.get('precision')} R={sm.get('recall')})",
            flush=True,
        )
    return res, s2_probs, roi_masks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("fold0_screen", "cv5_full"), default="fold0_screen")
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--k-passes", type=int, default=6)
    args = p.parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    raw15_kv = np.load(P35_ROOT / "datasets/kvasir_raw15_fixed1024.npz")
    id_to_px = {str(s): raw15_kv["pixel_xy"][i] for i, s in enumerate(raw15_kv["sample_ids"].astype(str))}
    s1_cv_dir = P35_ROOT / "cv_runs/proposed_v2_msg_geo15_180ep"

    out_doc: dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat(), "mode": args.mode}

    if args.mode == "fold0_screen":
        ck0 = [args.stage2_dir / "fold_0/stage2_final_ema_checkpoint.pth"]
        oof0 = np.load(s1_cv_dir / "fold_0/oof_predictions.npz")
        kv_ids = oof0["sample_ids"].astype(str)
        kv_px = np.stack([id_to_px[s] for s in kv_ids], axis=0)
        kv_res, _, _ = run_multicluster_stage2(
            "Kvasir_Fold0", ck0, kv_ids, kv_px,
            np.asarray(oof0["probs_hybrid_rf"], dtype=np.float32),
            np.asarray(oof0["targets"], dtype=np.int64),
            "kvasir", device, k_passes=args.k_passes, seed=0,
        )
        out_doc["kvasir_fold0"] = kv_res

        etis_npz = np.load(P4_ROOT / "datasets/etis_raw15_test.npz")
        etis_ens = np.load(P4_ROOT / "etis_proposed_v2_ensemble_probs.npz")
        etis_res, _, _ = run_multicluster_stage2(
            "ETIS_Stage2_Fold0_on_S1Ens", ck0,
            etis_npz["sample_ids"].astype(str),
            np.asarray(etis_npz["pixel_xy"], dtype=np.int32),
            np.asarray(etis_ens["probs_hybrid_rf"], dtype=np.float32),
            np.asarray(etis_npz["point_labels"], dtype=np.int64),
            "etis", device, k_passes=args.k_passes, seed=0,
        )
        out_doc["etis_fold0_screen"] = etis_res

        cvc_npz = np.load(P35_ROOT / "datasets/cvc_raw15_test.npz")
        cvc_ens = np.load(P35_ROOT / "final_report/cvc_proposed_v2_ensemble_k1_dih8.npz")
        cvc_res, _, _ = run_multicluster_stage2(
            "CVC_Stage2_Fold0_on_S1Dih8", ck0,
            cvc_npz["sample_ids"].astype(str),
            np.asarray(cvc_npz["pixel_xy"], dtype=np.int32),
            np.asarray(cvc_ens["probs_dihedral8"], dtype=np.float32),
            np.asarray(cvc_npz["point_labels"], dtype=np.int64),
            "cvc", device, k_passes=args.k_passes, seed=0,
        )
        out_doc["cvc_fold0_screen"] = cvc_res
    else:
        # Full leak-free 5-fold CV OOF + 5-Model Ensemble on ETIS & CVC
        fold_s1, fold_s2, fold_mask, fold_tgts, fold_ids = [], [], [], [], []
        for f in range(5):
            oof = np.load(s1_cv_dir / f"fold_{f}/oof_predictions.npz")
            ids_f = oof["sample_ids"].astype(str)
            px_f = np.stack([id_to_px[s] for s in ids_f], axis=0)
            s1_p = np.asarray(oof["probs_hybrid_rf"], dtype=np.float32)
            tgts_f = np.asarray(oof["targets"], dtype=np.int64)
            _, s2_p, rm_f = run_multicluster_stage2(
                f"Kvasir_Fold{f}", [args.stage2_dir / f"fold_{f}/stage2_final_ema_checkpoint.pth"],
                ids_f, px_f, s1_p, tgts_f, "kvasir", device, k_passes=args.k_passes, seed=f * 100,
            )
            fold_s1.append(s1_p); fold_s2.append(s2_p); fold_mask.append(rm_f)
            fold_tgts.append(tgts_f); fold_ids.append(ids_f)

        cv_blends = {}
        for alpha in (0.3, 0.5, 0.7, 1.0):
            ps_list = []
            for s1_p, s2_p, rm_f in zip(fold_s1, fold_s2, fold_mask):
                bl = s1_p.copy()
                bl[rm_f] = alpha * s2_p[rm_f] + (1.0 - alpha) * s1_p[rm_f]
                ps_list.append(bl)
            cv_blends[f"alpha_{alpha:.1f}"] = pri_s.nested_cv_threshold_calibration(ps_list, fold_tgts)
            cal = cv_blends[f"alpha_{alpha:.1f}"]
            print(
                f"  [Kvasir CV5 Stage2 a={alpha:.1f}] th=0.50 -> {cal['th_050_fold_agg']['polyp_iou_mean']*100:.2f}±{cal['th_050_fold_agg']['polyp_iou_std']*100:.2f}% "
                f"(img={cal['th_050_fold_agg']['per_image_mean_polyp_iou_mean']*100:.2f}%) | "
                f"Nested Cal -> {cal['nested_calibrated_fold_agg']['polyp_iou_mean']*100:.2f}±{cal['nested_calibrated_fold_agg']['polyp_iou_std']*100:.2f}% "
                f"(th={cal['global_5fold_oof_optimal_th']})",
                flush=True,
            )
        out_doc["kvasir_cv5"] = cv_blends

        np.savez_compressed(
            args.output_json.parent / "kvasir_cv5_stage2_multicluster_oof.npz",
            sample_ids=np.concatenate(fold_ids, axis=0),
            targets=np.concatenate(fold_tgts, axis=0),
            probs_stage1=np.concatenate(fold_s1, axis=0),
            probs_stage2=np.concatenate(fold_s2, axis=0),
            roi_masks=np.concatenate(fold_mask, axis=0),
        )

        # 5-Model Stage 2 Ensemble on ETIS & CVC (evaluated at th=0.50 AND Kvasir-calibrated threshold!)
        ck_all = [args.stage2_dir / f"fold_{f}/stage2_final_ema_checkpoint.pth" for f in range(5)]
        etis_npz = np.load(P4_ROOT / "datasets/etis_raw15_test.npz")
        etis_ens = np.load(P4_ROOT / "etis_proposed_v2_ensemble_probs.npz")
        e_s1 = np.asarray(etis_ens["probs_hybrid_rf"], dtype=np.float32)
        e_tgts = np.asarray(etis_npz["point_labels"], dtype=np.int64)
        etis_res, e_s2, e_rm = run_multicluster_stage2(
            "ETIS_5Ens_Stage2", ck_all,
            etis_npz["sample_ids"].astype(str),
            np.asarray(etis_npz["pixel_xy"], dtype=np.int32),
            e_s1, e_tgts, "etis", device, k_passes=args.k_passes, seed=0,
        )
        # Add Kvasir-OOF calibrated threshold evaluation zero-shot on ETIS
        etis_res["kvasir_cal_blends"] = {}
        for alpha in (0.3, 0.5, 0.7):
            k_th = float(cv_blends[f"alpha_{alpha:.1f}"]["global_5fold_oof_optimal_th"])
            bl = e_s1.copy()
            bl[e_rm] = alpha * e_s2[e_rm] + (1.0 - alpha) * e_s1[e_rm]
            m = pri_s.metrics_at_threshold(bl, e_tgts, k_th)
            sb = etis_v2.stratified_etis_size_stats((bl >= k_th).astype(np.int64), e_tgts)
            etis_res["kvasir_cal_blends"][f"alpha_{alpha:.1f}_th{k_th:.2f}"] = {"threshold": k_th, "overall": m, "size_bins": sb}
            print(
                f"  [ETIS 5-Ens Cal] a={alpha:.1f} th={k_th:.2f}: IoU={m['polyp_iou']*100:.2f}% "
                f"(P={m['polyp_precision']*100:.1f} R={m['polyp_recall']*100:.1f} img={m['per_image_mean_polyp_iou']*100:.2f}% z={m['per_image_iou_zero_count']})",
                flush=True,
            )
        out_doc["etis_5ens"] = etis_res
        np.savez_compressed(
            args.output_json.parent / "etis_5ens_stage2_multicluster_probs.npz",
            sample_ids=etis_npz["sample_ids"], targets=e_tgts,
            probs_stage1=e_s1, probs_stage2=e_s2, roi_masks=e_rm,
        )

        cvc_npz = np.load(P35_ROOT / "datasets/cvc_raw15_test.npz")
        cvc_ens = np.load(P35_ROOT / "final_report/cvc_proposed_v2_ensemble_k1_dih8.npz")
        c_s1 = np.asarray(cvc_ens["probs_dihedral8"], dtype=np.float32)
        c_tgts = np.asarray(cvc_npz["point_labels"], dtype=np.int64)
        cvc_res, c_s2, c_rm = run_multicluster_stage2(
            "CVC_5Ens_Stage2", ck_all,
            cvc_npz["sample_ids"].astype(str),
            np.asarray(cvc_npz["pixel_xy"], dtype=np.int32),
            c_s1, c_tgts, "cvc", device, k_passes=args.k_passes, seed=0,
        )
        cvc_res["kvasir_cal_blends"] = {}
        for alpha in (0.3, 0.5, 0.7):
            k_th = float(cv_blends[f"alpha_{alpha:.1f}"]["global_5fold_oof_optimal_th"])
            bl = c_s1.copy()
            bl[c_rm] = alpha * c_s2[c_rm] + (1.0 - alpha) * c_s1[c_rm]
            m = pri_s.metrics_at_threshold(bl, c_tgts, k_th)
            sb = etis_v2.stratified_etis_size_stats((bl >= k_th).astype(np.int64), c_tgts)
            cvc_res["kvasir_cal_blends"][f"alpha_{alpha:.1f}_th{k_th:.2f}"] = {"threshold": k_th, "overall": m, "size_bins": sb}
            print(
                f"  [CVC 5-Ens Cal]  a={alpha:.1f} th={k_th:.2f}: IoU={m['polyp_iou']*100:.2f}% "
                f"(P={m['polyp_precision']*100:.1f} R={m['polyp_recall']*100:.1f} img={m['per_image_mean_polyp_iou']*100:.2f}% z={m['per_image_iou_zero_count']})",
                flush=True,
            )
        out_doc["cvc_5ens"] = cvc_res
        np.savez_compressed(
            args.output_json.parent / "cvc_5ens_stage2_multicluster_probs.npz",
            sample_ids=cvc_npz["sample_ids"], targets=c_tgts,
            probs_stage1=c_s1, probs_stage2=c_s2, roi_masks=c_rm,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Multi-Cluster Stage 2 eval to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
