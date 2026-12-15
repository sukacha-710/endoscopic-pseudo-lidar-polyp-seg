#!/usr/bin/env python3
"""Evaluate Phase 3 5-fold CV baselines (Old E, Baseline E_new, Proposed 12ch + Priority S) on ETIS (196 images).

Provides a complete Phase 1 -> Phase 3 -> Phase 3.5 zero-shot comparison table on ETIS-LaribPolypDB,
100% consistent with CVC-ClinicDB and eval_etis_v2.py.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORKSPACE = Path("/home/stanaka/research_master")
V2_ROOT = WORKSPACE / "pseudo_lidar_v2"
P35_ROOT = V2_ROOT / "phase3_5"
P4_ROOT = V2_ROOT / "phase4_prep"
POINTNET_REPO = WORKSPACE / "Pointnet_Pointnet2_pytorch"

sys.path.insert(0, str(V2_ROOT))
sys.path.insert(0, str(P35_ROOT))
sys.path.insert(0, str(P4_ROOT))
sys.path.insert(0, str(POINTNET_REPO))

import build_kvasir_v2_dataset as v2
import step1_priority_s_eval as pri_s
import eval_etis_v2 as etis_v2
from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import seed_everything

ETIS_IMG_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/images"
ETIS_MASK_DIR = WORKSPACE / "dataset/2D_dataset/ETIS/masks"
ETIS_DEPTH_DIR = P4_ROOT / "etis_depth_v1_npy"
ETIS_RAW15_NPZ = P4_ROOT / "datasets/etis_raw15_test.npz"
P3_CV_DIR = V2_ROOT / "phase3_cv_runs"
OUT_JSON = P4_ROOT / "etis_phase3_baselines_eval.json"


def build_etis_old_e(sample_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build Old E (raw disparity, FOV=60, no border mask) 9ch point clouds on ETIS."""
    img_map = {p.stem: p for p in ETIS_IMG_DIR.iterdir() if p.is_file()}
    mask_map = {p.stem: p for p in ETIS_MASK_DIR.iterdir() if p.is_file()}
    n_imgs = len(sample_ids)
    feats = np.zeros((n_imgs, 1024, 9), dtype=np.float32)
    labels = np.zeros((n_imgs, 1024), dtype=np.int64)
    rng = np.random.default_rng(0)

    for i, sid in enumerate(sample_ids):
        raw_disp = np.load(ETIS_DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        mask = np.asarray(Image.open(mask_map[str(sid)]).convert("L"), dtype=np.uint8)
        if mask.shape[:2] != (h, w):
            mask = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST), dtype=np.uint8)
        bin_mask = (mask > 127).astype(np.int64)

        yy, xx = np.indices((h, w), dtype=np.int32)
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        fx_old = (w / 2.0) / np.tan(np.deg2rad(30.0))
        fy_old = (h / 2.0) / np.tan(np.deg2rad(30.0))
        x_old = (xx.astype(np.float32) - np.float32(w / 2.0)) * raw_disp / np.float32(fx_old)
        y_old = (yy.astype(np.float32) - np.float32(h / 2.0)) * raw_disp / np.float32(fy_old)
        xyz_old = np.stack((x_old, y_old, raw_disp), axis=-1)

        valid_z = raw_disp[base_valid]
        q01, q99 = np.quantile(valid_z, (0.01, 0.99))
        eth = max(float((q99 - q01) * 0.05), 1e-6)
        px_pad = np.pad(xyz_old, ((1, 1), (1, 1), (0, 0)), mode="edge")
        pv_pad = np.pad(base_valid, ((1, 1), (1, 1)), mode="constant")
        c_o = px_pad[1:-1, 1:-1]
        cz_o = c_o[..., 2]
        l_o, r_o = px_pad[1:-1, :-2], px_pad[1:-1, 2:]
        u_o, d_o = px_pad[:-2, 1:-1], px_pad[2:, 1:-1]
        lok = pv_pad[1:-1, :-2] & (np.abs(l_o[..., 2] - cz_o) <= eth)
        rok = pv_pad[1:-1, 2:] & (np.abs(r_o[..., 2] - cz_o) <= eth)
        uok = pv_pad[:-2, 1:-1] & (np.abs(u_o[..., 2] - cz_o) <= eth)
        dok = pv_pad[2:, 1:-1] & (np.abs(d_o[..., 2] - cz_o) <= eth)
        tx = np.zeros_like(xyz_old)
        ty = np.zeros_like(xyz_old)
        tx[lok & rok] = r_o[lok & rok] - l_o[lok & rok]
        tx[rok & ~lok] = r_o[rok & ~lok] - c_o[rok & ~lok]
        tx[lok & ~rok] = c_o[lok & ~rok] - l_o[lok & ~rok]
        ty[uok & dok] = d_o[uok & dok] - u_o[uok & dok]
        ty[dok & ~uok] = d_o[dok & ~uok] - c_o[dok & ~uok]
        ty[uok & ~dok] = c_o[uok & ~dok] - u_o[uok & ~dok]
        nrm_old = np.cross(tx, ty)
        len_o = np.linalg.norm(nrm_old, axis=-1)
        us_o = base_valid & (lok | rok) & (uok | dok) & (len_o > 1e-12)
        nrm_old[us_o] /= len_o[us_o, None]
        nrm_old[~us_o] = 0.0
        nrm_old[np.einsum("...i,...i->...", nrm_old, c_o) > 0] *= -1.0

        vflat = np.flatnonzero(base_valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz_old.reshape(-1, 3)[vflat])
        sel = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
        p_s = pts_norm[sel]
        n_s = nrm_old.reshape(-1, 3)[vflat][sel]
        feats[i] = np.concatenate([p_s, n_s, p_s], axis=-1)
        labels[i] = bin_mask.reshape(-1)[vflat][sel]
    return feats, labels


def predict_k1_p3(model: torch.nn.Module, feats: np.ndarray, device: torch.device, seed: int) -> np.ndarray:
    model.eval()
    seed_everything(seed)
    t = torch.from_numpy(feats)
    out = []
    with torch.no_grad():
        for st in range(0, len(feats), 8):
            bx = t[st:st + 8].to(device).transpose(2, 1).contiguous()
            lp, _ = model(bx)
            out.append(torch.exp(lp[:, :, 1]).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    started = time.perf_counter()
    device = torch.device("cuda")

    with np.load(ETIS_RAW15_NPZ) as ez:
        sids = ez["sample_ids"].astype(str)
        pts = np.asarray(ez["points"], dtype=np.float32)
        nrm = np.asarray(ez["normals"], dtype=np.float32)
        raw9 = np.asarray(ez["raw_geo9"], dtype=np.float32)
        tgts_new = np.asarray(ez["point_labels"], dtype=np.int64)

    print("Building ETIS Old E 9ch dataset...", flush=True)
    feats_old, tgts_old = build_etis_old_e(sids)
    feats_bnew = np.concatenate([pts, nrm, pts], axis=-1).astype(np.float32)

    results = {"created_at": datetime.now(timezone.utc).isoformat()}

    # 1) Old E (5-fold CV)
    ens_old = np.zeros((len(sids), 1024), dtype=np.float32)
    pf_old = []
    for f in range(5):
        ck = torch.load(P3_CV_DIR / "old_E" / f"fold_{f}" / "final_checkpoint.pth", map_location=device, weights_only=False)
        m = get_model(2, 9, 1024).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        pk1 = predict_k1_p3(m, feats_old, device, seed=f * 1000)
        ens_old += pk1 / 5.0
        pf_old.append(pri_s.metrics_at_threshold(pk1, tgts_old, 0.50)["polyp_iou"])
    results["old_E"] = {
        "per_fold_k1_mean": round(float(np.mean(pf_old)), 6),
        "per_fold_k1_std": round(float(np.std(pf_old, ddof=1)), 6),
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_old, tgts_old, 0.50),
        "ensemble_k1_size_stratified": etis_v2.stratified_etis_size_stats((ens_old >= 0.50).astype(np.int64), tgts_old),
    }
    print(f"  [ETIS Old E] per-fold K1={np.mean(pf_old)*100:.2f}±{np.std(pf_old,ddof=1)*100:.2f}% | 5-Ens K1={results['old_E']['ensemble_k1_th050']['polyp_iou']*100:.2f}%", flush=True)

    # 2) Baseline E_new (5-fold CV)
    ens_bn = np.zeros((len(sids), 1024), dtype=np.float32)
    pf_bn = []
    for f in range(5):
        ck = torch.load(P3_CV_DIR / "baseline_E_new" / f"fold_{f}" / "final_checkpoint.pth", map_location=device, weights_only=False)
        m = get_model(2, 9, 1024).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        pk1 = predict_k1_p3(m, feats_bnew, device, seed=f * 1000)
        ens_bn += pk1 / 5.0
        pf_bn.append(pri_s.metrics_at_threshold(pk1, tgts_new, 0.50)["polyp_iou"])
    results["baseline_E_new"] = {
        "per_fold_k1_mean": round(float(np.mean(pf_bn)), 6),
        "per_fold_k1_std": round(float(np.std(pf_bn, ddof=1)), 6),
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_bn, tgts_new, 0.50),
        "ensemble_k1_size_stratified": etis_v2.stratified_etis_size_stats((ens_bn >= 0.50).astype(np.int64), tgts_new),
    }
    print(f"  [ETIS Baseline E_new] per-fold K1={np.mean(pf_bn)*100:.2f}±{np.std(pf_bn,ddof=1)*100:.2f}% | 5-Ens K1={results['baseline_E_new']['ensemble_k1_th050']['polyp_iou']*100:.2f}%", flush=True)

    # 3) Proposed 12ch (5-fold CV, K1 + Dihedral K8 + Priority S Kvasir-cal th=0.73)
    ens_p12_k1 = np.zeros((len(sids), 1024), dtype=np.float32)
    ens_p12_d8 = np.zeros((len(sids), 1024), dtype=np.float32)
    pf_p12_k1 = []
    pf_p12_d8_cal = []
    for f in range(5):
        ck = torch.load(P3_CV_DIR / "proposed_12ch" / f"fold_{f}" / "final_checkpoint.pth", map_location=device, weights_only=False)
        q99 = ck["train_only_q99_params"]
        # raw9[..., 0:2] are raw var_r1, var_r4 (NOT yet log1p-transformed!)
        lv1 = np.clip(np.log1p(np.maximum(raw9[..., 0], 0.0) * 1000.0) / max(float(q99[0]), 1e-6), 0.0, 1.0)
        lv4 = np.clip(np.log1p(np.maximum(raw9[..., 1], 0.0) * 200.0) / max(float(q99[1]), 1e-6), 0.0, 1.0)
        nsc = np.clip(raw9[..., 2] / max(float(q99[2]), 1e-6), -1.0, 1.0)
        feats_12 = np.concatenate([pts, nrm, pts, lv1[..., None], lv4[..., None], nsc[..., None]], axis=-1).astype(np.float32)

        m = get_model(2, 12, 1024).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        pk1 = predict_k1_p3(m, feats_12, device, seed=f * 1000)
        pd8 = pri_s.eval_dihedral_k8(m, feats_12, device, seed=f * 1000)
        ens_p12_k1 += pk1 / 5.0
        ens_p12_d8 += pd8 / 5.0
        pf_p12_k1.append(pri_s.metrics_at_threshold(pk1, tgts_new, 0.50)["polyp_iou"])
        pf_p12_d8_cal.append(pri_s.metrics_at_threshold(pd8, tgts_new, 0.73)["polyp_iou"])

    results["proposed_12ch"] = {
        "per_fold_k1_mean": round(float(np.mean(pf_p12_k1)), 6),
        "per_fold_k1_std": round(float(np.std(pf_p12_k1, ddof=1)), 6),
        "per_fold_dih8_cal073_mean": round(float(np.mean(pf_p12_d8_cal)), 6),
        "per_fold_dih8_cal073_std": round(float(np.std(pf_p12_d8_cal, ddof=1)), 6),
        "ensemble_k1_th050": pri_s.metrics_at_threshold(ens_p12_k1, tgts_new, 0.50),
        "ensemble_dihedral8_th050": pri_s.metrics_at_threshold(ens_p12_d8, tgts_new, 0.50),
        "ensemble_dihedral8_cal073": pri_s.metrics_at_threshold(ens_p12_d8, tgts_new, 0.73),
        "ensemble_dihedral8_cal073_size_stratified": etis_v2.stratified_etis_size_stats((ens_p12_d8 >= 0.73).astype(np.int64), tgts_new),
    }
    print(
        f"  [ETIS Proposed 12ch] 5-Ens K1(0.50)={results['proposed_12ch']['ensemble_k1_th050']['polyp_iou']*100:.2f}% | "
        f"Dih8(0.50)={results['proposed_12ch']['ensemble_dihedral8_th050']['polyp_iou']*100:.2f}% | "
        f"Dih8(cal 0.73)={results['proposed_12ch']['ensemble_dihedral8_cal073']['polyp_iou']*100:.2f}%",
        flush=True,
    )

    results["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Phase 3 ETIS baselines to {OUT_JSON} in {results['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
