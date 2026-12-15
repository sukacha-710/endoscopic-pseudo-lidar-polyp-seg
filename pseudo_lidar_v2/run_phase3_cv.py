#!/usr/bin/env python3
"""Phase 3: Leak-free grouped 5-fold CV runner for Old E, Baseline E_new, and Proposed 12ch.

Strict CV Protocol:
  - Uses near-duplicate grouped, lesion-area stratified 5-fold split (cv_folds_candidate.csv)
  - Outer test fold is NEVER used during training or model selection
  - Class weights and (for proposed_12ch) 3ch curvature q99 scaling are computed ONLY on train fold (800 images)
  - Evaluates Epoch 100 Final checkpoint ONCE on outer test fold (200 images):
      * Canonical K=1 single-pass
      * K=5 FPS multi-pass
      * For proposed_12ch (and optionally baseline_E_new), Spatial Multi-Sampling TTA (K=5 independent draws + kNN)
  - Saves per-fold final_checkpoint.pth, metrics JSON, OOF predictions, and skips already completed folds safely.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kvasir_v2_dataset as v2
import build_kvasir_v2_geo12_dataset as geo12
import train_phase2_ablation as p2
import eval_multisampling_tta as tta_mod

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
POINTNET_REPO = WORKSPACE_ROOT / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(POINTNET_REPO))

from modality_ablation.models.pointnet2_sem_seg_modalities import get_model
from modality_ablation.runner_common import atomic_torch_save, seed_everything

CV_SPLIT_CSV = WORKSPACE_ROOT / "log_experiment/pointnetpp_cv_preflight_20261118/cv_folds_candidate.csv"
OLD_E_NPZ = WORKSPACE_ROOT / "log_experiment/pointnetpp_modality_ef/E/kvasir_pointnetpp_E.npz"
BASE_NEW_NPZ = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz"
RAW12_FIXED_NPZ = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets/cv_kvasir_R2p5_fov90_raw12_fixed1024.npz"
RAW12_POOL_NPZ = WORKSPACE_ROOT / "pseudo_lidar_v2/datasets/cv_kvasir_R2p5_fov90_raw12_pool.npz"

CV_OUT_ROOT = WORKSPACE_ROOT / "pseudo_lidar_v2/phase3_cv_runs"
BASE_FOLD_SEED = 20261118


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=("old_E", "baseline_E_new", "proposed_12ch"), required=True)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--spatial-tta-passes", type=int, default=5)
    return p.parse_args()


def load_cv_folds() -> tuple[np.ndarray, np.ndarray]:
    with CV_SPLIT_CSV.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["dataset_index"]))
    if len(rows) != 1000:
        raise ValueError(f"Expected 1000 rows in CV split CSV, got {len(rows)}")
    sids = np.array([r["sample_id"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows], dtype=np.int64)
    return sids, folds


class NormalizedPoolDataset(Dataset):
    """Per-epoch uniform resampling from raw-12ch float16 pool with train-only q99 normalization."""

    def __init__(
        self,
        pool_features: np.ndarray,
        pool_labels: np.ndarray,
        q99_params: tuple[float, float, float],
        num_points: int,
        base_seed: int,
    ):
        self.pool_features = pool_features  # (N_train, M, 12) float16
        self.pool_labels = pool_labels      # (N_train, M) uint8
        self.q1, self.q4, self.qsc = q99_params
        self.num_points = num_points
        self.base_seed = base_seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.pool_features.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 10007 + idx)
        pool_size = self.pool_features.shape[1]
        sel = rng.choice(pool_size, size=self.num_points, replace=pool_size < self.num_points)
        feat = self.pool_features[idx, sel].astype(np.float32)
        feat[:, 9] = np.clip(feat[:, 9] / max(self.q1, 1e-6), 0.0, 1.0)
        feat[:, 10] = np.clip(feat[:, 10] / max(self.q4, 1e-6), 0.0, 1.0)
        feat[:, 11] = np.clip(feat[:, 11] / max(self.qsc, 1e-6), -1.0, 1.0)
        lbl = self.pool_labels[idx, sel].astype(np.int64)
        return torch.from_numpy(feat), torch.from_numpy(lbl)


def evaluate_probs_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_passes: int,
    base_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (polyp_probs [N, 1024], targets [N, 1024])."""
    model.eval()
    prob_sum = None
    targets_arr = None
    with torch.no_grad():
        for p_idx in range(num_passes):
            seed_everything(base_seed + p_idx * 101)
            probs_list = []
            tgt_list = []
            for bx, by in loader:
                bx = bx.to(device, non_blocking=True)
                lp, _ = model(bx.transpose(2, 1).contiguous())
                probs_list.append(torch.exp(lp[:, :, 1]).cpu().numpy())
                if p_idx == 0:
                    tgt_list.append(by.numpy())
            p_arr = np.concatenate(probs_list, axis=0)
            if p_idx == 0:
                prob_sum = p_arr
                targets_arr = np.concatenate(tgt_list, axis=0)
            else:
                prob_sum += p_arr
    return (prob_sum / float(num_passes)).astype(np.float32), targets_arr


def evaluate_spatial_tta_on_fold(
    model: torch.nn.Module,
    test_ids: np.ndarray,
    test_px: np.ndarray,
    in_ch: int,
    q99_params: tuple[float, float, float] | None,
    device: torch.device,
    num_passes: int,
    seed: int,
) -> np.ndarray:
    """Spatial multi-sampling TTA (K independent 1024-pt draws -> 5-NN onto canonical eval pixels)."""
    model.eval()
    n_test = len(test_ids)
    out_probs = np.zeros((n_test, 1024), dtype=np.float32)
    rng = np.random.default_rng(seed + 999)

    for i, sid in enumerate(test_ids):
        img_path, _ = v2.find_image_and_mask(str(sid))
        depth_path = v2.DEPTH_DIR / f"{sid}_depth.npy"
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(depth_path).astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)

        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, 15, 7)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid

        z_map = v2.convert_disparity_to_depth(raw_disp, valid, 2.5)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, 90.0, valid)
        if in_ch == 12:
            assert q99_params is not None
            q1, q4, qsc = q99_params
            v1_map, v4_map, sc_map = geo12.compute_multiscale_curvature_maps(xyz, normals, valid, usable)

        yy, xx = np.indices((h, w), dtype=np.int32)
        vflat = np.flatnonzero(valid.reshape(-1))
        pts_norm = v2.normalize_points(xyz.reshape(-1, 3)[vflat])
        nrm_valid = normals.reshape(-1, 3)[vflat]
        px_x = xx.reshape(-1)[vflat]
        px_y = yy.reshape(-1)[vflat]

        if in_ch == 12:
            lv1 = np.clip(np.log1p(v1_map.reshape(-1)[vflat] * 1000.0) / max(q1, 1e-6), 0.0, 1.0)
            lv4 = np.clip(np.log1p(v4_map.reshape(-1)[vflat] * 200.0) / max(q4, 1e-6), 0.0, 1.0)
            nsc = np.clip(sc_map.reshape(-1)[vflat] / max(qsc, 1e-6), -1.0, 1.0)

        batch_clouds = np.zeros((num_passes, 1024, in_ch), dtype=np.float32)
        src_xy_list = []
        for k_i in range(num_passes):
            sel = rng.choice(len(pts_norm), size=1024, replace=len(pts_norm) < 1024)
            ps = pts_norm[sel]
            ns = nrm_valid[sel]
            if in_ch == 9:
                batch_clouds[k_i] = np.concatenate([ps, ns, ps], axis=-1)
            else:
                batch_clouds[k_i] = np.concatenate(
                    [ps, ns, ps, lv1[sel, None], lv4[sel, None], nsc[sel, None]], axis=-1
                )
            src_xy_list.append(np.stack([px_x[sel], px_y[sel]], axis=-1))

        with torch.no_grad():
            seed_everything(seed + i)
            bx = torch.from_numpy(batch_clouds).to(device).transpose(2, 1).contiguous()
            lp, _ = model(bx)
            probs_k = torch.exp(lp[:, :, 1]).cpu().numpy()

        all_src_xy = np.concatenate(src_xy_list, axis=0)
        all_src_prob = probs_k.reshape(-1)
        out_probs[i] = tta_mod.knn_interpolate_2d(test_px[i], all_src_xy, all_src_prob, k=5)

    return out_probs


def run_single_fold(
    condition: str,
    fold: int,
    cv_sids: np.ndarray,
    cv_folds: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    fold_dir = CV_OUT_ROOT / condition / f"fold_{fold}"
    eval_json_path = fold_dir / "outer_test_evaluation.json"
    if eval_json_path.is_file():
        print(f"[{condition} fold {fold}] Already completed -> skipping.", flush=True)
        return

    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_seed = BASE_FOLD_SEED + fold
    train_mask = cv_folds != fold
    test_mask = cv_folds == fold
    started = time.perf_counter()

    q99_params: tuple[float, float, float] | None = None
    test_px: np.ndarray | None = None

    if condition == "old_E":
        with np.load(OLD_E_NPZ) as z:
            sids = z["sample_ids"].astype(str)
            assert np.array_equal(sids, cv_sids)
            feats_all = np.asarray(z["features_e"], dtype=np.float32)
            labels_all = np.asarray(z["point_labels"], dtype=np.int64)
        in_ch = 9
        loss_type = "nll"
        lr_sched = "none"
        use_aug = False
        train_ds: Dataset = TensorDataset(torch.from_numpy(feats_all[train_mask]), torch.from_numpy(labels_all[train_mask]))
        test_feats = feats_all[test_mask]
        test_labels = labels_all[test_mask]
        train_labels_for_weight = labels_all[train_mask]
    elif condition == "baseline_E_new":
        with np.load(BASE_NEW_NPZ) as z:
            sids = z["sample_ids"].astype(str)
            assert np.array_equal(sids, cv_sids)
            feats_all = np.asarray(z["features_e"], dtype=np.float32)
            labels_all = np.asarray(z["point_labels"], dtype=np.int64)
            test_px = np.asarray(z["pixel_xy"][test_mask], dtype=np.int32)
        in_ch = 9
        loss_type = "nll"
        lr_sched = "none"
        use_aug = False
        train_ds = TensorDataset(torch.from_numpy(feats_all[train_mask]), torch.from_numpy(labels_all[train_mask]))
        test_feats = feats_all[test_mask]
        test_labels = labels_all[test_mask]
        train_labels_for_weight = labels_all[train_mask]
    elif condition == "proposed_12ch":
        with np.load(RAW12_FIXED_NPZ) as z:
            sids = z["sample_ids"].astype(str)
            assert np.array_equal(sids, cv_sids)
            pts_all = np.asarray(z["points"], dtype=np.float32)
            nrm_all = np.asarray(z["normals"], dtype=np.float32)
            raw3_all = np.asarray(z["raw_geo3"], dtype=np.float32)
            labels_all = np.asarray(z["point_labels"], dtype=np.int64)
            test_px = np.asarray(z["pixel_xy"][test_mask], dtype=np.int32)
        with np.load(RAW12_POOL_NPZ) as pz:
            assert np.array_equal(pz["sample_ids"].astype(str), cv_sids)
            pool_feats_train = np.asarray(pz["pool_features"][train_mask])
            pool_labels_train = np.asarray(pz["pool_labels"][train_mask])

        # Fit q99 strictly on train fold ONLY (zero leakage!)
        q1 = float(np.quantile(raw3_all[train_mask, :, 0], 0.99))
        q4 = float(np.quantile(raw3_all[train_mask, :, 1], 0.99))
        qsc = float(np.quantile(np.abs(raw3_all[train_mask, :, 2]), 0.99))
        q99_params = (q1, q4, qsc)

        t_v1 = np.clip(raw3_all[test_mask, :, 0] / max(q1, 1e-6), 0.0, 1.0)
        t_v4 = np.clip(raw3_all[test_mask, :, 1] / max(q4, 1e-6), 0.0, 1.0)
        t_sc = np.clip(raw3_all[test_mask, :, 2] / max(qsc, 1e-6), -1.0, 1.0)
        test_feats = np.concatenate(
            [pts_all[test_mask], nrm_all[test_mask], pts_all[test_mask], t_v1[..., None], t_v4[..., None], t_sc[..., None]],
            axis=-1,
        ).astype(np.float32)
        test_labels = labels_all[test_mask]
        train_labels_for_weight = labels_all[train_mask]

        in_ch = 12
        loss_type = "ce_dice"
        lr_sched = "cosine"
        use_aug = True
        train_ds = NormalizedPoolDataset(pool_feats_train, pool_labels_train, q99_params, num_points=1024, base_seed=fold_seed)
    else:
        raise ValueError(condition)

    train_counts = np.bincount(train_labels_for_weight.ravel(), minlength=2)
    cw_vals = (train_counts.sum() / (2.0 * np.maximum(train_counts, 1))).astype(np.float32).tolist()
    class_weights = torch.tensor(cw_vals, dtype=torch.float32, device=device)

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(fold_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=shuffle_gen)
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(test_feats), torch.from_numpy(test_labels)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    seed_everything(fold_seed)
    model = get_model(num_classes=2, input_channels=in_ch, input_points=1024).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        if lr_sched == "cosine"
        else None
    )

    seed_everything(fold_seed)
    train_log_rows = []
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        if isinstance(train_ds, NormalizedPoolDataset):
            train_ds.set_epoch(epoch)
        model.train()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        loss_sum = 0.0
        n_b = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            if use_aug:
                bx = p2.apply_3d_endoscope_augmentation(bx)
            optimizer.zero_grad(set_to_none=True)
            lp, _ = model(bx.transpose(2, 1).contiguous())
            loss = p2.compute_loss(lp, by, class_weights, loss_type, 0.5)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_b += 1
        if scheduler is not None:
            scheduler.step()
        tr_loss = loss_sum / max(1, n_b)
        ep_sec = time.perf_counter() - ep_t0
        train_log_rows.append({"epoch": epoch, "lr": round(cur_lr, 7), "train_loss": round(tr_loss, 6), "elapsed_sec": round(ep_sec, 2)})
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"[{condition} fold {fold}] Ep {epoch:3d}/{args.epochs} (lr={cur_lr:.5f}) tr_loss={tr_loss:.4f} ({ep_sec:.1f}s)", flush=True)

    with (fold_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "lr", "train_loss", "elapsed_sec"])
        w.writeheader()
        w.writerows(train_log_rows)

    ckpt_payload = {
        "model_state_dict": model.state_dict(),
        "condition": condition,
        "fold": fold,
        "epoch": args.epochs,
        "fold_seed": fold_seed,
        "input_channels": in_ch,
        "class_weights_bg_polyp": cw_vals,
        "train_only_q99_params": list(q99_params) if q99_params is not None else None,
    }
    atomic_torch_save(ckpt_payload, fold_dir / "final_checkpoint.pth")

    # Outer test fold evaluation ONCE on Final Epoch 100
    probs_k1, targets_arr = evaluate_probs_on_loader(model, test_loader, device, num_passes=1, base_seed=fold_seed)
    probs_k5, _ = evaluate_probs_on_loader(model, test_loader, device, num_passes=5, base_seed=fold_seed)

    metrics_k1 = tta_mod.metrics_from_preds((probs_k1 >= 0.5).astype(np.int64), targets_arr)
    metrics_k5 = tta_mod.metrics_from_preds((probs_k5 >= 0.5).astype(np.int64), targets_arr)

    oof_dict: dict[str, Any] = {
        "sample_ids": cv_sids[test_mask],
        "targets": targets_arr.astype(np.uint8),
        "probs_k1": probs_k1,
        "probs_k5_fps": probs_k5,
    }
    spatial_metrics = None
    hybrid_metrics = None
    if condition in ("baseline_E_new", "proposed_12ch") and test_px is not None:
        probs_sp = evaluate_spatial_tta_on_fold(
            model,
            cv_sids[test_mask],
            test_px,
            in_ch=in_ch,
            q99_params=q99_params,
            device=device,
            num_passes=args.spatial_tta_passes,
            seed=fold_seed,
        )
        probs_hyb = 0.5 * probs_k5 + 0.5 * probs_sp
        spatial_metrics = tta_mod.metrics_from_preds((probs_sp >= 0.5).astype(np.int64), targets_arr)
        hybrid_metrics = tta_mod.metrics_from_preds((probs_hyb >= 0.5).astype(np.int64), targets_arr)
        oof_dict["probs_k5_spatial"] = probs_sp
        oof_dict["probs_k5_hybrid"] = probs_hyb

    np.savez_compressed(fold_dir / "oof_predictions.npz", **oof_dict)

    total_min = (time.perf_counter() - started) / 60.0
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "condition": condition,
        "fold": fold,
        "fold_seed": fold_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "input_channels": in_ch,
        "train_images": int(train_mask.sum()),
        "test_images": int(test_mask.sum()),
        "class_weights_bg_polyp": cw_vals,
        "train_only_q99_params": list(q99_params) if q99_params is not None else None,
        "elapsed_minutes": round(total_min, 2),
        "outer_test_final_k1": metrics_k1,
        "outer_test_final_k5_fps": metrics_k5,
        "outer_test_final_k5_spatial": spatial_metrics,
        "outer_test_final_k5_hybrid": hybrid_metrics,
    }
    eval_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hyb_str = f", Hybrid K5={hybrid_metrics['polyp_iou']*100:.2f}%" if hybrid_metrics else ""
    print(
        f"[{condition} fold {fold}] COMPLETED in {total_min:.1f} min | "
        f"Outer Test Final ep{args.epochs}: K1={metrics_k1['polyp_iou']*100:.2f}%, "
        f"FPS K5={metrics_k5['polyp_iou']*100:.2f}%{hyb_str}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required.")
    cv_sids, cv_folds = load_cv_folds()
    for fold in args.folds:
        run_single_fold(args.condition, fold, cv_sids, cv_folds, args, device)


if __name__ == "__main__":
    main()
