"""Unified 2D full-pixel & 1,024-point evaluation metrics for Polyp-DAM comparison."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.polyp_dataset import PolypDAMDataset, SampleRecord, load_1024_eval_metadata


def compute_2d_metrics_from_probs(
    prob_maps: List[np.ndarray],
    gt_masks: List[np.ndarray],
    threshold: float = 0.5,
) -> dict:
    """Compute standard 2D polyp segmentation metrics at original resolution."""
    dices = []
    ious = []
    maes = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    iou_zero = 0

    for prob, gt in zip(prob_maps, gt_masks):
        gt_b = gt > 0
        pred_b = prob >= threshold
        tp = int(np.sum(pred_b & gt_b))
        fp = int(np.sum(pred_b & (~gt_b)))
        fn = int(np.sum((~pred_b) & gt_b))
        total_tp += tp
        total_fp += fp
        total_fn += fn

        denom_dice = 2 * tp + fp + fn
        denom_iou = tp + fp + fn
        d = (2.0 * tp / denom_dice) if denom_dice > 0 else 1.0
        iou = (tp / denom_iou) if denom_iou > 0 else 1.0
        if np.any(gt_b) and tp == 0:
            iou_zero += 1

        dices.append(d)
        ious.append(iou)
        maes.append(float(np.mean(np.abs(prob.astype(np.float32) - gt_b.astype(np.float32)))))

    pooled_iou = total_tp / max(total_tp + total_fp + total_fn, 1)
    pooled_dice = (2.0 * total_tp) / max(2 * total_tp + total_fp + total_fn, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)

    return {
        "n_images": len(gt_masks),
        "mDice": float(np.mean(dices)),
        "mIoU": float(np.mean(ious)),
        "pooled_polyp_iou": float(pooled_iou),
        "pooled_polyp_dice": float(pooled_dice),
        "mae": float(np.mean(maes)),
        "precision": float(precision),
        "recall": float(recall),
        "iou_zero_count": int(iou_zero),
        "per_image_iou": [float(x) for x in ious],
        "per_image_dice": [float(x) for x in dices],
    }


def compute_1024pt_metrics_from_probs(
    sample_ids: List[str],
    prob_maps: List[np.ndarray],
    dataset_name: str,
    threshold: float = 0.5,
) -> dict:
    """Evaluate 2D predicted probability maps at the exact 1,024 3D evaluation points."""
    meta = load_1024_eval_metadata(dataset_name)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    img_ious_pos = []  # images with >=1 GT polyp point (matches Phase 4C convention)
    img_ious_all = []
    iou_zero_pos = 0
    n_gt_zero = 0

    for sid, prob in zip(sample_ids, prob_maps):
        pxy, plab = meta[sid]  # pxy: (1024, 2) as (x=col, y=row)
        h, w = prob.shape
        xs = np.clip(pxy[:, 0], 0, w - 1)
        ys = np.clip(pxy[:, 1], 0, h - 1)
        pt_prob = prob[ys, xs]
        pt_pred = pt_prob >= threshold
        pt_gt = plab > 0

        tp = int(np.sum(pt_pred & pt_gt))
        fp = int(np.sum(pt_pred & (~pt_gt)))
        fn = int(np.sum((~pt_pred) & pt_gt))
        total_tp += tp
        total_fp += fp
        total_fn += fn

        gt_cnt = int(np.sum(pt_gt))
        union = tp + fp + fn
        if gt_cnt > 0:
            iou = tp / union if union > 0 else 0.0
            img_ious_pos.append(iou)
            img_ious_all.append(iou)
            if tp == 0:
                iou_zero_pos += 1
        else:
            n_gt_zero += 1
            img_ious_all.append(1.0 if union == 0 else 0.0)

    pooled_iou = total_tp / max(total_tp + total_fp + total_fn, 1)
    pooled_dice = (2.0 * total_tp) / max(2 * total_tp + total_fp + total_fn, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)

    return {
        "n_images": len(sample_ids),
        "n_images_with_gt_pts": len(img_ious_pos),
        "n_images_zero_gt_pts": int(n_gt_zero),
        "pooled_polyp_iou": float(pooled_iou),
        "pooled_polyp_dice": float(pooled_dice),
        "mean_image_iou_pos_gt": float(np.mean(img_ious_pos)) if img_ious_pos else 0.0,
        "mean_image_iou_all": float(np.mean(img_ious_all)) if img_ious_all else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "iou_zero_count_pos_gt": int(iou_zero_pos),
        "per_image_iou_all": [float(x) for x in img_ious_all],
    }


@torch.no_grad()
def predict_prob_maps(
    models: List[torch.nn.Module],
    records: List[SampleRecord],
    input_mode: str,
    device: torch.device,
    img_size: int = 352,
    depth_repr: str = "inferno",
    use_amp: bool = False,
    batch_size: int = 8,
    num_workers: int = 4,
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    """Run inference (single model or ensemble) and return orig-res prob maps & GT masks."""
    for m in models:
        m.eval()

    ds = PolypDAMDataset(
        records=records,
        input_mode=input_mode,
        img_size=img_size,
        augment=False,
        depth_repr=depth_repr,
        return_orig_gt=True,
    )

    # Collate manually because orig_gt has varying (H, W)
    def collate_fn(batch):
        inputs = torch.stack([b["input"] for b in batch], dim=0)
        return {
            "input": inputs,
            "mask_orig": [b["mask_orig"] for b in batch],
            "orig_hw": [b["orig_hw"] for b in batch],
            "sample_id": [b["sample_id"] for b in batch],
        }

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    all_sids: List[str] = []
    all_probs: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []

    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda") else torch.float32

    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        prob_sum = None
        for model in models:
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                m_o, _, _, _ = model(x)
            p = torch.sigmoid(m_o.float())
            prob_sum = p if prob_sum is None else (prob_sum + p)
        prob_avg = (prob_sum / len(models)).cpu().numpy()  # (B, 1, H_in, W_in)

        for i in range(len(batch["sample_id"])):
            oh, ow = batch["orig_hw"][i]
            p_2d = cv2.resize(prob_avg[i, 0], (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            all_sids.append(batch["sample_id"][i])
            all_probs.append(p_2d)
            all_gts.append(batch["mask_orig"][i])

    return all_sids, all_probs, all_gts


def evaluate_models_on_records(
    models: List[torch.nn.Module],
    records: List[SampleRecord],
    dataset_name: str,
    input_mode: str,
    device: torch.device,
    img_size: int = 352,
    depth_repr: str = "inferno",
    use_amp: bool = True,
    threshold: float = 0.5,
) -> dict:
    sids, probs, gts = predict_prob_maps(
        models=models,
        records=records,
        input_mode=input_mode,
        device=device,
        img_size=img_size,
        depth_repr=depth_repr,
        use_amp=use_amp,
    )
    m2d = compute_2d_metrics_from_probs(probs, gts, threshold=threshold)
    m1024 = compute_1024pt_metrics_from_probs(sids, probs, dataset_name=dataset_name, threshold=threshold)
    return {
        "dataset": dataset_name,
        "threshold": threshold,
        "metrics_2d": {k: v for k, v in m2d.items() if not k.startswith("per_image_")},
        "metrics_1024pt": {k: v for k, v in m1024.items() if not k.startswith("per_image_")},
        "per_image": {
            "sample_ids": sids,
            "iou_2d": m2d["per_image_iou"],
            "dice_2d": m2d["per_image_dice"],
            "iou_1024pt": m1024["per_image_iou_all"],
        },
    }
