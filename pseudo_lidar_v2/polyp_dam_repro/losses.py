"""F3Net / PraNet weighted IoU + weighted BCE loss with 4-scale deep supervision."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted BCE + Weighted IoU loss (F3Net / PraNet / Polyp-DAM Eq. 5).

    Args:
        pred: raw logits tensor (B, 1, H, W)
        mask: binary float mask tensor (B, 1, H, W) in [0, 1]
    """
    weit = 1.0 + 5.0 * torch.abs(
        F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
    )
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3)).clamp_min(1e-6)

    prob = torch.sigmoid(pred)
    inter = ((prob * mask) * weit).sum(dim=(2, 3))
    union = ((prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def polyp_dam_deep_supervision_loss(
    outputs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    gt_orig: torch.Tensor,
) -> Tuple[torch.Tensor, dict]:
    """Eq. (6): L_total = sum_{i in {o, 256, 128, 64}} L(M_i, O_i)."""
    m_o, m_256, m_128, m_64 = outputs

    gt_256 = F.interpolate(gt_orig, size=(256, 256), mode="bilinear", align_corners=False)
    gt_128 = F.interpolate(gt_orig, size=(128, 128), mode="bilinear", align_corners=False)
    gt_64 = F.interpolate(gt_orig, size=(64, 64), mode="bilinear", align_corners=False)

    # Ensure predictions match exact target shapes
    if m_o.shape[2:] != gt_orig.shape[2:]:
        m_o = F.interpolate(m_o, size=gt_orig.shape[2:], mode="bilinear", align_corners=False)
    if m_256.shape[2:] != (256, 256):
        m_256 = F.interpolate(m_256, size=(256, 256), mode="bilinear", align_corners=False)
    if m_128.shape[2:] != (128, 128):
        m_128 = F.interpolate(m_128, size=(128, 128), mode="bilinear", align_corners=False)
    if m_64.shape[2:] != (64, 64):
        m_64 = F.interpolate(m_64, size=(64, 64), mode="bilinear", align_corners=False)

    l_o = structure_loss(m_o, gt_orig)
    l_256 = structure_loss(m_256, gt_256)
    l_128 = structure_loss(m_128, gt_128)
    l_64 = structure_loss(m_64, gt_64)

    total = l_o + l_256 + l_128 + l_64
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_o": float(l_o.detach().item()),
        "loss_256": float(l_256.detach().item()),
        "loss_128": float(l_128.detach().item()),
        "loss_64": float(l_64.detach().item()),
    }
