"""PointNet++ semantic segmentation with explicit extra point-feature channels."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BASELINE_UTILS_PATH = (
    REPOSITORY_ROOT
    / "log/sem_seg/kvasir_pointnet2_semseg_200epochs/source/models/pointnet2_utils.py"
)
BASELINE_UTILS_MODULE = "_pointnet2_modality_ablation_baseline_utils"
VALID_INPUT_CHANNELS = (9, 10, 12, 13)
NUM_CLASSES = 2
NUM_POINTS = 1024


def _load_baseline_utils():
    if not BASELINE_UTILS_PATH.is_file():
        raise FileNotFoundError(f"Baseline PointNet++ utilities not found: {BASELINE_UTILS_PATH}")
    existing = sys.modules.get(BASELINE_UTILS_MODULE)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(BASELINE_UTILS_MODULE, BASELINE_UTILS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load PointNet++ utilities: {BASELINE_UTILS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[BASELINE_UTILS_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[BASELINE_UTILS_MODULE]
        raise
    return module


_baseline_utils = _load_baseline_utils()
PointNetSetAbstraction = _baseline_utils.PointNetSetAbstraction
PointNetFeaturePropagation = _baseline_utils.PointNetFeaturePropagation


class get_model(nn.Module):
    """The archived PointNet++ architecture with a configurable input width."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        input_channels: int = 9,
        input_points: int | None = None,
    ):
        super().__init__()
        if num_classes != NUM_CLASSES:
            raise ValueError(f"This experiment requires {NUM_CLASSES} classes, got {num_classes}.")
        if input_channels not in VALID_INPUT_CHANNELS:
            raise ValueError(
                f"input_channels must be one of {VALID_INPUT_CHANNELS}, got {input_channels}."
            )
        if input_points is not None and input_points < 512:
            raise ValueError("input_points must be at least 512 when explicitly set.")
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_points = input_points
        self.sa1 = PointNetSetAbstraction(
            min(NUM_POINTS, input_points or NUM_POINTS),
            0.1,
            32,
            input_channels + 3,
            [32, 32, 64],
            False,
        )
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128], False)
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512], False)
        self.fp4 = PointNetFeaturePropagation(768, [256, 256])
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        expected = self.sa1.mlp_convs[0].weight.shape
        first_layer = state_dict.get("sa1.mlp_convs.0.weight")
        if first_layer is not None and tuple(first_layer.shape) != tuple(expected):
            raise ValueError(
                "Checkpoint SA1 input-weight shape does not match model: "
                f"checkpoint={tuple(first_layer.shape)}, model={tuple(expected)}"
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, point_features: torch.Tensor):
        if point_features.ndim != 3:
            raise ValueError(
                f"Expected input shaped (batch, channels, points), got {tuple(point_features.shape)}"
            )
        if point_features.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {point_features.shape[1]}."
            )
        if self.input_points is not None and point_features.shape[2] != self.input_points:
            raise ValueError(
                f"Expected exactly {self.input_points} points, got {point_features.shape[2]}."
            )
        if self.input_points is None and point_features.shape[2] < NUM_POINTS:
            raise ValueError(
                f"PointNet++ requires at least {NUM_POINTS} points, got {point_features.shape[2]}."
            )
        if not torch.isfinite(point_features).all():
            raise ValueError("PointNet++ input contains NaN or Inf.")

        l0_points = point_features
        l0_xyz = point_features[:, :3, :]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)

        logits = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        logits = self.conv2(logits)
        logits = F.log_softmax(logits, dim=1).permute(0, 2, 1)
        return logits, l4_points


class get_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, trans_feat, weight):
        return F.nll_loss(pred, target, weight=weight)
