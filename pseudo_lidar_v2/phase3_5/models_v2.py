"""Phase 3.5 PointNet++ models (strictly within PointNet++ framework).

Architectures:
  - ssg          : Exact Phase 2/3 PointNet++ SSG (fp1 points1=None), arbitrary input_channels
  - ssg_fp1skip  : PointNet++ SSG with restored fp1 skip connection to input l0_points (Qi et al. 2017)
  - msg_fp1skip  : PointNet++ MSG (Multi-Scale Grouping, Qi et al. 2017) + restored fp1 skip connection
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_ROOT = Path("/home/stanaka/research_master")
BASELINE_UTILS_PATH = (
    WORKSPACE_ROOT
    / "Pointnet_Pointnet2_pytorch/log/sem_seg/kvasir_pointnet2_semseg_200epochs/source/models/pointnet2_utils.py"
)
UTILS_MODULE_NAME = "_phase3_5_pointnet2_utils"


def _load_utils():
    existing = sys.modules.get(UTILS_MODULE_NAME)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(UTILS_MODULE_NAME, BASELINE_UTILS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {BASELINE_UTILS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[UTILS_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


_utils = _load_utils()
PointNetSetAbstraction = _utils.PointNetSetAbstraction
PointNetSetAbstractionMsg = _utils.PointNetSetAbstractionMsg
PointNetFeaturePropagation = _utils.PointNetFeaturePropagation


class PointNet2SSG(nn.Module):
    """PointNet++ SSG with configurable input_channels and optional fp1 skip connection."""

    def __init__(
        self,
        num_classes: int = 2,
        input_channels: int = 12,
        input_points: int = 1024,
        fp1_skip: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_points = input_points
        self.fp1_skip = fp1_skip

        self.sa1 = PointNetSetAbstraction(
            min(1024, input_points), 0.1, 32, input_channels + 3, [32, 32, 64], False
        )
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128], False)
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512], False)

        self.fp4 = PointNetFeaturePropagation(768, [256, 256])
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        fp1_in = 128 + input_channels if fp1_skip else 128
        self.fp1 = PointNetFeaturePropagation(fp1_in, [128, 128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, point_features: torch.Tensor):
        l0_points = point_features
        l0_xyz = point_features[:, :3, :]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_skip = l0_points if self.fp1_skip else None
        l0_points = self.fp1(l0_xyz, l1_xyz, l0_skip, l1_points)

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        x = F.log_softmax(x, dim=1).permute(0, 2, 1)
        return x, l4_points


class PointNet2MSG(nn.Module):
    """PointNet++ MSG (Qi et al. 2017) with restored fp1 skip connection."""

    def __init__(
        self,
        num_classes: int = 2,
        input_channels: int = 12,
        input_points: int = 1024,
        fp1_skip: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_points = input_points
        self.fp1_skip = fp1_skip

        # Note: PointNetSetAbstractionMsg adds +3 internally to in_channel
        self.sa1 = PointNetSetAbstractionMsg(
            min(1024, input_points),
            [0.05, 0.1],
            [16, 32],
            input_channels,
            [[16, 16, 32], [32, 32, 64]],
        )
        self.sa2 = PointNetSetAbstractionMsg(
            256,
            [0.1, 0.2],
            [16, 32],
            32 + 64,
            [[64, 64, 128], [64, 96, 128]],
        )
        self.sa3 = PointNetSetAbstractionMsg(
            64,
            [0.2, 0.4],
            [16, 32],
            128 + 128,
            [[128, 196, 256], [128, 196, 256]],
        )
        self.sa4 = PointNetSetAbstractionMsg(
            16,
            [0.4, 0.8],
            [16, 32],
            256 + 256,
            [[256, 256, 512], [256, 384, 512]],
        )

        self.fp4 = PointNetFeaturePropagation(512 + 512 + 256 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128 + 128 + 256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32 + 64 + 256, [256, 128])
        fp1_in = 128 + input_channels if fp1_skip else 128
        self.fp1 = PointNetFeaturePropagation(fp1_in, [128, 128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, point_features: torch.Tensor):
        l0_points = point_features
        l0_xyz = point_features[:, :3, :]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_skip = l0_points if self.fp1_skip else None
        l0_points = self.fp1(l0_xyz, l1_xyz, l0_skip, l1_points)

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        x = F.log_softmax(x, dim=1).permute(0, 2, 1)
        return x, l4_points


def build_model(arch: str, input_channels: int, num_classes: int = 2, input_points: int = 1024) -> nn.Module:
    if arch == "ssg":
        return PointNet2SSG(num_classes, input_channels, input_points, fp1_skip=False)
    if arch == "ssg_fp1skip":
        return PointNet2SSG(num_classes, input_channels, input_points, fp1_skip=True)
    if arch == "msg_fp1skip":
        return PointNet2MSG(num_classes, input_channels, input_points, fp1_skip=True)
    raise ValueError(f"Unknown arch: {arch}")
