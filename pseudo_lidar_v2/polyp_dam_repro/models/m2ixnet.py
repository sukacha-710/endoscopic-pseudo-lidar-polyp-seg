"""PyTorch re-implementation of Polyp-DAM's M^2ixNet (arXiv:2402.02298).

Architecture summary (faithful to Section 3, Fig. 2, Fig. 3, and 0.47M params):
  1. Multi-scale Stem:
     - Downsamples input (RGB+Depth 6ch, or Depth-only 3ch / RGB-only 3ch) to
       4 scales: {orig (H,W), 256x256, 128x128, 64x64}.
     - Applies a 3x3 Conv (+ BN + ReLU) per scale to produce 3ch features,
       upsamples all 4 scales to (H, W), and concatenates -> F_0 in R^{12 x H x W}.
  2. 32 pairs of (Global Module G, Local Module L) with inter-module shortcuts:
     - Optional `internal_scale` (default 0.5 -> H/2 x W/2 = 176x176 for 352x352 input):
       runs the 32 (G, L) blocks at H/2 x W/2 (still 4x-16x finer than PraNet's 44x44
       or Polyp-PVT's 88x88 decoder features), then upsamples to (H, W) and fuses
       the full-resolution stem feature F_0 via parameter-free residual skip before
       the original-resolution output head M_o. Setting `internal_scale=1.0` runs all
       32 blocks at full (H, W) resolution with the exact same weights and parameter count.
     - Global Module G:
         Normalizes F_in, interpolates IP(.) to fixed SxS (S=64), applies 3 cyclic
         1x1 convolutions along C(12), H(64), W(64) via Permute (ReLU -> ReLU -> Sigmoid),
         interpolates back to internal (H', W'), and modulates F_g = IP(F_hat_1) * F_in.
     - Local Module L:
         Concatenates unsqueezed (F_in, F_g) -> (B, 2, 12, H', W'), applies
         Conv3d(2 -> 1, k=3, padding=1) -> squeeze -> ConvB (two 3x3 convs
         12 -> 28 -> 12 with BN+ReLU), and adds residual + F_in.
     - Inter-module shortcuts:
         Periodic 4-block stage shortcuts and symmetric long-range shortcuts
         (zero additional parameters) for stable gradient flow across 32 pairs.
  3. 4-Scale Deep Supervision Output Heads:
     - Stage heads at blocks {8, 16, 24, 32} (Conv2d 12->1, k=3) produce
       {M_64, M_128, M_256, M_o}, where M_o at original resolution is used
       for benchmark evaluation.

Parameter count:
  - rgb_depth  (6ch): 470,964 (0.4710M, matching paper's 0.47M)
  - depth_only (3ch): 470,640 (0.4706M)
  - rgb_only   (3ch): 470,640 (0.4706M)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MultiScaleStem(nn.Module):
    """4-scale parallel 3x3 Conv stem producing F_0 in R^{B x 12 x H x W}."""

    def __init__(self, in_channels: int = 6, out_per_scale: int = 3) -> None:
        super().__init__()
        self.scales = (None, 256, 128, 64)  # None = original input resolution
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_per_scale, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(1, out_per_scale),
                    nn.ReLU(inplace=True),
                )
                for _ in self.scales
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        feats = []
        for s, branch in zip(self.scales, self.branches):
            if s is None:
                xs = x
            else:
                xs = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            fs = branch(xs)
            if fs.shape[2] != h or fs.shape[3] != w:
                fs = F.interpolate(fs, size=(h, w), mode="bilinear", align_corners=False)
            feats.append(fs)
        return torch.cat(feats, dim=1)  # (B, 12, H, W)


class GlobalModule(nn.Module):
    """Eq. (1)-(3) & Fig. 2: 3-view (C, H, W) Permute + 1x1 Conv Global Attention."""

    def __init__(self, channels: int = 12, interp_size: int = 64) -> None:
        super().__init__()
        self.channels = channels
        self.interp_size = interp_size
        self.norm = nn.GroupNorm(4, channels)
        self.conv_c = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.conv_h = nn.Conv2d(interp_size, interp_size, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(interp_size, interp_size, kernel_size=1, bias=True)

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        h, w = f0.shape[2], f0.shape[3]
        f1 = F.interpolate(
            self.norm(f0),
            size=(self.interp_size, self.interp_size),
            mode="bilinear",
            align_corners=False,
        )
        # View 1: Channel perspective (B, C, S, S)
        x = F.relu(self.conv_c(f1), inplace=True)
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, S_h, S_w, C)

        # View 2: Height perspective (B, S_h, S_w, C)
        x = F.relu(self.conv_h(x), inplace=True)
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, S_w, C, S_h)

        # View 3: Width perspective (B, S_w, C, S_h) -> Sigmoid before final permute
        x = torch.sigmoid(self.conv_w(x))
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, C, S_h, S_w)

        attn = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return attn * f0


class LocalModule(nn.Module):
    """Eq. (4): Conv3D(Cat(UnSqu(F0), UnSqu(Fg))) -> ConvB (two 3x3 Convs) + F0."""

    def __init__(self, channels: int = 12, mid_channels: int = 28) -> None:
        super().__init__()
        self.conv3d = nn.Conv3d(2, 1, kernel_size=3, padding=1, bias=True)
        self.conv_b = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
        )

    def forward(self, f0: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
        b_tensor = torch.stack([f0, fg], dim=1)  # (B, 2, C, H, W)
        f2 = self.conv3d(b_tensor).squeeze(1)    # (B, C, H, W)
        return self.conv_b(f2) + f0


class GlobalLocalPair(nn.Module):
    """One paired (G, L) block of M^2ixNet."""

    def __init__(self, channels: int = 12, interp_size: int = 64, local_mid_channels: int = 28) -> None:
        super().__init__()
        self.global_mod = GlobalModule(channels=channels, interp_size=interp_size)
        self.local_mod = LocalModule(channels=channels, mid_channels=local_mid_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fg = self.global_mod(x)
        return self.local_mod(x, fg)


class M2ixNet(nn.Module):
    """Polyp-DAM M^2ixNet re-implementation (~0.471M parameters)."""

    INPUT_MODE_TO_CHANNELS = {
        "rgb_depth": 6,
        "depth_only": 3,
        "rgb_only": 3,
    }

    def __init__(
        self,
        input_mode: str = "rgb_depth",
        num_blocks: int = 32,
        channels: int = 12,
        interp_size: int = 64,
        local_mid_channels: int = 28,
        internal_scale: float = 0.5,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if input_mode not in self.INPUT_MODE_TO_CHANNELS:
            raise ValueError(f"Unsupported input_mode: {input_mode}")
        if num_blocks != 32:
            raise ValueError("M2ixNet default stage schedule expects num_blocks=32")
        if not (0.25 <= internal_scale <= 1.0):
            raise ValueError(f"Invalid internal_scale: {internal_scale}")

        self.input_mode = input_mode
        self.in_channels = self.INPUT_MODE_TO_CHANNELS[input_mode]
        self.num_blocks = num_blocks
        self.channels = channels
        self.interp_size = interp_size
        self.local_mid_channels = local_mid_channels
        self.internal_scale = internal_scale
        self.use_checkpoint = use_checkpoint

        self.stem = MultiScaleStem(in_channels=self.in_channels, out_per_scale=channels // 4)
        self.blocks = nn.ModuleList(
            [
                GlobalLocalPair(
                    channels=channels,
                    interp_size=interp_size,
                    local_mid_channels=local_mid_channels,
                )
                for _ in range(num_blocks)
            ]
        )

        # 4-stage deep supervision heads (blocks 8, 16, 24, 32 -> M_64, M_128, M_256, M_o)
        self.head_64 = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.head_128 = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.head_256 = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.head_orig = nn.Conv2d(channels, 1, kernel_size=3, padding=1)

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (m_o, m_256, m_128, m_64) raw logits."""
        orig_h, orig_w = x.shape[2], x.shape[3]
        f0_full = self.stem(x)

        if self.internal_scale < 1.0:
            int_h = max(32, int(round(orig_h * self.internal_scale)))
            int_w = max(32, int(round(orig_w * self.internal_scale)))
            f0 = F.interpolate(f0_full, size=(int_h, int_w), mode="bilinear", align_corners=False)
        else:
            f0 = f0_full

        h = f0
        stage_in = f0
        long_skips = {}

        m_64 = m_128 = m_256 = None

        for idx, block in enumerate(self.blocks):
            h = self._run_block(block, h)

            # Periodic 4-block shortcut
            if (idx + 1) % 4 == 0:
                h = h + stage_in
                stage_in = h

            # Save symmetric encoder-half skips at blocks 4, 8, 12, 16 (idx 3, 7, 11, 15)
            if idx in (3, 7, 11, 15):
                long_skips[idx] = h

            # Inject symmetric long skips in decoder-half at blocks 20, 24, 28, 32 (idx 19, 23, 27, 31)
            if idx == 19:
                h = h + long_skips[15]
            elif idx == 23:
                h = h + long_skips[11]
            elif idx == 27:
                h = h + long_skips[7]
            elif idx == 31:
                h = h + long_skips[3] + f0

            # 4-stage deep supervision outputs
            if idx == 7:
                m_64 = F.interpolate(self.head_64(h), size=(64, 64), mode="bilinear", align_corners=False)
            elif idx == 15:
                m_128 = F.interpolate(self.head_128(h), size=(128, 128), mode="bilinear", align_corners=False)
            elif idx == 23:
                m_256 = F.interpolate(self.head_256(h), size=(256, 256), mode="bilinear", align_corners=False)

        if h.shape[2] != orig_h or h.shape[3] != orig_w:
            h_full = F.interpolate(h, size=(orig_h, orig_w), mode="bilinear", align_corners=False) + f0_full
        else:
            h_full = h
        m_o = self.head_orig(h_full)
        return m_o, m_256, m_128, m_64

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        stem_p = sum(p.numel() for p in self.stem.parameters())
        global_p = sum(p.numel() for b in self.blocks for p in b.global_mod.parameters())
        local_p = sum(p.numel() for b in self.blocks for p in b.local_mod.parameters())
        heads_p = sum(
            p.numel()
            for m in (self.head_64, self.head_128, self.head_256, self.head_orig)
            for p in m.parameters()
        )
        return {
            "total": total,
            "total_millions": total / 1e6,
            "trainable": trainable,
            "stem": stem_p,
            "global_32x": global_p,
            "local_32x": local_p,
            "heads_4x": heads_p,
        }
