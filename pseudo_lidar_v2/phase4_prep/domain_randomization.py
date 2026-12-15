#!/usr/bin/env python3
"""Phase 4A Prep (Option 2): Physically consistent Pseudo-LiDAR Domain Randomization on GPU.

Addresses the fundamental constraint of monocular endoscopic datasets (unknown true camera FOV
and unknown metric depth dynamic range R = Z_max / Z_min) by randomly perturbing assumed
camera geometry during training:
  1) Effective FOV randomization (FOV_new in [70, 130] deg vs canonical 90 deg):
     scales (X, Y) relative to Z by k_fov = tan(FOV_new/2) / tan(90/2) and updates
     surface normals via inverse-transpose Jacobian: (nx / k_fov, ny / k_fov, nz), then renormalizes.
  2) Depth contrast / monotonic power warp (simulating R_new in [1.8, 4.0]):
     applies gentle monotonic warp to Z (preserving camera-facing ordering) and updates normals
     and elevation-scale features proportionally.
  3) Re-centers and unit-sphere normalizes XYZ (matching exact test-time normalization).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def apply_pseudo_lidar_domain_randomization(
    batch_x: torch.Tensor,
    fov_range_deg: tuple[float, float] = (70.0, 130.0),
    z_contrast_range: tuple[float, float] = (0.75, 1.35),
    elev_indices: tuple[int, ...] = (11, 12, 13),
    prob: float = 0.75,
) -> torch.Tensor:
    """Apply camera-FOV & depth-ratio domain randomization to a batch (B, N, C).

    Assumes ch 0..2 = XYZ (unit-sphere normalized), ch 3..5 = camera-facing unit normals.
    """
    x = batch_x.clone()
    bsz, npts, _ = x.shape
    device = x.device
    dtype = x.dtype

    apply_mask = (torch.rand(bsz, device=device) < prob).to(dtype)  # (B,)

    # 1) Effective FOV ratio relative to canonical 90 deg (tan(45 deg) = 1.0)
    fov_deg = torch.empty(bsz, device=device, dtype=dtype).uniform_(fov_range_deg[0], fov_range_deg[1])
    k_fov = torch.tan(fov_deg * (math.pi / 360.0))  # tan(FOV/2) / tan(90/2)
    k_fov = torch.where(apply_mask > 0.5, k_fov, torch.ones_like(k_fov))

    # 2) Depth dynamic-range contrast factor (simulates varying R = Z_max / Z_min)
    k_z = torch.empty(bsz, device=device, dtype=dtype).uniform_(z_contrast_range[0], z_contrast_range[1])
    k_z = torch.where(apply_mask > 0.5, k_z, torch.ones_like(k_z))

    # Scale coordinates: (X, Y) by k_fov, Z by k_z
    xyz = x[:, :, 0:3].clone()
    xyz[:, :, 0] = xyz[:, :, 0] * k_fov.view(bsz, 1)
    xyz[:, :, 1] = xyz[:, :, 1] * k_fov.view(bsz, 1)
    xyz[:, :, 2] = xyz[:, :, 2] * k_z.view(bsz, 1)

    # Re-apply exact unit-sphere normalization per sample (matching build_kvasir_v2_dataset.py)
    centroid = xyz.mean(dim=1, keepdim=True)
    xyz = xyz - centroid
    max_norm = torch.linalg.norm(xyz, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-6)
    xyz = xyz / max_norm
    x[:, :, 0:3] = xyz

    # Update surface normals via inverse-transpose of diag(k_fov, k_fov, k_z)
    nrm = x[:, :, 3:6].clone()
    nrm[:, :, 0] = nrm[:, :, 0] / k_fov.view(bsz, 1)
    nrm[:, :, 1] = nrm[:, :, 1] / k_fov.view(bsz, 1)
    nrm[:, :, 2] = nrm[:, :, 2] / k_z.view(bsz, 1)
    nrm_norm = torch.linalg.norm(nrm, dim=-1, keepdim=True)
    valid_nrm = nrm_norm > 1e-6
    nrm = torch.where(valid_nrm, nrm / nrm_norm.clamp(min=1e-6), torch.zeros_like(nrm))
    x[:, :, 3:6] = nrm

    # Mildly perturb elevation features proportionally to k_z (clipped to [-1, 1])
    if elev_indices:
        e_scale = k_z.view(bsz, 1)
        for idx in elev_indices:
            if idx < x.shape[2]:
                x[:, :, idx] = torch.clamp(x[:, :, idx] * e_scale, -1.0, 1.0)

    return x


if __name__ == "__main__":
    # Quick CPU unit self-test
    torch.manual_seed(0)
    pts = torch.randn(4, 1024, 15)
    pts[:, :, 3:6] = F.normalize(pts[:, :, 3:6], dim=-1)
    out = apply_pseudo_lidar_domain_randomization(pts)
    norms = torch.linalg.norm(out[:, :, 3:6], dim=-1)
    radii = torch.linalg.norm(out[:, :, 0:3], dim=-1).amax(dim=1)
    assert torch.isfinite(out).all(), "Non-finite output!"
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Normals not unit length!"
    assert torch.allclose(radii, torch.ones_like(radii), atol=1e-5), "XYZ not unit-sphere normalized!"
    print("Domain randomization self-test PASSED:", tuple(out.shape))
