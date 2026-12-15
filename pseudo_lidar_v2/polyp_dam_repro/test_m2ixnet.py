"""Unit tests for M^2ixNet: shapes, parameter count (~0.47M), gradients, and GPU VRAM/speed benchmark."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.m2ixnet import M2ixNet
from losses import polyp_dam_deep_supervision_loss
from data.polyp_dataset import make_sanity_split, PolypDAMDataset


def test_cpu_unit():
    print("=== 1. CPU Unit Tests (all 3 input modes + multi-scale shapes + gradients) ===")
    for mode, in_ch in [("rgb_depth", 6), ("depth_only", 3), ("rgb_only", 3)]:
        model = M2ixNet(input_mode=mode)
        pinfo = model.count_parameters()
        print(f"  [{mode:10s}] params={pinfo['total']:,} ({pinfo['total_millions']:.4f}M) | "
              f"stem={pinfo['stem']:,} global32={pinfo['global_32x']:,} local32={pinfo['local_32x']:,} heads={pinfo['heads_4x']:,}")
        assert 430_000 <= pinfo["total"] <= 500_000, f"Params out of target range: {pinfo['total']}"

        for sz in (256, 352, 448):
            x = torch.randn(2, in_ch, sz, sz)
            gt = (torch.rand(2, 1, sz, sz) > 0.7).float()
            outs = model(x)
            assert outs[0].shape == (2, 1, sz, sz)
            assert outs[1].shape == (2, 1, 256, 256)
            assert outs[2].shape == (2, 1, 128, 128)
            assert outs[3].shape == (2, 1, 64, 64)
            loss, _ = polyp_dam_deep_supervision_loss(outs, gt)
            assert torch.isfinite(loss), f"Non-finite loss at {mode}/{sz}"
            if sz == 352:
                model.zero_grad()
                loss.backward()
                grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
                assert len(grad_norms) == sum(1 for p in model.parameters() if p.requires_grad)
                assert all(g >= 0.0 for g in grad_norms) and max(grad_norms) > 0.0
    print("  -> CPU Unit Tests PASSED!")


def test_dataset_loader():
    print("\n=== 2. Dataset & Sanity Split Verification ===")
    split = make_sanity_split(seed=42)
    for k, recs in split.items():
        print(f"  split[{k:12s}]: {len(recs)} images")
    assert len(split["train"]) == 1450
    assert len(split["test_kvasir"]) == 100
    assert len(split["test_cvc"]) == 62
    assert len(split["test_etis"]) == 196

    for mode, ch in [("rgb_depth", 6), ("depth_only", 3), ("rgb_only", 3)]:
        ds = PolypDAMDataset(split["train"][:4], input_mode=mode, img_size=352, augment=True)
        inp, mask = ds[0]
        assert inp.shape == (ch, 352, 352), inp.shape
        assert mask.shape == (1, 352, 352), mask.shape
        assert torch.isfinite(inp).all()
    # Also test CVC and ETIS sample loading
    for name in ("test_kvasir", "test_cvc", "test_etis"):
        ds = PolypDAMDataset(split[name][:2], input_mode="rgb_depth", img_size=352, augment=False, return_orig_gt=True)
        item = ds[0]
        assert item["input"].shape == (6, 352, 352)
        assert item["mask_orig"].shape == item["orig_hw"]
    print("  -> Dataset & Split Verification PASSED!")


def benchmark_gpu(gpu_id: int = 3):
    if not torch.cuda.is_available():
        print("\nCUDA unavailable, skipping GPU benchmark.")
        return
    print(f"\n=== 3. GPU VRAM & Speed Benchmark (GPU {gpu_id}, bs=16, bf16 AMP) ===")
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    _ = torch.zeros(1, device=device)
    for bs in (8, 16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = M2ixNet(input_mode="rgb_depth", use_checkpoint=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

        try:
            for step in range(2):
                if step == 1:
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                for sz in (256, 352, 448):
                    x = torch.randn(bs, 6, sz, sz, device=device)
                    gt = (torch.rand(bs, 1, sz, sz, device=device) > 0.8).float()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs = model(x)
                        loss, _ = polyp_dam_deep_supervision_loss(outs, gt)
                    loss.backward()
                    opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            steps_per_ep = 1450 // bs
            est_ep_sec = dt * steps_per_ep
            print(f"  use_checkpoint=True, bs={bs:2d}: 1 multi-scale step={dt:.3f}s | "
                  f"est 1ep({steps_per_ep} steps)={est_ep_sec:.1f}s | est 200ep={est_ep_sec*200/60:.1f}min | "
                  f"peak_VRAM={peak_mib:.0f} MiB")
        except RuntimeError as e:
            print(f"  use_checkpoint=True, bs={bs:2d}: FAILED ({e})")
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_cpu_unit()
    test_dataset_loader()
    gpu_id = int(os.environ.get("TEST_GPU_ID", "3"))
    benchmark_gpu(gpu_id=gpu_id)
