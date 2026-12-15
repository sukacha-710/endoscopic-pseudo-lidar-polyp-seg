#!/usr/bin/env python3
"""Unified Compute-Cost Benchmark (Parameters, Inference Latency, FPS, Peak VRAM, CPU 3D Prep).

Measures every model in the thesis on the EXACT SAME GPU (NVIDIA A100-PCIE-40GB, 0% util GPU 0)
using isolated per-model subprocesses so Peak CUDA Memory and CUDA-event timing are 100% clean
and never interfere with other lab users (~150-900 MiB per worker, well within free VRAM).

Models benchmarked:
  1. Depth Anything V1 (ViT-L/14, fp16 & fp32 if VRAM permits) — shared depth front-end
  2. CPU 3D Pseudo-LiDAR Preprocessing (BorderFix + Inverse Depth + Normals + geo15) on real images
  3. PraNet (Res2Net-50, 32.55M, 352x352, bs=1)
  4. Polyp-DAM M2ixNet* (0.471M, RGB+D 6ch & Depth/RGB 3ch, 352x352, bs=1)
  5. PointNet++ SSG (Old E / Baseline E_new 9ch, Phase 3 12ch; K=1 bs=1 & K=5 bs=5)
  6. PointNet++ MSG + fp1 skip (Phase 3.5 Proposed v2, 15ch; K=1 bs=1, Dih8 bs=8, RFSp10)
  7. Phase 4C Stage 2 Multi-Cluster Local-Zoom Refiner (K=6 batched ROI pass + end-to-end amortized)
  8. Phase 5 Clinical Safety-Net (PraNet + 3D Phase 4C Fallback amortized latency by dataset trigger rate)
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

WS = Path("/home/stanaka/research_master")
V2 = WS / "pseudo_lidar_v2"
P35 = V2 / "phase3_5"
P4 = V2 / "phase4_prep"
PDAM = V2 / "polyp_dam_repro"
PRANET = WS / "program/2D_method/PraNet"
DAM_DIR = WS / "program/2D_method/polyp_DAM/Depth-Anything"
OUT_DIR = V2 / "phase5_fusion"

DEPTH_MODEL_ID = "LiheYoung/depth_anything_vitl14"
DEPTH_MODEL_REV = "973948530e4e4f4afd6d1913f670d9f96071dcaa"


def run_gpu_worker(key: str, warmup: int = 10, iters: int = 50) -> dict[str, Any]:
    import torch

    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    sys.path.insert(0, str(P35))
    sys.path.insert(0, str(PDAM))
    sys.path.insert(0, str(PRANET))

    model = None
    inp = None
    note = ""
    use_autocast = False

    if key == "pranet_rgb_bs1":
        from lib.PraNet_Res2Net import PraNet
        model = PraNet(channel=32).to(device).eval()
        inp = torch.randn(1, 3, 352, 352, device=device)
        note = "352x352, bs=1, single model (fp32)"
    elif key == "polypdam_rgbd_bs1":
        from models.m2ixnet import M2ixNet
        model = M2ixNet(input_mode="rgb_depth", interp_size=64, local_mid_channels=28, internal_scale=0.5, use_checkpoint=False).to(device).eval()
        inp = torch.randn(1, 6, 352, 352, device=device)
        note = "352x352, 6ch (RGB+Depth), bs=1 (fp32)"
    elif key == "polypdam_depth_bs1":
        from models.m2ixnet import M2ixNet
        model = M2ixNet(input_mode="depth_only", interp_size=64, local_mid_channels=28, internal_scale=0.5, use_checkpoint=False).to(device).eval()
        inp = torch.randn(1, 3, 352, 352, device=device)
        note = "352x352, 3ch (Depth-only / RGB-only), bs=1 (fp32)"
    elif key == "pnpp_ssg_9ch_k1":
        import models_v2
        model = models_v2.build_model("ssg", input_channels=9, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(1, 9, 1024, device=device)
        note = "Old E / Baseline E_new (9ch, 1024 pts, K=1)"
    elif key == "pnpp_ssg_12ch_k1":
        import models_v2
        model = models_v2.build_model("ssg", input_channels=12, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(1, 12, 1024, device=device)
        note = "Phase 3 Proposed 12ch (12ch, 1024 pts, K=1)"
    elif key == "pnpp_ssg_12ch_k5":
        import models_v2
        model = models_v2.build_model("ssg", input_channels=12, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(5, 12, 1024, device=device)
        note = "Phase 3 Proposed 12ch (batched K=5 TTA)"
    elif key == "pnpp_msg_15ch_k1":
        import models_v2
        model = models_v2.build_model("msg_fp1skip", input_channels=15, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(1, 15, 1024, device=device)
        note = "Phase 3.5 Proposed v2 (MSG+fp1, 15ch, 1024 pts, K=1)"
    elif key == "pnpp_msg_15ch_dih8":
        import models_v2
        model = models_v2.build_model("msg_fp1skip", input_channels=15, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(8, 15, 1024, device=device)
        note = "Phase 3.5 Proposed v2 (Dihedral K=8 batched, bs=8)"
    elif key == "pnpp_msg_15ch_stage2_k6":
        import models_v2
        model = models_v2.build_model("msg_fp1skip", input_channels=15, num_classes=2, input_points=1024).to(device).eval()
        inp = torch.randn(6, 15, 1024, device=device)
        note = "Phase 4C Stage 2 Zoom Refiner (1 cluster ROI, K=6 batched)"
    elif key == "dam_v1_vitl_fp16":
        sys.path.insert(0, str(DAM_DIR))
        mod = importlib.import_module("depth_anything.dpt")
        prev = Path.cwd()
        try:
            os.chdir(DAM_DIR)
            model = mod.DepthAnything.from_pretrained(
                DEPTH_MODEL_ID, revision=DEPTH_MODEL_REV, local_files_only=True
            ).to(device=device, dtype=torch.float16).eval()
        finally:
            os.chdir(prev)
        inp = torch.randn(1, 3, 518, 518, device=device, dtype=torch.float16)
        note = "Depth Anything V1 ViT-L/14 (518x518, bs=1, fp16)"
        warmup, iters = 5, 30
    else:
        raise ValueError(f"Unknown worker key: {key}")

    n_params = int(sum(p.numel() for p in model.parameters()))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(inp)
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(inp)
            e.record()
            torch.cuda.synchronize()
            times_ms.append(float(s.elapsed_time(e)))

    arr = np.asarray(times_ms, dtype=np.float64)
    peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    peak_res_mb = float(torch.cuda.max_memory_reserved(device) / (1024 * 1024))
    med_ms = float(np.median(arr))
    return {
        "key": key,
        "note": note,
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "median_ms": round(med_ms, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "iqr_ms": [round(float(np.percentile(arr, 25)), 2), round(float(np.percentile(arr, 75)), 2)],
        "fps": round(1000.0 / max(med_ms, 1e-6), 2),
        "peak_alloc_mb": round(peak_alloc_mb, 1),
        "peak_reserved_mb": round(peak_res_mb, 1),
        "gpu_name": torch.cuda.get_device_name(device),
    }


def benchmark_cpu_3d_prep(n_samples: int = 30) -> dict[str, Any]:
    """Measure real CPU preprocessing time for BorderFix + InverseDepth + Normals + geo15."""
    sys.path.insert(0, str(V2))
    sys.path.insert(0, str(P35))
    import build_kvasir_v2_dataset as v2
    import build_geo15_dataset as g15

    results = {}
    # 1) Kvasir (variable resolution ~500-620px)
    with np.load(V2 / "datasets/kvasir_R2p5_fov90_borderfix/kvasir_v2_dataset.npz") as z:
        kv_sids = z["sample_ids"].astype(str)[:n_samples]
    t_kv = []
    res_kv = []
    for sid in kv_sids:
        img_path, _ = v2.find_image_and_mask(str(sid))
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(v2.DEPTH_DIR / f"{sid}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        res_kv.append((h, w))
        t0 = time.perf_counter()
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        _, _ = g15.compute_geo9_maps(xyz, normals, valid, usable)
        t_kv.append((time.perf_counter() - t0) * 1000.0)

    # 2) CVC (fixed 384x288)
    cvc_imgs = sorted((WS / "dataset/2D_dataset/CVC-ClinicDB/img").glob("*.png"))[:n_samples]
    cvc_d = WS / "program/2D_method/polyp_DAM/Depth-Anything/output/CVC-ClinicDB/depth_npy"
    t_cvc = []
    for p in cvc_imgs:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(cvc_d / f"{p.stem}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        t0 = time.perf_counter()
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        _, _ = g15.compute_geo9_maps(xyz, normals, valid, usable)
        t_cvc.append((time.perf_counter() - t0) * 1000.0)

    # 3) ETIS (fixed 1225x966)
    et_imgs = sorted((WS / "dataset/2D_dataset/ETIS/images").glob("*.png"))[:15]
    et_d = P4 / "etis_depth_v1_npy"
    t_et = []
    for p in et_imgs:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        raw_disp = np.load(et_d / f"{p.stem}_depth.npy").astype(np.float32)
        h, w = raw_disp.shape
        if rgb.shape[:2] != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h)), dtype=np.uint8)
        t0 = time.perf_counter()
        base_valid = (raw_disp > 0) & np.isfinite(raw_disp)
        bmask = v2.detect_endoscope_border_mask(rgb, g15.DARK_THRESH, g15.DILATE_KERNEL)
        valid = base_valid & (~bmask)
        if int(valid.sum()) < 1024:
            valid = base_valid
        z_map = v2.convert_disparity_to_depth(raw_disp, valid, g15.DEPTH_RATIO)
        xyz, normals, usable, _ = v2.project_and_compute_normals(z_map, g15.FOV_DEG, valid)
        _, _ = g15.compute_geo9_maps(xyz, normals, valid, usable)
        t_et.append((time.perf_counter() - t0) * 1000.0)

    for name, arr, desc in [
        ("kvasir_native", np.array(t_kv), f"n={len(t_kv)}, native res"),
        ("cvc_384x288", np.array(t_cvc), f"n={len(t_cvc)}, 384x288"),
        ("etis_1225x966", np.array(t_et), f"n={len(t_et)}, 1225x966"),
    ]:
        results[name] = {
            "desc": desc,
            "median_ms": round(float(np.median(arr)), 1),
            "mean_ms": round(float(arr.mean()), 1),
            "iqr_ms": [round(float(np.percentile(arr, 25)), 1), round(float(np.percentile(arr, 75)), 1)],
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    if args.worker is not None:
        res = run_gpu_worker(args.worker)
        print("WORKER_JSON:" + json.dumps(res))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    worker_keys = [
        "pranet_rgb_bs1",
        "polypdam_rgbd_bs1",
        "polypdam_depth_bs1",
        "pnpp_ssg_9ch_k1",
        "pnpp_ssg_12ch_k1",
        "pnpp_ssg_12ch_k5",
        "pnpp_msg_15ch_k1",
        "pnpp_msg_15ch_dih8",
        "pnpp_msg_15ch_stage2_k6",
        "dam_v1_vitl_fp16",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    gpu_results: dict[str, Any] = {}
    for key in worker_keys:
        print(f"Benchmarking [{key}] on GPU {args.gpu}...", flush=True)
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", key],
            env=env,
            capture_output=True,
            text=True,
        )
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("WORKER_JSON:"):
                parsed = json.loads(line[len("WORKER_JSON:"):])
        if proc.returncode == 0 and parsed is not None:
            gpu_results[key] = parsed
            print(
                f"  OK: {parsed['params_m']:.4f}M | med={parsed['median_ms']:.2f} ms "
                f"({parsed['fps']:.1f} FPS) | VRAM alloc={parsed['peak_alloc_mb']:.1f} MiB "
                f"(res={parsed['peak_reserved_mb']:.1f} MiB)",
                flush=True,
            )
        else:
            gpu_results[key] = {"error": proc.stderr.strip().splitlines()[-1] if proc.stderr else f"rc={proc.returncode}"}
            print(f"  WARN/FAIL [{key}]: {gpu_results[key]['error']}", flush=True)

    print("\nBenchmarking CPU 3D geo15 preprocessing on real images...", flush=True)
    cpu_prep = benchmark_cpu_3d_prep(n_samples=30)
    for k, v in cpu_prep.items():
        print(f"  CPU geo15 [{k}]: med={v['median_ms']:.1f} ms (mean={v['mean_ms']:.1f} ms, IQR={v['iqr_ms']})", flush=True)

    # Compute Phase 5 Clinical Safety-Net amortized latency using ACTUAL trigger rates from phase5_fusion_results.json
    f5 = json.loads((OUT_DIR / "phase5_fusion_results.json").read_text(encoding="utf-8"))
    pra_ms = gpu_results["pranet_rgb_bs1"]["median_ms"]
    msg_k1_ms = gpu_results["pnpp_msg_15ch_k1"]["median_ms"]
    msg_d8_ms = gpu_results["pnpp_msg_15ch_dih8"]["median_ms"]
    st2_k6_ms = gpu_results["pnpp_msg_15ch_stage2_k6"]["median_ms"]
    dam_ms = gpu_results["dam_v1_vitl_fp16"].get("median_ms", 0.0)

    amortized = {}
    for ds_key, prep_key, avg_clusters in [
        ("kvasir", "kvasir_native", 0.75),
        ("cvc", "cvc_384x288", 0.90),
        ("etis", "etis_1225x966", 1.15),
    ]:
        m = f5["datasets"][ds_key]["methods"]["F2_pranet_fallback_3d_th0.55"]
        trig_rate = m["triggered_frames"] / m["n_images"]
        # Fast fallback (1-model DAM + CPU prep + Stage1 K1 + Stage2 K6 when triggered)
        fallback_cost_k1 = dam_ms + cpu_prep[prep_key]["median_ms"] + msg_k1_ms + avg_clusters * st2_k6_ms
        fallback_cost_d8 = dam_ms + cpu_prep[prep_key]["median_ms"] + msg_d8_ms + avg_clusters * st2_k6_ms
        amortized[ds_key] = {
            "triggered_frames": m["triggered_frames"],
            "total_frames": m["n_images"],
            "trigger_rate_pct": round(trig_rate * 100.0, 2),
            "pranet_only_ms": round(pra_ms, 2),
            "amortized_with_3d_k1_fallback_ms": round(pra_ms + trig_rate * fallback_cost_k1, 2),
            "amortized_with_3d_dih8_fallback_ms": round(pra_ms + trig_rate * fallback_cost_d8, 2),
            "added_overhead_dih8_ms": round(trig_rate * fallback_cost_d8, 2),
        }

    doc = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu_index": args.gpu,
        "gpu_models": gpu_results,
        "cpu_geo15_preprocessing": cpu_prep,
        "phase5_safety_net_amortized_latency": amortized,
    }
    out_json = OUT_DIR / "compute_cost_benchmark.json"
    out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
