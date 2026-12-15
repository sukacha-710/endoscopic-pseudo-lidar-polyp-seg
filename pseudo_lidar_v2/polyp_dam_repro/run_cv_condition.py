"""Sequential 5-fold CV launcher for one input_mode on a specified GPU (resumable)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_mode", choices=["rgb_depth", "depth_only", "rgb_only"], required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval_every", type=int, default=30)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    train_script = root / "train_polyp_dam.py"
    base_out = root / "runs" / f"cv5_{args.input_mode}"

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t0_all = time.perf_counter()
    for fold in range(5):
        fold_dir = base_out / f"fold_{fold}"
        if (fold_dir / "final_checkpoint.pth").exists() and (fold_dir / "final_eval.json").exists():
            print(f"[SKIP] {args.input_mode} fold {fold} already finished at {fold_dir}", flush=True)
            continue

        print(f"\n========== START {args.input_mode} fold {fold}/4 on GPU {args.gpu} ==========", flush=True)
        cmd = [
            sys.executable,
            str(train_script),
            "--mode", "cv",
            "--input_mode", args.input_mode,
            "--fold", str(fold),
            "--gpu", str(args.gpu),
            "--epochs", str(args.epochs),
            "--batch_size", "4",
            "--grad_accum", "4",
            "--lr", str(args.lr),
            "--weight_decay", "1e-4",
            "--scheduler", "cosine",
            "--warmup_epochs", "5",
            "--internal_scale", "0.5",
            "--eval_every", str(args.eval_every),
            "--seed", "42",
            "--out_dir", str(fold_dir),
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            print(f"[ERROR] {args.input_mode} fold {fold} failed with exit code {res.returncode}", flush=True)
            sys.exit(res.returncode)

    total_h = (time.perf_counter() - t0_all) / 3600.0
    print(f"\n========== ALL 5 FOLDS DONE for {args.input_mode} in {total_h:.2f} hours ==========", flush=True)


if __name__ == "__main__":
    main()
