#!/usr/bin/env python3
"""Resumable runner for a subset of PraNet 5-fold CV folds on a specified GPU."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated fold indices")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval_every", type=int, default=10)
    args = parser.parse_args()

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]
    root = Path(__file__).resolve().parent
    train_script = root / "train_pranet_cv.py"
    base_out = root / "runs" / "cv5_rgb_only"

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t0_all = time.perf_counter()
    for fold in folds:
        fold_dir = base_out / f"fold_{fold}"
        if (fold_dir / "final_checkpoint.pth").exists() and (fold_dir / "final_eval.json").exists():
            print(f"[SKIP] PraNet fold {fold} already finished at {fold_dir}", flush=True)
            continue

        print(f"\n========== START PraNet fold {fold}/4 on GPU {args.gpu} ==========", flush=True)
        cmd = [
            sys.executable,
            str(train_script),
            "--fold", str(fold),
            "--gpu", str(args.gpu),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--weight_decay", "1e-4",
            "--warmup_epochs", "3",
            "--clip", "0.5",
            "--eval_every", str(args.eval_every),
            "--seed", "42",
            "--out_dir", str(fold_dir),
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            print(f"[ERROR] PraNet fold {fold} failed with exit code {res.returncode}", flush=True)
            sys.exit(res.returncode)

    total_m = (time.perf_counter() - t0_all) / 60.0
    print(f"\n========== FOLDS {folds} DONE on GPU {args.gpu} in {total_m:.2f} min ==========", flush=True)


if __name__ == "__main__":
    main()
