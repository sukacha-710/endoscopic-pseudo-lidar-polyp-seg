#!/usr/bin/env python3
"""Summarize and plot the 3 unified Step 1-2 baseline runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2/step1_2_runs")
RUN_SPECS = [
    ("old_E_bs8", "Old E (raw disp, FOV60, bs=8)"),
    ("new_R3_fov120_bs8", "New+BorderFix (R=3.0, FOV120, bs=8)"),
    ("new_R2p5_fov90_bs8", "New+BorderFix (R=2.5, FOV90, bs=8)"),
]


def load_log(run_dir: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with (run_dir / "training_log.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "epoch": int(r["epoch"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
                "polyp_iou": float(r["polyp_iou"]) * 100.0,
                "polyp_precision": float(r["polyp_precision"]) * 100.0,
                "polyp_recall": float(r["polyp_recall"]) * 100.0,
                "per_image_mean_polyp_iou": float(r["per_image_mean_polyp_iou"]) * 100.0,
            })
    return rows


def main() -> None:
    summaries: list[tuple[str, dict[str, Any], list[dict[str, float]]]] = []
    for folder, label in RUN_SPECS:
        run_dir = RUNS_ROOT / folder
        eval_path = run_dir / "final_evaluation.json"
        if not eval_path.is_file():
            raise FileNotFoundError(f"Missing evaluation file: {eval_path}")
        summary = json.loads(eval_path.read_text(encoding="utf-8"))
        logs = load_log(run_dir)
        summaries.append((label, summary, logs))

    # Plot learning curves (Polyp IoU, Loss, Precision/Recall, Per-image mean IoU)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    colors = ["#457b9d", "#e63946", "#2a9d8f"]

    for (label, summary, logs), col in zip(summaries, colors):
        ep = [r["epoch"] for r in logs]
        axes[0, 0].plot(ep, [r["polyp_iou"] for r in logs], label=label, color=col, linewidth=1.8)
        axes[0, 1].plot(ep, [r["per_image_mean_polyp_iou"] for r in logs], label=label, color=col, linewidth=1.8)
        axes[1, 0].plot(ep, [r["train_loss"] for r in logs], linestyle="--", color=col, alpha=0.65, linewidth=1.3, label=f"{label} (train)")
        axes[1, 0].plot(ep, [r["val_loss"] for r in logs], color=col, linewidth=1.8, label=f"{label} (val)")
        axes[1, 1].plot(ep, [r["polyp_precision"] for r in logs], color=col, linewidth=1.6, label=f"{label} (P)")
        axes[1, 1].plot(ep, [r["polyp_recall"] for r in logs], linestyle=":", color=col, linewidth=1.6, label=f"{label} (R)")

    axes[0, 0].set_title("Validation Global Pooled Polyp IoU (%)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Polyp IoU (%)")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("Validation Per-Image Mean Polyp IoU (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Mean Polyp IoU (%)")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].set_title("Train & Validation Weighted NLL Loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].set_title("Validation Precision (solid) & Recall (dotted)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("%")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=7)

    plt.tight_layout()
    chart_path = RUNS_ROOT / "step1_2_learning_curves.png"
    plt.savefig(chart_path)
    plt.close(fig)

    # Write Markdown report
    lines = [
        "# Step 1-2: 統一条件（batch_size=8, 100 epochs）3条件ベースライン比較結果",
        "",
        "共通設定: Kvasir-SEG 固定 split（train 800 / val 200）、1,024 点、9ch `[XYZ, normals, XYZ]`、PointNet++、Adam (lr=0.001, wd=0.0001)、batch_size=8、seed=0、100 epochs、resume なし、train-only weighted NLL。",
        "",
        "※参考（旧 batch_size=1 の E）：Best ep 71 = **42.58%**、Final ep 100 = **40.53%**（所要約 16 時間）",
        "",
        "## 1. Best Checkpoint 比較（学習時記録 / 独立再評価 seed 0）",
        "",
        "| 条件 | Best ep | Polyp IoU (学習時) | Polyp IoU (再評価) | Precision | Recall | mIoU | 画像平均 IoU | IoU=0 件数 | 所要時間 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s, _ in summaries:
        b = s["best_during_training"]
        br = s["best_canonical_reeval_seed0"]
        lines.append(
            f"| {label} | {s['best_epoch']} | **{b['polyp_iou']*100:.2f}%** | {br['polyp_iou']*100:.2f}% "
            f"| {b['polyp_precision']*100:.2f}% | {b['polyp_recall']*100:.2f}% | {b['miou']*100:.2f}% "
            f"| {b['per_image_mean_polyp_iou']*100:.2f}% | {b['per_image_iou_zero_count']}/200 | {s['elapsed_minutes']:.1f}分 |"
        )

    lines.extend([
        "",
        "## 2. Final Checkpoint (Epoch 100) 比較",
        "",
        "| 条件 | Final Polyp IoU (学習時) | Final Polyp IoU (再評価) | Precision | Recall | mIoU | 画像平均 IoU | Best との差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, s, _ in summaries:
        b = s["best_during_training"]
        f_m = s["final_during_training"]
        fr = s["final_canonical_reeval_seed0"]
        diff_pt = (f_m["polyp_iou"] - b["polyp_iou"]) * 100.0
        lines.append(
            f"| {label} | **{f_m['polyp_iou']*100:.2f}%** | {fr['polyp_iou']*100:.2f}% "
            f"| {f_m['polyp_precision']*100:.2f}% | {f_m['polyp_recall']*100:.2f}% | {f_m['miou']*100:.2f}% "
            f"| {f_m['per_image_mean_polyp_iou']*100:.2f}% | {diff_pt:+.2f} pt |"
        )

    lines.extend([
        "",
        "## 3. 学習曲線",
        "",
        f"![Step 1-2 Learning Curves](./step1_2_learning_curves.png)",
    ])

    report_path = RUNS_ROOT / "step1_2_comparison_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report to {report_path} and chart to {chart_path}", flush=True)


if __name__ == "__main__":
    main()
