#!/usr/bin/env python3
"""Summarize all Phase 2 ablation runs and generate comparison report + charts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
P2_ROOT = V2_ROOT / "phase2_runs"

RUN_LIST = [
    (V2_ROOT / "step1_2_runs/old_E_bs8", "0. Old E (raw disp, FOV60, bs=8)"),
    (V2_ROOT / "step1_2_runs/new_R2p5_fov90_bs8", "1. Baseline E_new (R=2.5, FOV90, BorderFix)"),
    (P2_ROOT / "p2_1_geo12", "2-1. + 12ch Multiscale Curvature"),
    (P2_ROOT / "p2_2a_resample", "2-2a. + Per-Epoch Uniform Resampling"),
    (P2_ROOT / "p2_2b_uniform_grid", "2-2b. + 2D Uniform Grid Sampling"),
    (P2_ROOT / "p2_3a_cosine_dice", "2-3a. + Cosine LR + CE/Dice Loss"),
    (P2_ROOT / "p2_3b_cosine_dice_aug", "2-3b. + Cosine LR + CE/Dice + 3D Aug"),
    (P2_ROOT / "p2_4_proposed_9ch", "2-4a. Proposed 9ch (Resample+Cosine+Dice+Aug)"),
    (P2_ROOT / "p2_4_proposed_12ch", "2-4b. Proposed 12ch (Geo12+Resample+Cosine+Dice+Aug)"),
]


def load_log(run_dir: Path) -> list[dict[str, float]]:
    rows = []
    with (run_dir / "training_log.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "epoch": int(r["epoch"]),
                "polyp_iou": float(r["polyp_iou"]) * 100.0,
                "img_mean": float(r["per_image_mean_polyp_iou"]) * 100.0,
                "val_loss": float(r["val_loss"]),
                "train_loss": float(r["train_loss"]),
            })
    return rows


def main() -> None:
    entries: list[tuple[str, dict[str, Any], list[dict[str, float]]]] = []
    for run_dir, label in RUN_LIST:
        eval_path = run_dir / "final_evaluation.json"
        if eval_path.is_file():
            entries.append((label, json.loads(eval_path.read_text(encoding="utf-8")), load_log(run_dir)))

    # Load spatial TTA jsons if present
    tta_map: dict[str, dict[str, Any]] = {}
    for key, fname in [
        ("1. Baseline E_new (R=2.5, FOV90, BorderFix)", "tta_eval_baseline_R2p5_fov90.json"),
        ("2-4a. Proposed 9ch (Resample+Cosine+Dice+Aug)", "tta_eval_p2_4_proposed_9ch.json"),
        ("2-4b. Proposed 12ch (Geo12+Resample+Cosine+Dice+Aug)", "tta_eval_p2_4_proposed_12ch.json"),
    ]:
        p = P2_ROOT / fname
        if p.is_file():
            tta_map[key] = json.loads(p.read_text(encoding="utf-8"))

    # Plot 1: Bar chart of Best (K1 re-eval), Final (K1 re-eval), and Hybrid Spatial TTA (if available)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160)
    labels_short = [lbl.split(".")[0] + "." + lbl.split(".")[1][:28] for lbl, _, _ in entries]
    best_vals = []
    final_vals = []
    for _, s, _ in entries:
        b = s.get("best_canonical_reeval_k1") or s.get("best_canonical_reeval_seed0")
        f = s.get("final_canonical_reeval_k1") or s.get("final_canonical_reeval_seed0")
        best_vals.append(b["polyp_iou"] * 100.0)
        final_vals.append(f["polyp_iou"] * 100.0)

    y_pos = list(range(len(entries)))
    h = 0.36
    ax1.barh([y - h / 2 for y in y_pos], best_vals, height=h, label="Best ckpt (K=1 re-eval)", color="#2a9d8f")
    ax1.barh([y + h / 2 for y in y_pos], final_vals, height=h, label="Final ep100 (K=1 re-eval)", color="#457b9d")
    for y, bv, fv in zip(y_pos, best_vals, final_vals):
        ax1.text(bv + 0.4, y - h / 2, f"{bv:.2f}%", va="center", fontsize=8)
        ax1.text(fv + 0.4, y + h / 2, f"{fv:.2f}%", va="center", fontsize=8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_short, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(45, 72)
    ax1.set_xlabel("Validation Global Pooled Polyp IoU (%)")
    ax1.set_title("Phase 2 Ablation Summary (K=1 Canonical Re-eval)")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8)

    # Plot 2: Learning curves for key progression milestones
    key_prefixes = ("0.", "1.", "2-1.", "2-3b.", "2-4a.", "2-4b.")
    palette = ["#6c757d", "#457b9d", "#e9c46a", "#f4a261", "#2a9d8f", "#e63946"]
    c_idx = 0
    for label, _, logs in entries:
        if any(label.startswith(pref) for pref in key_prefixes):
            ep = [r["epoch"] for r in logs]
            ax2.plot(ep, [r["polyp_iou"] for r in logs], label=label, color=palette[c_idx % len(palette)], linewidth=1.8)
            c_idx += 1
    ax2.set_title("Validation Polyp IoU Progression (100 Epochs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Polyp IoU (%)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    chart_path = P2_ROOT / "phase2_ablation_summary.png"
    plt.savefig(chart_path)
    plt.close(fig)

    # Write markdown report
    lines = [
        "# Phase 2: 内視鏡適応アブレーション結果まとめ",
        "",
        "共通設定: Kvasir-SEG 固定 split（train 800 / val 200）、1,024 点、PointNet++、Adam (`lr=0.001`, `wd=0.0001`)、`batch_size=8`、100 epochs、seed=0、resume なし。",
        "",
        "## 1. 全条件比較表（学習時記録および独立再評価）",
        "",
        "| 条件 | Best ep | Best Polyp IoU (学習時) | Best K=1 再評価 | Best K=5 FPS | Final ep100 (K=1) | Best P / R | 画像平均 IoU (Best) | IoU=0 件数 | 時間 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s, _ in entries:
        b = s["best_during_training"]
        bk1 = s.get("best_canonical_reeval_k1") or s.get("best_canonical_reeval_seed0")
        bk5 = s.get("best_fps_tta_k5")
        fk1 = s.get("final_canonical_reeval_k1") or s.get("final_canonical_reeval_seed0")
        k5_str = f"{bk5['polyp_iou']*100:.2f}%" if bk5 else "—"
        lines.append(
            f"| {label} | {s['best_epoch']} | **{b['polyp_iou']*100:.2f}%** | {bk1['polyp_iou']*100:.2f}% "
            f"| {k5_str} | {fk1['polyp_iou']*100:.2f}% "
            f"| {b['polyp_precision']*100:.1f}% / {b['polyp_recall']*100:.1f}% "
            f"| {b['per_image_mean_polyp_iou']*100:.2f}% | {b['per_image_iou_zero_count']}/200 | {s['elapsed_minutes']:.1f}分 |"
        )

    if tta_map:
        lines.extend([
            "",
            "## 2. 推論時 空間マルチサンプリング TTA（K=5 独立抽出＋kNN 統合、同一 204,800 評価画素上）",
            "",
            "| モデル | 単一推論 K=1 | FPS K=5 | 空間マルチ K=5 (kNN) | ハイブリッド (FPS+空間 K=5) | 画像平均 IoU (Hybrid) | IoU=0 (Spatial K=5) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label, td in tta_map.items():
            lines.append(
                f"| {label} | {td['single_pass_k1']['polyp_iou']*100:.2f}% "
                f"| {td['fps_multipass_k5']['polyp_iou']*100:.2f}% "
                f"| **{td['spatial_multisampling_k5_knn']['polyp_iou']*100:.2f}%** "
                f"| **{td['hybrid_fps_plus_spatial_k5']['polyp_iou']*100:.2f}%** "
                f"| {td['hybrid_fps_plus_spatial_k5']['per_image_mean_polyp_iou']*100:.2f}% "
                f"| {td['spatial_multisampling_k5_knn']['per_image_iou_zero_count']}/200 |"
            )

    lines.extend([
        "",
        "## 3. 可視化",
        "",
        "![Phase 2 Ablation Summary](./phase2_ablation_summary.png)",
    ])

    report_path = P2_ROOT / "phase2_ablation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
