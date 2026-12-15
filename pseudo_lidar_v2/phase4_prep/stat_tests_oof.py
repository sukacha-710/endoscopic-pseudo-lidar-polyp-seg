#!/usr/bin/env python3
"""Paired statistical significance & image-level bootstrap 95% CI suite for 5-fold CV OOF predictions.

Computes publication-ready statistical evidence across all 1,000 Kvasir-SEG OOF images
(plus morphological subsets: Sessile n=196 vs Non-Sessile n=804):
  1. Per-model Pooled Polyp IoU with image-level Bootstrap 95% CI (B=2000)
  2. Per-image Mean IoU, Median [Q25, Q75], and IoU=0 failure rate
  3. Pairwise comparisons (B vs A):
       - Paired Bootstrap 95% CI & two-sided p-value for Pooled Polyp IoU delta
       - Two-sided Wilcoxon signed-rank test on per-image Polyp IoU (exact/asymptotic p, wins/ties/losses)
       - Paired Bootstrap 95% CI for per-image Mean IoU delta
       - Exact McNemar test on catastrophic failure (IoU == 0) reduction

Reusable: Pass `--extra-cv-dir <name>=<path>` once Phase 3.5 Proposed v2 (or Phase 4 v3) finishes!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def wilcoxon_signed_rank_two_sided(diff: np.ndarray) -> tuple[float, float, float]:
    """Two-sided Wilcoxon signed-rank test (normal approximation with tie & continuity correction).

    Returns (W_plus, z_score, two_sided_p). Exact to high precision for N >= 20.
    """
    d = diff[np.abs(diff) > 1e-12]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 1.0
    abs_d = np.abs(d)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    w_stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0.0:
        return w_stat, 0.0, 1.0
    sd_w = math.sqrt(var_w)
    # Continuity correction
    z = (abs(w_plus - mean_w) - 0.5) / sd_w
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2.0))
    return w_stat, (w_plus - mean_w) / sd_w, float(min(max(p, 0.0), 1.0))


def mcnemar_exact_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar test for discordant counts (n10, n01)."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    prob = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return float(min(1.0, 2.0 * prob))

V2_ROOT = Path("/home/stanaka/research_master/pseudo_lidar_v2")
P3_CV = V2_ROOT / "phase3_cv_runs"
P35_PRIS = V2_ROOT / "phase3_5/step1_priority_s/cv5_proposed12ch_rotflip_tta_oof.npz"
P4_ROOT = V2_ROOT / "phase4_prep"
SESSILE_IDS_JSON = P4_ROOT / "sessile_kvasir_ids.json"


def load_5fold_cv(cv_dir: Path, prob_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load fold_0..fold_4 OOF arrays plus fold index per image."""
    sids, tgts, probs, fold_ids = [], [], [], []
    for f in range(5):
        with np.load(cv_dir / f"fold_{f}" / "oof_predictions.npz") as z:
            s = z["sample_ids"].astype(str)
            sids.append(s)
            tgts.append(z["targets"].astype(np.uint8))
            probs.append(z[prob_key].astype(np.float32))
            fold_ids.append(np.full(len(s), f, dtype=np.int32))
    return (
        np.concatenate(sids),
        np.concatenate(tgts),
        np.concatenate(probs),
        np.concatenate(fold_ids),
    )


def nested_oof_thresholds(probs: np.ndarray, targets: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    """Strictly leak-free nested OOF thresholds (threshold for fold f tuned ONLY on folds != f)."""
    grid = np.linspace(0.30, 0.85, 56)
    th_vec = np.zeros((len(targets), 1), dtype=np.float32)
    gt = targets == 1
    for f in range(5):
        tr = fold_ids != f
        p_tr, g_tr = probs[tr], gt[tr]
        best_th, best_iou = 0.50, -1.0
        for th in grid:
            pred = p_tr >= th
            tp = int((pred & g_tr).sum())
            fp = int((pred & ~g_tr).sum())
            fn = int((~pred & g_tr).sum())
            iou = tp / max(1, tp + fp + fn)
            if iou > best_iou:
                best_iou = iou
                best_th = float(th)
        th_vec[fold_ids == f, 0] = best_th
    return th_vec


def per_image_counts(probs: np.ndarray, targets: np.ndarray, th: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pred = probs >= th
    gt = targets == 1
    tp = (pred & gt).sum(axis=1).astype(np.int64)
    fp = (pred & ~gt).sum(axis=1).astype(np.int64)
    fn = (~pred & gt).sum(axis=1).astype(np.int64)
    denom = tp + fp + fn
    img_iou = np.where(denom > 0, tp / np.maximum(denom, 1), 1.0).astype(np.float64)
    return tp, fp, fn, img_iou


def summarize_model(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    img_iou: np.ndarray,
    gt_pos: np.ndarray,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    pooled_iou = float(tp.sum() / max(1, (tp + fp + fn).sum()))
    boot_tp = tp[boot_idx].sum(axis=1)
    boot_den = (tp + fp + fn)[boot_idx].sum(axis=1)
    boot_pooled = boot_tp / np.maximum(boot_den, 1)
    ci_lo, ci_hi = np.percentile(boot_pooled, [2.5, 97.5])

    boot_img_mean = img_iou[boot_idx].mean(axis=1)
    ici_lo, ici_hi = np.percentile(boot_img_mean, [2.5, 97.5])

    q25, med, q75 = np.percentile(img_iou, [25.0, 50.0, 75.0])
    iou_zero = int(((tp == 0) & gt_pos).sum())
    return {
        "n_images": int(len(tp)),
        "pooled_iou_pct": round(pooled_iou * 100.0, 2),
        "pooled_iou_ci95_pct": [round(float(ci_lo) * 100.0, 2), round(float(ci_hi) * 100.0, 2)],
        "img_mean_iou_pct": round(float(img_iou.mean()) * 100.0, 2),
        "img_mean_ci95_pct": [round(float(ici_lo) * 100.0, 2), round(float(ici_hi) * 100.0, 2)],
        "img_median_iqr_pct": [round(float(med) * 100.0, 2), round(float(q25) * 100.0, 2), round(float(q75) * 100.0, 2)],
        "iou_zero_count": iou_zero,
        "iou_zero_pct": round(100.0 * iou_zero / max(1, len(tp)), 2),
    }


def compare_pair(
    a: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    gt_pos: np.ndarray,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    tp_a, fp_a, fn_a, iou_a = a
    tp_b, fp_b, fn_b, iou_b = b

    den_a = tp_a + fp_a + fn_a
    den_b = tp_b + fp_b + fn_b
    pooled_a = float(tp_a.sum() / max(1, den_a.sum()))
    pooled_b = float(tp_b.sum() / max(1, den_b.sum()))
    delta_pooled = pooled_b - pooled_a

    # Paired image-level bootstrap for pooled IoU difference
    bp_a = tp_a[boot_idx].sum(axis=1) / np.maximum(den_a[boot_idx].sum(axis=1), 1)
    bp_b = tp_b[boot_idx].sum(axis=1) / np.maximum(den_b[boot_idx].sum(axis=1), 1)
    b_diff = bp_b - bp_a
    p_lo, p_hi = np.percentile(b_diff, [2.5, 97.5])
    # Two-sided bootstrap p-value (fraction crossing 0)
    p_boot_pooled = float(2.0 * min(np.mean(b_diff <= 0.0), np.mean(b_diff >= 0.0)))
    p_boot_pooled = max(p_boot_pooled, 1.0 / len(boot_idx))

    # Per-image paired Wilcoxon signed-rank test (tie & continuity corrected)
    diff_img = iou_b - iou_a
    w_stat, w_z, w_p = wilcoxon_signed_rank_two_sided(diff_img)

    bi_diff = diff_img[boot_idx].mean(axis=1)
    di_lo, di_hi = np.percentile(bi_diff, [2.5, 97.5])

    # McNemar exact test on catastrophic failures (IoU == 0)
    fail_a = (tp_a == 0) & gt_pos
    fail_b = (tp_b == 0) & gt_pos
    n10 = int((fail_a & ~fail_b).sum())  # rescued by B
    n01 = int((~fail_a & fail_b).sum())  # newly failed in B
    mcnemar_p = mcnemar_exact_two_sided(n10, n01)

    return {
        "n_images": int(len(tp_a)),
        "delta_pooled_iou_pt": round(delta_pooled * 100.0, 2),
        "delta_pooled_ci95_pt": [round(float(p_lo) * 100.0, 2), round(float(p_hi) * 100.0, 2)],
        "bootstrap_pooled_p_upper": f"<{1.0/len(boot_idx):.4f}" if np.mean(b_diff <= 0.0) == 0.0 or np.mean(b_diff >= 0.0) == 0.0 else round(p_boot_pooled, 6),
        "delta_img_mean_iou_pt": round(float(diff_img.mean()) * 100.0, 2),
        "delta_img_mean_ci95_pt": [round(float(di_lo) * 100.0, 2), round(float(di_hi) * 100.0, 2)],
        "wilcoxon_stat": round(w_stat, 2),
        "wilcoxon_p": w_p,
        "wins_ties_losses": [int((diff_img > 1e-9).sum()), int((np.abs(diff_img) <= 1e-9).sum()), int((diff_img < -1e-9).sum())],
        "mcnemar_rescued_vs_regressed": [n10, n01],
        "mcnemar_exact_p": round(mcnemar_p, 6),
    }


def fmt_p(p: float) -> str:
    if p < 1e-10:
        return "< 1e-10"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--extra-cv",
        action="append",
        default=[],
        help="Optional extra 5-fold CV directory as NAME=PATH:PROB_KEY (e.g. proposed_v2=/path/to/cv:probs_hybrid_rf)",
    )
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", type=Path, default=P4_ROOT / "phase3_statistical_tests")
    args = ap.parse_args()

    # Load canonical Phase 3 5-fold CV OOFs (use proposed_12ch as canonical v2 sample_id & target order)
    sids_ref, tgts_ref, p_prop_k1, fold_ids = load_5fold_cv(P3_CV / "proposed_12ch", "probs_k1")
    _, _, p_prop_hyb, _ = load_5fold_cv(P3_CV / "proposed_12ch", "probs_k5_hybrid")
    sids_b, tgts_b, p_base_k1, _ = load_5fold_cv(P3_CV / "baseline_E_new", "probs_k1")
    sids_o, tgts_o, p_old_k1, _ = load_5fold_cv(P3_CV / "old_E", "probs_k1")

    # Align by sample_id strictly
    def align(sids: np.ndarray, arr: np.ndarray) -> np.ndarray:
        idx_map = {s: i for i, s in enumerate(sids)}
        order = np.array([idx_map[s] for s in sids_ref], dtype=np.int64)
        return arr[order]

    # All v2 models (baseline_E_new, proposed_12ch, priorityS, Proposed v2) share identical canonical 1024-pt targets;
    # old_E uses pre-border-fix sampling so it keeps its own aligned point targets paired strictly by image sample_id.
    assert np.array_equal(align(sids_b, tgts_b), tgts_ref), "Target mismatch baseline_E_new vs proposed_12ch!"
    tgts_old_al = align(sids_o, tgts_o)

    models: dict[str, tuple[np.ndarray, np.ndarray, float | np.ndarray]] = {
        "old_E_k1_th050": (align(sids_o, p_old_k1), tgts_old_al, 0.50),
        "baseline_E_new_k1_th050": (align(sids_b, p_base_k1), tgts_ref, 0.50),
        "proposed_12ch_k1_th050": (p_prop_k1, tgts_ref, 0.50),
        "proposed_12ch_hybK5_th050": (p_prop_hyb, tgts_ref, 0.50),
    }

    # Include Phase 3.5 Priority S (zero-retraining RotFlip+Dih8+Nested OOF th) if present
    if P35_PRIS.is_file():
        with np.load(P35_PRIS) as pz:
            pri_t = pz["targets"].astype(np.uint8)
            pri_hyb = pz["probs_hybrid_rf"].astype(np.float32)
        if np.array_equal(pri_t, tgts_ref):
            th_nested = nested_oof_thresholds(pri_hyb, tgts_ref, fold_ids)
            models["phase3_5_priorityS_nested_th"] = (pri_hyb, tgts_ref, th_nested)

    # Optional extra CV dirs (for Phase 3.5 Proposed v2 / Phase 4 v3!)
    extra_names = []
    for spec in args.extra_cv:
        name, rest = spec.split("=", 1)
        path_str, pkey = rest.rsplit(":", 1)
        es, et, ep, _ = load_5fold_cv(Path(path_str), pkey)
        assert np.array_equal(align(es, et), tgts_ref), f"Target mismatch in {name}!"
        ep_al = align(es, ep)
        models[f"{name}_th050"] = (ep_al, tgts_ref, 0.50)
        models[f"{name}_nested_th"] = (ep_al, tgts_ref, nested_oof_thresholds(ep_al, tgts_ref, fold_ids))
        extra_names.append(name)

    sessile_set = set(json.loads(SESSILE_IDS_JSON.read_text(encoding="utf-8")))
    is_sessile = np.array([s in sessile_set for s in sids_ref], dtype=bool)
    gt_pos_all = (tgts_ref == 1).sum(axis=1) > 0

    subsets = {
        "all_1000": np.ones(len(sids_ref), dtype=bool),
        "non_sessile_804": ~is_sessile,
        "sessile_196": is_sessile,
    }

    per_model_counts = {
        mname: per_image_counts(probs, tgts, th) for mname, (probs, tgts, th) in models.items()
    }

    pairs = [
        ("old_E_k1_th050", "baseline_E_new_k1_th050"),
        ("baseline_E_new_k1_th050", "proposed_12ch_k1_th050"),
        ("proposed_12ch_k1_th050", "proposed_12ch_hybK5_th050"),
        ("old_E_k1_th050", "proposed_12ch_hybK5_th050"),
    ]
    if "phase3_5_priorityS_nested_th" in models:
        pairs.append(("proposed_12ch_hybK5_th050", "phase3_5_priorityS_nested_th"))
        pairs.append(("old_E_k1_th050", "phase3_5_priorityS_nested_th"))
    for ename in extra_names:
        if "phase3_5_priorityS_nested_th" in models:
            pairs.append(("phase3_5_priorityS_nested_th", f"{ename}_nested_th"))
        pairs.append(("proposed_12ch_hybK5_th050", f"{ename}_nested_th"))
        pairs.append(("old_E_k1_th050", f"{ename}_nested_th"))

    rng = np.random.default_rng(args.seed)
    report: dict[str, Any] = {
        "bootstrap_resamples": args.bootstrap,
        "seed": args.seed,
        "subsets": {},
    }

    for sub_name, mask in subsets.items():
        n_sub = int(mask.sum())
        boot_idx = rng.integers(0, n_sub, size=(args.bootstrap, n_sub))
        gt_sub = gt_pos_all[mask]

        sub_counts = {
            m: tuple(arr[mask] for arr in cnts) for m, cnts in per_model_counts.items()
        }
        sub_models = {
            m: summarize_model(*sub_counts[m], gt_sub, boot_idx) for m in models
        }
        sub_pairs = {
            f"{b}__vs__{a}": compare_pair(sub_counts[a], sub_counts[b], gt_sub, boot_idx)
            for a, b in pairs
        }
        report["subsets"][sub_name] = {"models": sub_models, "pairwise_tests": sub_pairs}

    json_path = args.out_prefix.with_suffix(".json")
    md_path = args.out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write publication-ready Markdown summary
    lines = [
        "# 5-Fold CV 統計的有意差検定・95% 信頼区間サマリ（Kvasir-SEG OOF 1,000 枚）",
        "",
        f"- **Bootstrap 反復数**: $B = {args.bootstrap}$（画像単位の対応のあるリサンプリング、seed={args.seed}）",
        "- **検定手法**:",
        "  - Pooled Polyp IoU 差分: Paired Image-Level Bootstrap 95% CI",
        "  - 画像単位 Polyp IoU 差分: 両側 Wilcoxon 符号付順位検定（$p$ 値 ＆ 勝/分/敗 枚数）",
        "  - 検出失敗（`IoU = 0`）削減: 両側 McNemar 正確検定",
        "",
    ]
    for sub_name, title in (
        ("all_1000", "全体（n = 1,000）"),
        ("non_sessile_804", "隆起型 Non-Sessile（n = 804）"),
        ("sessile_196", "平坦型 Sessile（n = 196）"),
    ):
        sdata = report["subsets"][sub_name]
        lines += [
            f"## {title}",
            "",
            "### モデル別性能（95% Bootstrap CI 付き）",
            "| モデル | Pooled Polyp IoU [95% CI] | 1画像平均 IoU [95% CI] | 中央値 [IQR] | IoU=0 枚数 (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for m, v in sdata["models"].items():
            med, q25, q75 = v["img_median_iqr_pct"]
            lines.append(
                f"| `{m}` | **{v['pooled_iou_pct']:.2f}%** [{v['pooled_iou_ci95_pct'][0]:.2f}, {v['pooled_iou_ci95_pct'][1]:.2f}] "
                f"| {v['img_mean_iou_pct']:.2f}% [{v['img_mean_ci95_pct'][0]:.2f}, {v['img_mean_ci95_pct'][1]:.2f}] "
                f"| {med:.2f}% [{q25:.2f}–{q75:.2f}] | {v['iou_zero_count']} ({v['iou_zero_pct']:.2f}%) |"
            )
        lines += [
            "",
            "### ペア別 統計的有意差検定",
            "| 比較（改善後 vs 比較元） | ΔPooled IoU [95% CI] | Δ1画像平均 IoU [95% CI] | Wilcoxon $p$ | 勝/分/敗 | IoU=0 救済/悪化 (McNemar $p$) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, v in sdata["pairwise_tests"].items():
            b, a = k.split("__vs__")
            w, t, l = v["wins_ties_losses"]
            r, rg = v["mcnemar_rescued_vs_regressed"]
            lines.append(
                f"| `{b}` vs `{a}` | **{v['delta_pooled_iou_pt']:+.2f}pt** [{v['delta_pooled_ci95_pt'][0]:+.2f}, {v['delta_pooled_ci95_pt'][1]:+.2f}] "
                f"| {v['delta_img_mean_iou_pt']:+.2f}pt [{v['delta_img_mean_ci95_pt'][0]:+.2f}, {v['delta_img_mean_ci95_pt'][1]:+.2f}] "
                f"| `{fmt_p(v['wilcoxon_p'])}` | {w}/{t}/{l} | {r}/{rg} (`{fmt_p(v['mcnemar_exact_p'])}`) |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD  : {md_path}")
    # Print concise summary for all_1000
    print("\n=== ALL 1,000 OOF PAIRWISE SIGNIFICANCE ===")
    for k, v in report["subsets"]["all_1000"]["pairwise_tests"].items():
        b, a = k.split("__vs__")
        print(
            f"  {b} vs {a}: dPooled={v['delta_pooled_iou_pt']:+.2f}pt "
            f"{v['delta_pooled_ci95_pt']} | dImg={v['delta_img_mean_iou_pt']:+.2f}pt | "
            f"Wilcoxon p={fmt_p(v['wilcoxon_p'])} | W/T/L={v['wins_ties_losses']} | "
            f"McNemar IoU=0 rescued/reg={v['mcnemar_rescued_vs_regressed']} (p={fmt_p(v['mcnemar_exact_p'])})"
        )


if __name__ == "__main__":
    main()
