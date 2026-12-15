# Phase 3.5 最終実験レポート：内視鏡特化 3D 幾何特徴・PointNet++ MSG・学習/推論最適化（`Proposed v2`）

**作成日**: 2026-12-13  
**保存先**: `/home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/`  
**固定パイプライン（完全維持）**: `内視鏡 RGB 画像 → 単眼深度推定 (Depth Anything V1) → 擬似LiDAR 3D 点群 → PointNet++ セグメンテーション`（**RGB 色情報は一切未使用・純 3D 幾何のみ**）

---

## 1. エグゼクティブ・サマリー

Phase 3 の確定ライン（`Proposed 12ch`: Kvasir 5-fold CV `61.11%`、CVC-ClinicDB ゼロショット `37.29%`）を完全保存したうえで、`研究方針` で策定した優先順位（**優先度 S → A1 → A2 → B → C → 統合 `Proposed v2`**）に従い Phase 3.5 を完遂しました。

すべての改善は **PointNet++ の枠組みおよび純 3D 幾何入力** の範囲内で実施され、リーク完全ゼロの 5-fold CV（Kvasir-SEG 1,000 画像）および外部データセット（CVC-ClinicDB 612 画像・ゼロショット）において以下の圧倒的な飛躍を達成しました：

| 評価ベンチマーク | Old E (Phase 3) | Baseline $E_{\text{new}}$ (Phase 3) | Proposed 12ch (Phase 3) | Proposed 12ch (+優先度 S) | **Proposed v2 (Phase 3.5)** | vs Old E 改善幅 | 2D RGB PraNet 参考値 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kvasir 5-fold CV (K=1, th=0.50)** | 50.74 ± 1.03% | 54.30 ± 2.52% | 59.94 ± 0.93% | 61.87 ± 1.00% *(Cal)* | **65.73 ± 1.79%** | **+14.99 pt** | 74.22% |
| **Kvasir 5-fold CV (Hybrid TTA, th=0.50)** | — | 55.73 ± 2.50% | 61.11 ± 0.91% | — | **67.21 ± 2.18%** | **+16.47 pt** | 74.22% |
| **Kvasir 5-fold CV (Hybrid TTA, Nested Cal)** | — | 55.48 ± 3.35% | — | 63.45 ± 1.04% | **67.34 ± 2.25%** | **+16.60 pt** | 74.22% |
| **Kvasir 5-fold CV 画像平均 IoU (Hybrid)** | 50.02% | 55.40% | 60.29% | 62.66% *(Fixed)* | **68.61 ± 1.02%** | **+18.59 pt** | — |
| **Kvasir 5-fold CV mIoU (Hybrid, Cal)** | — | — | — | — | **79.44 ± 1.48%** | — | — |
| **CVC-ClinicDB 外部 (単一 fold 平均)** | 27.49 ± 1.82% | 30.54 ± 3.36% | 36.16 ± 2.25% | 40.70% *(th=0.68)* | **44.55 ± 1.40%** *(0.50)* / **45.10 ± 1.47%** *(0.55)* | **+17.61 pt** | 65.91% |
| **CVC-ClinicDB 外部 (5-Model Ensemble)** | 33.69% | 34.71% | 37.29% | 43.15% *(Dih8, th=0.73)* | **47.20%** *(0.50)* / **47.65%** *(0.55)* | **+13.96 pt** *(vs 歴史PN++ `30.27%`: **+17.38 pt**)* | 65.91% |

- **ギャップ縮小率（2D RGB PraNet との差）**：
  - Kvasir 5-fold CV：`Old E`（`50.74%`）と 2D RGB PraNet（`74.22%`）の差 `23.48 pt` のうち **`16.60 pt`（70.7%）を純 3D 幾何点群のみで縮小**しました（画像平均 IoU は **`68.61%`**、Fold 3 では **`69.86%` / 画像平均 `70.10%`** に到達）。
  - 外部 CVC-ClinicDB：`Old E` 5-Ens（`33.69%`）と PraNet（`65.91%`）の差 `32.22 pt` のうち **`13.96 pt`（43.3%）を縮小**しました（歴史的 PN++ `30.27%` 基準では `35.64 pt` の差のうち `17.38 pt`＝**48.8%** 縮小）。

---

## 2. 優先度別スクリーニング結果と科学的根拠

### 2.1 優先度 S（再学習なし）：リークゼロ Nested しきい値校正 ＋ 回転/反転込み TTA
- 根拠：Phase 2/3 の `Proposed 12ch` は 4.4 倍のクラス重み付き NLL と Soft Dice を併用した結果、確率が過検出側（Precision `70.7%` vs Recall `82.9%`）へ偏位していた（Lipton et al., 2014; Maier-Hein et al., 2024）。
- 結果（[priority_s_results.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/step1_priority_s/priority_s_results.json)）：
  - **Kvasir 5-fold CV（Nested OOF 校正：各 fold で残り 4 fold の OOF のみからしきい値決定）**：
    - `Proposed 12ch` K=1：`59.94%` → **`61.87 ± 1.00%`**（**+1.93 pt**、`th=0.78`）
    - `Proposed 12ch` Dihedral K=8 ＋ Spatial K=5 Hybrid：`61.11%` → **`63.45 ± 1.04%`**（**+2.34 pt**、`th=0.68`）
  - **外部 CVC-ClinicDB（Kvasir 校正しきい値のゼロショット適用・リークゼロ）**：
    - 5-Model Ensemble：`37.29%` → Dihedral K=8（`th=0.73`）**`43.15%`**（**+5.86 pt**、Precision `42.4% → 56.9%`）／ Hybrid RF（`th=0.68`）**`42.87%`**（画像平均 **`42.04%`**）。

### 2.2 優先度 A1〜C 段階的アブレーション（Kvasir 固定 800/200 split・seed=0・単一モデル・`th=0.50`）

| 実験 ID | 追加・変更した要素 | Kvasir K1 (th=0.50) | Kvasir 画像平均 (K1) | Kvasir Dih8 (th=0.50) | 外部 CVC K1 (th=0.50) | 外部 CVC Dih8 (th=0.50) | 主な効果・知見 |
|---|---|---:|---:|---:|---:|---:|---|
| Phase 1 `Old E (bs=1)` | 従来パイプライン（視差直接投影・`bs=1`） | 42.58% | 40.80% | — | 30.27% *(200ep)* | — | 深度反転 88%・BN 不安定 |
| Phase 1 `Old E (bs=8)` | `batch_size=8` 適正化 | 51.58% | 50.20% | — | 29.22% | — | BN 安定化・約 8 倍高速化 |
| Phase 1 `Baseline E_new` | 逆深度変換 `R=2.5`・FOV 90°・黒枠マスク | 53.05% | 53.79% | — | 31.90% | — | 3D 幾何復元・IoU=0 激減 |
| Phase 2 `Proposed 12ch` | 12ch 曲率＋再抽出＋Cosine/Dice＋3D 拡張 v1 | 61.13% | 60.98% | 62.42% | 40.35% | 41.48% *(HybK5)* | 過検出寄り（P 70.7% / R 82.9%） |
| **P3.5 A1** (`a1`) | **`fp1` スキップ復活 ＋ Per-Image Soft Dice ＋ 平方根クラス重み ＋ EMA** (100ep) | **62.69%** *(+1.56)* | **63.80%** *(+2.82)* | **63.40%** | 37.58% | 38.75% | **小病変（画像平均）大幅改善＆`th=0.50` 自然校正** |
| **P3.5 A2** (`a2`) | **新 3D 幾何 15ch (`geo15`: Shape Index / Curvedness ＋ マルチスケール 3D 突出量 ＋ 視線入射角、XYZ 重複撤去)** (100ep) | **64.74%** *(+2.05)* | **64.73%** | **65.40%** | **40.44%** *(+2.86)* | **40.70%** *(+1.95)* | **Kvasir・CVC 双方で大幅向上（ヒダ FP 激減）** |
| **P3.5 B1** (`b1`) | **確率的 2D 格子再抽出 ＋ 3D 拡張 v2（Pitch/Yaw ±12°・Z 比摂動 ±15%・Random Input Dropout）** (100ep) | 64.75% *(Ep99: 65.43%)* | 64.82% | 64.70% | **40.80%** | **41.49%** *(+0.79)* | **外部 CVC 汎化と完全見逃し（50→47）を改善** |
| **P3.5 B2** (`b2`) | B1 の **180 epoch 延長 ＋ EMA 平滑 BN** | **65.83%** *(+1.08)* | **66.01%** | **65.94%** | 40.90% | 41.18% | 180 ep 延長で Kvasir +1.2 pt（ただし SSG は CVC ~41% で頭打ち） |
| **P3.5 C1** (`c1`) | **PointNet++ MSG（Multi-Scale Grouping）＋ `fp1` スキップ** (`geo15`, 100ep) | 64.45% | **66.14%** *(Ep90: 66.61%)* | **65.67%** | **45.05%** *(+4.61)* | **45.89%** *(+5.19)* | **多スケール集約が外部 CVC 汎化を +5.2 pt 劇的改善** |
| **P3.5 `Proposed v2`** (`d1`) | **全勝ち要素統合（MSG＋`fp1`＋`geo15`＋確率的 2D 格子＋3D 拡張 v2＋Per-Image Dice＋180ep＋EMA）** | **66.55%** *(Best 67.21%)* | **67.61%** | **66.42%** | **45.10%** | **45.70%** | **Kvasir・CVC 双方で総合最高性能（P 79.6% / R 80.3%）** |

![Phase 1 -> Phase 3.5 Controlled Progression](phase3_5_ablation_progression.png)

### 2.3 新 3D 幾何特徴 15ch（`geo15`）の分離度検証（Cohen's $d$）
Kvasir 学習 800 画像（RGB 未使用・純 3D 形状のみ）において、新特徴は Phase 2 の最良曲率特徴（`signed_curv`, $d = +0.398$）を大きく凌駕しました（[geo15_manifest.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/datasets/geo15_manifest.json)）：

- **3D 局所突出量 `elev_s30`（30% スケール）**：ポリープ `+0.1967` vs 背景 `-0.0486`（**Cohen's $d = +1.006$**）
- **3D 局所突出量 `elev_s15`（15% スケール）**：ポリープ `+0.1714` vs 背景 `-0.0418`（**Cohen's $d = +0.900$**）
- **主曲率 Shape Index $S$（Koenderink & van Doorn 1992; Yoshida & Näppi IEEE TMI 2001）**：ポリープ `+0.3860` vs 背景 `+0.0058`（**Cohen's $d = +0.828$**、従来曲率の **2.1 倍**）
- **3D 局所突出量 `elev_s05`（5% スケール）**：ポリープ `+0.0940` vs 背景 `-0.0226`（**Cohen's $d = +0.588$**）

![Pure 3D Feature Separability](phase3_5_geo15_feature_separation.png)

---

## 3. 最終検証：リーク完全ゼロ 5-Fold CV ＆ 外部 CVC-ClinicDB（`Proposed v2`）

Phase 3 と完全同一の近重複グループ化・病変面積層別化 5-fold split（`cv_folds_candidate.csv`）を用い、各 fold の `geo9` 正規化統計量（`q99`）およびクラス重みを**学習 800 画像のみ**で算出して `Final EMA (ep 180)` を外側テスト 200 画像へ 1 回のみ評価しました（[proposed_v2_cv5_and_cvc_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/proposed_v2_cv5_and_cvc_eval.json)）。

### 3.1 Kvasir-SEG 5-Fold CV（N=1,000 OOF）fold 別詳細
| Fold | EMA K=1 (th=0.50) | Dihedral K=8 (th=0.50) | RotFlip-Spatial K=10 | Hybrid RF (th=0.50) | Hybrid RF (Nested Cal) | 画像平均 IoU (HybRF) | mIoU (HybRF, Cal) | 完全見逃し (IoU=0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fold 0 | 65.85% | 66.72% | 67.83% | 68.26% | **68.47%** (`th=0.55`) | 67.51% | 80.21% | 2 / 200 |
| Fold 1 | 66.39% | 66.54% | 66.97% | 67.56% | **67.54%** (`th=0.55`) | 68.67% | 79.68% | 2 / 200 |
| Fold 2 | 62.97% | 62.61% | 63.59% | 63.75% | **63.82%** (`th=0.55`) | 68.98% | 77.09% | 4 / 200 |
| Fold 3 | 67.90% | 68.19% | 69.66% | 69.60% | **69.86%** (`th=0.54`) | **70.08%** | **81.03%** | 3 / 200 |
| Fold 4 | 65.55% | 66.01% | 65.78% | 66.88% | **67.03%** (`th=0.55`) | 67.81% | 79.18% | 6 / 200 |
| **5-Fold 平均 ± SD** | **65.73 ± 1.79%** | **66.01 ± 2.06%** | **66.77 ± 2.27%** | **67.21 ± 2.18%** | **67.34 ± 2.25%** | **68.61 ± 1.02%** | **79.44 ± 1.48%** | **17 / 1,000 (1.7%)** |

- **全 5 folds すべてで `Old E`・`Baseline E_new`・Phase 3 `Proposed 12ch` を圧倒（5/5 完勝）**。
- Precision **`80.57%`** / Recall **`80.38%`**（Nested Cal）と極めて均衡したセグメンテーションを実現。

### 3.2 外部 CVC-ClinicDB（612 画像・ゼロショット・5-Model Ensemble）病変サイズ層別分析
| 病変点数帯 | 画像数 | Phase 3 `Proposed 12ch` 平均 IoU | **`Proposed v2` 平均 IoU (Dih8, th=0.50)** | **`Proposed v2` (th=0.58)** | IoU ≥ 0.50 達成率 (th=0.50) | Recall ≤ 0.10 割合 |
|---|---:|---:|---:|---:|---:|---:|
| **極小 (`2–31 pts`)** | 77 | 7.09% | **13.29%** *(約 1.9 倍)* | **14.83%** | 6.49% | 27.27% |
| **小 (`32–63 pts`)** | 154 | — | **37.52%** | **38.69%** | 35.06% | 16.88% |
| **中 (`64–127 pts`)** | 161 | — | **54.99%** | **55.36%** | **57.76%** | **4.97%** |
| **大 (`128+ pts`)** | 220 | 57.88% | **58.57%** | 56.73% | **60.91%** | 6.82% |

- 5-Model Ensemble 全体：**K1 `45.79%`** → **Dihedral K=8 `46.14%`** → **RotFlip-Spatial K=10 `47.26%`（IoU=0 わずか `41/612`）** → **Hybrid RF (`th=0.55` Kvasir 校正ゼロショット) `47.65%`**（Precision **`63.62%`**, Recall **`65.50%`**, 画像平均 **`47.55%`**）。

![5-Fold CV and CVC Comparison](phase3_5_cv5_and_cvc_comparison.png)

### 3.3 定性比較（Kvasir-SEG 外側テスト OOF）
下図のとおり、`Proposed 12ch`（Phase 3）で顕著だった**腸管ヒダ・粘膜壁への広範な誤検出（赤点 FP）**が、`Proposed v2` では **Shape Index ＋ マルチスケール 3D 突出量 ＋ `fp1` スキップ ＋ PointNet++ MSG** によって劇的に抑制され、小病変（Case 4：34 点）でも `IoU 88.2%`、中〜大病変でも `82.2%〜93.9%` の鮮明な 3D 境界を捉えています。

![Qualitative OOF Comparison](phase3_5_qualitative_oof_comparison.png)

---

## 4. 生成物・保存先一覧（論文執筆用）
すべての成果物は既存ファイルを一切改変せず [phase3_5](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5) 配下に保存されています：

- **最終レポート・数値 JSON・論文用図表（4 枚）**：
  - [phase3_5_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_final_report.md)
  - [proposed_v2_cv5_and_cvc_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/proposed_v2_cv5_and_cvc_eval.json)
  - [priority_s_results.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/step1_priority_s/priority_s_results.json)
  - [phase3_5_geo15_feature_separation.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_geo15_feature_separation.png)
  - [phase3_5_ablation_progression.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_ablation_progression.png)
  - [phase3_5_cv5_and_cvc_comparison.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_cv5_and_cvc_comparison.png)
  - [phase3_5_qualitative_oof_comparison.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_qualitative_oof_comparison.png)
- **実装コード**：
  - [models_v2.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/models_v2.py)（`ssg`, `ssg_fp1skip`, `msg_fp1skip`）
  - [build_geo15_dataset.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/build_geo15_dataset.py)（純 3D 幾何 15ch 生成・単体テスト付き）
  - [train_phase3_5.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/train_phase3_5.py)（固定 split スクリーニング）
  - [run_phase3_5_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/run_phase3_5_cv.py)（リークゼロ 5-fold CV）
  - [eval_cvc_v2.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/eval_cvc_v2.py) / [finalize_phase3_5.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/finalize_phase3_5.py) / [generate_phase3_5_figures.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/generate_phase3_5_figures.py)
- **チェックポイント・OOF 予測**：
  - 5-fold CV モデル・OOF：`pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15_180ep/fold_{0..4}/`
  - 固定 split スクリーニング一式：`pseudo_lidar_v2/phase3_5/runs/{a1,a2,b1,b2,c1,d1}_*/`
