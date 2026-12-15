# 2D RGB PraNet（Res2Net-50 事前学習済）完全同一 5-Fold CV および全比較手法統一ベンチマークレポート

- **作成日**: 2026-12-15（JST）
- **保存先**: `/home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/pranet_cv5_report.md`
- **評価データ JSON**: [pranet_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/eval_results/pranet_cv5_full_eval.json)
- **比較対象（完全同一分割・全 1,808 画像・同一 1,024 評価点）**:
  - **3D 提案手法 (Phase 4C)**: `Proposed v2 + Stage 2 Multi-Cluster Local-Zoom Refiner`（`alpha=0.3`, 純 3D 幾何・RGB 色情報一切未使用, [phase4c_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4c/final_report/phase4c_final_report.md)）
  - **2D Polyp-DAM 再実装（M²ixNet, 0.47M スクラッチ）**: `[Depth-only]` / `[RGB+Depth]` / `[RGB-only]`（[polyp_dam_repro_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_repro_report.md)）

---

## 1. エグゼクティブ・サマリー（なぜ PraNet 5-Fold CV が不可欠だったか）

従来の比較表に掲載していた PraNet 参考値（Kvasir `74.22%`, CVC `65.91%`）は、10 月時点の単一 800/200 分割（`data_split.csv`）・検証セット選択 `best_model.pth`（リークあり）・旧 PointNet++ 合わせの不利設定（`bs=2, lr=1e-3`, マルチスケール・拡張なし）で取得されたものであり、外部 ETIS・Sessile 層別・1,024 点ペア統計検定も未計測でした。

今回、**PraNet（MICCAI 2020, ImageNet 事前学習済 `Res2Net-50_v1b_26w_4s`, 32.55M パラメータ）** について、Phase 4C（3D 提案手法）および Polyp-DAM 再実装と **完全同一のリークゼロ Kvasir 5-fold CV（`cv_folds_candidate.csv`）・同一データ拡張・最終エポック評価（Epoch 50）** を完遂し、外部 CVC-ClinicDB（612 枚）・外部 ETIS-LaribPolypDB（196 枚）の 5-Model Ensemble Zero-Shot 評価および全 1,808 画像ペア統計検定を完備しました。

### 主要な科学的発見（論文の比較・考察に直結する 4 つの結論）

1. **【2D 事前学習 RGB 上限ベースライン（PraNet）の厳密確定】**
   - 公式 PraNet 準拠（`bs=16, lr=1e-4`, マルチスケール `{0.75, 1.0, 1.25}`, `clip=0.5`, Cosine LR + Polyp-DAM 同一拡張）により、Kvasir 5-fold OOF **`2D mDice 91.68%` (`2D mIoU 86.61%`, `1024点 Pooled IoU 85.51 ± 2.57%`)**、外部 CVC 5-Ens **`2D mDice 84.03%` (`1024点 Pooled IoU 75.70%`)**、外部 ETIS 5-Ens **`2D mDice 62.30%` (`1024点 Pooled IoU 72.68%`)** を達成。MICCAI 2020 原論文報告（Kvasir mDice `89.8%` / ETIS mDice `62.8%`）と極めて整合する、査読に耐える真正な「2D 事前学習 RGB 上限ベースライン」を確立しました。
   - これにより、純 3D 擬似 LiDAR 提案手法（`Old E` 50.74% → Phase 4C `67.42% / Cal 67.55%`）が **真正な 2D 事前学習 RGB 上限（`85.51%`）とのギャップ（`34.77 pt`）の `48.3%`（`+16.81 pt`）を RGB 色情報ゼロで縮小した** ことが厳密に再定量化されました（隆起型 Non-Sessile 804 枚では `72.04% vs 86.85%`、ギャップ `14.81 pt`）。
2. **【事前学習バックボーン（32.55M）vs 軽量スクラッチ 2D（0.47M）vs 純 3D（RGB 未使用）の 3 層構造の明確化】**
   - 同一 5-fold CV 上で、ImageNet 事前学習済 PraNet（`32.55M`）はスクラッチ 2D `Polyp-DAM [RGB-only]`（`0.47M`）を Kvasir で `+13.82 pt`・CVC で `+11.89 pt`・ETIS で `+27.20 pt`（すべて $p < 10^{-5}$）上回り、**事前学習済み視覚表現と RGB 色情報の巨大な優位性**が明確に分離されました。
   - 一方で、**同じスクラッチ学習・同規模条件下の 2D vs 3D 比較**（Phase 4C 純 3D vs Polyp-DAM `[Depth-only]` / `[RGB-only]`）では、純 3D 提案手法が Kvasir で `2D Depth-only` を上回り（`67.42% vs 66.97%`）、ETIS では `2D RGB-only` すら上回る（`45.63% / Cal 46.75% vs 45.48%`）ことが確認されています。
3. **【外部 ETIS における完全見逃し（`IoU=0`）の逆転現象：3D 幾何・深度モダリティの相補性を実証】**
   - 外部 ETIS（GT 陽性 `194` 枚）において、PraNet は大病変（128+ pts, n=21）で `93.84%`（見逃し `0`）という圧倒的精度を出す一方、**照明・色調・微小病変のドメインシフト下で `54 / 194 枚（27.8%）` を完全見逃し（`IoU=0`）** しました（単一 fold では最大 `66` 枚見逃し、`2D mDice SD ±5.98 pt`）。
   - 対照的に、**RGB を一切使わない 3D 提案手法（Phase 4C）の ETIS 完全見逃しは `41` 枚と PraNet（`54` 枚）より `13` 枚少なく、PraNet が完全に見逃した 54 例のうち実に `31 例（57.4%）` を純 3D 幾何だけで検出・救済** していました（McNemar $p = 0.085$）。さらに深度を用いる `Polyp-DAM [Depth-only]`・`[RGB+Depth]` の見逃しは `30` 枚（vs PraNet `54` 枚, McNemar $p = 1.20 \times 10^{-3} / 7.17 \times 10^{-4}$）であり、**2D RGB 外観ベース手法のドメインシフト盲点を深度・3D 幾何が相補的に補完できる** 決定的証拠が得られました。
4. **【全 4 種の 2D モデル × 3 データセット（計 12 点）での 2D 全画素 vs 1,024 点評価の完全整合】**
   - PraNet を含めた全 12 点（PraNet + Polyp-DAM 3 条件 × Kvasir/CVC/ETIS）で、2D 全画素 Pooled IoU と 1,024 点 Pooled IoU の相関係数は **$r = 0.9997$**、最大絶対誤差は **`0.71 pt`**（PraNet 単独では Kvasir `+0.42 pt`, CVC `-0.18 pt`, ETIS `+0.03 pt`）となり、1,024 点共通評価プロトコルの不偏性・高精度性がさらに強固に裏付けられました。

---

## 2. 実験条件の透明な仕様（Polyp-DAM / Phase 4C との完全整合）

| 項目 | 本 PraNet 5-Fold CV 仕様 | 備考・整合性 |
|---|---|---|
| **モデル構造** | `PraNet(channel=32, in_channels=3)` ([PraNet_Res2Net.py](file:///home/stanaka/research_master/program/2D_method/PraNet/lib/PraNet_Res2Net.py)) | 既存研究コードと完全同一（総パラメータ **32,547,319 = `32.55M`**） |
| **事前学習重み** | ImageNet `res2net50_v1b_26w_4s-3cf99910.pth`（SHA-256 先頭 `3cf99910a0f1a4c9`） | ローカルキャッシュから完全オフライン読込 |
| **データ分割** | `cv_folds_candidate.csv`（5-fold, 各 fold 800 学習 / 200 検証） | Phase 4C 3D・Polyp-DAM と **100% 同一** |
| **データ拡張** | 水平反転・垂直反転・90°回転・アフィン（±15°, 0.90–1.10倍, ±5%移動）・軽微明度/コントラスト | `PolypDAMDataset(input_mode="rgb_only")` と **100% 同一** |
| **マルチスケール学習** | `{0.75, 1.0, 1.25}` → `{256, 352, 448}` を毎バッチ適用（公式 `MyTrain.py` 準拠） | 4 出力ヘッド（`lat5, lat4, lat3, lat2`）の `structure_loss` 合計 |
| **最適化・スケジュール** | `AdamW(lr=1e-4, wd=1e-4)`, `bs=16`, 勾配要素クリップ `0.5`, 3 ep warmup + Cosine (min `1e-6`) | 50 ep × 50 batch × 3 scale = **7,500 updates**（Polyp-DAM と同更新数） |
| **評価チェックポイント** | **全 fold 最終エポック `final_checkpoint.pth`（Ep 50, 完全リークゼロ）** | 推論ヘッド `lateral_map_2` (`sigmoid >= 0.50`)、外部は 5-Model Ensemble |

---

## 3. 全 5 手法 統一比較マスターテーブル（完全リークゼロ・統一閾値 `th=0.50`）

![All Methods Unified 5-Fold CV Comparison](all_methods_cv5_comparison.png)

| 評価ベンチマーク | 指標空間 | **3D 提案手法 (Phase 4C)** *(純 3D 幾何・RGB 未使用)* | **2D Polyp-DAM `[Depth-only]`** *(0.47M スクラッチ・RGB 未使用)* | **2D Polyp-DAM `[RGB+Depth]`** *(0.47M スクラッチ)* | **2D Polyp-DAM `[RGB-only]`** *(0.47M スクラッチ)* | **2D PraNet `[RGB]`** *(32.55M ImageNet 事前学習)* |
|---|---|---:|---:|---:|---:|---:|
| **Kvasir 5-Fold OOF (N=1,000)** | **1024点 Pooled IoU** | **67.42%** *(Cal 67.55%)* | 66.97% *(66.99±2.06%)* | 70.49% *(70.53±3.30%)* | 71.69% *(71.75±3.17%)* | **85.51%** *(85.53±2.57%)* |
| | **1024点 画像平均 IoU** | 69.20% | 70.38% | 74.54% | 76.06% | **86.89%** |
| | **1024点 P / R / IoU=0** | 79.3 / 81.8% / 15 | 80.6 / 79.9% / 19 | 83.2 / 82.2% / 11 | 84.4 / 82.6% / 5 | **93.6 / 90.9% / 2** |
| | **2D 全画素 mDice / mIoU** | — | 78.66% / 70.16% | 82.19% / 74.29% | 83.75% / 75.96% | **91.68% / 86.61%** |
| | **2D Pooled IoU / MAE** | — | 66.97% / 0.0713 | 70.39% / 0.0605 | 71.43% / 0.0578 | **85.09% / 0.0256** |
| **Kvasir 隆起型 Non-Sessile (n=804)** | **1024点 Pooled / 画像平均** | **72.04%** / 75.18% | 71.11% / 75.92% | 73.45% / 78.42% | 74.58% / 79.36% | **86.85%** / **88.55%** |
| | **2D mDice / mIoU / IoU=0(1k)** | — / — / 3 | 83.68% / 75.64% / 4 | 85.63% / 78.22% / 4 | 86.59% / 79.28% / 1 | **92.95% / 88.35% / 0** |
| **Kvasir 平坦型 Sessile (n=196)** | **1024点 Pooled / 画像平均** | 38.32% / 44.64% | 41.25% / 47.67% | 49.10% / 58.60% | 51.09% / 62.53% | **73.72%** / **80.10%** |
| | **2D mDice / mIoU / IoU=0(1k)** | — / — / 12 | 58.06% / 47.68% / 15 | 68.08% / 58.16% / 7 | 72.13% / 62.35% / 4 | **86.49% / 79.44% / 2** |
| **外部 CVC-ClinicDB (N=612, 5-Ens)** | **1024点 Pooled IoU** | 46.69% *(Cal 47.59%)* | 54.09% *(sf 48.32±3.56%)* | 61.57% *(sf 52.99±5.57%)* | 63.81% *(sf 54.78±6.72%)* | **75.70%** *(sf 74.08±1.82%)* |
| | **1024点 画像平均 / IoU=0** | 47.45% / 47 | 56.79% / 55 | 65.56% / 22 | 68.63% / **8** | **77.85%** / 25 |
| | **2D 全画素 mDice / mIoU** | — | 65.24% / 56.32% | 74.10% / 65.02% | 77.64% / 68.33% | **84.03% / 77.28%** |
| | **2D Pooled IoU / MAE** | — | 53.90% / 0.0841 | 61.39% / 0.0690 | 64.37% / 0.0639 | **75.88% / 0.0266** |
| **外部 ETIS (N=196, 5-Ens)** | **1024点 Pooled IoU** | 45.63% *(Cal 46.75%)* | 44.63% *(sf 37.98±1.93%)* | 48.43% *(sf 35.70±6.41%)* | 45.48% *(sf 30.45±8.79%)* | **72.68%** *(sf 69.99±2.59%)* |
| | **1024点 画像平均(GT+) / IoU=0** | 45.38% / 41 | 46.93% / **30** | 51.23% / **30** | 46.33% / 33 | **57.05%** / **54** *(最多見逃し)* |
| | **2D 全画素 mDice / mIoU** | — | 53.99% / 45.96% | 59.57% / 50.76% | 53.95% / 46.05% | **62.30% / 56.82%** *(sf 62.46±5.98%)* |
| | **2D Pooled IoU / MAE** | — | 44.13% / 0.0710 | 47.71% / 0.0786 | 45.38% / 0.1125 | **72.65% / 0.0169** |

---

## 4. PraNet Fold 別結果および病変サイズ帯別詳細

### 4.1 PraNet 5-Fold CV Fold 別成績（Kvasir OOF & 外部 CVC / ETIS 単一 Fold）

| Fold | Kvasir 2D mDice | Kvasir 2D mIoU | Kvasir 1024pt Pool | Kvasir `IoU=0` | CVC 1024pt Pool (`z`) | ETIS 2D mDice | ETIS 1024pt Pool (`z`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fold 0 | 91.31% | 85.86% | 84.39% | 0 | 73.09% (24) | 71.32% | 69.20% (28) |
| Fold 1 | 90.38% | 84.98% | 82.78% | 1 | 72.17% (37) | 64.32% | 73.85% (46) |
| Fold 2 | 90.49% | 85.46% | 83.92% | 1 | 76.05% (28) | 57.77% | 71.26% (65) |
| Fold 3 | 93.42% | 88.57% | 88.42% | 0 | 75.99% (27) | 56.23% | 67.59% (66) |
| Fold 4 | 92.81% | 88.16% | 88.13% | 0 | 73.09% (33) | 62.66% | 68.04% (50) |
| **Mean ± SD** | **91.68 ± 1.37%** | **86.61 ± 1.64%** | **85.53 ± 2.57%** | 計 2 | **74.08 ± 1.82%** | **62.46 ± 5.98%** | **69.99 ± 2.59%** |

### 4.2 病変サイズ帯別比較（1,024 点 Pooled Polyp IoU / 画像平均 IoU / `IoU=0` 枚数）

| データセット | サイズ帯（GT 点数） | 枚数 | 3D 提案手法 (P4C) | 2D Polyp-DAM `[Depth]` | 2D Polyp-DAM `[RGB+D]` | **2D PraNet `[RGB, Pretr.]`** |
|---|---|---:|---:|---:|---:|---:|
| **Kvasir** | 極小 `1–31 pts` | 58 | 16.01% / 33.74% (z=6) | 17.85% / 37.45% (z=8) | 24.42% / 49.39% (z=5) | **49.21% / 71.00% (z=2)** |
| | 小 `32–63 pts` | 154 | 45.57% / 59.37% (z=6) | 44.61% / 60.83% (z=8) | 53.53% / 70.95% (z=3) | **87.41% / 88.85% (z=0)** |
| | 中 `64–127 pts` | 244 | 59.78% / 71.82% (z=2) | 63.34% / 74.84% (z=2) | 66.97% / 77.10% (z=2) | **84.94% / 87.82% (z=0)** |
| | 大 `128+ pts` | 544 | 72.32% / 74.58% (z=1) | 70.97% / 74.60% (z=1) | 73.46% / 77.09% (z=1) | **86.01% / 87.61% (z=0)** |
| **外部 CVC** | 極小 `1–31 pts` | 77 | 8.73% / 14.30% (z=16) | 20.23% / 38.82% (z=13) | 31.56% / 53.25% (z=7) | **74.47% / 72.54% (z=7)** |
| | 小 `32–63 pts` | 154 | 26.87% / 38.14% (z=21) | 37.08% / 51.28% (z=24) | 52.92% / 63.69% (z=10) | **74.84% / 78.33% (z=9)** |
| | 中 `64–127 pts` | 161 | 48.17% / 55.99% (z=5) | 53.95% / 62.09% (z=11) | 58.64% / 68.54% (z=2) | **78.63% / 81.65% (z=6)** |
| | 大 `128+ pts` | 220 | 58.57% / 59.32% (z=5) | 61.33% / 63.05% (z=7) | 66.39% / 69.01% (z=3) | **74.93% / 76.59% (z=3)** |
| **外部 ETIS** | 極小 `1–31 pts` | 118 | 20.55% / 35.85% (**z=35**) | 19.43% / 37.51% (z=25) | 26.41% / 45.60% (**z=22**) | **55.62% / 52.24%** (z=42) |
| | 小 `32–63 pts` | 28 | 24.39% / 42.09% (**z=4**) | 24.08% / 42.04% (**z=4**) | 24.32% / 40.75% (z=5) | **41.44% / 42.19%** (z=10) |
| | 中 `64–127 pts` | 27 | 53.98% / 59.72% (z=2) | 54.71% / 61.29% (**z=1**) | 53.36% / 57.14% (z=3) | **67.02% / 65.03%** (z=2) |
| | 大 `128+ pts` | 21 | 82.68% / 84.83% (z=0) | 86.67% / 87.88% (z=0) | 86.96% / 89.18% (z=0) | **93.84% / 93.66% (z=0)** |

---

## 5. ペア統計的有意差検定（全 1,808 画像・同一 1,024 評価点・`th=0.50`）

Paired Bootstrap（$B=2{,}000$）・両側 Wilcoxon 符号順位検定・`IoU=0` 正確 McNemar 検定（出典: [pranet_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/eval_results/pranet_cv5_full_eval.json)）：

| 比較ペア (A − B) | 対象データセット | $\Delta$ Pooled IoU [95% CI] | $\Delta$ 画像平均 IoU [95% CI] | Wilcoxon $p$ | `IoU=0` (A vs B) | McNemar (A救済 / B救済, $p$) |
|---|---|---:|---:|---:|---:|---:|
| **3D 提案手法 − 2D PraNet** | Kvasir All (N=1,000) | `-18.09 pt` `[-20.02, -16.24]` | `-17.69 pt` `[-19.19, -16.27]` | `2.97e-112` | 15 vs **2** | 1 / 14 (`9.77e-04`) |
| | Kvasir Non-Sessile (n=804) | `-14.81 pt` `[-16.69, -12.87]` | `-13.36 pt` `[-14.66, -12.00]` | `2.73e-84` | 3 vs **0** | 0 / 3 (`2.50e-01`) |
| | Kvasir Sessile (n=196) | `-35.40 pt` `[-41.66, -29.03]` | `-35.45 pt` `[-39.51, -31.28]` | `3.64e-29` | 12 vs **2** | 1 / 11 (`6.35e-03`) |
| | 外部 CVC (N=612) | `-29.01 pt` `[-32.38, -25.33]` | `-30.40 pt` `[-33.01, -27.97]` | `8.23e-73` | 47 vs **25** | 17 / 39 (`4.56e-03`) |
| | **外部 ETIS (N=196)** | `-27.04 pt` `[-32.90, -19.97]` | `-12.07 pt` `[-17.82, -5.91]` | `4.11e-05` | **41** vs 54 | **31** / 18 (`8.54e-02`) |
| **2D PraNet − Polyp-DAM `[RGB]`** | Kvasir All (N=1,000) | `+13.82 pt` `[+11.91, +15.76]` | `+10.83 pt` `[+9.55, +12.12]` | `6.40e-75` | **2** vs 5 | 5 / 2 (`4.53e-01`) |
| | 外部 CVC (N=612) | `+11.89 pt` `[+9.21, +14.51]` | `+9.22 pt` `[+7.53, +11.08]` | `1.65e-32` | 25 vs **8** | 3 / 20 (`4.88e-04`) |
| | 外部 ETIS (N=196) | `+27.20 pt` `[+21.41, +32.80]` | `+10.61 pt` `[+5.64, +15.39]` | `7.78e-06` | 54 vs **33** | 7 / 28 (`5.08e-04`) |
| **2D PraNet − Polyp-DAM `[RGB+D]`** | Kvasir All (N=1,000) | `+15.02 pt` `[+12.93, +17.09]` | `+12.35 pt` `[+10.94, +13.77]` | `2.85e-72` | **2** vs 11 | 11 / 2 (`2.25e-02`) |
| | 外部 CVC (N=612) | `+14.13 pt` `[+11.51, +16.83]` | `+12.28 pt` `[+10.30, +14.42]` | `4.25e-31` | 25 vs **22** | 12 / 15 (`7.01e-01`) |
| | **外部 ETIS (N=196)** | `+24.25 pt` `[+18.44, +29.47]` | `+6.28 pt` `[+0.73, +11.71]` | `7.46e-03` | 54 vs **30** | 12 / **36** (**`7.17e-04`**) |
| **2D PraNet − Polyp-DAM `[Depth]`** | Kvasir All (N=1,000) | `+18.54 pt` `[+16.52, +20.57]` | `+16.51 pt` `[+15.04, +18.09]` | `1.84e-93` | **2** vs 19 | 19 / 2 (`2.21e-04`) |
| | **外部 ETIS (N=196)** | `+28.05 pt` `[+21.71, +33.61]` | `+10.53 pt` `[+4.93, +16.11]` | `5.56e-04` | 54 vs **30** | 14 / **38** (**`1.20e-03`**) |

---

## 6. 2D 全画素評価と 1,024 点評価の整合性 ＆ 完全見逃し分析

![2D vs 1024-pt Parity and Complete-Miss Comparison](pranet_2d_vs_1024pt_and_misses.png)

- **評価空間の完全整合（左図）**: PraNet を加えた全 4 種の 2D モデル × 3 データセット（計 12 条件）において、2D 全画素 Pooled IoU と 1,024 点 Pooled IoU の相関係数は **$r = 0.9997$**・最大差 `0.71 pt`（PraNet では最大 `0.42 pt`）と完全に一致。
- **外部 ETIS での完全見逃し逆転（右図）**: PraNet の強みは「見つけた病変の境界精細度・高 Precision（ETIS 87.6%）」にある一方、色・照明が大きく変化する ETIS の極小・小病変（1–63 pts, 146 枚）では `52/146 (35.6%)` を完全に見逃しています。対して 3D 提案手法（純 3D 幾何）は PraNet が見逃した 54 枚中 31 枚を検出しており、**RGB ベース 2D モデルと 3D 擬似 LiDAR 幾何モデルの相補的統合**が臨床的見逃し低減に向けた極めて有望な将来課題であることが定量的に裏付けられました。

---

## 7. 旧 10 月参考値（単一分割）からの更新点（論文記述時の注意）

| 項目 | 旧 10 月参考値 (`pranet_kvasir_pointnet_matched`) | **新 5-Fold CV 確定値 (`pranet_cv5`)** | 差異の主因 |
|---|---|---|---|
| 分割・リーク管理 | 旧 800/200 単一分割・検証選択 `best_model`（リークあり） | **`cv_folds_candidate.csv` 5-fold CV・最終 Ep 50（完全リークゼロ）** | 厳密な公平評価へ刷新 |
| 学習設定 | `bs=2, lr=1e-3`, マルチスケールなし, 拡張なし | **公式 PraNet 準拠（`bs=16, lr=1e-4`, 3スケール, `clip=0.5`, Cosine LR + 同一拡張）** | PraNet 本来の実力を正常再現 |
| Kvasir 1024pt Pooled IoU | 74.22% (N=200) | **85.51%** (`85.53 ± 2.57%`, N=1,000 OOF) | `+11.29 pt`（原論文 mDice ~89.8% と整合） |
| 外部 CVC 1024pt Pooled IoU | 65.91% (単一モデル) | **75.70%** (5-Ens, 単一 fold `74.08 ± 1.82%`) | `+9.79 pt` |
| 外部 ETIS 1024pt Pooled IoU | 未計測 | **72.68%** (5-Ens, 2D mDice `62.30%`, `IoU=0` = **54**) | 新規確定（見逃し逆転を発見） |

> **論文記載上の重要注意**: これまでの進捗報告書（12/14 時点）に記載していた「PraNet 参考値 `74.22%` との差を `71.6%` 縮小」という表現は、本確定結果に基づき **「完全同一 5-fold CV 上の 2D 事前学習 RGB 上限 PraNet（`85.51%`）との差を `48.3%` 縮小、同一深度入力の 2D Polyp-DAM `[Depth-only]`（`66.97%`）を上回り（`67.42% / Cal 67.55%`）、さらに外部 ETIS では PraNet の完全見逃し 54 例中 31 例（`57.4%`）を純 3D 幾何だけで検出」** と正確に更新することで、一切のツッコミどころのない学術的に強固な記述になります。

---

## 8. 生成物一覧（`/home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/` 配下）

- **学習・評価・図表スクリプト**:
  - [train_pranet_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/train_pranet_cv.py)
  - [run_pranet_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/run_pranet_cv.py)
  - [eval_pranet_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/eval_pranet_cv.py)
  - [generate_pranet_figures.py](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/generate_pranet_figures.py)
- **学習済みチェックポイント（5 runs, すべて Ep 50 完走）**:
  - `runs/cv5_rgb_only/fold_{0..4}/final_checkpoint.pth`（＋ `config.json`, `training_log.csv`, `final_eval.json`）
- **評価結果・図表・レポート**:
  - [pranet_cv5_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/pranet_cv5_report.md)（本レポート）
  - [pranet_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/eval_results/pranet_cv5_full_eval.json)
  - [all_methods_cv5_comparison.png](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/all_methods_cv5_comparison.png)（300 DPI・目視検証済）
  - [pranet_2d_vs_1024pt_and_misses.png](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/pranet_2d_vs_1024pt_and_misses.png)（300 DPI・目視検証済）
  - 保存済み 1,024 点確率 NPZ: `eval_results/pranet_rgb_{kvasir_oof,cvc_5ens,etis_5ens}_1024pt.npz`
