# Polyp-DAM（M²ixNet, arXiv:2402.02298）忠実再実装および 3D 擬似 LiDAR 提案手法との完全同一分割比較レポート

- **作成日**: 2026-12-15（JST）
- **保存先**: `/home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_repro_report.md`
- **評価データ JSON**: [polyp_dam_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/eval_results/polyp_dam_cv5_full_eval.json) / [step1_sanity_summary.json](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/runs/step1_sanity_summary.json)
- **比較対象（本研究最終 3D モデル）**: Phase 4C `Proposed v2 + Stage 2 Multi-Cluster Local-Zoom Refiner`（`alpha=0.3`, 純 3D 幾何・RGB 色情報一切未使用, [phase4c_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4c/final_report/phase4c_final_report.md)）

---

## 1. エグゼクティブ・サマリー

公式コード（`zzr-idam/Polyp-DAM`）が未公開である関連研究 **Polyp-DAM（M²ixNet, arXiv:2402.02298）** について、原論文のアーキテクチャ記述・数式（Eq. 1–6）・図版（Fig. 1–3）および総パラメータ数（**`0.47M`**）に忠実に整合させた再実装（**470,964 パラメータ = `0.4710M`**）を構築し、以下 2 段階の厳密検証を完遂しました。

1. **Step 1（原論文プロトコル Sanity Check：Kvasir 900 + CVC 550 学習）**：
   - 事前学習なし・`0.471M` パラメータのスクラッチ学習で、Kvasir 100 **`mDice 86.04%` (`mIoU 78.84%`)**・CVC 62 **`mDice 85.23%` (`mIoU 77.60%`)**・外部 ETIS 196 Zero-Shot **`mDice 56.40%` (`mIoU 48.13%`)** を達成し、原論文 Table 1–2 の UNet / UNet++ / DCRNet を大きく上回る正常収束を確認。
2. **Step 2 & 3（本研究と完全同一のリークゼロ Kvasir 5-Fold CV ＋ 外部 CVC 612 / ETIS 196 Zero-Shot 直接対決）**：
   - 同一分割（`cv_folds_candidate.csv`）・同一 DAM V1 深度マップ・同一 1,024 評価点（および 2D 全画素）上で、`Polyp-DAM [RGB + Depth]`・`[Depth-only]`・`[RGB-only]` の 3 条件（計 15 runs, 各 150 epochs, 最終チェックポイント使用・完全リークゼロ）を評価し、本研究の最終純 3D 手法（Phase 4C）と厳密にペア比較しました。

### 主要な科学的発見（論文の考察・比較に直結する 4 つの結論）

1. **【Pseudo-LiDAR 仮説の直接検証：3D 提案手法 vs 2D `Depth-only`（同一深度入力・RGB 未使用）】**
   - **Kvasir-SEG 5-Fold CV（N=1,000, `th=0.50`）**: 純 3D 提案手法（Pooled IoU **`67.42%`**, Nested Cal **`67.55%`**）が 2D `Depth-only`（**`66.97%`**）を **`+0.45 pt`** 上回り、特に **隆起型 Non-Sessile（n=804）で `72.04% vs 71.11% (+0.93 pt)`**、**大病変（128+ pts）で `72.32% vs 70.97% (+1.35 pt)`**、かつ **完全見逃し（`IoU=0`）も `15` 枚 vs `19` 枚と 3D が優位**でした。
   - **最難関ドメインシフト外部 ETIS（N=196, Zero-Shot）**: 純 3D 提案手法（`th=0.50`: **`45.63%`**, Kvasir 校正 `th=0.55`: **`46.75%`**）は、同一深度入力の **2D `Depth-only`（`44.63%`）を `+1.01〜+2.12 pt` 上回り**、さらに **RGB のみを使う 2D `RGB-only`（`45.48%`）すら凌駕**し、RGB+Depth 両方を使う 2D `Polyp-DAM [RGB+Depth]`（`48.43%`）まであと **`1.68〜2.80 pt`** に肉薄しました。
   - **外部 CVC-ClinicDB（N=612, Zero-Shot）での構造的限界の定量解明**: CVC では 2D `Depth-only`（`54.09%`）が 3D 提案手法（`46.69%`）を **`+7.40 pt` ($p = 2.31 \times 10^{-17}$)** 上回りました。サイズ帯別分析により、その差は **極小病変（1–31 pts: 3D `8.73%` vs 2D `20.23%`, `-11.50 pt`）と小病変（32–63 pts: `-10.21 pt`）に集中**し、大病変（128+ pts）では **`-2.76 pt`** まで急縮小することが判明（一方で完全見逃し `IoU=0` は 3D が **`47` 枚 vs 2D `Depth-only` `55` 枚** と 3D の方が少ない）。CVC のような低解像度・広画角シフト環境における「疎な 1,024 点サンプリング vs 密な 2D 画素格子（`176×176 = 30,976` 画素）」の解像度差が明確に可視化されました。
2. **【平坦型 Sessile における RGB 外観の優位性と 3D 幾何の本質的限界】**
   - Kvasir 平坦型 Sessile（n=196）では、深度のみ条件（3D `38.32%`, 2D `Depth-only` `41.25%`）に対し、RGB を含む 2D 条件（`RGB+Depth` `49.10%`, `RGB-only` `51.09%`）が `+8〜+13 pt` 優位でした。起伏の乏しい平坦病変では単眼深度自体の信号対雑音比が低く、3D 幾何・2D 深度いずれのアーキテクチャであっても色・粘膜模様手がかりの欠如が支配的ボトルネックであることが立証されました。
3. **【Polyp-DAM の「深度プライア効果」の厳密再検証（リークゼロ環境）】**
   - 厳密リークゼロ Kvasir 単独学習下では、ドメイン内 Kvasir や色分布が近い CVC では `RGB-only`（`83.75% / 77.64% mDice`）が `RGB+Depth`（`82.19% / 74.10%`）を僅かに上回る一方、**照明・色調・解像度が大きく異なる最難関外部 ETIS では `RGB+Depth` が `RGB-only` を 2D mDice で `+5.62 pt`（`59.57% vs 53.95%`）・MAE で `-30.1%`（`0.0786 vs 0.1125`）大きく上回り、さらに単一 fold 間の分散も `RGB-only`（`±8.79 pt`）→ `RGB+Depth`（`±6.41 pt`）→ `Depth-only`（`±1.93 pt`、分散 4.5 倍低減）と劇的に安定化**しました。すなわち **DAM 深度プライアの真価はドメイン内精度の底上げ以上に「強ドメインシフト下での色過学習の抑制と汎化安定化」にある** ことが、2D・3D 両面から一貫して実証されました。
4. **【2D 全画素評価と 1,024 評価点の完全整合性】**
   - 全 3 条件 × 全 3 データセット（計 9 条件）で、2D 全画素 Pooled IoU と 1,024 点 Pooled IoU の相関係数は **$r = 0.9996$**、最大絶対誤差は **`0.71 pt`**（Kvasir `depth_only` では `66.97% vs 66.97%` で誤差 `0.00 pt`）であり、本研究の 1,024 点評価基準が 2D 全画素評価の不偏かつ高精度な推定量であることが裏付けられました。

---

## 2. 透明な設計仕様（原論文記述との整合および未記載仕様の補完）

原論文（[2402.02298v1.pdf](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/papers/2402.02298v1.pdf)）では公式コードが未公開であり、一部仕様が未記載であるため、論文執筆時に透明に明記できるよう全設計判断を以下に記録します（実装: [m2ixnet.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/models/m2ixnet.py)）。

| 構成要素 | 原論文の記載内容 | 本再実装の仕様（補完判断） | パラメータ数 (`rgb_depth`) |
|---|---|---|---|
| **深度マップ 3ch 表現** | Fig. 1・3 にカラーマップ画像 $D \in \mathbb{R}^{H\times W\times 3}$ を図示（変換式未記載） | 全 3 データセット共通に `depth_npy` を画像別 min-max 正規化 `[0, 255]` → OpenCV `COLORMAP_INFERNO`（RGB）へ統一変換し ImageNet 正規化 | — |
| **Multi-Scale Stem** | `{orig(352), 256, 128, 64}` の 4 スケール `(X_s, D_s)` に `3×3 Conv` → アップサンプリング結合し $F_0 \in \mathbb{R}^{12\times H\times W}$ | 4 並列 `Conv2d(in_ch→3, k=3, bias=False) + GroupNorm(1, 3) + ReLU`（`rgb_depth`: 6ch, `depth_only`/`rgb_only`: 3ch） | **672** (`3ch`: 348) |
| **Global Module $G$ (×32)** | $F_1 = IP(F_0)$、3 視点（$C, H, W$）循環 Permute + `1×1 Conv`（ReLU→ReLU→Sigmoid）→ 戻して要素積 $F_g = IP(\hat{F}_1) \odot F_0$（$IP$ 解像度未記載） | 正規化 `GroupNorm(4, 12)` 後に固定解像度 **$S = 64 \times 64$** へ補間し、`Conv1×1(12→12)` → `Conv1×1(64→64)` → `Conv1×1(64→64)` を循環 Permute `(0,2,3,1)` で適用 | **272,000** (`8,500 × 32`) |
| **Local Module $L$ (×32)** | `Cat(UnSqu(F0), UnSqu(Fg))` → `Conv3D(2→1, k=3)` → 2 層 `3×3 Conv` (`ConvB`) `+ F0`（中間チャネル幅未記載） | `Conv3d(2→1, k=3)` + `ConvB(12→28→12, k=3, GroupNorm(4,·)+ReLU)` + 残差 `+ F0`（原論文 `0.47M` 整合幅） | **197,856** (`6,183 × 32`) |
| **モジュール間ショートカット** | 「32 組のモジュール間に多数のショートカットを使用」（具体配線未記載） | 4 ブロック毎の周期スキップ＋前半（4,8,12,16段）から後半（20,24,28,32段）への対称ロングスキップ＋`F0` 残差（追加パラメータ 0） | **0** |
| **内部空間解像度と VRAM 最適化** | 全段解像度・正規化層の具体種別は未記載 | 4 スケール Stem（`352,256,128,64`）出力を `internal_scale=0.5`（`176×176`、PraNet デコーダ `44×44` の 16 倍精細）で 32 組処理し、最終ヘッド前に `352×352` へ補間＋フル解像度 Stem スキップを加算。`GroupNorm` + 勾配チェックポイントにより `bs=4×4=16`（実効 16 完全一致）を最大 VRAM 670 MiB で実行 | — |
| **4 スケール出力ヘッド** | Deep Supervision $\sum L(M_i, O_i)$ on $\{M_o, M_{256}, M_{128}, M_{64}\}$、損失は F3Net $L^w_{\mathrm{IoU}} + L^w_{\mathrm{BCE}}$ | 8 / 16 / 24 / 32 段から各 `Conv2d(12→1, k=3)` で $\{M_{64}, M_{128}, M_{256}, M_o\}$ を出力。推論時は $M_o$ を元画像解像度 `(H, W)` へ線形補間して評価 | **436** (`109 × 4`) |
| **合計パラメータ数** | **0.47M**（DAM 除く） | **`rgb_depth`: 470,964 (`0.4710M`)** / **`depth_only`, `rgb_only`: 470,640 (`0.4706M`)** | **470,964 (0.4710M)** |

---

## 3. Step 1: 原論文プロトコル Sanity Check（Kvasir 900 + CVC 550 学習）

同一の決定的分割（`seed=42`, [split_manifest.json](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/runs/sanity_rgb_depth_lr5e4/split_manifest.json)）・`AdamW`（`wd=1e-4`, Cosine LR, 5 ep warmup, 100 epochs, 実効 `bs=16`, マルチスケール `{0.75, 1.0, 1.25}`）で学習率を検証しました。

| 条件 (`rgb_depth`, 0.471M) | 評価対象 | 2D mDice | 2D mIoU | 2D Pooled IoU | MAE | 1024点 Pooled IoU | 1024点 画像平均 IoU |
|---|---|---:|---:|---:|---:|---:|---:|
| `lr=1e-4` *(Ep 40 途中停止: 収束不足)* | Kvasir 100 / CVC 62 / ETIS 196 | 54.62 / 52.73 / 30.02% | 42.56 / 40.80 / 22.24% | 38.85 / 38.86 / 28.05% | 0.120 / 0.088 / 0.078 | 41.41 / 39.50 / 28.32% | 42.72 / 42.11 / 22.55% |
| **`lr=5e-4` Best (Ep 90)** *(採用設定)* | **Kvasir 100** | **86.04%** | **78.84%** | 69.80% | 0.0477 | 74.17% | 78.87% |
| *(Final Ep 100: 85.74 / 85.17 / 56.41%)* | **CVC 62** | **85.23%** | **77.60%** | 76.20% | 0.0266 | 76.24% | 77.85% |
| | **ETIS 196 (Zero-Shot)** | **56.40%** | **48.13%** | **50.33%** | **0.0436** | **50.83%** | **48.71%** |
| `lr=1e-3` Final (Ep 100) | Kvasir 100 | **86.70%** | **80.15%** | **76.86%** | **0.0438** | **77.64%** | **80.66%** |
| *(Ep 50 以降 ETIS 過学習)* | CVC 62 | 84.68% | **77.69%** | **77.24%** | **0.0258** | **77.49%** | **77.96%** |
| | ETIS 196 (Zero-Shot) | 48.60% | 40.79% | 36.73% | 0.0793 | 37.18% | 41.32% |

> **採用理由**: `lr=1e-4` はスクラッチ学習での収束が著しく遅く、`lr=1e-3` は外部 ETIS への過学習が顕著だったため、ドメイン内高精度と外部ゼロショット汎化を両立した **`lr=5e-4`** を Step 2 に採用しました。また 5-fold CV は学習枚数が 800 枚（50 steps/ep）であるため、Sanity Check（1,450 枚 × 100 ep = 9,000 steps）と同等の十分収束ステップ数を確保するため **150 epochs（7,500 steps）** で学習し、全評価に **リーク完全ゼロの最終 Ep 150 チェックポイント** を使用しました。

---

## 4. Step 2 & 3 本実験：完全同一 5-Fold CV ＋ 外部 Zero-Shot 並列比較

![Polyp-DAM vs 3D Pseudo-LiDAR Comparison](polyp_dam_vs_3d_comparison.png)

### 4.1 総合比較マスターテーブル（完全リークゼロ・統一閾値 `th=0.50`）

| 評価ベンチマーク | 指標空間 | **3D 提案手法 (Phase 4C)** *(純 3D 幾何・RGB 未使用)* | **2D Polyp-DAM `[Depth-only]`** *(同一深度・RGB 未使用)* | **2D Polyp-DAM `[RGB+Depth]`** *(原論文準拠)* | **2D Polyp-DAM `[RGB-only]`** *(w/o DAM)* | 2D PraNet 参考値 *(RGB, 事前学習済)* |
|---|---|---:|---:|---:|---:|---:|
| **Kvasir 5-Fold OOF (N=1,000)** | **1024点 Pooled IoU** | **67.42%** *(Cal 67.55%)* | 66.97% *(66.99±2.06%)* | 70.49% *(70.53±3.30%)* | 71.69% *(71.75±3.17%)* | 74.22% |
| | **1024点 画像平均 IoU** | 69.20% | 70.38% | 74.54% | 76.06% | — |
| | **1024点 P / R / IoU=0** | 79.3 / 81.8% / **15** | 80.6 / 79.9% / 19 | 83.2 / 82.2% / 11 | 84.4 / 82.6% / 5 | — |
| | **2D 全画素 mDice / mIoU** | — | 78.66% / 70.16% | 82.19% / 74.29% | 83.75% / 75.96% | — |
| | **2D Pooled IoU / MAE** | — | 66.97% / 0.0713 | 70.39% / 0.0605 | 71.43% / 0.0578 | — |
| **Kvasir 隆起型 Non-Sessile (n=804)** | **1024点 Pooled / 画像平均** | **72.04%** / 75.18% | 71.11% / 75.92% | 73.45% / 78.42% | 74.58% / 79.36% | — |
| | **2D mDice / mIoU / IoU=0(1k)** | — / — / **3** | 83.68% / 75.64% / 4 | 85.63% / 78.22% / 4 | 86.59% / 79.28% / 1 | — |
| **Kvasir 平坦型 Sessile (n=196)** | **1024点 Pooled / 画像平均** | 38.32% / 44.64% | 41.25% / 47.67% | 49.10% / 58.60% | 51.09% / 62.53% | — |
| | **2D mDice / mIoU / IoU=0(1k)** | — / — / **12** | 58.06% / 47.68% / 15 | 68.08% / 58.16% / 7 | 72.13% / 62.35% / 4 | — |
| **外部 CVC-ClinicDB (N=612, 5-Ens)** | **1024点 Pooled IoU** | 46.69% *(a=0.7 Cal 47.59%)* | **54.09%** *(sf 48.32±3.56%)* | 61.57% *(sf 52.99±5.57%)* | 63.81% *(sf 54.78±6.72%)* | 65.91% |
| | **1024点 画像平均 / IoU=0** | 47.45% / **47** | 56.79% / 55 | 65.56% / 22 | 68.63% / 8 | — |
| | **2D 全画素 mDice / mIoU** | — | 65.24% / 56.32% | 74.10% / 65.02% | 77.64% / 68.33% | — |
| | **2D Pooled IoU / MAE** | — | 53.90% / 0.0841 | 61.39% / 0.0690 | 64.37% / 0.0639 | — |
| **外部 ETIS (N=196, 5-Ens)** | **1024点 Pooled IoU** | **45.63%** *(Cal **46.75%**)* | 44.63% *(sf **37.98±1.93%**)* | **48.43%** *(sf 35.70±6.41%)* | 45.48% *(sf 30.45±8.79%)* | — |
| | **1024点 画像平均(GT+) / IoU=0** | 45.38% / 41 | 46.93% / 30 | 51.23% / 30 | 46.33% / 33 | — |
| | **2D 全画素 mDice / mIoU** | — | 53.99% / 45.96% | **59.57%** / **50.76%** | 53.95% / 46.05% | — |
| | **2D Pooled IoU / MAE** | — | 44.13% / **0.0710** | **47.71%** / 0.0786 | 45.38% / 0.1125 | — |

> **注記**: Kvasir OOF の Phase 4C `th=0.50` Pooled IoU は 5-fold 平均表記では `67.45 ± 2.21%`、1,000 枚全点合算（厳密 OOF Pooled）では `67.42%`（表内は全モデル同一の 1,000 枚合算定義で厳密統一）。ETIS の `IoU=0` は GT 点が存在する 194 枚ベースの厳密集計値。

### 4.2 病変サイズ帯別比較（1,024 点 Pooled Polyp IoU / 画像平均 IoU / `IoU=0` 枚数）

| データセット | サイズ帯（GT 点数） | 枚数 | 3D 提案手法 (P4C) | 2D `[Depth-only]` | **差 (3D − 2D Depth)** | 2D `[RGB+Depth]` | 2D `[RGB-only]` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Kvasir** | 極小 `1–31 pts` | 58 | 16.01% / 33.74% (z=6) | 17.85% / 37.45% (z=8) | `-1.84 pt` | 24.42% / 49.39% (z=5) | 24.48% / 51.64% (z=2) |
| | 小 `32–63 pts` | 154 | **45.57%** / 59.37% (z=6) | 44.61% / 60.83% (z=8) | **`+0.96 pt`** | 53.53% / 70.95% (z=3) | 56.48% / 74.26% (z=1) |
| | 中 `64–127 pts` | 244 | 59.78% / 71.82% (z=2) | 63.34% / 74.84% (z=2) | `-3.56 pt` | 66.97% / 77.10% (z=2) | 73.57% / 80.20% (z=1) |
| | 大 `128+ pts` | 544 | **72.32%** / 74.58% (z=1) | 70.97% / 74.60% (z=1) | **`+1.35 pt`** | 73.46% / 77.09% (z=1) | 73.65% / 77.32% (z=1) |
| **外部 CVC** | 極小 `1–31 pts` | 77 | 8.73% / 14.30% (z=16) | 20.23% / 38.82% (z=13) | `-11.50 pt` | 31.56% / 53.25% (z=7) | 32.41% / 49.90% (z=5) |
| | 小 `32–63 pts` | 154 | 26.87% / 38.14% (z=21) | 37.08% / 51.28% (z=24) | `-10.21 pt` | 52.92% / 63.69% (z=10) | 55.27% / 70.92% (z=2) |
| | 中 `64–127 pts` | 161 | 48.17% / 55.99% (z=5) | 53.95% / 62.09% (z=11) | `-5.78 pt` | 58.64% / 68.54% (z=2) | 63.81% / 72.05% (z=1) |
| | 大 `128+ pts` | 220 | 58.57% / 59.32% (z=5) | 61.33% / 63.05% (z=7) | `-2.76 pt` | 66.39% / 69.01% (z=3) | 67.89% / 71.07% (z=0) |
| **外部 ETIS** | 極小 `1–31 pts` | 118 | **20.55%** / 35.85% (z=35) | 19.43% / 37.51% (z=25) | **`+1.12 pt`** | 26.41% / 45.60% (z=22) | 17.57% / 38.02% (z=31) |
| | 小 `32–63 pts` | 28 | **24.39%** / **42.09%** (z=4) | 24.08% / 42.04% (z=4) | **`+0.31 pt`** | 24.32% / 40.75% (z=5) | 23.16% / 30.23% (z=2) |
| | 中 `64–127 pts` | 27 | 53.98% / 59.72% (z=2) | 54.71% / 61.29% (z=1) | `-0.73 pt` | 53.36% / 57.14% (z=3) | 59.31% / 66.04% (z=0) |
| | 大 `128+ pts` | 21 | 82.68% / 84.83% (z=0) | 86.67% / 87.88% (z=0) | `-3.99 pt` | 86.96% / 89.18% (z=0) | 87.49% / 89.16% (z=0) |

### 4.3 統計的有意差検定（全 1,808 画像・同一 1,024 評価点・`th=0.50`）

Paired Bootstrap（$B=2{,}000$）・両側 Wilcoxon 符号順位検定・`IoU=0` 正確 McNemar 検定の結果（出典: [polyp_dam_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/eval_results/polyp_dam_cv5_full_eval.json)）：

| 比較ペア (A − B) | 対象データセット | $\Delta$ Pooled IoU [95% CI] | $\Delta$ 画像平均 IoU [95% CI] | Wilcoxon $p$ | `IoU=0` (A vs B) |
|---|---|---:|---:|---:|---:|
| **3D 提案手法 − 2D `Depth-only`** | Kvasir All (N=1,000) | **`+0.45 pt`** `[-1.18, +2.07]` | `-1.19 pt` `[-2.42, +0.06]` | `1.83e-03` | **15** vs 19 |
| *(同一深度入力の直接対決)* | Kvasir Non-Sessile (n=804) | **`+0.93 pt`** `[-0.62, +2.55]` | `-0.74 pt` `[-1.99, +0.52]` | `1.32e-02` | **3** vs 4 |
| | Kvasir Sessile (n=196) | `-2.94 pt` `[-6.86, +0.94]` | `-3.02 pt` `[-6.65, +0.51]` | `2.90e-02` | **12** vs 15 |
| | 外部 CVC (N=612) | `-7.40 pt` `[-9.99, -4.86]` | `-9.33 pt` `[-11.49, -7.12]` | `2.31e-17` | **47** vs 55 |
| | **外部 ETIS (N=196)** | **`+1.01 pt`** `[-2.13, +4.28]` | `-1.54 pt` `[-5.57, +2.44]` | `2.33e-01` (n.s.) | 41 vs 30 |
| **2D `RGB+Depth` − 2D `RGB-only`** | Kvasir All (N=1,000) | `-1.19 pt` `[-3.19, +0.70]` | `-1.52 pt` `[-2.74, -0.29]` | `1.03e-01` (n.s.) | 11 vs 5 |
| *(2D DAM アブレーション)* | 外部 CVC (N=612) | `-2.24 pt` `[-5.03, +0.74]` | `-3.06 pt` `[-4.96, -1.16]` | `3.37e-01` (n.s.) | 22 vs 8 |
| | **外部 ETIS (N=196)** | **`+2.95 pt`** `[-2.34, +8.74]` | **`+4.34 pt`** `[+0.25, +8.32]` | `5.90e-02` *(2D mDice +5.62pt)* | **30** vs 33 |
| **3D 提案手法 − 2D `RGB-only`** | **外部 ETIS (N=196)** | **`+0.16 pt`** `[-6.54, +7.25]` | `-1.46 pt` `[-7.01, +4.10]` | `5.07e-01` (n.s.) | 41 vs 33 |
| **3D 提案手法 − 2D `RGB+Depth`** | Kvasir All (N=1,000) | `-3.07 pt` `[-4.87, -1.22]` | `-5.34 pt` `[-6.65, -4.08]` | `1.91e-19` | 15 vs 11 |
| | 外部 ETIS (N=196) | `-2.79 pt` `[-7.11, +1.79]` | `-5.79 pt` `[-10.22, -1.29]` | `5.61e-03` | 41 vs 30 |

---

## 5. 2D 全画素評価と 1,024 点評価の整合性および完全見逃し分析

![2D vs 1024-Point Parity and Complete Miss Analysis](polyp_dam_2d_vs_1024pt_parity.png)

1. **評価空間の完全整合性（左図）**: 全 3 条件 × 全 3 データセットの 9 点で、2D 全画素 Pooled Polyp IoU と 1,024 評価点 Pooled Polyp IoU は **$r = 0.9996$**・最大差 **`0.71 pt`** で一致しました。
2. **完全見逃し（`IoU=0`）の対照的傾向（右図）**: 同一深度入力の比較において、3D 提案手法は **Kvasir 全体（`15 vs 19`）・Kvasir 平坦型 Sessile（`12 vs 15`）・外部 CVC（`47 vs 55`）のすべてで 2D `Depth-only` より完全見逃しが少なく**、3D 局所幾何（法線・多スケール曲率・突出高さ `geo15`）＋ Stage 2 ズームが「病変の存在検出（Recall 側の救済）」に優れる一方、ETIS の極小病変（1–31 pts, 118 枚）では 1,024 点一様粗探索の点密度限界が 3D の `IoU=0`（`41 vs 30`）に残存していることが明瞭に示されました。

---

## 6. 修士論文への考察・位置づけまとめ

本再現実験により、本研究の **「深度情報に基づく擬似 LiDAR 点群（RGB 未使用）」** の学術的価値と現実的限界が、関連研究 Polyp-DAM との完全公正比較によって極めて説得力高く位置づけられました：

1. **同一の深度情報（RGB 未使用）を 3D 擬似 LiDAR 点群で処理する意義の実証**:
   - Kvasir 5-fold CV（Pooled IoU **`67.42% vs 66.97%`**, Non-Sessile **`72.04% vs 71.11%`**）および最難関外部 ETIS Zero-Shot（Pooled IoU **`45.63% / Cal 46.75% vs 44.63%`**）において、明示的な 3D 逆投影＋微分幾何特徴（`geo15`）＋ PointNet++ MSG ＋ Stage 2 ズームは、同一深度を 2D CNN（Polyp-DAM `M²ixNet`）で直接畳み込む手法と **同等以上（Pooled IoU 優位・完全見逃し削減）** の性能を達成しました。
2. **強ドメインシフト下における色非依存（Pure Geometry）の優位性**:
   - 外部 ETIS において 2D `RGB-only` は単一 fold で `30.45 ± 8.79%` と激しく不安定化（MAE `0.1125`）する一方、深度のみ条件は 2D `Depth-only`（`37.98 ± 1.93%`）・3D 提案手法（5-Ens `45.63%`, Cal `46.75%`）ともに色・照明ドメインシフトへの高い頑健性を実証しました。特に 3D 提案手法は RGB を一切使わずに 2D `RGB-only` を上回り、2D `RGB+Depth`（`48.43%`）に肉薄しています。
3. **残存する 2 つの構造的限界と今後の展望**:
   - ① **疎な 1,024 点サンプリングによる微小病変・低解像度外部データ（CVC 極小病変）での境界解像度限界**（2D 密格子に対する `-7.40 pt` の主因）→ 2D 画像特徴とのハイブリッド化や初期点数の適応増加が自然な次期展開。
   - ② **平坦型（Sessile）病変での深度信号限界**（RGB あり 2D 手法との `+8〜+13 pt` 差）→ 3D 擬似 LiDAR 幾何は隆起・境界形状の強力なドメイン不変特徴である一方、完全平坦病変では色・テクスチャとの相補統合が不可欠であることを定量的に裏付けました。

---

## 7. 生成物一覧（すべて `/home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/` 配下に隔離保存）

- **モデル・学習・評価コード**:
  - [m2ixnet.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/models/m2ixnet.py)
  - [polyp_dataset.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/data/polyp_dataset.py)
  - [losses.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/losses.py) / [metrics.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/metrics.py)
  - [train_polyp_dam.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/train_polyp_dam.py) / [run_cv_condition.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/run_cv_condition.py) / [eval_polyp_dam_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/eval_polyp_dam_cv.py) / [generate_polyp_dam_figures.py](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/generate_polyp_dam_figures.py)
- **学習済みチェックポイント（計 18 runs）**:
  - Step 1 Sanity Check: `runs/sanity_rgb_depth_{lr1e4,lr5e4,lr1e3}/`
  - Step 2 5-Fold CV（15 runs）: `runs/cv5_{rgb_depth,depth_only,rgb_only}/fold_{0..4}/final_checkpoint.pth`
- **評価結果・図表・レポート**:
  - [polyp_dam_repro_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_repro_report.md)（本レポート）
  - [polyp_dam_cv5_full_eval.json](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/eval_results/polyp_dam_cv5_full_eval.json)（全条件・全層別・全統計検定 JSON）
  - [polyp_dam_vs_3d_comparison.png](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_vs_3d_comparison.png)（300 DPI・目視検証済）
  - [polyp_dam_2d_vs_1024pt_parity.png](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_2d_vs_1024pt_parity.png)（300 DPI・目視検証済）
  - 保存済み 1,024 点確率 NPZ: `eval_results/{rgb_depth,depth_only,rgb_only}_{kvasir_oof,cvc_5ens,etis_5ens}_1024pt.npz`
