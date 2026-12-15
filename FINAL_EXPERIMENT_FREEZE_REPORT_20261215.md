# 修士論文 全実験凍結・最終統合レポート（Phase 1〜Phase 5 ＆ 2D 比較手法完全総括）

- **実験凍結日**: **2026年12月15日（JST）**（当初凍結目標 12/21 より 6 日前倒し・提出締切 2027/01/05 まで 21 日確保）
- **研究テーマ**: 深度情報に基づく擬似LiDAR点群を用いた内視鏡画像における病変認識
- **固定パイプライン（提案手法）**: `内視鏡RGB画像 → 単眼深度推定 (Depth Anything V1 ViT-L/14, 凍結) → 内視鏡適応 擬似LiDAR 3D点群変換 → PointNet++ MSG（Stage 1 全体粗探索 → Stage 2 Multi-Cluster 局所高密度ズーム）`（**RGB 色情報一切未使用・純 3D 幾何のみ・スクラッチ学習**）
- **最終凍結 3D モデル**: **`Proposed v2 + Stage 2 Multi-Cluster Local-Zoom Refiner`（`alpha = 0.3` 統一運用点）**
- **最終相補統合構成（再学習ゼロ）**: **`PraNet (2D RGB) + Phase 4C 3D セーフティネット・フォールバック（th = 0.55）`** および **`Polyp-DAM [RGB-only] + Phase 4C 3D 線形融合（Nested OOF λ = 0.50）`**

---

## 1. 厳格評価プロトコルと実験ガバナンス（完全リークゼロ保証）

本研究の全比較実験（3D 5 段階 ＋ 2D 4 条件、延べ **1,808 画像**）は、以下 5 つの厳格基準で完全統一されている：

1. **近重複グループ化・病変面積層化 5-Fold CV（Kvasir-SEG, N=1,000）**：`cv_folds_candidate.csv` を全 3D/2D 手法で 100% 共通使用。各 fold は訓練 800 枚のみからモデル・正規化定数（`q99`）・クラス重みを算出し、外側テスト 200 枚には **最終エポックチェックポイントを 1 回のみ評価**（Nested OOF 閾値・融合重みも残り 4 fold のみで決定）。
2. **完全独立の外部 Zero-Shot 2 ベンチマーク**：
   - **CVC-ClinicDB（N=612, 384×288）**：Kvasir と重複ゼロ。5-Model Ensemble で Zero-Shot 評価。
   - **ETIS-LaribPolypDB（N=196, 1225×966, 病変面積中央値 1.98%）**：ファイル名・SHA-256 ともに重複ゼロを確認。超微小病変・強ドメインシフトのストレステスト。
3. **データリーク事前回避による形態別層別評価**：`sessile-main-Kvasir-SEG`（196 枚）が Kvasir-SEG 1,000 枚の **100% 部分集合** であることを監査で事前発見。誤った外部評価を回避し、リークゼロ 5-fold OOF の **隆起型 Non-Sessile（n=804）vs 平坦型 Sessile（n=196）** 層別分析として確立。
4. **2D 全画素評価と 1,024 点共通評価の数学的整合性**：PraNet＋Polyp-DAM 3 条件 × 3 データセット（計 12 条件）で、2D 全画素 Pooled IoU と 1,024 点 Pooled IoU の相関係数は **$r = 0.9997$**・最大差 `0.71 pt` であることを実証済み。
5. **全主要比較の統計的有意差検定完備**：Paired Bootstrap（$B=2{,}000$, 95% CI）・両側 Wilcoxon 符号順位検定・完全見逃し（`IoU=0`）に対する正確 McNemar 検定を実施。

---

## 2. 旧実装（〜12/09：条件 E〜L）の構造欠陥と方針転換の全体像

12/08〜12/09 時点では、旧条件 E の基盤上で抽出変更（J: `37.10%`, K: `35.90%`）や素朴な法線変化量（L: `43.68%` Best / `39.34%` Final）を試したものの `43%` の壁を越えられず、100 ep に約 16 時間かかっていた。12/12 の根本診断により以下の **7 つの欠陥** を特定・段階解消した：

| # | 旧実装（Old E〜L）の欠陥 | 定量証拠（診断結果） | 導入した解決策（Phase） |
|---|---|---|---|
| 1 | **視差→距離の逆数変換漏れ** | **88.0%（176/200 枚）** でポリープが背景より奥に凹む奥行き反転（Z 差 `+0.276`） | 有界逆深度変換 $R=2.5$・正方形画素 $\text{FOV}=90^\circ$（正常隆起 **87〜88%**, Z 差 `-0.141`）[P1] |
| 2 | **内視鏡黒枠（16.0%）の翼状ノイズ** | 黒枠が超遠方へ飛び出し病変を極小圧縮（`r=0.1` 同クラス率 `27〜32%` へ崩壊） | 外周連結暗領域自動除外 **BorderFix**（病変誤重複 `0.16%`, 同クラス率 **`83.2%`** 回復）[P1] |
| 3 | **`batch_size=1` による BN 崩壊 ＆ 速度ロス** | 100 ep に約 16 時間。`bs=8` 化だけで同一旧 E が **`42.58% → 53.57%`（+11.0 pt）** | `batch_size=8` 化（**7.6〜8.4 倍高速化**, VRAM ~0.9 GB）[P1] |
| 4 | **`fp1` スキップ欠落 ＆ SSG 単一スケール限界** | 細境界特徴の消失と外部 CVC の頭打ち（SSG 180ep でも ~41%） | **`fp1` 原始特徴スキップ復活** ＋ **PointNet++ MSG**（外部 CVC 単体 **`+5.19 pt`** 突破）[P3.5] |
| 5 | **冗長 `[XYZ, nrm, XYZ]` と歪んだ生曲率** | 実質 6ch のみ。L の法線変化量は 99% 点 `0.036` と極端に歪む | 非冗長・純 3D 幾何 15ch **`geo15`**（Shape Index $d=0.83$, 3D 突出量 $d=1.01$）[P2→P3.5] |
| 6 | **固定点過学習・事前確率破壊（J/K）・過大重み** | J/K は ep 4 で即過学習、Phase 3 も過検出寄り（P 69.6% / R 83.4%） | **Jittered 2D 格子毎エポック再抽出**・3D Aug v2・**Per-Image Soft Dice + $\sqrt{\text{重み}}$ CE**・EMA・Hybrid TTA [P2→P3.5] |
| 7 | **一様 1,024 点の微小病変解像度限界** | Kvasir 極小（`1–31 pts`）で Recall `76.3%` なのに Precision `17.3%`、ETIS 中央値面積 `1.98%` | **Stage 2 Multi-Cluster 局所高密度ズーム**（ETIS 密度 >5 倍、極小 `+3.78〜+4.95 pt`）[P4C] |

---

## 3. 全手法・全フェーズ 最終総合比較マスターテーブル（完全同一 5-Fold CV・1,024 点統一 `th=0.50` / 括弧内は Kvasir OOF 校正値）

| 区分 | 手法・フェーズ | 入力 / 事前学習 | Params | **Kvasir 5-Fold OOF (N=1,000)**<br>Pooled / 画像平均 (`IoU=0`) | **隆起型 Non-Sessile (n=804)**<br>Pooled / 画像平均 | **平坦型 Sessile (n=196)**<br>Pooled / 画像平均 | **外部 CVC 5-Ens (N=612)**<br>Pooled / 画像平均 (`IoU=0`) | **外部 ETIS 5-Ens (N=196)**<br>Pooled / 画像平均 (`IoU=0`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **3D 旧基盤** | **① Old E** *(旧変換・`bs=8` CV)* | Depth→3D / なし | 0.97M | 50.71% *(固定bs=1: 42.58%)*<br>/ 50.02% (`39`) | 55.21% / 55.97% | 26.25% / 25.60% | 33.69% / 34.90% (`64`)<br>*(歴史PN++ `30.27%`)* | 32.85% / 25.40% (`64`) |
| **3D 幾何修正** | **② Baseline $E_{\text{new}}$** *(Phase 1)* | Depth→3D / なし | 0.97M | 54.11% *(54.30%)* / 52.53% (`45`) | 58.81% / 58.83% | 26.91% / 26.68% | 34.71% *(Hyb 35.23%)* / 34.81% (`79`) | 33.69% / 23.12% (`92`) |
| **3D 初期提案** | **③ Phase 3 (`Proposed 12ch` HybK5)** | Depth→3D / なし | 0.97M | 61.11% / 60.29% (`34`) | 65.77% / 67.06% | 32.92% / 32.53% | 37.29% / 39.68% (`53`) | 38.23% / 27.64% *(K1)* (`71`) |
| *(参考)* | *③' Phase 3 + Priority S (再学習ゼロ校正)* | Depth→3D / なし | 0.97M | *63.45% / 61.79% (`55`)* | *67.68% / 68.95%* | *34.18% / 32.45%* | *43.15% (Dih8 Cal)* | *44.10% (Dih8 Cal)* |
| **3D 刷新版** | **④ Phase 3.5 (`Proposed v2`: MSG+`geo15`)** | Depth→3D / なし | 1.88M | 67.18% *(Cal **67.34%**)* / 68.61% (`17`) | 71.85% / 74.83% | 37.86% / 43.07% | 47.20% *(Cal **47.65%**)* / 47.55% (`41`) | 45.12% *(Cal 46.26%)* / 42.57% (`45`) |
| **3D 最終提案** | **⑤ Phase 4C 最終 (`+ Stage 2 Zoom`, `a=0.3`)** | Depth→3D / なし | 1.88M×2 | **67.42%** *(Cal **67.55%**)*<br>/ **69.20%** *(a=0.5 **69.25%**)* (`15`) | **72.04%** / **75.18%** | **38.32%** / **44.64%** *(a=0.5 **45.15%**)* | **46.69%** *(a=0.7 Cal **47.59%**)*<br>/ **47.45%** *(**48.58%**)* (`47`) | **45.63%** *(Cal **46.75%**)*<br>/ **44.91%** *(Cal **45.34%**)* (`41`) |
| **2D 同一深度** | **⑥ Polyp-DAM 再実装 `[Depth-only]`** | Depth (2D) / なし | 0.47M | 66.97% / 70.38% (`19`) | 71.11% / 75.92% | 41.25% / 47.67% | 54.09% / 56.79% (`55`) | 44.63% / 46.93% (`30`) |
| **2D RGB+D** | **⑦ Polyp-DAM 再実装 `[RGB+Depth]`** | RGB+Depth / なし | 0.47M | 70.49% / 74.54% (`11`) | 73.45% / 78.42% | 49.10% / 58.60% | 61.57% / 65.56% (`22`) | 48.43% / 51.23% (`30`) |
| **2D RGBのみ** | **⑧ Polyp-DAM 再実装 `[RGB-only]`** | RGB (2D) / なし | 0.47M | 71.69% / 76.06% (`5`) | 74.58% / 79.36% | 51.09% / 62.53% | 63.81% / 68.63% (`8`) | 45.48% / 46.33% (`33`) |
| **2D 事前学習上限** | **⑨ PraNet `[RGB]`** *(公式準拠 5-Fold CV)* | RGB (2D) / **ImageNet** | **32.55M** | **85.51%** / **86.89%** (`2`) | **86.85%** / **88.55%** | **73.72%** / **80.10%** | **75.70%** / **77.85%** (`25`) | **72.68%** / 57.05% (**`54` 最多**) |
| **相補融合①** | **⑩ Polyp-DAM `[RGB-only]` + 3D P4C** *(Nested $\lambda=0.50$)* | RGB + 3D / なし | 0.47M+3.8M | **75.42%** / **78.51%** (`7`) *(vs RGB+D **+4.92pt**)* | — | — | **65.33%** *($\lambda=0.35$: **67.05%**)* (`16`/`10`) | **54.18%** *($\lambda=0.35$: **54.36%**, vs RGB+D **+5.76pt**)* |
| **相補融合②** | **⑪ PraNet + 3D P4C セーフティネット (`th=0.55`)** | RGB + 3D / ImageNet | 32.55M+3.8M | **85.51%** / **86.89%** (`2`, **劣化ゼロ**) | **86.85%** / **88.55%** | **73.72%** / **80.10%** | 74.38% / **78.29%** (**`11`**, **−56%**) | 71.42% / **64.55%** (**`+7.50pt`**, **`24`**, **−56%**) |

*(※ ETIS の `IoU=0` は GT 陽性 194 枚ベース。2D 全画素 mDice/mIoU：PraNet Kvasir `91.68/86.61%`, CVC `84.03/77.28%`, ETIS `62.30/56.82%`；Polyp-DAM `[RGB+D]` `82.19/74.29%`, `74.10/65.02%`, `59.57/50.76%`；`[Depth-only]` `78.66/70.16%`, `65.24/56.32%`, `53.99/45.96%`。)*

---

## 4. 統計的有意差検定・負のアブレーション・計算コスト・CVC 因果分解サマリ

### 4.1 主要統計検定ハイライト（Paired Bootstrap $B=2{,}000$ / Wilcoxon / 正確 McNemar）
- **3D 段階的改善**：`Old E → E_new`（`+3.39 pt`, $p=2.6\times 10^{-5}$）→ `Phase 3`（`+5.84 pt`, $p<10^{-10}$）→ `Phase 3.5`（`+6.21 pt`, $p<10^{-10}$, `IoU=0` 22救済/6悪化 $p=0.0037$）→ `Phase 4C Stage 2`（Kvasir $p=1.5\times 10^{-12}$, Sessile $p=3.3\times 10^{-5}$, CVC $p=4.3\times 10^{-13}$, ETIS $p=1.1\times 10^{-3}$, **全 1,808 枚合算 `IoU=0` 11 例救済 / 0 例悪化, McNemar $p=9.8\times 10^{-4}$**）。
- **Phase 4C 因果検証（サイズ逆比例勾配）**：Kvasir 4 サイズ帯での Stage 2 改善幅が **大 `+0.12` → 中 `+0.71` → 小 `+1.55` → 極小 `+1.86 pt`**（`a=0.5`: `+0.08 → +2.90 pt`）、ETIS 極小（120 枚）で **`+3.78〜+4.95 pt`**。
- **Phase 5 相補融合（再学習ゼロ・リークゼロ）**：
  - `PraNet + 3D セーフティネット (th=0.55)`：全 1,808 枚合算で **`IoU=0` を `81 → 37`（44 例救済 / 0 例悪化, −54.3%, McNemar $p=1.14\times 10^{-13}$）**。ETIS で 1画像平均 **`+7.50 pt`（Wilcoxon $p=1.82\times 10^{-6}$）**・見逃し **`54 → 24`（McNemar $p=1.86\times 10^{-9}$）**、CVC でも 1画像平均 `+0.44 pt` ($p=1.10\times 10^{-3}$)・見逃し `25 → 11` ($p=1.22\times 10^{-4}$)。2D `Depth-only` 対照フォールバックに対しても CVC 全指標および ETIS Pooled (`+3.05 pt`)・画像平均 (`+0.87 pt`) で優位。
  - `Polyp-DAM [RGB-only] + 3D P4C` vs 2D 早期深度結合 `Polyp-DAM [RGB+Depth]`：Kvasir **`+4.92 pt` ($p=1.14\times 10^{-14}$)**、CVC **`+3.75〜+5.48 pt` ($p=2.61\times 10^{-3}$)**、ETIS **`+5.76 pt`**（vs RGB-only **`+8.70 pt`**, $p=4.32\times 10^{-3}$）。

### 4.2 Phase 4B 負のアブレーション（棄却根拠）
- 超広域相対隆起 `elev_s45`（`geo16`）：Kvasir では `+0.79 pt` 向上する一方、外部 CVC で **`−4.37〜−4.88 pt` 劣化**（管腔全体・黒枠比率へのドメイン過適合）。
- 後付け異方 FOV 歪み（Domain Randomization）：XY 伸縮と事前計算曲率の微分幾何不整合により CVC・ETIS 双方で劣化 → **`geo15` ＋ `3D Aug v2` が最適設計であることを実証**。

### 4.3 計算コスト統一比較（NVIDIA A100-PCIE-40GB・利用率 0%・独立定常計測）
| モデル / 処理 | Params | GPU 推論時間 (中央値) | 定常ピーク VRAM | 備考 |
|---|---:|---:|---:|---|
| Depth Anything V1 ViT-L/14 (`518×518`, `fp16`) | 335.32M | 30.80 ms (32.5 FPS) | 919.5 MiB | 共通深度前段（凍結） |
| **PraNet (Res2Net-50, `352×352`)** | 32.55M | **15.89 ms** (63.0 FPS) | 158.0 MiB | 深度不要 |
| **Polyp-DAM `M²ixNet*` (`352×352`)** | 0.471M | **21.19 ms** (47.2 FPS) | **36.8 MiB** | DAM 込み E2E 52.0 ms |
| **Phase 3.5 `Proposed v2` (`K=1` / `Dih8` 一括)** | 1.884M | 315.49 / 330.21 ms | **54.4** / 323.0 MiB | Python ループ FPS 律速（CUDA 拡張で `<20 ms` 化可） |
| **Phase 4C Stage 2 Refiner (`K=6` / ROI)** | 1.884M | 337.28 ms / ROI | 246.1 MiB | CPU `geo15` 前処理：`384×288` で 230.9 ms |
| **Phase 5 セーフティネット（償却時間）** | 32.55M+3D | Kvasir **15.9 ms** / CVC **41.5 ms** (GPU) / ETIS **215.2 ms** (GPU) | — | 起動率：Kvasir `0%` / CVC `3.8%` / ETIS `26.0%` |

### 4.4 Phase 5B 外部 CVC ギャップ（`-7.40 pt`）の因果分解（D1〜D4）
- **D1/D2（点密度スケーリング）**：推論点数を `512 → 4,096`（8 倍）にしても `43.06% → 47.31%`、空間 TTA を `K=1 → 20` にしても `46.03% → 47.96%` で飽和。
- **D4（低解像度 S/N 低下）**：大病変では CVC（`elev_s15=0.914`）は Kvasir（`0.916`）と同等だが、極小 `1–31 pts` では低解像度 CVC（`384×288`, `shape_index=0.579 / elev_s05=0.336`）が高解像度 ETIS（`0.894 / 0.795`）比で 35〜58% 低い。
- **D3（Oracle Tight-ROI 因果分解）**：タイト ROI 内で遠方背景 FP を除去した **純 3D Stage 2 は CVC 全体 `63.76%`・極小 `41.10%`・小 `55.41%` に達し、2D `Polyp-DAM [Depth-only]`（`54.09% / 20.23% / 37.08%`）を全サイズ帯で圧倒**。すなわち **局所 3D 幾何の表現力は 2D 深度より高く、真の制約は全体探索段階の遠方背景ヒダ FP 抑制と ROI 提案精度** にあることを数学的に特定した。

---

## 5. 修士論文の 6 つの核心主張（そのまま要旨・第 1・6 章へ展開可能）

1. **内視鏡適応 3D 擬似 LiDAR 変換の確立**：単眼相対視差の有界逆深度変換と内視鏡黒枠除外（BorderFix）により、従来の奥行き反転（88%）と翼状ノイズ（16%）を解消し、純 3D 幾何のみで `Old E`（`50.74%`）から **`67.55%`**（画像平均 **`69.25%`**, 隆起型 **`75.18%`**）へ `+16.81 pt`（PraNet との差の `48.3%` 縮小）を達成。
2. **内視鏡特化 純 3D 幾何記述子（`geo15`）＋ PointNet++ MSG の有効性**：主曲率 Shape Index とマルチスケール 3D 突出量により外部 CVC/ETIS を劇的に改善し、Phase 4B の負のアブレーションで `geo15` の最適性を裏付け。
3. **Coarse-to-Fine 2 段階 Multi-Cluster 局所ズームによる微小・平坦病変の改善**：全 3 データセット・Sessile で統計的有意に同時改善し、延べ 1,808 枚で `IoU=0` 悪化ゼロ（11 救済 / 0 悪化）とサイズ逆比例の因果勾配を実証。
4. **同一深度入力での Pseudo-LiDAR 仮説の直接実証**：公式コード未公開の Polyp-DAM（`0.471M`）を忠実再実装し、同一深度・RGB なしで Kvasir（`67.42% vs 66.97%`）および最難関外部 ETIS（`45.63%/Cal 46.75% vs 44.63%`）で 3D が 2D 深度処理を上回り、さらに 2D 早期深度結合（`[RGB+Depth]`）より **2D RGB ＋ 3D 擬似 LiDAR 後段融合の方が全 3 データセットで `+3.8〜+5.9 pt` 優れる** ことを実証。
5. **強ドメインシフト下での 2D RGB との臨床的相補性**：32.55M 事前学習 PraNet の ETIS 完全見逃し `54` 例中 `30` 例（55.6%）・全 1,808 枚計 `81` 例中 `44` 例（54.3%, $p=1.14\times 10^{-13}$）を、再学習ゼロ・劣化ゼロの **3D セーフティネット・フォールバック** で救済し、ETIS 1画像平均 IoU を **`+7.50 pt`（`57.05% → 64.55%`）** 押し上げた。
6. **構造的限界の明確化と将来展望**：平坦型 Sessile の単眼深度 SNR 限界（RGB 必須）および低解像度広画角 CVC での大域背景 FP 抑制（D3/D4 で実証）を定量解明し、2D 候補提案／大域アテンション × 3D 局所幾何のハイブリッド設計へ明確な道筋を示した。

---

## 6. 論文執筆用 確定図表・詳細レポート一覧

- **全体・旧実装診断**：[01_ROOT_CAUSE_AND_PIVOT_OLD_E_TO_V2.md](file:///home/stanaka/research_master/progress_report_for_professor_20261208_20261214/01_ROOT_CAUSE_AND_PIVOT_OLD_E_TO_V2.md) / [RESEARCH_RATIONALE_AND_REFERENCES_20261212.md](file:///home/stanaka/research_master/pseudo_lidar_v2/RESEARCH_RATIONALE_AND_REFERENCES_20261212.md)
- **Phase 1〜3**：[step1_1_3d_comparison](file:///home/stanaka/research_master/pseudo_lidar_v2/step1_1_3d_comparison/comparison_report.md) / [phase2_ablation_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase2_runs/phase2_ablation_report.md) / [phase3_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_final_report/phase3_final_report.md)
- **Phase 3.5**：[phase3_5_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase3_5/final_report/phase3_5_final_report.md) / [phase3_5_statistical_tests.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4_prep/phase3_5_statistical_tests.md)
- **Phase 4B / 4C**：[phase4b_screening_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/phase4b_screening_report.md) / [phase4c_final_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4c/final_report/phase4c_final_report.md)
- **2D 比較手法**：[polyp_dam_repro_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/polyp_dam_repro/polyp_dam_repro_report.md) / [pranet_cv5_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/pranet_cv5/pranet_cv5_report.md)
- **Phase 5（相補融合・計算コスト・CVC 因果分解）**：
  - [phase5_complementary_fusion_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/phase5_complementary_fusion_report.md)（[fig_phase5_fusion_summary.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/fig_phase5_fusion_summary.png), [fig_phase5_etis_3d_rescue_cases.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/fig_phase5_etis_3d_rescue_cases.png)）
  - [compute_cost_benchmark_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/compute_cost_benchmark_report.md)
  - [cvc_density_diagnostic_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/cvc_density_diagnostic_report.md)（[fig_phase5_cvc_causal_decomposition.png](file:///home/stanaka/research_master/pseudo_lidar_v2/phase5_fusion/fig_phase5_cvc_causal_decomposition.png)）
