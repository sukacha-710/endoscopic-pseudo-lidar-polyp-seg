# 研究判断の論理的根拠・関連文献・内部ソース一覧（Phase 1〜3 および追加実験候補）

- **作成日**: 2026-12-12
- **目的**: 論文執筆（Related Work / Method / Experiments / Discussion）において、「なぜその設計・実験を行ったのか」を **先行研究（外部文献）** と **本研究の実測診断（内部ソース）** の両面から論理的に説明できるように整理した根拠集。

---

## 第 1 部：これまでの Phase 1〜3 を実施した論理的根拠とソース

### 0. 研究全体の枠組みと「法線付き E」を妥当な基準ベースラインに据えた根拠

| 項目 | 外部文献（先行研究） | 内部ソース（本研究の実測・コード） | 論理的な位置づけ |
|---|---|---|---|
| **擬似LiDAR点群学習の枠組み** | **Wang et al. (CVPR 2019)**：単眼推定深度を 3D 点群へ逆投影して 3D 認識器に入力する Pseudo-LiDAR を提案し、2D 画像表現と 3D 点群表現のギャップを橋渡しした。 | `program/2D_method/polyp_DAM/Depth-Anything/pseudo_lidar_pointnetpp_pipeline.py` | 自動運転由来の擬似LiDAR枠組み（画像→深度→点群→PointNet++）を医療内視鏡へ転用する本研究の出発点。 |
| **点群認識器と法線入力 E の妥当性** | **Qi et al. (NeurIPS 2017, PointNet++)**：階層的な Set Abstraction / Feature Propagation により局所幾何構造を学習。3D セグメンテーションでは座標に加えて表面法線等の点属性を入力可能。 | `log_experiment/pointnetpp_research_full_report_20261118.md`（A: 38.12% vs E: 42.58%） | 旧実験 A（`[XYZ, zeros, XYZ]`）は入力スロットをゼロ埋めした不完全な条件だったため、「意図的に弱いベースラインとの比較」という査読批判を防ぎ、表面法線を備えた **E** を「単純転用の妥当な基準」に設定した。 |

---

### 1. Phase 1：基盤高速化・物理変換の正常化・内視鏡黒枠除外の根拠

#### (1) `batch_size=1 → 8` への適正化
- **外部文献（理論的根拠）**:
  - **Wu & He (ECCV 2018, Group Normalization)**：Batch Normalization（BN）はミニバッチ次元で平均・分散を推定するため、`batch_size=1` や `2` の極小バッチでは統計量推定誤差が急増し、学習の不安定化と精度劣化を引き起こすことが理論・実験の両面で実証されている。
- **内部ソース（実測根拠）**:
  - `Pointnet_Pointnet2_pytorch/log/sem_seg/kvasir_pointnet2_semseg_200epochs/source/models/pointnet2_utils.py`：PointNet++ 内部の全 MLP 層が `BatchNorm2d` / `BatchNorm1d` を使用しており、かつ FPS（Farthest Point Sampling）が Python ループで実装されている。
  - `log_experiment/pointnetpp_research_full_report_20261118.md`：`batch_size=2` の初回 100 ep モデル（46.52%）が、`batch_size=1` の後続実験 A〜L（37.4〜43.7%）をすべて上回っていた逆転現象。
  - `pseudo_lidar_v2/step1_1_benchmark/benchmark_report.md`：`batch_size=1 → 8` で 1 step 所要時間がほぼ不変（0.355s → 0.374s）であり、**7.60 倍の高速化**と BN 安定化（Old E が 42.58% → 53.57%）を実測確認。
- **論文での主張**: 「`batch_size=1` による BN 破綻という交絡因子を排除するため、ベースライン（Old E）にも新手法にも平等に `batch_size=8` を適用し、フェアな比較土台を確立した」。

#### (2) 視差（Disparity）→ 距離（Depth）の逆数変換と正方形画素・広角 FOV
- **外部文献（理論的根拠）**:
  - **Wang et al. (CVPR 2019, Pseudo-LiDAR)**：ピンホールカメラ逆投影 $X=(u-c_x)Z/f_x, \; Y=(v-c_y)Z/f_y$ は、**距離 $Z$（カメラから遠いほど大きい値）**とカメラ内部パラメータを前提とする。
  - **Ranftl et al. (IEEE TPAMI 2022, MiDaS)** および **Yang et al. (CVPR 2024, Depth Anything)**：これらの単眼相対深度推定モデルは、カメラごとのスケール差を吸収するため **affine-invariant inverse depth（視差空間：近い物体ほど値が大きく、無限遠が 0）** を出力する仕様である。
  - **内視鏡光学の既知仕様（臨床・医用画像文献）**：大腸内視鏡はヒダ裏の死角を減らすため **広角視野（対角 FOV 120°〜170°）** を持ち、撮像素子の画素は正方形（$f_x = f_y$）が標準である。
- **内部ソース（実測根拠）**:
  - `program/2D_method/polyp_DAM/Depth-Anything/pseudo_lidar_pointnetpp_pipeline.py`（L44-L54）：Depth Anything の出力（視差）を逆数変換せずそのまま $Z$ に代入し、さらに縦横別計算の狭角 `fov_x=60°, fov_y=60°` を使っていたため、Kvasir のアスペクト比ばらつき（`W/H = 0.68〜1.79`）により $f_x \neq f_y$ の歪みが発生していた。
  - `pseudo_lidar_v2/step1_1_3d_comparison/comparison_report.md`：Kvasir 検証 200 画像の定量診断により、旧変換では **88.0% の画像でポリープが背景より奥（Z 大）に裏返っていた**ことを実証。有界逆数変換により **87〜88% で正しく手前（Z 小）**へ修正された。

#### (3) 内視鏡特有の「黒枠マスク翼状ノイズ」の発見と除外（Border Mask Fix）
- **外部文献（ドメイン知見）**:
  - 内視鏡画像解析の標準前処理（**Bernal et al. 2015** や内視鏡 CAD 前処理文献全般）では、レンズ鏡筒に由来する四隅の黒枠や機器注釈の黒箱は非撮像領域（無効領域）であり、特徴抽出や検出の前にマスク除去することが推奨される。
  - **Yang et al. (CVPR 2024, Depth Anything)** では空などの極小視差領域が 0 付近に張り付く性質があり、これを逆数変換すると $1/d \to \infty$ の極端な遠方外れ値になる。
- **内部ソース（実測根拠）**:
  - `pseudo_lidar_v2/step1_1_3d_comparison/comparison_report.md` および `visualizations/black_border_fix_preview.png`：Kvasir 検証 200 画像で黒枠領域は平均 **16.04%**（ポリープ重複はわずか **0.16%**）。黒枠未除外のまま逆数変換すると黒枠画素が遠方へ巨大な翼状に飛び出し、単位球正規化でポリープ本体が極度に圧縮され、PointNet++ 初段（`r=0.1`）に 355〜488 点が押し込められて同クラス率が 27〜32% まで低下した。Border Mask Fix により `r=0.1` 平均 29.4 点（`nsample=32` に適合）・同クラス率 83.2% を回復した。
  - `pseudo_lidar_v2/step1_2_runs/step1_2_comparison_report.md`：統一 `bs=8` 比較で `R=2.5, FOV=90°` が Best 54.77%・画像平均 53.79%・完全見逃し最小（10件）となり、かつ `FOV=120°`（54.70%）との感度分析も確認した上で新基準 $E_{\text{new}}$ に採用。

---

### 2. Phase 2：内視鏡適応アブレーション（幾何特徴・点抽出・学習法）の根拠

#### (1) Phase 2-1：対数正規化マルチスケール法線変化量＋符号付き平均曲率（12ch）
- **外部文献（理論的根拠）**:
  - **Koenderink & van Doorn (IVC 1992)** および **Yoshida & Näppi (IEEE TMI 2001)**：大腸粘膜面におけるポリープは周囲に対して「凸隆起（positive curvature）」を示す一方、粘膜溝や壁のくぼみは「凹（negative curvature）」を示すため、**凹凸の符号を持つ局所曲率**が病変識別の核心的幾何特徴である。
  - **Qi et al. (NeurIPS 2017)**：疎な 1,024 点へのダウンサンプリング後は高周波な局所曲面形状が失われるため、密な表面上で事前計算した微分幾何量を点属性として付与することが有効。
- **内部ソース（実測根拠）**:
  - `log_experiment/pointnetpp_l_curvature_20261209.md`：旧実験 L で法線変化量 1ch を追加すると E より改善（+1.10pt）したものの、値分布が **中央値 `0.000158`・99%点 `0.0387`・最大 `0.753`** と極端な右裾偏りを持ち、座標 `[-1, 1]` に比べて 3 桁以上小さく、さらに凹凸の符号を区別していなかった。
  - これを受け、`log1p` 対数正規化（train-only `q99` スケーリング）＋マルチスケール（3×3, 9×9/17×17）＋カメラ向き法線による符号付き曲率（12ch）を設計し、単独で **+2.46pt（54.77% → 57.23%）** を実証。

#### (2) Phase 2-2：毎 epoch 一様再抽出・空間均一 2D 格子抽出・推論時空間マルチサンプリング TTA
- **外部文献（理論的根拠）**:
  - **Qi et al. (NeurIPS 2017, PointNet++)**：固定半径 Ball Query は**訓練時と評価時の点密度分布の不一致（density shift）**に極めて脆弱であることが明示されている。
  - **Wang et al. (Neurocomputing 2019)** および **Isensee et al. (Nature Methods 2021, nnU-Net)**：医用画像セグメンテーションでは推論時の複数摂動アンサンブル（Test-Time Augmentation, TTA）が予測分散と境界誤差を低減し、汎化性能を一貫して向上させる。
- **内部ソース（実測根拠）**:
  - `log_experiment/pointnetpp_j_fixed_balanced_20261207.md` / `pointnetpp_k_boundary_20261209.md`：訓練時のみ病変や境界を重点抽出すると、① 二重のクラス重み付け、② 訓練時と一様検証時の局所点密度シフトが起き、E（42.58%）から J（37.10%）・K（35.90%）へ大きく悪化した。
  - `log_experiment/2_2cvc_failure_analysis_report.txt`：正解サンプル点数が少ない小病変ほど IoU=0 の完全見逃しが増える傾向が確認された。
  - この 2 つの知見から、「**訓練/推論の点密度分布を崩さずに**疎サンプリングの情報損失を補う」3 手法（毎 epoch 一様再抽出・空間均一 2D 格子抽出・推論時空間マルチサンプリング $K=5$＋kNN 統合）を設計し、全手法で単独改善（完全見逃し 10件 → 2〜5件、TTA で +1.9〜2.3pt）を実証。

#### (3) Phase 2-3：Cosine LR・CE + Soft Dice Loss・内視鏡 3D 点群データ拡張
- **外部文献（理論的根拠）**:
  - **Loshchilov & Hutter (ICLR 2017, SGDR)**：Cosine Annealing LR は学習後半の振動を抑え、平坦な最適解へ安定収束させる。
  - **Milletari et al. (3DV 2016, V-Net)** および **Isensee et al. (Nature Methods 2021, nnU-Net)**：クラス不均衡の強い医用セグメンテーションでは、領域重なり指標（IoU/Dice）を直接最適化する **Soft Dice Loss** と、初期勾配が安定な **Cross-Entropy Loss** の複合損失（CE + Dice）が最も堅牢な標準設計である。
  - **Qi et al. (NeurIPS 2017)**：点群学習は学習サンプル数が少ないと絶対座標・向きに過学習しやすいため、座標と法線に整合した 3D 幾何変換拡張が不可欠。大腸内視鏡は管腔内で光軸（Z 軸）回りに任意回転するため、**Z 軸 360° 回転＋X/Y 反転＋微小スケール・ジッタ**は物理的に完全に妥当な不変性である。
- **内部ソース（実測根拠）**:
  - `pseudo_lidar_v2/step1_2_runs/step1_2_learning_curves.png`：Phase 1 の定数 LR (`0.001`) + Weighted NLL では Epoch 20 以降 `val_loss` が上昇（過学習）し、`val IoU` が毎 epoch ±3〜5% 振動していた。
  - これらを導入した `2-3b` では過学習が完全解消し（`tr_loss=0.305` vs `val_loss=0.321`）、Final = Best = **61.19%** を達成。

---

### 3. Phase 3：リークゼロ 5-fold CV ＋ CVC-ClinicDB 外部評価 ＋ PraNet 対比の根拠

- **外部文献（評価設計の根拠）**:
  - **Maier-Hein et al. (Nature Methods 2024, *Metrics Reloaded*)**：医用画像 AI の検証では、① データリークの完全排除（重複・類似画像の同一グループ化、正規化定数やクラス重みの train-only 算出）、② 全点合算指標（pooled IoU）と画像単位指標（per-image mean IoU・失敗率）の併記、③ 独立した外部ドメインデータセットでの汎化検証が不可欠と勧告されている。
  - **Jha et al. (MMM 2020, Kvasir-SEG)**・**Bernal et al. (CMIG 2015, CVC-ClinicDB)**・**Fan et al. (MICCAI 2020, PraNet)**：ポリープセグメンテーション分野の標準ベンチマークおよび代表的 2D ベースライン。
- **内部ソース**:
  - `log_experiment/pointnetpp_cv_preflight_20261118/preflight_report.md`：Kvasir-SEG 内の近似重複画像ペアを事前検出し、リーク防止済みの層化 5-fold split（`cv_folds_candidate.csv`）を構築済み。
  - `log_experiment/2_3_1kvasir_common_pixel_comparison_report.txt`：PraNet と PointNet++ を同一 204,800 画素上で比較する共通評価プロトコルを確立済み。

---

## 第 2 部：追加実験候補（Phase 3.5）の妥当性と文献根拠

ここからは、Phase 3 完了後に余剰期間で検討する各追加候補について、**「なぜそれを試すことが学術的・論理的に妥当か」**を文献と現行コードの根拠に基づいて整理する。

### 候補 1：主曲率に基づく Shape Index・Curvedness の追加（新 3D 特徴）
- **文献根拠**:
  - **Koenderink & van Doorn (IVC 1992)**：主曲率 $(\kappa_1, \kappa_2)$ から局所表面の「形状タイプ（Shape Index $S \in [-1, 1]$）」と「曲がりの強さ（Curvedness $C$）」をスケール独立に分離する理論を確立。
  - **Yoshida & Näppi (IEEE TMI 2001)**：3D 大腸ポリープ CAD の古典的名論文。大腸内壁では **ポリープ（球冠・ドーム型：$S \approx +1$）** と **正常な腸管ヒダ（円筒・尾根型：$S \approx +0.5$）** がどちらも正の平均曲率を持つため、Shape Index と Curvedness の併用こそが偽陽性（FP）削減の鍵であることを実証。
- **本研究における妥当性**:
  - Phase 2 の `Proposed 12ch` はすでに **Recall 82.9%** に達している一方、**Precision は 70.7%** であり、今後の最大の伸びしろは「腸管ヒダ等の背景構造への誤検出（FP）削減」にある。
  - 現行の `signed_curv` は平均曲率 $H = (\kappa_1+\kappa_2)/2$ 相当の 1 変数のみであり、ドームとヒダを原理的に分離できない。したがって Shape Index + Curvedness の導入は、**誤差要因（FP）と先行医用 3D 理論が 1 対 1 で噛み合う最も筋の通った拡張**である。

### 候補 2：マルチスケール 3D 局所突出量（Relative Elevation）および PCA 固有値特徴
- **文献根拠**:
  - **Weinmann et al. (ISPRS J. Photogramm. Remote Sens. 2015)**：3D 点群セマンティックセグメンテーションにおいて、単一スケールの局所特徴ではなく、対象構造のサイズに応じた近傍スケール選択および局所共分散行列の固有値特徴（Planarity・Sphericity・Linearity・Surface Variation）が識別性能を大きく左右することを体系的に実証。
- **本研究における妥当性**:
  - 現行 12ch 特徴の最大近傍半径は 8px であり、画像幅 500〜1000px クラスにおける中〜大型ポリープ（直径 100〜300px）の内部頂上付近では局所曲率が平坦に見えてしまう。中〜大スケール（短辺の 5〜30%）の平滑化曲面からの相対突出量 $Z_{\text{smooth}} - Z$ は、このスケール限界を直接補完する。

### 候補 3：PointNet++ 最終デコード層 `fp1` への入力スキップ接続の復活
- **文献根拠**:
  - **Qi et al. (NeurIPS 2017, PointNet++)**：原論文の Feature Propagation モジュールは、U-Net と同様に上位層からの距離重み補間特徴と、同解像度エンコーダ層からの **skip link** を結合することで微細な点単位境界を復元する設計になっている。
- **現行コード上の直接根拠**:
  - `Pointnet_Pointnet2_pytorch/modality_ablation/models/pointnet2_sem_seg_modalities.py`（L137）では、`l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)` と **`points1=None` が渡されており、入力層の 12ch 特徴（法線・曲率）のスキップ接続が欠落している**。
  - これは元リポジトリの S3DIS 実装に由来する仕様だが、密な深度からせっかく計算した高精細幾何特徴を最終分類直前で捨てている状態であり、原論文の skip link 設計へ忠実に戻す妥当性が極めて高い。

### 候補 4：PointNet++ MSG（Multi-Scale Grouping）＋ Random Input Dropout
- **文献根拠**:
  - **Qi et al. (NeurIPS 2017, PointNet++)**：単一半径の SSG は点密度のばらつきや物体サイズ差に弱く、原論文自身が本命モデルとして **MSG（複数半径の同時集約）＋訓練時 Random Input Dropout** を提案・実証している。
- **本研究における妥当性**:
  - 内視鏡の擬似LiDAR点群では、カメラに近い手前領域と奥の腸管壁で 3D 点密度が大きく異なり（透視投影の幾何的必然）、かつポリープ面積も画像全体の 1% 未満〜50% 超まで大きく変動する。MSG はまさにこの「透視投影由来の非一様密度＋多サイズ病変」に対する PointNet++ 枠組み内の正統解である。

### 候補 5：Per-Image Soft Dice / Tversky Loss および 推論しきい値校正
- **文献根拠**:
  - **Salehi et al. (MLMI 2017, Tversky Loss)**：クラス不均衡な 3D 医用セグメンテーションにおいて、FP と FN のペナルティ比（$\alpha, \beta$）を制御することで Precision/Recall トレードオフを最適化できることを示した。
  - **Isensee et al. (Nature Methods 2021, nnU-Net)**：医用セグメンテーションではバッチ全体のクラス比と画像単位の病変サイズ差が損失勾配に大きく影響する（Batch Dice vs Sample/Per-Image Dice の議論）。
  - **Lipton et al. (ECML/PKDD 2014)** および **Maier-Hein et al. (Nature Methods 2024)**：不均衡データや重み付き Cross-Entropy 学習下では出力確率が事前分布から歪むため、既定のしきい値 `0.5`（`argmax`）は IoU / F1 最大化に対して理論的に非最適であり、検証データ上でのしきい値校正が必要であることが数学的に示されている。
- **本研究における妥当性**:
  - 現行 [train_phase2_ablation.py](file:///home/stanaka/research_master/pseudo_lidar_v2/train_phase2_ablation.py) は NLL で病変重み約 4.4 倍を掛けたまま `argmax`（`0.5` 固定）で判定しており、Recall 82.9% に対し Precision 70.7% の過検出バイアスが実測されている。また Soft Dice もバッチ合算（L167-172）のため小病変の寄与が埋もれやすい。この 2 点の修正は理論・実測ともに完全に整合する。

### 候補 6：学習エポック延長（150〜200 ep）＋ EMA、確率的 2D 格子再抽出、3D 拡張拡充、回転/反転込み TTA
- **文献根拠**:
  - **Qi et al. (NeurIPS 2017)**：点群認識では 200〜250 epoch 程度の学習と、物理的に妥当な 3D 剛体回転・スケール・摂動拡張が標準。
  - **Wang et al. (Neurocomputing 2019)**：医用セグメンテーションの TTA において、訓練時と同等の幾何変換（回転・反転等）を推論時にも統合することで境界精度と頑健性が一貫して向上する。
- **本研究における妥当性**:
  - Phase 2 の学習ログで `Proposed 12ch` は Ep 97、`2-3b` は Ep 100 で Best を更新して打ち切られており未収束の兆候が明確。また Phase 2-2b（2D 格子抽出: 56.80%）が 2-2a（一様ランダム再抽出: 56.22%）を上回った事実から、両者を統合した「確率的 2D 格子再抽出」への発展は自然な帰結である。

### 候補 7：（余裕があれば）深度推定モデルの差し替え比較（Depth Anything V2 / EndoDAC）
- **文献根拠**:
  - **Yang et al. (NeurIPS 2024, Depth Anything V2)**：合成教師データ＋大規模擬似ラベルにより、V1 より微細構造（輪郭・凹凸）の深度精度を大幅に向上。
  - **Cui et al. (MICCAI 2024, EndoDAC)**：Depth Anything を内視鏡ドメインへ LoRA 適応＋カメラ内部パラメータ自己教師あり推定する内視鏡特化モデル。
- **本研究における妥当性**:
  - 論文の Discussion において「点群認識性能の上限が、フロントエンドの単眼深度推定モデルの精度によってどの程度規定されるか」を検証する比較実験として高い学術的価値を持つ。

---

## 第 3 部：検証済み参考文献一覧（論文 References 作成用）

1. **Wang, Y., Chao, W.-L., Garg, D., Hariharan, B., Campbell, M., & Weinberger, K. Q.** (2019). Pseudo-LiDAR from Visual Depth Estimation: Bridging the Gap in 3D Object Detection for Autonomous Driving. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 8445–8453.
2. **Qi, C. R., Yi, L., Su, H., & Guibas, L. J.** (2017). PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
3. **Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., & Zhao, H.** (2024). Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 10371–10381.
4. **Ranftl, R., Lasinger, K., Hafner, D., Schindler, K., & Koltun, V.** (2022). Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 44(3), 1623–1637.
5. **Wu, Y., & He, K.** (2018). Group Normalization. *Proceedings of the European Conference on Computer Vision (ECCV)*, pp. 3–19.
6. **Koenderink, J. J., & van Doorn, A. J.** (1992). Surface shape and curvature scales. *Image and Vision Computing*, 10(8), 557–564.
7. **Yoshida, H., & Näppi, J.** (2001). Three-dimensional computer-aided diagnosis scheme for detection of colonic polyps. *IEEE Transactions on Medical Imaging*, 20(12), 1261–1274.
8. **Weinmann, M., Jutzi, B., Hinz, S., & Mallet, C.** (2015). Semantic point cloud interpretation based on optimal neighborhoods, relevant features and efficient classifiers. *ISPRS Journal of Photogrammetry and Remote Sensing*, 105, 286–304. DOI: `10.1016/j.isprsjprs.2015.01.016`.
9. **Milletari, F., Navab, N., & Ahmadi, S.-A.** (2016). V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. *Fourth International Conference on 3D Vision (3DV)*, pp. 565–571.
10. **Salehi, S. S. M., Erdoğmuş, D., & Gholipour, A.** (2017). Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks. *International Workshop on Machine Learning in Medical Imaging (MLMI)*, pp. 379–387.
11. **Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H.** (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18(2), 203–211.
12. **Loshchilov, I., & Hutter, F.** (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *International Conference on Learning Representations (ICLR)*.
13. **Wang, G., Li, W., Aertsen, M., Deprest, J., Ourselin, S., & Vercauteren, T.** (2019). Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation with convolutional neural networks. *Neurocomputing*, 338, 34–45.
14. **Lipton, Z. C., Elkan, C., & Naryanaswamy, B.** (2014). Optimal Thresholding of Classifiers to Maximize F1 Measure. *Joint European Conference on Machine Learning and Knowledge Discovery in Databases (ECML PKDD)*, pp. 225–239.
15. **Maier-Hein, L., Reinke, A., Godau, P., et al.** (2024). Metrics reloaded: recommendations for image analysis validation. *Nature Methods*, 21(2), 195–212.
16. **Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., & Johansen, H. D.** (2020). Kvasir-SEG: A Segmented Polyp Dataset. *International Conference on Multimedia Modeling (MMM)*, pp. 451–462.
17. **Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., & Vilariño, F.** (2015). WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians. *Computerized Medical Imaging and Graphics*, 43, 99–111.
18. **Fan, D.-P., Ji, G.-P., Zhou, T., Chen, G., Fu, H., Shen, J., & Shao, L.** (2020). PraNet: Parallel Reverse Attention Network for Polyp Segmentation. *Medical Image Computing and Computer Assisted Intervention (MICCAI)*, pp. 263–273.
19. *(追加比較候補)* **Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H.** (2024). Depth Anything V2. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.
20. *(追加比較候補)* **Cui, B., Islam, M., Bai, L., Wang, A., & Ren, H.** (2024). EndoDAC: Efficient Adapting Foundation Model for Self-Supervised Depth Estimation from Any Endoscopic Camera. *Medical Image Computing and Computer Assisted Intervention (MICCAI)*.
