# Phase 4B スクリーニング完了レポート：Pseudo-LiDAR Domain Randomization ＆ `geo16` 検証・昇格ゲート判定

**作成日**: 2026-12-14  
**保存先**: `/home/stanaka/research_master/pseudo_lidar_v2/phase4b/phase4b_screening_report.md`  
**検証条件**: Kvasir 固定 800/200 split（`seed=0`, 180 ep, PointNet++ MSG + `fp1` skip + Per-Image Soft Dice + Jittered Grid + 3D Aug v2 + EMA）で 4 条件（`e1`〜`e4`）を学習し、**Kvasir Val (200)・外部 CVC-ClinicDB (612)・外部 ETIS-LaribPolypDB (196)** の 3 ベンチマークで `d1`（`Proposed v2` 基準）と完全同一条件（EMA, `th=0.50`）で比較。

---

## 1. 全 5 条件スクリーニング比較表（単一モデル EMA・180 ep・`th=0.50`）

| モデル | 特徴量 | Domain Randomization (DR) | Kvasir K1 | Kvasir Dih8 | Kvasir 画像平均 | 外部 CVC K1 / Dih8 | 外部 ETIS K1 / Dih8 | 3 データセット平均 (Dih8) | ゲート判定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`d1` (`Proposed v2`)［基準］** | `geo15` | なし | **66.43%** *(Final 66.55%)* | 66.20% *(Final 66.42%)* | 67.11% *(Final 67.61%)* | **45.10% / 45.70%** | 38.04% / 39.58% | **50.49%** | **基準維持（最優秀）** |
| `e1` (`v2 + 強 DR`) | `geo15` | FOV `70–130°`, Z `0.75–1.35`, `p=0.75` | 65.50% | 66.26% *(+0.06)* | **67.86%** | 44.06% / 44.61% *(−1.09)* | 36.97% / 37.44% *(−2.14)* | 49.44% *(−1.05)* | **不採用** |
| `e4` (`v2 + 穏健 DR`) | `geo15` | FOV `80–105°`, Z `0.85–1.18`, `p=0.50` | 65.16% | 65.80% *(−0.40)* | 66.73% | 41.76% / 42.24% *(−3.46)* | 36.60% / 38.12% *(−1.46)* | 48.72% *(−1.77)* | **不採用** |
| `e2` (`v2 + geo16 + 強 DR`) | `geo16` | FOV `70–130°`, Z `0.75–1.35`, `p=0.75` | 66.33% | 66.07% *(−0.13)* | **67.86%** | 40.27% / 40.82% *(−4.88)* | **39.99% / 40.58%** *(+1.00)* | 49.16% *(−1.33)* | **不採用** |
| `e3` (`v2 + geo16`, DR なし) | `geo16` | なし | 65.83% | **66.99%** *(+0.79)* | 67.15% | 40.04% / 41.33% *(−4.37)* | 39.03% / 39.06% *(−0.52)* | 49.13% *(−1.36)* | **不採用** |

- 昇格基準（`RESEARCH_SCHEDULE_V3_POST_P35_20261214.md`）：外部 CVC/ETIS **+1.5 pt 以上** または Kvasir **+0.8 pt 以上**（かつ外部劣化なし）を満たした構成のみ 5-fold CV へ昇格。
- **判定**：4 条件すべて昇格基準未達。**5-fold CV への昇格は行わず、`Proposed v2`（`geo15` + MSG + `fp1` + Jittered Grid + 3D Aug v2 + 180 ep + EMA）を正式ベースラインとして維持し、ただちに Phase 4C（Coarse-to-Fine 2 段階ズーム点群リサンプリング）へ移行する。**

---

## 2. 論文の考察（Discussion / Ablation）に直結する 2 つの重要な科学的知見

1. **超広域特徴（`elev_s45`）のドメイン過適合トレードオフ（`geo15` vs `geo16`）**：
   - 学習ドメイン（Kvasir）単体では `elev_s45` が $d = +0.997$ と高い分離度を示し、`e3`（`geo16`・DR なし）は Kvasir Dihedral K=8 で **`66.99%`**（`d1` 比 `+0.79 pt`）に到達した。
   - しかし外部 CVC-ClinicDB では DR の有無を問わず **`−4.37 〜 −4.88 pt` 大きく低下**した（`45.70% → 41.33% / 40.82%`）。$\sigma = 45\%$ の超広域平滑化は画像ほぼ全体の管腔形状・黒枠比率（CVC 21.3% vs Kvasir 16.0%）に強く依存するため、ドメイン固有バイアスを拾いやすい。
   - この負の結果により、**`geo15`（最大スケール 30%＋Shape Index＋視線入射角）が「ドメイン内精度と外部汎化の最適バランス点」であること**が実証的に裏付けられた。

2. **事前計算曲率に対する後付け異方 FOV 歪み（DR）の幾何不整合**：
   - 強 DR（`e1`）・穏健 DR（`e4`）ともに CVC・ETIS の双方で `d1` を下回った。
   - 点群の `(X, Y)` を `k_fov` で異方伸縮させると 3D 表面の主曲率・Shape Index も本来変化するが、密深度マップ上で事前計算済みの `shape_index`・`curvedness` は不変のまま残るため、**座標/法線と曲率特徴量の間に微分幾何学的な不整合**が生じる。既存の 3D Aug v2（剛体回転・軽度 Z 比摂動・Random Input Dropout）が幾何整合性と汎化の最適点であったことが確認された。

---

## 3. 生成ファイル一覧（[phase4b](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b) 配下）
- `datasets/kvasir_geo16_fixed_split.npz`, `datasets/cvc_raw16_test.npz`, `datasets/etis_raw16_test.npz`, [geo16_manifest.json](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/datasets/geo16_manifest.json)
- `runs/{e1_v2_dr_180ep, e2_v2_dr_geo16_180ep, e3_v2_geo16_nodr_180ep, e4_v2_mild_dr_180ep}/summary.json`
- [build_geo16_dataset.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/build_geo16_dataset.py) / [train_phase4b.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/train_phase4b.py) / [run_phase4b_cv.py](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/run_phase4b_cv.py)
- [phase4b_screening_report.md](file:///home/stanaka/research_master/pseudo_lidar_v2/phase4b/phase4b_screening_report.md)（本レポート）
