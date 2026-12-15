# Step 1-2: 統一条件（batch_size=8, 100 epochs）3条件ベースライン比較結果

共通設定: Kvasir-SEG 固定 split（train 800 / val 200）、1,024 点、9ch `[XYZ, normals, XYZ]`、PointNet++、Adam (lr=0.001, wd=0.0001)、batch_size=8、seed=0、100 epochs、resume なし、train-only weighted NLL。

※参考（旧 batch_size=1 の E）：Best ep 71 = **42.58%**、Final ep 100 = **40.53%**（所要約 16 時間）

## 1. Best Checkpoint 比較（学習時記録 / 独立再評価 seed 0）

| 条件 | Best ep | Polyp IoU (学習時) | Polyp IoU (再評価) | Precision | Recall | mIoU | 画像平均 IoU | IoU=0 件数 | 所要時間 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Old E (raw disp, FOV60, bs=8) | 89 | **53.57%** | 53.06% | 68.10% | 71.51% | 71.24% | 52.02% | 10/200 | 120.2分 |
| New+BorderFix (R=3.0, FOV120, bs=8) | 90 | **54.70%** | 54.40% | 67.87% | 73.82% | 70.86% | 53.11% | 15/200 | 114.6分 |
| New+BorderFix (R=2.5, FOV90, bs=8) | 86 | **54.77%** | 54.51% | 71.55% | 70.02% | 71.29% | 53.79% | 10/200 | 92.2分 |

## 2. Final Checkpoint (Epoch 100) 比較

| 条件 | Final Polyp IoU (学習時) | Final Polyp IoU (再評価) | Precision | Recall | mIoU | 画像平均 IoU | Best との差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old E (raw disp, FOV60, bs=8) | **51.58%** | 51.47% | 60.67% | 77.49% | 69.21% | 50.47% | -1.99 pt |
| New+BorderFix (R=3.0, FOV120, bs=8) | **53.69%** | 53.20% | 63.51% | 77.63% | 69.67% | 52.30% | -1.02 pt |
| New+BorderFix (R=2.5, FOV90, bs=8) | **53.05%** | 53.43% | 64.34% | 75.15% | 69.44% | 52.93% | -1.72 pt |

## 3. 学習曲線

![Step 1-2 Learning Curves](./step1_2_learning_curves.png)
