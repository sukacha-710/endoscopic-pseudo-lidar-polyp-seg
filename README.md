# Endoscopic Polyp Segmentation via Depth-Derived Pseudo-LiDAR Point Clouds

Official reproducibility repository for the Master's Thesis:
**"Lesion Recognition in Endoscopic Images Using Pseudo-LiDAR Point Clouds Based on Depth Information"**
*(Experiment Freeze: 2026-12-15)*

## Overview & Fixed Pipeline

```
Endoscopic RGB Image
  -> Monocular Depth Estimation (Depth Anything V1 ViT-L/14, frozen)
  -> Endoscope-Adapted Pseudo-LiDAR 3D Point Cloud (Bounded Inverse Depth R=2.5, FOV=90 deg, BorderFix)
  -> Pure-3D Geometric Descriptors (geo15: Shape Index, Curvedness, Multi-Scale 3D Elevation, Normals; ZERO RGB)
  -> PointNet++ MSG + fp1 skip (Stage 1 Global Coarse Search)
  -> Stage 2 Multi-Cluster Tight-ROI Local-Zoom Refiner (4x-13x higher local 3D point density)
```

All experiments enforce a **strict zero-leakage protocol**:
- **Kvasir-SEG (N=1,000)**: Near-duplicate grouped, lesion-area stratified 5-fold CV (`splits/cv_folds_candidate.csv`), final-epoch evaluation only, train-only normalization (`q99`) and class weights, Nested OOF calibration.
- **External Zero-Shot Benchmarks**: CVC-ClinicDB (N=612) and ETIS-LaribPolypDB (N=196, 0/196 overlap verified by SHA-256).
- **Morphological Stratification**: `sessile-main-Kvasir-SEG` (196 images, verified 100% Kvasir subset) evaluated strictly via 5-fold OOF (`Non-Sessile n=804` vs `Sessile n=196`).
- **2D Baselines on Identical Split**: Faithful re-implementation of Polyp-DAM (`M^2ixNet`, 0.471M params; `[Depth-only]`, `[RGB+Depth]`, `[RGB-only]`) and official-protocol PraNet (`Res2Net-50`, 32.55M pretrained).

## Headline Results (1,024 Canonical Evaluation Points, Unified `th=0.50`; `Cal` = Leak-Free Kvasir OOF Threshold)

| Method | Modality / Pretrain | Params | Kvasir 5-Fold OOF | Non-Sessile (804) | Sessile (196) | External CVC (612) | External ETIS (196) |
|---|---|---:|---:|---:|---:|---:|---:|
| Old E (`bs=8` CV) | Depth->3D / None | 0.97M | 50.71% (img 50.02%) | 55.21% | 26.25% | 33.69% | 32.85% |
| Baseline `E_new` (Phase 1) | Depth->3D / None | 0.97M | 54.11% (img 52.53%) | 58.81% | 26.91% | 34.71% | 33.69% |
| Phase 3 `Proposed 12ch` | Depth->3D / None | 0.97M | 61.11% (img 60.29%) | 65.77% | 32.92% | 37.29% | 38.23% |
| Phase 3.5 `Proposed v2` (MSG+`geo15`) | Depth->3D / None | 1.88M | 67.18% (Cal 67.34%) | 71.85% | 37.86% | 47.20% (Cal 47.65%) | 45.12% (Cal 46.26%) |
| **Phase 4C Final (`+ Stage 2 Zoom`)** | **Depth->3D / None** | **1.88M x2** | **67.42% (Cal 67.55%, img 69.25%)** | **72.04% (img 75.18%)** | **38.32% (img 45.15%)** | **46.69% (a=0.7 Cal 47.59%, img 48.58%)** | **45.63% (Cal 46.75%, img 45.34%)** |
| Polyp-DAM Re-impl `[Depth-only]` | Depth 2D / None | 0.47M | 66.97% | 71.11% | 41.25% | 54.09% | 44.63% |
| Polyp-DAM Re-impl `[RGB+Depth]` | RGB+D 2D / None | 0.47M | 70.49% | 73.45% | 49.10% | 61.57% | 48.43% |
| Polyp-DAM Re-impl `[RGB-only]` | RGB 2D / None | 0.47M | 71.69% | 74.58% | 51.09% | 63.81% | 45.48% |
| PraNet `[RGB]` (Official 5-Fold CV) | RGB 2D / ImageNet | 32.55M | 85.51% (z=2) | 86.85% | 73.72% | 75.70% (z=25) | 72.68% (img 57.05%, **z=54**) |
| **Phase 5: PraNet + 3D Safety-Net (`th=0.55`)** | **RGB + 3D (Zero-Retrain)** | 32.55M+3D | **85.51% (z=2, 0 deg.)** | **86.85%** | **73.72%** | 74.38% / img **78.29%** (**z=11**, -56%) | 71.42% / img **64.55% (+7.50pt)** (**z=24**, -56%) |
| **Phase 5: Polyp-DAM `[RGB]` + 3D (`lam=0.50`)** | **RGB + 3D (Zero-Retrain)** | 0.47M+3D | **75.42%** (+4.92pt vs RGB+D) | — | — | **65.33%** (lam=0.35: **67.05%**) | **54.18%** (+5.76pt vs RGB+D) |

See [`FINAL_EXPERIMENT_FREEZE_REPORT_20261215.md`](./FINAL_EXPERIMENT_FREEZE_REPORT_20261215.md) for the complete thesis freeze report, statistical tests, compute benchmarks, and CVC causal decomposition.

---

## Repository Structure

```
.
├── FINAL_EXPERIMENT_FREEZE_REPORT_20261215.md  # Complete master report (all phases & comparisons)
├── README.md                                   # This guide
├── requirements.txt                            # Verified Python/PyTorch environment
├── splits/                                     # Exact CV splits, Sessile IDs, sanity split manifest
├── pseudo_lidar_v2/                            # All 58 experiment scripts (Phase 1 -> Phase 5, Polyp-DAM, PraNet)
│   ├── *.py                                    # Phase 1-3 scripts
│   ├── phase3_5/                               # Proposed v2 (geo15, PointNet++ MSG+fp1, 5-fold CV, CVC eval)
│   ├── phase4_prep/                            # External dataset audit, ETIS depth/eval, Sessile OOF, stats, 3D viz
│   ├── phase4b/                                # Negative ablation screening (geo16, Domain Randomization)
│   ├── phase4c/                                # Stage 2 Multi-Cluster Local-Zoom Refiner (5-fold CV & eval)
│   ├── polyp_dam_repro/                        # Faithful Polyp-DAM (M^2ixNet, 0.471M) re-implementation
│   ├── pranet_cv5/                             # Official-protocol PraNet 5-fold CV & eval
│   └── phase5_fusion/                          # Zero-retraining 2D x 3D fusion, compute benchmark, CVC causal audit
├── third_party_core/                           # Core PointNet++ & PraNet model/utility files imported by scripts
├── manifests_and_results_json/                 # All primary evaluation JSONs and dataset manifests
├── reports/                                    # Individual phase & comparison Markdown reports
└── figures/                                    # Publication-ready 300 DPI figures
```

---

## Environment Setup

Verified environment (Linux x86_64, NVIDIA A100-PCIE-40GB, CUDA 12.1):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## External Data & Pretrained Weights (Not Bundled Due to Size / License)

Download the public benchmarks and place them under `<WORKSPACE>/dataset/2D_dataset/`:
1. **Kvasir-SEG** (1,000 images): `dataset/2D_dataset/Kvasir-SEG/{images,masks}`
2. **CVC-ClinicDB** (612 images): `dataset/2D_dataset/CVC-ClinicDB/{img,ann}`
3. **ETIS-LaribPolypDB** (196 images): `dataset/2D_dataset/ETIS/{images,masks}`
4. **Depth Anything V1 ViT-L/14** (`LiheYoung/depth_anything_vitl14`, revision `973948530e4e4f4afd6d1913f670d9f96071dcaa`) via [LiheYoung/Depth-Anything](https://github.com/LiheYoung/Depth-Anything).
5. **Res2Net-50 ImageNet weights** (`res2net50_v1b_26w_4s-3cf99910.pth`) for PraNet 5-fold CV.

> **Path Note**: Scripts default to workspace root `/home/stanaka/research_master`. To run on another machine, update `WORKSPACE` / `WORKSPACE_ROOT` constants (or symlink your workspace root) and place `third_party_core/` files at their corresponding module paths (`Pointnet_Pointnet2_pytorch/` and `program/2D_method/PraNet/lib/`).

---

## End-to-End Reproduction Commands

### Phase 1–3: Geometry Fixes, 12ch Ablation & Initial 5-Fold CV
```bash
python3 pseudo_lidar_v2/step1_1_compare_3d_projection.py
python3 pseudo_lidar_v2/build_kvasir_v2_dataset.py
python3 pseudo_lidar_v2/build_phase3_datasets.py
python3 pseudo_lidar_v2/run_phase3_cv.py
python3 pseudo_lidar_v2/eval_external_cvc.py
```

### Phase 3.5: Pure-3D `geo15` + PointNet++ MSG + `fp1` Skip (`Proposed v2`)
```bash
python3 pseudo_lidar_v2/phase3_5/build_geo15_dataset.py
python3 pseudo_lidar_v2/phase3_5/run_phase3_5_cv.py   --name proposed_v2_msg_geo15_180ep   --output-dir pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15_180ep   --arch msg_fp1skip --epochs 180 --augment v2 --resampling-mode jittered_grid
python3 pseudo_lidar_v2/phase3_5/eval_cvc_v2.py   --cv-dir pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15_180ep   --output-json pseudo_lidar_v2/phase3_5/final_report/proposed_v2_cv5_and_cvc_eval.json
```

### Phase 4A/4B/4C: ETIS Zero-Shot, Negative Ablations & Stage 2 Multi-Cluster Local-Zoom
```bash
# Phase 4A: External dataset audit + ETIS depth inference & Zero-Shot eval
python3 pseudo_lidar_v2/phase4_prep/audit_external_datasets.py
python3 pseudo_lidar_v2/phase4_prep/infer_etis_depth_v1.py
python3 pseudo_lidar_v2/phase4_prep/eval_etis_v2.py   --cv-dir pseudo_lidar_v2/phase3_5/cv_runs/proposed_v2_msg_geo15_180ep   --output-json pseudo_lidar_v2/phase4_prep/etis_proposed_v2_eval.json

# Phase 4B: Negative ablation screening (geo16 + Domain Randomization)
python3 pseudo_lidar_v2/phase4b/build_geo16_dataset.py
python3 pseudo_lidar_v2/phase4b/train_phase4b.py --help

# Phase 4C: Stage 2 Multi-Cluster Local-Zoom Refiner (5-fold CV + CVC/ETIS eval + stats)
python3 pseudo_lidar_v2/phase4c/train_stage2_zoom_refiner.py --folds 0 1 2 3 4 --epochs 80
python3 pseudo_lidar_v2/phase4c/eval_stage2_multicluster.py
python3 pseudo_lidar_v2/phase4c/run_phase4c_stats_and_sessile.py
python3 pseudo_lidar_v2/phase4c/generate_phase4c_figures.py
```

### 2D Baselines on Identical 5-Fold CV: Polyp-DAM Re-Implementation & PraNet
```bash
# Polyp-DAM (M^2ixNet, 0.471M): unit test -> 5-fold CV (3 modes) -> unified eval
python3 pseudo_lidar_v2/polyp_dam_repro/test_m2ixnet.py
python3 pseudo_lidar_v2/polyp_dam_repro/run_cv_condition.py --input-mode rgb_depth --epochs 150 --lr 5e-4
python3 pseudo_lidar_v2/polyp_dam_repro/run_cv_condition.py --input-mode depth_only --epochs 150 --lr 5e-4
python3 pseudo_lidar_v2/polyp_dam_repro/run_cv_condition.py --input-mode rgb_only --epochs 150 --lr 5e-4
python3 pseudo_lidar_v2/polyp_dam_repro/eval_polyp_dam_cv.py

# PraNet (Res2Net-50, 32.55M): official 5-fold CV -> unified eval
python3 pseudo_lidar_v2/pranet_cv5/run_pranet_cv.py --epochs 50
python3 pseudo_lidar_v2/pranet_cv5/eval_pranet_cv.py
```

### Phase 5: Zero-Retraining Complementary Fusion, Compute Benchmark & CVC Causal Audit
```bash
python3 pseudo_lidar_v2/phase5_fusion/run_complementary_fusion.py
python3 pseudo_lidar_v2/phase5_fusion/generate_fusion_figures.py
python3 pseudo_lidar_v2/phase5_fusion/benchmark_compute_cost.py --gpu 0
python3 pseudo_lidar_v2/phase5_fusion/run_cvc_density_diagnostic.py
python3 pseudo_lidar_v2/phase5_fusion/generate_cvc_diagnostic_figure.py
```
