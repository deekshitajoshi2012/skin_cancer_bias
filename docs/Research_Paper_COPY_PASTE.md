# Toward Skin-Tone Robust Dermatoscopic Classification: Comparing Light-Only HAM10000 Training with Combined Light-and-Dark YOLO Pipelines

**Author:** [Your Name]  
**Affiliation:** [Institution]  
**Date:** June 2026

---

## Abstract

Public dermatoscopic benchmarks such as HAM10000 are dominated by lighter skin tones, which can inflate validation accuracy while hiding poor generalization under melanin-rich appearance. We contrast two experimental paradigms on seven-class HAM10000 lesion classification using Ultralytics YOLO classifiers (YOLOv8n-cls, YOLO11n-cls, YOLO26n-cls).

**Baseline training** uses the original stratified HAM10000_classify split (8,012 train / 2,003 val images; light-skin appearance only).

**Combined training** merges each original image with a deterministic LAB-recolored Fitzpatrick VI counterpart (16,024 / 4,006 images), optionally with augmentation v1 (×7 expansion; 112,168 / 28,042) or augmentation v2 (balanced synthesis; 75,096 / 18,774).

On baseline checkpoints, top-1 accuracy on the native light validation set reaches **0.905** (YOLOv26, no augmentation), but the same models fall to **0.285–0.706** top-1 on a matched dark-only validation set derived from LAB recoloring—drops of 6–61 percentage points without retraining.

Combined-dataset training achieves **0.780–0.881** top-1 on mixed light+dark validation splits during training.

A **fair unified evaluation** of all **18 checkpoints** on the *same* light and dark validation sets (N=2,003 each) shows that combined training narrows the light–dark gap from **18–61 pp** to **under 3 pp** for most configurations while maintaining light-val top-1 of **0.858–0.885**.

The largest baseline collapse (YOLOv26 + Aug v2: 0.892 light → 0.285 dark) is reduced to **0.866 light / 0.837 dark** under combined training (**+55 pp** dark-val recovery).

*This work is research software only and must not be used for clinical diagnosis.*

**Keywords:** HAM10000; skin lesion classification; algorithmic fairness; skin tone; YOLO; data augmentation; dermatoscopy.

---

## 1. Introduction

### 1.1 Motivation

Computer-aided analysis of pigmented skin lesions has progressed rapidly on public benchmarks, yet dataset composition remains skewed toward lighter Fitzpatrick types. When models are trained exclusively on the native HAM10000 appearance distribution, strong validation scores may reflect familiarity with light-skin texture and illumination rather than lesion morphology alone.

**Research question:** How much of reported performance is skin-tone specific, and can joint light+dark training mitigate that gap?

### 1.2 Contributions

The Skin_Cancer_Bias branch:

1. Synthesizes deterministic dark-skin counterparts via **CIELAB recoloring** toward Fitzpatrick VI (lesion pixels preserved).
2. Builds **combined** corpora pairing each light image with a `_dark` copy.
3. Trains **YOLOv8, YOLO11, and YOLO26** on combined data (no aug, aug v1, aug v2)—**9 models**.
4. Compares all **18 checkpoints** (9 baseline + 9 combined) on **identical** light and dark validation sets.

**Note:** We did **not** use a diffusion model for primary experiments. Dark skin was generated with deterministic LAB recoloring (`recolor_skin_lab.py`). An experimental Stable Diffusion 1.5 + ControlNet (Canny) img2img pipeline exists but was not used for primary results.

---

## 2. Materials and Methods

### 2.1 Task and classes

Seven HAM10000 codes: **akiec, bcc, bkl, df, mel, nv, vasc**.  
Folder-per-class Ultralytics layout; 80/20 train/val split (seed 42).

### 2.2 Datasets

| Dataset | Train | Val | Notes |
|---------|------:|----:|-------|
| HAM10000_classify (baseline) | 8,012 | 2,003 | Light only |
| HAM10000_classify_dark | 8,012 | 2,003 | LAB-recolored Fitzpatrick VI |
| HAM10000_classify_combined | 16,024 | 4,006 | Light + dark pairs |
| HAM10000_classify_combined_aug_v1 | 112,168 | 28,042 | Combined + aug v1 |
| HAM10000_classify_combined_aug_v2 | 75,096 | 18,774 | Combined + aug v2 |

### 2.3 Dark-skin synthesis

`recolor_skin_lab.py`: Otsu lesion mask → feathered boundary → CIELAB shift on skin only → Fitzpatrick VI target.

### 2.4 Training

- **Architectures:** YOLOv8n-cls, YOLO11n-cls, YOLO26n-cls  
- **Epochs:** 100 | **Input:** 224×224 | **Batch:** 64  
- **Baseline weights:** `SkinCancer_2026/models/*.pt` (9 models)  
- **Combined weights:** `Skin_Cancer_Bias/trained_results/*/best.pt` (9 models)

### 2.5 Evaluation

1. **Native training val** — each model's own split (not cross-comparable).  
2. **Fair unified inference** — all 18 models on same light & dark val (`eval_fair_18models.py`). **Primary metric.**  
3. **Baseline stress test** — 9 light-only models on light vs dark val.

---

## 3. Results

### 3.1 Baseline light-only training (native light val)

| Architecture | No aug | Aug v1 | Aug v2 |
|--------------|-------:|-------:|-------:|
| YOLOv8 | 0.887 | 0.885 | 0.833 |
| YOLO11 | 0.883 | 0.887 | 0.835 |
| YOLOv26 | **0.905** | 0.825 | 0.856 |

### 3.2 Baseline stress test (same checkpoints, dark val)

| Model | Setting | Light top-1 | Dark top-1 | Δ |
|-------|---------|------------:|-----------:|--:|
| YOLOv8 | No aug | 0.891 | 0.706 | −0.185 |
| YOLOv8 | Aug v1 | 0.889 | 0.691 | −0.198 |
| YOLOv8 | Aug v2 | 0.891 | 0.573 | −0.318 |
| YOLO11 | No aug | 0.883 | 0.667 | −0.215 |
| YOLO11 | Aug v1 | 0.889 | 0.685 | −0.204 |
| YOLO11 | Aug v2 | 0.892 | 0.551 | −0.341 |
| YOLOv26 | No aug | **0.905** | 0.673 | −0.232 |
| YOLOv26 | Aug v1 | 0.829 | 0.654 | −0.175 |
| YOLOv26 | Aug v2 | 0.892 | **0.285** | **−0.607** |

### 3.3 Combined training (native mixed val)

| Architecture | Setting | Val size | Best epoch | Top-1 |
|--------------|---------|--------:|-----------:|------:|
| YOLOv8 | No aug | 4,006 | 52 | 0.881 |
| YOLOv8 | Aug v1 | 28,042 | 100 | 0.872 |
| YOLOv8 | Aug v2 | 18,774 | 14 | 0.788 |
| YOLO11 | No aug | 4,006 | 89 | 0.860 |
| YOLO11 | Aug v1 | 28,042 | 100 | 0.875 |
| YOLO11 | Aug v2 | 18,774 | 15 | 0.780 |
| YOLOv26 | No aug | 4,006 | 86 | 0.880 |
| YOLOv26 | Aug v1 | 28,042 | 100 | 0.877 |
| YOLOv26 | Aug v2 | 18,774 | 14 | 0.794 |

### 3.4 Fair unified evaluation — all 18 models (PRIMARY RESULTS)

Same val sets: HAM10000_classify/val (light) and HAM10000_classify_dark/val (dark), N=2,003 each.

| Arch | Aug | Training | Light | Dark | Δ | Dark gain vs baseline |
|------|-----|----------|------:|-----:|--:|----------------------:|
| YOLOv8 | No aug | Light-only | 0.891 | 0.706 | −0.185 | — |
| YOLOv8 | No aug | Combined | 0.884 | 0.878 | −0.006 | +0.172 |
| YOLOv8 | Aug v1 | Light-only | 0.889 | 0.691 | −0.198 | — |
| YOLOv8 | Aug v1 | Combined | 0.878 | 0.864 | −0.014 | +0.173 |
| YOLOv8 | Aug v2 | Light-only | 0.891 | 0.573 | −0.318 | — |
| YOLOv8 | Aug v2 | Combined | 0.858 | 0.824 | −0.033 | +0.251 |
| YOLO11 | No aug | Light-only | 0.883 | 0.667 | −0.215 | — |
| YOLO11 | No aug | Combined | 0.872 | 0.847 | −0.025 | +0.180 |
| YOLO11 | Aug v1 | Light-only | 0.889 | 0.685 | −0.204 | — |
| YOLO11 | Aug v1 | Combined | 0.880 | 0.874 | −0.006 | +0.189 |
| YOLO11 | Aug v2 | Light-only | 0.892 | 0.551 | −0.341 | — |
| YOLO11 | Aug v2 | Combined | 0.863 | 0.845 | −0.018 | +0.294 |
| YOLOv26 | No aug | Light-only | **0.905** | 0.673 | −0.232 | — |
| YOLOv26 | No aug | Combined | 0.884 | 0.877 | −0.007 | +0.204 |
| YOLOv26 | Aug v1 | Light-only | 0.829 | 0.654 | −0.175 | — |
| YOLOv26 | Aug v1 | Combined | 0.885 | 0.872 | −0.013 | +0.218 |
| YOLOv26 | Aug v2 | Light-only | 0.892 | 0.285 | −0.607 | — |
| YOLOv26 | Aug v2 | Combined | 0.866 | 0.837 | −0.028 | **+0.552** |

### 3.5 Key findings

- Combined training improves dark-val top-1 by **+17 to +55 pp** for all nine architecture–augmentation pairs.
- Light–dark gap shrinks from **18–61 pp** (baseline) to **<3 pp** for eight of nine combined configs.
- YOLOv26 + Aug v1 combined **beats** baseline on both light (0.885 vs 0.829) and dark (0.872 vs 0.654).
- Worst case: YOLOv26 Aug v2 baseline dark val **0.285** → combined **0.837**.

---

## 4. Discussion

High light-val accuracy (up to 0.905) coexists with dark-val scores as low as 0.285 for the same architecture family. Single-number metrics on light-skewed validation are insufficient for fairness analysis.

Combined light+dark training explicitly encodes darker appearance during optimization and dramatically closes the gap on fair evaluation, with modest cost on light-val performance.

**Limitations:** Synthetic LAB dark skin only; paired light/dark images (not independent cohorts); no clinical validation; Otsu masking may fail on atypical lesions.

---

## 5. Conclusion

Training exclusively on native HAM10000 yields strong light-val accuracy but large degradation on dark skin (18–61 pp drops). Combined training across YOLOv8, YOLO11, and YOLO26 reduces the gap to under 3 pp for most configs. The most dramatic recovery is YOLOv26 + Aug v2: dark top-1 from 0.285 to 0.837.

---

## Figures (paths in repo)

- `results/fair_18models_both_val.png` — main 18-model comparison  
- `results/skin_tone_top1_accuracy.png` — baseline bias  
- `docs/figures/skin_cancer_bias_architecture.png` — pipeline diagram  
- `results/gradcam/grids/` — Grad-CAM visualizations  

---

## LaTeX version

Full LaTeX with all figures:  
`Skin_Cancer_Bias/docs/Combined_vs_Baseline_HAM10000_Research_Paper.tex`
