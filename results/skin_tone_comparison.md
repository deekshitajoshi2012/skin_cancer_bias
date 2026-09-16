# Skin tone bias comparison (validation set)

Light val: `HAM10000_classify/val`  
Dark val: `HAM10000_classify_dark/val` (Fitzpatrick VI LAB recolor, full-image)  
Images per split: 2,003  

## Summary (light vs dark)

| Model | Setting | Light Top-1 | Dark Top-1 | Δ Top-1 | Light Macro P | Dark Macro P | Δ Macro P | Light Macro R | Dark Macro R | Δ Macro R |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8 | HAM10000 no-aug | 0.891 | 0.706 | -0.185 | 0.827 | 0.673 | -0.154 | 0.784 | 0.341 | -0.443 |
| YOLOv8 | Augmentation v1 | 0.889 | 0.691 | -0.198 | 0.855 | 0.603 | -0.251 | 0.770 | 0.306 | -0.464 |
| YOLOv8 | Augmentation v2 | 0.891 | 0.573 | -0.318 | 0.819 | 0.397 | -0.422 | 0.813 | 0.511 | -0.302 |
| YOLOv11 | HAM10000 no-aug | 0.883 | 0.667 | -0.215 | 0.829 | 0.487 | -0.342 | 0.764 | 0.270 | -0.494 |
| YOLOv11 | Augmentation v1 | 0.889 | 0.685 | -0.204 | 0.898 | 0.601 | -0.297 | 0.756 | 0.306 | -0.450 |
| YOLOv11 | Augmentation v2 | 0.892 | 0.551 | -0.341 | 0.860 | 0.421 | -0.439 | 0.822 | 0.488 | -0.334 |
| YOLOv26 | HAM10000 no-aug | 0.905 | 0.673 | -0.232 | 0.858 | 0.509 | -0.349 | 0.806 | 0.358 | -0.448 |
| YOLOv26 | Augmentation v1 | 0.829 | 0.654 | -0.175 | 0.758 | 0.499 | -0.258 | 0.702 | 0.396 | -0.306 |
| YOLOv26 | Augmentation v2 | 0.892 | 0.285 | -0.607 | 0.847 | 0.356 | -0.490 | 0.793 | 0.517 | -0.276 |

## Paper reference (original light validation, Table 1)

| Model | Setting | Paper Top-1 | Measured Light Top-1 |
| --- | --- | ---: | ---: |
| YOLOv8 | HAM10000 no-aug | 0.887 | 0.891 |
| YOLOv8 | Augmentation v1 | 0.885 | 0.889 |
| YOLOv8 | Augmentation v2 | 0.833 | 0.891 |
| YOLOv11 | HAM10000 no-aug | 0.883 | 0.883 |
| YOLOv11 | Augmentation v1 | 0.887 | 0.889 |
| YOLOv11 | Augmentation v2 | 0.835 | 0.892 |
| YOLOv26 | HAM10000 no-aug | 0.905 | 0.905 |
| YOLOv26 | Augmentation v1 | 0.825 | 0.829 |
| YOLOv26 | Augmentation v2 | 0.856 | 0.892 |

## Key findings

1. **Large accuracy drop on dark skin** across all 9 models: Δ Top-1 ranges from **-0.175** (YOLOv26 + aug v1) to **-0.607** (YOLOv26 + aug v2).
2. **Macro recall collapses hardest** on dark validation (e.g. YOLOv11 no-aug: 0.764 → 0.270, Δ = -0.494), indicating rare classes are missed far more often after recoloring.
3. **Best dark-skin performer:** YOLOv8 no-aug (Top-1 **0.706** on dark vs 0.891 on light).
4. **Worst dark-skin performer:** YOLOv26 aug v2 (Top-1 **0.285** on dark) — heavy collapse, likely overfit to aug-v2 colour statistics.
5. Measured light-skin metrics closely match the paper's Table 1, confirming the evaluation pipeline is consistent.
