# Fair 18-model inference comparison

Light val: `/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val`  
Dark val: `/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark/val`  
Images per split: 2003  

## Summary (same val sets for all 18 models)

| Architecture | Aug | Training | Light Top-1 | Dark Top-1 | Δ (dark−light) |
| --- | --- | --- | ---: | ---: | ---: |
| YOLOv8 | No aug | Light-only HAM10000 | 0.891 | 0.706 | -0.185 |
| YOLOv8 | No aug | Combined light+dark | 0.884 | 0.878 | -0.006 |
| YOLOv8 | Aug v1 | Light-only HAM10000 | 0.889 | 0.691 | -0.198 |
| YOLOv8 | Aug v1 | Combined light+dark | 0.878 | 0.864 | -0.014 |
| YOLOv8 | Aug v2 | Light-only HAM10000 | 0.891 | 0.573 | -0.318 |
| YOLOv8 | Aug v2 | Combined light+dark | 0.858 | 0.824 | -0.033 |
| YOLO11 | No aug | Light-only HAM10000 | 0.883 | 0.667 | -0.215 |
| YOLO11 | No aug | Combined light+dark | 0.872 | 0.847 | -0.025 |
| YOLO11 | Aug v1 | Light-only HAM10000 | 0.889 | 0.685 | -0.204 |
| YOLO11 | Aug v1 | Combined light+dark | 0.880 | 0.874 | -0.006 |
| YOLO11 | Aug v2 | Light-only HAM10000 | 0.892 | 0.551 | -0.341 |
| YOLO11 | Aug v2 | Combined light+dark | 0.863 | 0.845 | -0.018 |
| YOLOv26 | No aug | Light-only HAM10000 | 0.905 | 0.673 | -0.232 |
| YOLOv26 | No aug | Combined light+dark | 0.884 | 0.877 | -0.007 |
| YOLOv26 | Aug v1 | Light-only HAM10000 | 0.829 | 0.654 | -0.175 |
| YOLOv26 | Aug v1 | Combined light+dark | 0.885 | 0.872 | -0.013 |
| YOLOv26 | Aug v2 | Light-only HAM10000 | 0.892 | 0.285 | -0.607 |
| YOLOv26 | Aug v2 | Combined light+dark | 0.866 | 0.837 | -0.028 |
