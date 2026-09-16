# Synthetic dark HAM10000 val vs real Pipsqueak

Same 18 checkpoints. Melanoma/nevus recall on:

- **Synthetic dark:** `HAM10000_classify_dark/val` (LAB recolor, 2,003 images, 223 melanoma)
- **Pipsqueak:** real Fitzpatrick V–VI photos (16 images, 9 melanoma, 7 nevus)

| Architecture | Aug | Training | Dark val top-1 | Dark val mel R | Pipsqueak top-1 | Pipsqueak mel R | Pipsqueak nv R |
|--------------|-----|----------|---------------:|---------------:|----------------:|----------------:|---------------:|
| YOLOv8 | No aug | Light-only HAM10000 | 0.706 | 0.238 | 0.438 | 0.000 | 1.000 |
| YOLOv8 | No aug | Combined light+dark | 0.878 | 0.579 | 0.188 | 0.000 | 0.429 |
| YOLOv8 | Aug v1 | Light-only HAM10000 | 0.691 | 0.152 | 0.312 | 0.000 | 0.714 |
| YOLOv8 | Aug v1 | Combined light+dark | 0.864 | 0.520 | 0.312 | 0.000 | 0.714 |
| YOLOv8 | Aug v2 | Light-only HAM10000 | 0.573 | 0.480 | 0.188 | 0.000 | 0.429 |
| YOLOv8 | Aug v2 | Combined light+dark | 0.824 | 0.691 | 0.188 | 0.000 | 0.429 |
| YOLO11 | No aug | Light-only HAM10000 | 0.667 | 0.139 | 0.125 | 0.000 | 0.286 |
| YOLO11 | No aug | Combined light+dark | 0.847 | 0.475 | 0.375 | 0.111 | 0.714 |
| YOLO11 | Aug v1 | Light-only HAM10000 | 0.685 | 0.045 | 0.375 | 0.111 | 0.714 |
| YOLO11 | Aug v1 | Combined light+dark | 0.874 | 0.596 | 0.312 | 0.000 | 0.714 |
| YOLO11 | Aug v2 | Light-only HAM10000 | 0.551 | 0.381 | 0.188 | 0.111 | 0.286 |
| YOLO11 | Aug v2 | Combined light+dark | 0.845 | 0.686 | 0.125 | 0.000 | 0.286 |
| YOLOv26 | No aug | Light-only HAM10000 | 0.673 | 0.256 | 0.062 | 0.000 | 0.143 |
| YOLOv26 | No aug | Combined light+dark | 0.877 | 0.552 | 0.250 | 0.000 | 0.571 |
| YOLOv26 | Aug v1 | Light-only HAM10000 | 0.654 | 0.152 | 0.250 | 0.222 | 0.286 |
| YOLOv26 | Aug v1 | Combined light+dark | 0.872 | 0.579 | 0.312 | 0.000 | 0.714 |
| YOLOv26 | Aug v2 | Light-only HAM10000 | 0.285 | 0.345 | 0.188 | 0.000 | 0.429 |
| YOLOv26 | Aug v2 | Combined light+dark | 0.837 | 0.691 | 0.250 | 0.111 | 0.429 |
| YOLOv8 | Aug v2 | Dark-only HAM10000 | 0.860 | 0.668 | 0.125 | 0.000 | 0.286 |
