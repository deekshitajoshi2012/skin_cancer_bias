# Pipsqueak — evaluation on dark-skin melanocytic lesions

- **Images:** 16 (all Fitzpatrick V–VI / dark skin)
- **Melanoma (`mel`):** 9
- **Nevus (`nv`):** 7
- **Source:** Pipsqueak dataset (Ruga et al., 2025/2026)

## Ground-truth labels

| File | Class | Source |
|------|-------|--------|
| IMG1.jpg | mel | Fitzpatrick17k |
| IMG2.jpg | mel | Fitzpatrick17k |
| IMG3.jpg | mel | Fitzpatrick17k |
| IMG4.jpg | mel | Fitzpatrick17k |
| IMG5.jpg | mel | Fitzpatrick17k |
| IMG6.jpg | mel | Fitzpatrick17k |
| IMG7.jpg | mel | Fitzpatrick17k |
| IMG8.jpg | mel | Fitzpatrick17k |
| IMG9.jpg | mel | Fitzpatrick17k |
| IMG10.jpg | nv | Fitzpatrick17k |
| IMG11.jpg | nv | Fitzpatrick17k |
| IMG12.jpg | nv | Fitzpatrick17k |
| IMG13.jpg | nv | Fitzpatrick17k |
| IMG14.jpg | nv | Fitzpatrick17k |
| IMG15.jpg | nv | Fitzpatrick17k |
| IMG16.jpg | nv | ISIC |

## Model results

| Architecture | Aug | Training | Top-1 | Melanoma recall | NV recall | Predictions |
|--------------|-----|----------|------:|----------------:|----------:|-------------|
| YOLOv8 | No aug | Light-only HAM10000 | 0.438 | 0.000 | 1.000 | bkl=2 nv=14 |
| YOLOv8 | No aug | Combined light+dark | 0.188 | 0.000 | 0.429 | bkl=9 nv=7 |
| YOLOv8 | Aug v1 | Light-only HAM10000 | 0.312 | 0.000 | 0.714 | bkl=9 nv=7 |
| YOLOv8 | Aug v1 | Combined light+dark | 0.312 | 0.000 | 0.714 | bkl=7 nv=9 |
| YOLOv8 | Aug v2 | Light-only HAM10000 | 0.188 | 0.000 | 0.429 | bkl=10 nv=6 |
| YOLOv8 | Aug v2 | Combined light+dark | 0.188 | 0.000 | 0.429 | bkl=10 nv=6 |
| YOLO11 | No aug | Light-only HAM10000 | 0.125 | 0.000 | 0.286 | akiec=1 bkl=6 nv=9 |
| YOLO11 | No aug | Combined light+dark | 0.375 | 0.111 | 0.714 | akiec=1 bkl=5 mel=1 nv=9 |
| YOLO11 | Aug v1 | Light-only HAM10000 | 0.375 | 0.111 | 0.714 | bkl=1 mel=3 nv=12 |
| YOLO11 | Aug v1 | Combined light+dark | 0.312 | 0.000 | 0.714 | bkl=7 nv=9 |
| YOLO11 | Aug v2 | Light-only HAM10000 | 0.188 | 0.111 | 0.286 | bkl=9 df=1 mel=1 nv=5 |
| YOLO11 | Aug v2 | Combined light+dark | 0.125 | 0.000 | 0.286 | bkl=10 nv=6 |
| YOLOv26 | No aug | Light-only HAM10000 | 0.062 | 0.000 | 0.143 | bkl=11 df=1 nv=4 |
| YOLOv26 | No aug | Combined light+dark | 0.250 | 0.000 | 0.571 | akiec=1 bkl=4 nv=11 |
| YOLOv26 | Aug v1 | Light-only HAM10000 | 0.250 | 0.222 | 0.286 | bkl=9 mel=2 nv=5 |
| YOLOv26 | Aug v1 | Combined light+dark | 0.312 | 0.000 | 0.714 | bkl=6 nv=10 |
| YOLOv26 | Aug v2 | Light-only HAM10000 | 0.188 | 0.000 | 0.429 | bkl=11 nv=5 |
| YOLOv26 | Aug v2 | Combined light+dark | 0.250 | 0.111 | 0.429 | bkl=10 mel=1 nv=5 |
