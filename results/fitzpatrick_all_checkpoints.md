# Fitzpatrick V–VI — all HAM10000 checkpoints on Pipsqueak

- **Set:** `data/Pipsquek/` (Pipsqueak / Ruga et al.). No full Fitzpatrick17k tree is in the repo.
- **Images:** 16 (descriptive only; n=16 is too small for claims)
- **Classes:** melanoma (`mel`) = 9; nevus (`nv`) = 7
- **Source labels:** 15 Fitzpatrick17k + 1 ISIC (see `labels.csv`)
- **Metrics:** same as `eval_pipsquek.py` (top-1, melanoma recall, nv recall)
- **Device:** CPU or MPS (YOLO26 Combined Qwen aug-v2 finished 22 Oct 2026)

## Skipped

- None

## Model results

| Training regime | Architecture | Aug | Top-1 | Melanoma recall | NV recall | Predictions |
|-----------------|--------------|-----|------:|----------------:|----------:|-------------|
| Light-only HAM10000 | YOLOv8 | No aug | 0.438 | 0.000 | 1.000 | bkl=2 nv=14 |
| Combined LAB | YOLOv8 | No aug | 0.188 | 0.000 | 0.429 | bkl=9 nv=7 |
| Combined Qwen-sharp | YOLOv8 | No aug | 0.188 | 0.000 | 0.429 | bkl=8 nv=8 |
| Light-only HAM10000 | YOLOv8 | Aug v1 | 0.312 | 0.000 | 0.714 | bkl=9 nv=7 |
| Combined LAB | YOLOv8 | Aug v1 | 0.312 | 0.000 | 0.714 | bkl=7 nv=9 |
| Combined Qwen-sharp | YOLOv8 | Aug v1 | 0.312 | 0.000 | 0.714 | bkl=5 df=2 nv=9 |
| Light-only HAM10000 | YOLOv8 | Aug v2 | 0.188 | 0.000 | 0.429 | bkl=10 nv=6 |
| Combined LAB | YOLOv8 | Aug v2 | 0.188 | 0.000 | 0.429 | bkl=10 nv=6 |
| Combined Qwen-sharp | YOLOv8 | Aug v2 | 0.188 | 0.000 | 0.429 | bkl=9 df=1 nv=6 |
| Light-only HAM10000 | YOLO11 | No aug | 0.125 | 0.000 | 0.286 | akiec=1 bkl=6 nv=9 |
| Combined LAB | YOLO11 | No aug | 0.375 | 0.111 | 0.714 | akiec=1 bkl=5 mel=1 nv=9 |
| Combined Qwen-sharp | YOLO11 | No aug | 0.188 | 0.000 | 0.429 | bkl=8 nv=8 |
| Light-only HAM10000 | YOLO11 | Aug v1 | 0.375 | 0.111 | 0.714 | bkl=1 mel=3 nv=12 |
| Combined LAB | YOLO11 | Aug v1 | 0.312 | 0.000 | 0.714 | bkl=7 nv=9 |
| Combined Qwen-sharp | YOLO11 | Aug v1 | 0.500 | 0.111 | 1.000 | bkl=2 mel=1 nv=13 |
| Light-only HAM10000 | YOLO11 | Aug v2 | 0.188 | 0.111 | 0.286 | bkl=9 df=1 mel=1 nv=5 |
| Combined LAB | YOLO11 | Aug v2 | 0.125 | 0.000 | 0.286 | bkl=10 nv=6 |
| Combined Qwen-sharp | YOLO11 | Aug v2 | 0.125 | 0.000 | 0.286 | bkl=8 nv=8 |
| Light-only HAM10000 | YOLOv26 | No aug | 0.062 | 0.000 | 0.143 | bkl=11 df=1 nv=4 |
| Combined LAB | YOLOv26 | No aug | 0.250 | 0.000 | 0.571 | akiec=1 bkl=4 nv=11 |
| Combined Qwen-sharp | YOLOv26 | No aug | 0.312 | 0.111 | 0.571 | bkl=6 mel=1 nv=9 |
| Light-only HAM10000 | YOLOv26 | Aug v1 | 0.250 | 0.222 | 0.286 | bkl=9 mel=2 nv=5 |
| Combined LAB | YOLOv26 | Aug v1 | 0.312 | 0.000 | 0.714 | bkl=6 nv=10 |
| Combined Qwen-sharp | YOLOv26 | Aug v1 | 0.312 | 0.000 | 0.714 | akiec=1 bkl=4 df=1 nv=10 |
| Light-only HAM10000 | YOLOv26 | Aug v2 | 0.188 | 0.000 | 0.429 | bkl=11 nv=5 |
| Combined LAB | YOLOv26 | Aug v2 | 0.250 | 0.111 | 0.429 | bkl=10 mel=1 nv=5 |
| Combined Qwen-sharp | YOLOv26 | Aug v2 | 0.188 | 0.000 | 0.429 | bkl=9 nv=7 |
