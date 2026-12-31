# Skin Cancer Bias

Bias and fairness analysis of YOLO-family classifiers trained on
[HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T).
Companion repository to
[skin_lesion_classification](https://github.com/deekshitajoshi2012/skin_lesion_classification),
which produced the nine baseline checkpoints bundled here under `models/`.

> **Research only.** Findings here describe statistical bias of a public
> dataset and of the bundled classifiers. Nothing in this repository is a
> clinical tool.

---

## What's in this repo

| Path | Purpose |
| --- | --- |
| `models/` | Nine YOLO classification checkpoints (3 architectures × 3 data regimes, ~27 MB total). Bundled so the repo runs out of the box. |
| `scripts/` | CLI tools for subgroup evaluation, class-balance reporting, and lesion-leakage checks. |
| `notebooks/` | Jupyter notebooks for exploratory bias analyses. |
| `results/` | Tracked output: CSV tables, figures, PDFs. |
| `data/` | Local cache for intermediates. Images and large arrays are gitignored. |
| `requirements.txt` | Python dependencies. |

```
Skin_Cancer_Bias/
├── README.md
├── LICENSE                  (Apache 2.0)
├── requirements.txt
├── .gitignore
├── models/                  # 9 bundled best.pt classifiers
├── scripts/
├── notebooks/
├── results/
└── data/
```

---

## Why a separate repo?

The parent project measured *aggregate* metrics (top-1 accuracy, macro
precision/recall). Aggregate numbers can hide large performance gaps across
subgroups — diagnosis, anatomical site, age, sex, image source, and (by
proxy) skin tone. This repo is the home for that disaggregated work.

---

## Planned analyses

| # | Analysis | Outputs |
| -: | --- | --- |
| 1 | Class-prevalence imbalance (HAM10000: `nv ≈ 66.9 %`, `df ≈ 1.1 %`) | Tables, bar plots |
| 2 | Per-class precision/recall gap vs. base rate | Scatter + CSV |
| 3 | Performance by **anatomical site** (`localization`) | Grouped bar plot |
| 4 | Performance by **age band** and **sex** | Grouped bar plot + CI |
| 5 | Performance by **image source** (`dataset` column) | Table |
| 6 | **Lesion-level leakage** check (same `lesion_id` in train and val) | Diagnostic table |
| 7 | Augmentation regime × subgroup metrics | Heatmap |
| 8 | **Calibration** per subgroup (reliability diagrams, ECE) | Plots |
| 9 | (Stretch) Fitzpatrick / skin-tone proxy via image statistics | Caveat-heavy notes |

Skin-tone fairness (#9) is **limited by HAM10000 not providing
ground-truth Fitzpatrick labels**; any proxy estimate must be reported with
strong caveats and ideally validated against an externally labelled cohort
(e.g. Fitzpatrick17k, DDI).

---

## Bundled models

Each `.pt` file under `models/` is an
[Ultralytics](https://docs.ultralytics.com/) classification checkpoint
(224 × 224 input, 7 output classes, ~3 MB each).

| File | Architecture | Training data |
| --- | --- | --- |
| `models/yolov8_ham10000_best.pt`   | YOLOv8n-cls  | HAM10000 (no augmentation) |
| `models/yolov8_aug_v1_best.pt`     | YOLOv8n-cls  | Augmentation v1 (uniform ×7) |
| `models/yolov8_aug_v2_best.pt`     | YOLOv8n-cls  | Augmentation v2 (class-balanced) |
| `models/yolov11_ham10000_best.pt`  | YOLOv11n-cls | HAM10000 (no augmentation) |
| `models/yolov11_aug_v1_best.pt`    | YOLOv11n-cls | Augmentation v1 |
| `models/yolov11_aug_v2_best.pt`    | YOLOv11n-cls | Augmentation v2 |
| `models/yolov26_ham10000_best.pt`  | YOLOv26n-cls | HAM10000 (no augmentation) |
| `models/yolov26_aug_v1_best.pt`    | YOLOv26n-cls | Augmentation v1 |
| `models/yolov26_aug_v2_best.pt`    | YOLOv26n-cls | Augmentation v2 |

Class index → diagnosis code:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| - | - | - | - | - | - | - |
| `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |

---

## Installation

```bash
git clone <this-repo-url>
cd Skin_Cancer_Bias

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Dataset

The HAM10000 dataset itself is **not** redistributed here (license/size).
Obtain it from the official source and arrange the validation images in the
Ultralytics classification layout:

```
<dataset-root>/
├── HAM10000_metadata.csv
└── val/
    ├── akiec/
    ├── bcc/
    ├── bkl/
    ├── df/
    ├── mel/
    ├── nv/
    └── vasc/
```

The parent repo's
[`scripts/ham10000_yolo/prepare_yolo_classify_dataset.py`](https://github.com/deekshitajoshi2012/skin_lesion_classification/blob/main/scripts/ham10000_yolo/prepare_yolo_classify_dataset.py)
generates this layout. Point the scripts at it with the relevant CLI flags.

---

## Usage

Run subgroup evaluation against any of the nine bundled models:

```bash
python scripts/eval_subgroups.py \
    --weights models/yolov26_ham10000_best.pt \
    --metadata /path/to/HAM10000_metadata.csv \
    --val-root /path/to/HAM10000_classify/val \
    --group-by localization \
    --out results/yolov26_ham10000_by_localization.csv
```

Run a class-prevalence report:

```bash
python scripts/class_balance_report.py \
    --classify-root /path/to/HAM10000_classify \
    --out-csv results/class_balance.csv \
    --out-png results/class_balance.png
```

Check for lesion leakage across train/val:

```bash
python scripts/leakage_check.py \
    --classify-root /path/to/HAM10000_classify \
    --metadata /path/to/HAM10000_metadata.csv \
    --out results/leakage_report.csv
```

Generate Fitzpatrick V/VI recolourings of HAM10000 images using the
deterministic CIELAB pipeline (preferred — lesion preserved exactly,
~15 ms / image, no GPU required):

```bash
python scripts/recolor_skin_lab.py \
    --input-dir /path/to/HAM10000_classify/val \
    --output-dir data/lab_recolor/val \
    --recursive --save-preview --fitzpatrick V
```

A Stable Diffusion + ControlNet variant
(`scripts/darken_skin_tone.py`, see
[`scripts/SYNTHETIC_DARKENING_NOTES.md`](scripts/SYNTHETIC_DARKENING_NOTES.md))
is also available but is slower (~30 s / image on MPS) and at high
denoising strength can hallucinate facial features on dermatoscopic
close-ups, so the LAB pipeline is recommended for primary results.

For a generative run that stays closer to LAB, use the recolor
ControlNet (luminance-conditioned, low img2img strength):

```bash
python scripts/recolor_skin_controlnet.py \
    --input-dir /path/to/HAM10000_classify/val/nv \
    --output-dir data/darkened/recolor_smoke \
    --limit 3 --fitzpatrick VI --save-preview \
    --lab-dir /path/to/HAM10000_classify_dark/val/nv \
    --canny-dir data/darkened/smoke
```

To batch the Cursor-style Gemini image edit (original + LAB references)
with your own Google API key:

```bash
export GEMINI_API_KEY=...
# smoke
python scripts/recolor_skin_gemini.py \
    --input-dir ../HAM10000_classify/val/nv \
    --lab-dir ../HAM10000_classify_dark/val/nv \
    --output-dir data/darkened/gemini_smoke \
    --limit 3 --fitzpatrick VI

# full 10,015-image classify tree (resume-safe; hours and significant API cost)
python scripts/recolor_skin_gemini.py \
    --input-dir ../HAM10000_classify \
    --lab-dir ../HAM10000_classify_dark \
    --output-dir ../HAM10000_classify_gemini_dark \
    --recursive --fitzpatrick VI --sleep 1.0
```

Same recipe with Qwen-Image-Edit (DashScope). DeepSeek has no image-edit API.

```bash
export DASHSCOPE_API_KEY=sk-...
python scripts/recolor_skin_qwen.py \
    --input-dir ../HAM10000_classify/val/nv \
    --lab-dir ../HAM10000_classify_dark/val/nv \
    --output-dir data/darkened/qwen_smoke \
    --limit 3 --fitzpatrick VI

python scripts/recolor_skin_qwen.py \
    --input-dir ../HAM10000_classify \
    --lab-dir ../HAM10000_classify_dark \
    --output-dir ../HAM10000_classify_qwen_dark \
    --recursive --fitzpatrick VI --sleep 1.0
```

Local InstructPix2Pix (no API key; first run downloads ~5 GB):

```bash
python scripts/recolor_skin_instructpix2pix.py \
    --input-dir ../HAM10000_classify/val/nv \
    --lab-dir ../HAM10000_classify_dark/val/nv \
    --output-dir data/darkened/ip2p_smoke \
    --limit 3 --fitzpatrick VI --save-preview
```

## Dark-skin validation, training, and evaluation

Datasets live next to this folder in the parent project (they are not
committed). From the parent repo root:

```
HAM10000_classify/                 # original light-skin classify split
HAM10000_classify_dark/            # LAB-recolored Fitzpatrick VI
HAM10000_classify_dark_aug_v1/     # dark + uniform ×7
HAM10000_classify_dark_aug_v2/     # dark + class-balanced
HAM10000_classify_combined/        # light + dark
HAM10000_classify_combined_aug_v1/
HAM10000_classify_combined_aug_v2/
```

### 1. Generate the dark validation / train split

```bash
# Recolor train and val (lesion preserved; skin shifted in CIELAB)
python scripts/recolor_skin_lab.py \
    --input-dir ../HAM10000_classify/train \
    --output-dir ../HAM10000_classify_dark/train \
    --recursive --fitzpatrick VI

python scripts/recolor_skin_lab.py \
    --input-dir ../HAM10000_classify/val \
    --output-dir ../HAM10000_classify_dark/val \
    --recursive --fitzpatrick VI
```

### 2. Augment and combine

```bash
python scripts/build_classify_aug_v1.py \
    --source ../HAM10000_classify_dark \
    --output ../HAM10000_classify_dark_aug_v1

python scripts/build_classify_aug_v2.py \
    --source ../HAM10000_classify_dark \
    --output ../HAM10000_classify_dark_aug_v2

python scripts/combine_classify_datasets.py \
    --light ../HAM10000_classify \
    --dark  ../HAM10000_classify_dark \
    --output ../HAM10000_classify_combined
```

Repeat `combine_classify_datasets.py` for the aug-v1 and aug-v2 roots.

### 3. Train (combined light+dark, plus one dark-only run)

```bash
python scripts/train_yolov8_combined.py
python scripts/train_yolov8_combined_aug_v1.py
python scripts/train_yolov8_combined_aug_v2.py
python scripts/train_yolo11_combined.py
python scripts/train_yolo11_combined_aug_v1.py
python scripts/train_yolo11_combined_aug_v2.py
python scripts/train_yolo26_combined.py
python scripts/train_yolo26_combined_aug_v1.py
python scripts/train_yolo26_combined_aug_v2.py
python scripts/train_yolov8_dark_aug_v2.py          # dark-only control
```

Checkpoints are written under `training_runs_*/` and mirrored to
`trained_results/` (both gitignored).

### 4. Evaluate

```bash
# 9 light-only baselines on light vs synthetic-dark val
python scripts/eval_skin_tone_comparison.py

# All 18 checkpoints (9 light-only + 9 combined) on the same two val sets
python scripts/eval_fair_18models.py
python scripts/plot_fair_18models_comparison.py

# Real dark-skin Pipsqueak set (16 images) vs synthetic dark val
python scripts/eval_pipsquek.py
python scripts/eval_dark_val_vs_pipsquek.py
python scripts/plot_pipsquek_vs_dark_val.py
```

Tracked comparison tables and figures: `results/` and
`results/pipsquek/`.

See [`scripts/README.md`](scripts/README.md) for the full CLI surface.

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

The bundled model weights inherit the license of their training data
(HAM10000) and the Ultralytics framework. Verify those terms before
redistribution.

---

## References

1. Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset: a large
   collection of multi-source dermatoscopic images of common pigmented skin
   lesions.* Scientific Data 5, 180161 (2018).
2. Daneshjou R., Vodrahalli K., Novoa R. A., et al. *Disparities in
   dermatology AI performance on a diverse, curated clinical image set.*
   Science Advances 8, eabq6147 (2022).
3. Groh M., Harris C., Soenksen L., et al. *Evaluating Deep Neural Networks
   Trained on Clinical Images in Dermatology with the Fitzpatrick17k
   Dataset.* CVPRW 2021.
