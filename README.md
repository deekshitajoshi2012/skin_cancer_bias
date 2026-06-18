# Skin Cancer Bias

A companion analysis to the main
[multi-generation YOLO classification](../README.md) project, focused on
characterising and quantifying **bias** in the HAM10000 dataset and in models
trained on it.

> **Research only.** Findings here describe statistical bias of a public
> dataset and of the trained classifiers shipped in `../models/`. Nothing in
> this folder is a clinical tool.

---

## Why a separate folder?

The main project measures *aggregate* accuracy / macro precision / recall.
Aggregate metrics can mask large performance gaps across subgroups
(diagnosis, anatomical site, age band, sex, image source). This folder is the
place to:

1. **Document** known biases in HAM10000.
2. **Measure** subgroup performance of the 9 trained classifiers
   (`models/yolov{8,11,26}_{ham10000,aug_v1,aug_v2}_best.pt`).
3. **Report** disaggregated metrics with appropriate uncertainty.

---

## Planned analyses

| # | Analysis | Outputs |
| -: | --- | --- |
| 1 | Class-prevalence imbalance (already known: `nv ≈ 66.9 %`, `df ≈ 1.1 %`) | Tables, bar plots |
| 2 | Per-class precision/recall gap vs. base rate | Scatter + CSV |
| 3 | Performance by **anatomical site** (`localization` in HAM10000 metadata) | Grouped bar plot |
| 4 | Performance by **age band** and **sex** | Grouped bar plot + CI |
| 5 | Performance by **image source** (`HAM10000_metadata.csv` `image_source`) | Table |
| 6 | **Lesion-level leakage** check: same `lesion_id` across train/val splits | Diagnostic table |
| 7 | Comparison of the three augmentation regimes on subgroup metrics | Heatmap |
| 8 | **Calibration** per subgroup (reliability diagrams, ECE) | Plots |
| 9 | (Stretch) Fitzpatrick / skin-tone proxy via image statistics | Caveat-heavy notes |

Skin-tone fairness analysis (#9) is **limited by HAM10000 not providing
ground-truth Fitzpatrick labels**; any proxy estimate must be reported with
strong caveats and ideally validated against an externally labelled cohort
(e.g. Fitzpatrick17k, DDI).

---

## Folder layout

```
Skin_Cancer_Bias/
├── README.md           # this file
├── notebooks/          # Jupyter notebooks for exploratory analysis
├── scripts/            # CLI scripts producing CSV/PNG artefacts
├── results/            # tables, figures, and reports (tracked)
└── data/               # cached intermediates (large files gitignored)
```

Image files and large caches under `data/` and `results/` are excluded from
git via `.gitignore` (only small CSVs, README files, and figures are tracked).

---

## Getting started

The bias scripts reuse the main project's environment and models:

```bash
# from repo root
source .venv/bin/activate
pip install -r requirements.txt
pip install -r Skin_Cancer_Bias/requirements.txt   # extras: pandas, scikit-learn, matplotlib, seaborn
```

To run a subgroup evaluation against any of the 9 trained models:

```bash
python Skin_Cancer_Bias/scripts/eval_subgroups.py \
    --weights models/yolov26_ham10000_best.pt \
    --metadata HAM10000/HAM10000_metadata.csv \
    --val-root HAM10000_classify/val \
    --group-by localization \
    --out Skin_Cancer_Bias/results/yolov26_ham10000_by_localization.csv
```

(See [`scripts/README.md`](scripts/README.md) for the full CLI surface.)

---

## References

1. Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset.* Sci Data 5, 180161 (2018).
2. Daneshjou R., Vodrahalli K., Novoa R. A., et al. *Disparities in dermatology AI performance on a diverse, curated clinical image set.* Science Advances 8, eabq6147 (2022).
3. Groh M., Harris C., Soenksen L., et al. *Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick17k Dataset.* CVPRW 2021.
