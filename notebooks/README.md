# Notebooks

Place exploratory Jupyter notebooks here. Each notebook should:

1. Start with a short markdown cell stating the question being asked.
2. Load data and models from the repo root (relative paths like
   `../../models/yolov26_ham10000_best.pt`, `../../HAM10000_classify/`).
3. Save any tables / figures it produces into `../results/` (so they get
   tracked in git), not inline-only.
4. Clear large output (e.g. tensors, image grids) before committing — keep
   notebooks readable on GitHub.

Suggested starting notebooks:

| File | Question |
| --- | --- |
| `01_class_prevalence.ipynb` | How skewed is HAM10000 by class? |
| `02_metadata_overview.ipynb` | What do the `localization`, `age`, `sex`, `dataset` columns look like? |
| `03_subgroup_performance.ipynb` | Where do the trained models under-perform? |
| `04_confidence_calibration.ipynb` | Are the models well-calibrated per subgroup? |
