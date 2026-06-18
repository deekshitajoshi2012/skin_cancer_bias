# Notebooks

Place exploratory Jupyter notebooks here. Each notebook should:

1. Start with a short markdown cell stating the question being asked.
2. Load models from the bundled `models/` folder using paths relative to
   the repo root (e.g. `../models/yolov26_ham10000_best.pt` when running
   from a notebook in this directory).
3. Read HAM10000 from a path the user provides — do **not** hardcode an
   absolute path. A common pattern is reading from a `HAM10000_ROOT`
   environment variable or a top-of-notebook constant.
4. Save tables and figures into `../results/` (so they get tracked in
   git), not inline-only.
5. Clear large outputs (e.g. tensors, image grids) before committing —
   keep notebooks readable on GitHub.

Suggested starting notebooks:

| File | Question |
| --- | --- |
| `01_class_prevalence.ipynb` | How skewed is HAM10000 by class? |
| `02_metadata_overview.ipynb` | What do the `localization`, `age`, `sex`, `dataset` columns look like? |
| `03_subgroup_performance.ipynb` | Where do the bundled models under-perform? |
| `04_confidence_calibration.ipynb` | Are the bundled models well-calibrated per subgroup? |
