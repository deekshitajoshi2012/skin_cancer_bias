# `data/` — local cache for intermediates

This folder holds **derived data** produced by the scripts and notebooks —
per-image prediction CSVs, subgroup-joined tables, downsized image grids
used in figures, etc.

Raw HAM10000 images do **not** belong here. They live wherever you keep
the dataset on disk; pass their location to the scripts via
`--metadata`, `--val-root`, `--classify-root`, etc.

Large binary files in this folder (`*.jpg`, `*.png`, `*.npy`, `*.npz`,
`*.parquet`, …) are excluded from git via the repo-root `.gitignore`.
Only small CSVs, JSON manifests, and this README are tracked.
