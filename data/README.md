# `data/` — cached intermediates

This folder is for **intermediate, derived data** produced by the bias scripts
(e.g. per-image prediction CSVs, subgroup-joined tables).

Raw HAM10000 images do **not** belong here — they live at the repo root in
`HAM10000/` and `HAM10000_classify/`, which are gitignored.

Large binary files in this folder are excluded from git by the local
`.gitignore` below. Only small CSVs and JSON manifests are tracked.
