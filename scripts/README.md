# Bias-analysis scripts

CLI utilities that consume the trained models in `../models/`, a
HAM10000 metadata CSV, and the per-class validation folders, and write
CSV / PNG artefacts into `../results/`.

All scripts accept `--help` for the full argument list. Outputs go into
`results/` so they can be tracked in git alongside the code that produced
them.

| Script | Purpose | Key flags |
| --- | --- | --- |
| [`eval_subgroups.py`](eval_subgroups.py) | Run a model over the validation set, then compute per-subgroup top-1 accuracy + macro precision/recall. | `--weights`, `--metadata`, `--val-root`, `--group-by`, `--out` |
| [`class_balance_report.py`](class_balance_report.py) | Tabulate class prevalence in train / val and emit a stacked bar plot. | `--classify-root`, `--out-csv`, `--out-png` |
| [`leakage_check.py`](leakage_check.py) | Verify that no `lesion_id` appears in both train and val splits. | `--classify-root`, `--metadata`, `--out` |
| [`darken_skin_tone.py`](darken_skin_tone.py) | Generate Fitzpatrick V–VI synthetic recolourings of HAM10000 images via Stable Diffusion 1.5 + ControlNet (Canny), img2img. Slow (~30s/img on MPS) and at high strength SD hallucinates facial features on dermatoscopic close-ups. **Read [`SYNTHETIC_DARKENING_NOTES.md`](SYNTHETIC_DARKENING_NOTES.md) first.** | `--input-dir`, `--output-dir`, `--fitzpatrick`, `--strength`, `--controlnet-scale`, `--limit`, `--save-preview` |
| [`recolor_skin_lab.py`](recolor_skin_lab.py) | **Preferred** deterministic skin-tone shift in CIELAB space: detects lesion via Otsu, applies per-channel (L, a, b) offsets only to the skin region with a feathered boundary. Fast (~15 ms/img, no GPU), reproducible, lesion stays pixel-identical. | `--input-dir`, `--output-dir`, `--fitzpatrick`, `--no-mask`, `--mask-blur`, `--mask-dilate`, `--feather`, `--limit`, `--save-preview` |

## Conventions for new scripts

- Use `argparse` and accept `--out` (a path under `../results/`) rather
  than printing to stdout only.
- Take all data paths as flags; do not hardcode any path to the user's
  filesystem.
- Import heavy deps (`pandas`, `ultralytics`, `matplotlib`) inside
  `main()` so `--help` is fast and works without the full env installed.
- Keep one script = one responsibility. Compose via shell, not via
  growing-script monoliths.
