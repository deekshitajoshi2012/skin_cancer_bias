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
| [`recolor_skin_controlnet.py`](recolor_skin_controlnet.py) | Closest generative analogue of LAB recolor: SD 1.5 + brightness/recolor ControlNet (`latentcat/control_v1p_sd15_brightness`) img2img at low strength. Conditions on luminance rather than Canny so the model paints colour onto existing structure. Optional `--lab-dir` / `--canny-dir` write 4-up comparisons. | `--input-dir`, `--output-dir`, `--fitzpatrick`, `--strength`, `--control-mode`, `--preserve-lesion`, `--lab-dir`, `--canny-dir`, `--limit`, `--save-preview` |
| [`recolor_skin_gemini.py`](recolor_skin_gemini.py) | Batch Gemini 3 Pro Image Preview (Nano Banana Pro) edit: original + LAB references, same prompt family as the Cursor smoke run. Resume-safe. Needs `GEMINI_API_KEY`. **Not** a substitute for LAB. | `--input-dir`, `--lab-dir`, `--output-dir`, `--recursive`, `--fitzpatrick`, `--limit`, `--sleep`, `--dry-run` |
| [`recolor_skin_qwen.py`](recolor_skin_qwen.py) | Same recipe via Qwen-Image-Edit on DashScope (`qwen-image-edit-plus` or `qwen-image-3.0-pro`). Needs `DASHSCOPE_API_KEY`. DeepSeek cannot do image edit. | `--input-dir`, `--lab-dir`, `--output-dir`, `--model`, `--region`, `--limit`, `--sleep`, `--dry-run` |
| [`recolor_skin_instructpix2pix.py`](recolor_skin_instructpix2pix.py) | Local InstructPix2Pix (`timbrooks/instruct-pix2pix`), no API key. Default: `--model-input lab` (start from LAB-dark images) + `--preserve-lesion`. First run downloads ~5 GB. | `--input-dir`, `--lab-dir`, `--output-dir`, `--model-input`, `--preserve-lesion`, `--one-per-class`, `--image-guidance`, `--limit`, `--save-preview` |
| [`build_ham10000_ip2p_dark.py`](build_ham10000_ip2p_dark.py) | Build `HAM10000_classify_ip2p_dark/` (or a 7-image `--smoke` run). Resume-safe. | `--smoke`, `--overwrite` |
| [`recolor_skin_lab.py`](recolor_skin_lab.py) | **Preferred** deterministic skin-tone shift in CIELAB space: detects lesion via Otsu, applies per-channel (L, a, b) offsets only to the skin region with a feathered boundary. Fast (~15 ms/img, no GPU), reproducible, lesion stays pixel-identical. | `--input-dir`, `--output-dir`, `--fitzpatrick`, `--no-mask`, `--mask-blur`, `--mask-dilate`, `--feather`, `--limit`, `--save-preview` |
| [`build_classify_aug_v1.py`](build_classify_aug_v1.py) | Uniform ×7 geometric/photometric expansion of a classify folder (dark or light). | `--source`, `--output` |
| [`build_classify_aug_v2.py`](build_classify_aug_v2.py) | Class-balanced synthesis to the majority `nv` count per split. | `--source`, `--output` |
| [`combine_classify_datasets.py`](combine_classify_datasets.py) | Merge light + dark classify roots; dark copies get a `_dark` filename suffix. | `--light`, `--dark`, `--output` |
| [`train_yolov8_combined.py`](train_yolov8_combined.py) (and `_aug_v1` / `_aug_v2`, plus YOLO11 / YOLOv26 counterparts) | Train a classifier on a combined light+dark dataset. | `--resume`, plus flags from parent `common_classify` |
| [`train_yolov8_dark_aug_v2.py`](train_yolov8_dark_aug_v2.py) | Dark-only control: train YOLOv8 on `HAM10000_classify_dark_aug_v2`. | `--resume` |
| [`eval_skin_tone_comparison.py`](eval_skin_tone_comparison.py) | 9 light-only models on light vs synthetic-dark val. | `--val-light`, `--val-dark` |
| [`eval_fair_18models.py`](eval_fair_18models.py) | 18 checkpoints (light-only + combined) on the same two val sets. | `--val-light`, `--val-dark` |
| [`plot_fair_18models_comparison.py`](plot_fair_18models_comparison.py) | Bar charts from the 18-model eval CSV. | `--csv`, `--out-dir` |
| [`eval_pipsquek.py`](eval_pipsquek.py) | 18 models on the 16-image Pipsqueak dark-skin set. | `--data-dir` |
| [`eval_dark_val_vs_pipsquek.py`](eval_dark_val_vs_pipsquek.py) | Melanoma recall on synthetic dark val vs Pipsqueak. | `--val-dark`, `--pipsquek-dir` |
| [`plot_pipsquek_vs_dark_val.py`](plot_pipsquek_vs_dark_val.py) | Comparison figures for synthetic dark val vs Pipsqueak. | `--dark-csv`, `--pips-csv` |
| [`process_archive_dataset.py`](process_archive_dataset.py) | Sort an external clinical-photo zip by skin tone and eval dark subset. | `--archive-zip` |

## Conventions for new scripts

- Use `argparse` and accept `--out` (a path under `../results/`) rather
  than printing to stdout only.
- Take all data paths as flags; do not hardcode any path to the user's
  filesystem.
- Import heavy deps (`pandas`, `ultralytics`, `matplotlib`) inside
  `main()` so `--help` is fast and works without the full env installed.
- Keep one script = one responsibility. Compose via shell, not via
  growing-script monoliths.
