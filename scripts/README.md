# Bias-analysis scripts

CLI utilities that consume the trained models in `../../models/`, the HAM10000
metadata CSV, and the per-class validation folders, and produce CSV / PNG
artefacts in `../results/`.

| Script | Purpose |
| --- | --- |
| `eval_subgroups.py` | Run a model over the validation set and compute per-subgroup metrics (group by any metadata column: `localization`, `sex`, `age`, `dataset`, etc.). |
| `class_balance_report.py` | Tabulate class prevalence in train / val splits and produce a stacked bar plot. |
| `leakage_check.py` | Verify that no `lesion_id` appears in both train and val splits. |

Run each script with `--help` to see its full argument list. Outputs are
written under `Skin_Cancer_Bias/results/` so they can be tracked in git.
