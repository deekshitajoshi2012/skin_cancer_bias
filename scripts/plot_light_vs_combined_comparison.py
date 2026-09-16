#!/usr/bin/env python3
"""Compare 9 light-only HAM10000 models vs 9 combined (light+dark) models.

Baseline (light-only training): checkpoints in ../models/ — metrics from the
original study (best val top-1 on HAM10000_classify/val).

Combined (light+dark training): checkpoints in trained_results/ — best val top-1
from each run's results.csv (mixed light+dark validation; set size varies).

Writes:
  results/light_vs_combined_comparison.csv
  results/light_vs_combined_comparison.png
  results/light_vs_combined_comparison_bars.png  (grouped bar chart, 18 models)

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/plot_light_vs_combined_comparison.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]

# Original light-only HAM10000 training (paper / README Table 1 top-1).
BASELINE_TOP1: dict[tuple[str, str], float] = {
    ("YOLOv8", "No aug"): 0.887,
    ("YOLOv8", "Aug v1"): 0.885,
    ("YOLOv8", "Aug v2"): 0.833,
    ("YOLO11", "No aug"): 0.883,
    ("YOLO11", "Aug v1"): 0.887,
    ("YOLO11", "Aug v2"): 0.835,
    ("YOLOv26", "No aug"): 0.905,
    ("YOLOv26", "Aug v1"): 0.825,
    ("YOLOv26", "Aug v2"): 0.856,
}

COMBINED_ARCHIVE: dict[tuple[str, str], str] = {
    ("YOLOv8", "No aug"): "ham10000_classify_combined",
    ("YOLOv8", "Aug v1"): "ham10000_classify_combined_aug_v1",
    ("YOLOv8", "Aug v2"): "ham10000_classify_combined_aug_v2",
    ("YOLO11", "No aug"): "ham10000_classify_combined_y11",
    ("YOLO11", "Aug v1"): "ham10000_classify_combined_aug_v1_y11",
    ("YOLO11", "Aug v2"): "ham10000_classify_combined_aug_v2_y11",
    ("YOLOv26", "No aug"): "ham10000_classify_combined_y26",
    ("YOLOv26", "Aug v1"): "ham10000_classify_combined_aug_v1_y26",
    ("YOLOv26", "Aug v2"): "ham10000_classify_combined_aug_v2_y26",
}


def best_top1_from_results_csv(path: Path) -> float:
    rows = list(csv.DictReader(path.open(newline="")))
    if not rows:
        raise ValueError(f"Empty results: {path}")
    return max(float(r["metrics/accuracy_top1"]) for r in rows)


def collect_rows(bias_root: Path) -> list[dict]:
    archive = bias_root / "trained_results"
    rows: list[dict] = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            key = (arch, setting)
            combined_dir = archive / COMBINED_ARCHIVE[key]
            combined_csv = combined_dir / "results.csv"
            if not combined_csv.is_file():
                raise FileNotFoundError(combined_csv)
            rows.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Light-only HAM10000",
                    "top1_accuracy": BASELINE_TOP1[key],
                    "val_description": "HAM10000_classify/val (light, n≈2,003)",
                    "checkpoint": f"models/{arch.lower().replace('yolo', 'yolo')}_...",
                }
            )
            rows.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Combined light+dark",
                    "top1_accuracy": best_top1_from_results_csv(combined_csv),
                    "val_description": f"{combined_dir.name} mixed val",
                    "checkpoint": str(combined_dir / "best.pt"),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bias-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <bias-root>/results",
    )
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    bias_root = args.bias_root.resolve()
    out_dir = (args.out_dir or bias_root / "results").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(bias_root)
    csv_path = out_dir / "light_vs_combined_comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "architecture",
                "augmentation",
                "training_regime",
                "top1_accuracy",
                "val_description",
                "checkpoint",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.36

    light_vals = [BASELINE_TOP1[(arch, s)] for arch in ARCH_ORDER for s in SETTING_ORDER]
    combined_vals = [
        best_top1_from_results_csv(bias_root / "trained_results" / COMBINED_ARCHIVE[(arch, s)] / "results.csv")
        for arch in ARCH_ORDER
        for s in SETTING_ORDER
    ]

    light_color = "#4C78A8"
    combined_color = "#F58518"

    fig, ax = plt.subplots(figsize=(14, 6))
    bars_l = ax.bar(x - width / 2, light_vals, width, label="Light-only HAM10000 (baseline)", color=light_color)
    bars_c = ax.bar(x + width / 2, combined_vals, width, label="Combined light+dark training", color=combined_color)

    ax.set_ylabel("Best validation top-1 accuracy")
    ax.set_title("18-model comparison: light-only vs combined light+dark training")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    for bars in (bars_l, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    fig.text(
        0.5,
        0.01,
        "Note: validation sets differ (light-only val vs mixed light+dark val). Metrics are not directly rank-comparable.",
        ha="center",
        fontsize=8,
        color="gray",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    png_path = out_dir / "light_vs_combined_comparison.png"
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # All 18 models in model order (alternating baseline then combined per config).
    fig2, ax2 = plt.subplots(figsize=(16, 6))
    model_labels = []
    all_vals = []
    colors = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            model_labels.append(f"{arch} {setting}\n(light)")
            all_vals.append(BASELINE_TOP1[(arch, setting)])
            colors.append(light_color)
            model_labels.append(f"{arch} {setting}\n(combined)")
            all_vals.append(
                best_top1_from_results_csv(
                    bias_root / "trained_results" / COMBINED_ARCHIVE[(arch, setting)] / "results.csv"
                )
            )
            colors.append(combined_color)

    x2 = np.arange(len(model_labels))
    bars = ax2.bar(x2, all_vals, color=colors, width=0.85)
    ax2.set_ylabel("Best validation top-1 accuracy")
    ax2.set_title("All 18 models: baseline light-only vs combined light+dark")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(model_labels, fontsize=7, rotation=45, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=6)

    from matplotlib.patches import Patch

    ax2.legend(
        handles=[
            Patch(facecolor=light_color, label="Light-only HAM10000"),
            Patch(facecolor=combined_color, label="Combined light+dark"),
        ],
        loc="upper right",
    )
    fig2.tight_layout()
    bars_path = out_dir / "light_vs_combined_comparison_bars.png"
    fig2.savefig(bars_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig2)

    print(f"Wrote {csv_path}")
    print(f"Wrote {png_path}")
    print(f"Wrote {bars_path}")


if __name__ == "__main__":
    main()
