#!/usr/bin/env python3
"""Generate Skin_Cancer_Bias pipeline architecture diagram.

Writes:
  docs/figures/skin_cancer_bias_architecture.png
  docs/figures/skin_cancer_bias_architecture.pdf
  results/skin_cancer_bias_architecture.png

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/plot_architecture_diagram.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(ax, x, y, w, h, text, *, fc, ec="#333333", fontsize=8, bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        weight=weight,
        wrap=True,
    )
    return patch


def arrow(ax, x1, y1, x2, y2, *, color="#555555"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.2,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "docs" / "figures",
    )
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Colors
    c_data = "#E8F4FC"
    c_proc = "#FFF3E0"
    c_train_l = "#BBDEFB"
    c_train_c = "#FFE0B2"
    c_eval = "#E8F5E9"
    c_out = "#F3E5F5"

    ax.text(
        8,
        9.55,
        "Skin Cancer Bias (Skin_Cancer_Bias) — End-to-End Architecture",
        ha="center",
        va="center",
        fontsize=14,
        weight="bold",
    )
    ax.text(
        8,
        9.15,
        "HAM10000 seven-class lesion classification · YOLOv8 / YOLO11 / YOLO26 · Light vs synthetic dark skin",
        ha="center",
        va="center",
        fontsize=9,
        color="#444444",
    )

    # --- Row 1: Source data ---
    box(ax, 0.4, 7.5, 2.6, 1.0, "HAM10000_classify\n(light only)\n8,012 train / 2,003 val", fc=c_data, bold=True)
    box(ax, 3.3, 7.5, 2.4, 1.0, "Parent repo\nbaseline checkpoints\nmodels/*.pt (×9)", fc=c_train_l)

    # --- Row 2: Data synthesis ---
    box(ax, 0.4, 5.8, 2.6, 1.0, "recolor_skin_lab.py\nOtsu mask + LAB\nFitzpatrick VI dark skin", fc=c_proc)
    box(ax, 3.3, 5.8, 2.4, 1.0, "HAM10000_classify_dark\n(synthetic dark val\nstress test)", fc=c_data)
    box(ax, 6.1, 5.8, 2.6, 1.0, "combine_classify_datasets.py\nlight + _dark pairs", fc=c_proc)
    box(ax, 9.0, 5.8, 2.8, 1.0, "HAM10000_classify_combined\n16,024 train / 4,006 val", fc=c_data, bold=True)

    arrow(ax, 1.7, 7.5, 1.7, 6.8)
    arrow(ax, 2.9, 6.3, 3.3, 6.3)
    arrow(ax, 1.7, 7.5, 7.4, 6.8)
    arrow(ax, 4.5, 7.5, 7.4, 6.8)
    arrow(ax, 8.7, 6.3, 9.0, 6.3)

    # --- Row 3: Augmentation branches ---
    box(ax, 9.0, 4.2, 2.8, 0.85, "combined (no aug)", fc=c_data, fontsize=7.5)
    box(ax, 12.0, 4.2, 3.5, 0.85, "combined_aug_v1\n112,168 / 28,042", fc=c_data, fontsize=7.5)
    box(ax, 9.0, 3.1, 2.8, 0.85, "combined_aug_v2\n75,096 / 18,774", fc=c_data, fontsize=7.5)

    arrow(ax, 10.4, 5.8, 10.4, 5.05)
    arrow(ax, 10.4, 5.8, 13.75, 5.05)
    arrow(ax, 10.4, 5.8, 10.4, 3.95)

    # --- Row 4: Training grids ---
    box(
        ax,
        0.3,
        1.0,
        4.5,
        1.55,
        "Baseline training (parent repo)\n9 models: YOLOv8 / YOLO11 / YOLO26\n× no aug · aug v1 · aug v2\nTrained on light-only HAM10000",
        fc=c_train_l,
        fontsize=8,
    )
    box(
        ax,
        5.2,
        1.0,
        5.0,
        1.55,
        "Combined training (Skin_Cancer_Bias)\n9 models: same architectures & aug grid\nTrained on light+dark combined data\ntrained_results/*/best.pt",
        fc=c_train_c,
        fontsize=8,
        bold=True,
    )
    box(
        ax,
        10.6,
        1.0,
        5.1,
        1.55,
        "Ultralytics classify\nyolov8n-cls · yolo11n-cls · yolo26n-cls\n100 epochs · 224×224 · batch 64\nMPS/CUDA",
        fc="#EEEEEE",
        fontsize=8,
    )

    arrow(ax, 4.5, 7.5, 2.5, 2.55)
    arrow(ax, 10.4, 3.1, 7.5, 2.55)
    arrow(ax, 13.75, 4.2, 8.5, 2.55)
    arrow(ax, 10.4, 4.2, 7.2, 2.55)

    # --- Row 5: Evaluation ---
    box(
        ax,
        0.3,
        3.5,
        3.2,
        1.35,
        "Fair evaluation\n eval_fair_18models.py\nAll 18 checkpoints →\nsame light & dark val (2,003 each)",
        fc=c_eval,
        fontsize=7.5,
        bold=True,
    )
    box(
        ax,
        0.3,
        5.0,
        3.2,
        0.75,
        "Skin-tone stress test\n eval_skin_tone_comparison.py\n9 baseline models only",
        fc=c_eval,
        fontsize=7.5,
    )

    arrow(ax, 2.5, 2.55, 1.9, 4.85)
    arrow(ax, 7.5, 2.55, 1.9, 4.85)
    arrow(ax, 2.5, 2.55, 1.9, 5.75)

    # --- Outputs ---
    box(
        ax,
        12.2,
        6.5,
        3.5,
        2.3,
        "Outputs\n• results/fair_18models_*.csv/png\n• results/skin_tone_*.png\n• trained_results/ (weights, CM)\n• docs/ research paper (LaTeX)\n• 18-model fair comparison",
        fc=c_out,
        fontsize=8,
    )
    arrow(ax, 3.5, 4.15, 12.2, 7.5)
    arrow(ax, 7.5, 2.55, 13.0, 6.5)

    # Legend
    legend_y = 0.25
    for i, (label, color) in enumerate(
        [
            ("Data", c_data),
            ("Processing", c_proc),
            ("Baseline train", c_train_l),
            ("Combined train", c_train_c),
            ("Evaluation", c_eval),
            ("Outputs", c_out),
        ]
    ):
        x = 0.5 + i * 2.6
        box(ax, x, legend_y, 0.35, 0.25, "", fc=color, fontsize=1)
        ax.text(x + 0.45, legend_y + 0.12, label, va="center", fontsize=8)

    fig.tight_layout(pad=0.3)
    png = args.out_dir / "skin_cancer_bias_architecture.png"
    pdf = args.out_dir / "skin_cancer_bias_architecture.pdf"
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(results_dir / "skin_cancer_bias_architecture.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(f"Wrote {results_dir / 'skin_cancer_bias_architecture.png'}")


if __name__ == "__main__":
    main()
