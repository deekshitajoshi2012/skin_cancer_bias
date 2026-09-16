#!/usr/bin/env python3
"""Plot fair 18-model comparison from eval_fair_18models.py output.

Reads results/fair_18models_summary.csv and writes:
  results/fair_18models_light_val.png   — top-1 on HAM10000_classify/val
  results/fair_18models_dark_val.png    — top-1 on HAM10000_classify_dark/val
  results/fair_18models_both_val.png    — single chart: light+dark val for both regimes
  results/fair_18models_all_18.png      — all 18 models (light val)

Example
-------
    python scripts/plot_fair_18models_comparison.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]
LIGHT_COLOR = "#4C78A8"
COMBINED_COLOR = "#F58518"
LIGHT_VAL_COLOR = "#4C78A8"
DARK_VAL_COLOR = "#E45756"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("results/fair_18models_summary.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def grouped_regime_chart(summary, *, val_col: str, title: str, ylabel: str):
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.36

    light_vals = []
    combined_vals = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            base = summary[
                (summary.architecture == arch)
                & (summary.augmentation == setting)
                & (summary.training_regime == "Light-only HAM10000")
            ].iloc[0]
            comb = summary[
                (summary.architecture == arch)
                & (summary.augmentation == setting)
                & (summary.training_regime == "Combined light+dark")
            ].iloc[0]
            light_vals.append(base[val_col])
            combined_vals.append(comb[val_col])

    fig, ax = plt.subplots(figsize=(14, 6))
    bars_l = ax.bar(x - width / 2, light_vals, width, label="Light-only training", color=LIGHT_COLOR)
    bars_c = ax.bar(x + width / 2, combined_vals, width, label="Combined light+dark training", color=COMBINED_COLOR)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    for bars in (bars_l, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    return fig


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    import pandas as pd

    summary = pd.read_csv(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig_light = grouped_regime_chart(
        summary,
        val_col="light_top1",
        title="Fair comparison on light validation (HAM10000_classify/val, n≈2,003)",
        ylabel="Top-1 accuracy",
    )
    path_light = args.out_dir / "fair_18models_light_val.png"
    fig_light.savefig(path_light, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig_light)

    fig_dark = grouped_regime_chart(
        summary,
        val_col="dark_top1",
        title="Fair comparison on dark validation (HAM10000_classify_dark/val, n≈2,003)",
        ylabel="Top-1 accuracy",
    )
    path_dark = args.out_dir / "fair_18models_dark_val.png"
    fig_dark.savefig(path_dark, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig_dark)

    # Single chart: light val + dark val for both training regimes (4 bars per config).
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.2
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    bar_specs = [
        ("Light-only HAM10000", "light_top1", LIGHT_COLOR, "Light-only · light val"),
        ("Light-only HAM10000", "dark_top1", "#72B7B2", "Light-only · dark val"),
        ("Combined light+dark", "light_top1", COMBINED_COLOR, "Combined · light val"),
        ("Combined light+dark", "dark_top1", "#FF9DA6", "Combined · dark val"),
    ]

    fig, ax = plt.subplots(figsize=(16, 7))
    for offset, (regime, col, color, legend_label) in zip(offsets, bar_specs):
        vals = [
            summary[
                (summary.architecture == arch)
                & (summary.augmentation == setting)
                & (summary.training_regime == regime)
            ].iloc[0][col]
            for arch in ARCH_ORDER
            for setting in SETTING_ORDER
        ]
        bars = ax.bar(x + offset, vals, width, label=legend_label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
            )

    ax.set_ylabel("Top-1 accuracy")
    ax.set_title(
        "Fair inference on light and dark validation (same val sets for all 18 models, n≈2,003 each)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    path_both = args.out_dir / "fair_18models_both_val.png"
    fig.savefig(path_both, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # All 18 bars on light val.
    model_labels = []
    all_vals = []
    colors = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            for regime, color in [("Light-only HAM10000", LIGHT_COLOR), ("Combined light+dark", COMBINED_COLOR)]:
                row = summary[
                    (summary.architecture == arch)
                    & (summary.augmentation == setting)
                    & (summary.training_regime == regime)
                ].iloc[0]
                short = "light" if regime.startswith("Light-only") else "combined"
                model_labels.append(f"{arch}\n{setting}\n({short})")
                all_vals.append(row.light_top1)
                colors.append(color)

    fig2, ax2 = plt.subplots(figsize=(16, 6))
    x2 = np.arange(len(model_labels))
    bars = ax2.bar(x2, all_vals, color=colors, width=0.85)
    ax2.set_ylabel("Top-1 accuracy (light val)")
    ax2.set_title("All 18 models — fair inference on HAM10000_classify/val")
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
            Patch(facecolor=LIGHT_COLOR, label="Light-only training"),
            Patch(facecolor=COMBINED_COLOR, label="Combined light+dark training"),
        ],
        loc="upper right",
    )
    fig2.tight_layout()
    path_all = args.out_dir / "fair_18models_all_18_light_val.png"
    fig2.savefig(path_all, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig2)

    print(f"Wrote {path_light}")
    print(f"Wrote {path_dark}")
    print(f"Wrote {path_both}")
    print(f"Wrote {path_all}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
