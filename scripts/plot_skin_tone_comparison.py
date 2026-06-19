#!/usr/bin/env python3
"""Plot light vs dark validation metrics from skin_tone_comparison.csv.

Example
-------
    python scripts/plot_skin_tone_comparison.py \\
        --csv results/skin_tone_comparison.csv \\
        --out-dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

SETTING_ORDER = ["HAM10000 no-aug", "Augmentation v1", "Augmentation v2"]
SETTING_LABELS = {"HAM10000 no-aug": "No aug", "Augmentation v1": "Aug v1", "Augmentation v2": "Aug v2"}
ARCH_ORDER = ["YOLOv8", "YOLOv11", "YOLOv26"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("results/skin_tone_comparison.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    df = pd.read_csv(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Build wide table keyed by (architecture, setting).
    rows = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            sub = df[(df.architecture == arch) & (df.training_setting == setting)]
            light = sub[sub.skin_tone == "light"].iloc[0]
            dark = sub[sub.skin_tone == "dark"].iloc[0]
            rows.append(
                {
                    "label": f"{arch}\n{SETTING_LABELS[setting]}",
                    "arch": arch,
                    "setting": setting,
                    "light_top1": light.top1_accuracy,
                    "dark_top1": dark.top1_accuracy,
                    "light_macro_p": light.macro_precision,
                    "dark_macro_p": dark.macro_precision,
                    "light_macro_r": light.macro_recall,
                    "dark_macro_r": dark.macro_recall,
                }
            )
    wide = pd.DataFrame(rows)

    metrics = [
        ("top1_accuracy", "light_top1", "dark_top1", "Top-1 accuracy"),
        ("macro_precision", "light_macro_p", "dark_macro_p", "Macro precision"),
        ("macro_recall", "light_macro_r", "dark_macro_r", "Macro recall"),
    ]

    x = np.arange(len(wide))
    width = 0.36
    light_color = "#4C78A8"
    dark_color = "#E45756"

    for stem, light_col, dark_col, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        bars_l = ax.bar(x - width / 2, wide[light_col], width, label="Light skin (original val)", color=light_color)
        bars_d = ax.bar(x + width / 2, wide[dark_col], width, label="Dark skin (LAB recolor val)", color=dark_color)

        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}: pre-trained models on light vs dark validation (n=2,003)")
        ax.set_xticks(x)
        ax.set_xticklabels(wide["label"], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.axhline(1.0, color="gray", linewidth=0.5, alpha=0.4)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(axis="y", alpha=0.25)

        for bars in (bars_l, bars_d):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

        # Vertical separators between architecture groups.
        for sep in [2.5, 5.5]:
            ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")

        fig.tight_layout()
        png = args.out_dir / f"skin_tone_{stem}.png"
        pdf = args.out_dir / f"skin_tone_{stem}.pdf"
        fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {png}")
        print(f"Wrote {pdf}")

    # Combined 3-panel figure.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    for ax, (_, light_col, dark_col, ylabel) in zip(axes, metrics):
        ax.bar(x - width / 2, wide[light_col], width, label="Light", color=light_color)
        ax.bar(x + width / 2, wide[dark_col], width, label="Dark", color=dark_color)
        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(wide["label"], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
        for sep in [2.5, 5.5]:
            ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    axes[0].set_ylabel("Score")
    axes[2].legend(loc="upper right")
    fig.suptitle("Inference on light vs dark validation (9 pre-trained models)", y=1.02, fontsize=12)
    fig.tight_layout()
    combined_png = args.out_dir / "skin_tone_comparison_bars.png"
    combined_pdf = args.out_dir / "skin_tone_comparison_bars.pdf"
    fig.savefig(combined_png, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(combined_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {combined_png}")
    print(f"Wrote {combined_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
