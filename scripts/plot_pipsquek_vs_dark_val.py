#!/usr/bin/env python3
"""Plot synthetic dark HAM10000 val vs real Pipsqueak comparison.

Reads:
  data/Pipsquek/results/dark_val_melanoma_metrics.csv
  data/Pipsquek/results/pipsquek_summary.csv

Writes under data/Pipsquek/results/:
  pipsquek_vs_dark_val_melanoma_recall.png/.pdf
  pipsquek_vs_dark_val_top1.png/.pdf
  pipsquek_vs_dark_val_grouped.png/.pdf

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/plot_pipsquek_vs_dark_val.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]
LIGHT_COLOR = "#4C78A8"
COMBINED_COLOR = "#F58518"
SYNTH_COLOR = "#4C78A8"
PIPS_COLOR = "#E45756"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent.parent / "data" / "Pipsquek" / "results"
    p.add_argument("--dark-csv", type=Path, default=root / "dark_val_melanoma_metrics.csv")
    p.add_argument("--pips-csv", type=Path, default=root / "pipsquek_summary.csv")
    p.add_argument("--out-dir", type=Path, default=root)
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def lookup(df, arch: str, setting: str, regime: str, col: str) -> float:
    sub = df[
        (df.architecture == arch)
        & (df.augmentation == setting)
        & (df.training_regime == regime)
    ]
    if sub.empty:
        raise KeyError((arch, setting, regime, col))
    return float(sub.iloc[0][col])


def save(fig, out_dir: Path, stem: str, dpi: int) -> None:
    import matplotlib.pyplot as plt

    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def two_panel_regime_chart(
    dark,
    pips,
    *,
    col: str,
    ylabel: str,
    left_title: str,
    right_title: str,
    suptitle: str,
):
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    panels = [
        (axes[0], dark, left_title),
        (axes[1], pips, right_title),
    ]
    for ax, src, title in panels:
        light_vals = [
            lookup(src, arch, setting, "Light-only HAM10000", col)
            for arch in ARCH_ORDER
            for setting in SETTING_ORDER
        ]
        comb_vals = [
            lookup(src, arch, setting, "Combined light+dark", col)
            for arch in ARCH_ORDER
            for setting in SETTING_ORDER
        ]
        bars_l = ax.bar(x - width / 2, light_vals, width, label="Light-only training", color=LIGHT_COLOR)
        bars_c = ax.bar(x + width / 2, comb_vals, width, label="Combined light+dark training", color=COMBINED_COLOR)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
        for sep in [2.5, 5.5]:
            ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
        for bars in (bars_l, bars_c):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=90,
                )
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=13, y=1.02)
    fig.tight_layout()
    return fig


def grouped_four_series(dark, pips, *, col: str, ylabel: str, title: str):
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.2
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    specs = [
        ("Light-only HAM10000", dark, LIGHT_COLOR, "Light-only · synthetic dark val"),
        ("Combined light+dark", dark, COMBINED_COLOR, "Combined · synthetic dark val"),
        ("Light-only HAM10000", pips, "#72B7B2", "Light-only · Pipsqueak"),
        ("Combined light+dark", pips, PIPS_COLOR, "Combined · Pipsqueak"),
    ]

    fig, ax = plt.subplots(figsize=(16, 7))
    for offset, (regime, src, color, legend) in zip(offsets, specs):
        vals = [
            lookup(src, arch, setting, regime, col)
            for arch in ARCH_ORDER
            for setting in SETTING_ORDER
        ]
        bars = ax.bar(x + offset, vals, width, label=legend, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                rotation=90,
            )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    return fig


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    import pandas as pd

    dark = pd.read_csv(args.dark_csv)
    pips = pd.read_csv(args.pips_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig_mel = two_panel_regime_chart(
        dark,
        pips,
        col="melanoma_recall",
        ylabel="Melanoma recall",
        left_title="Synthetic dark HAM10000 val\n(n=2,003; 223 melanoma)",
        right_title="Pipsqueak real dark skin\n(n=16; 9 melanoma)",
        suptitle="Melanoma recall: synthetic dark validation vs real Pipsqueak",
    )
    save(fig_mel, args.out_dir, "pipsquek_vs_dark_val_melanoma_recall", args.dpi)

    fig_top1 = two_panel_regime_chart(
        dark,
        pips,
        col="top1_accuracy",
        ylabel="Top-1 accuracy",
        left_title="Synthetic dark HAM10000 val\n(n=2,003)",
        right_title="Pipsqueak real dark skin\n(n=16)",
        suptitle="Top-1 accuracy: synthetic dark validation vs real Pipsqueak",
    )
    save(fig_top1, args.out_dir, "pipsquek_vs_dark_val_top1", args.dpi)

    fig_grp = grouped_four_series(
        dark,
        pips,
        col="melanoma_recall",
        ylabel="Melanoma recall",
        title="Melanoma recall on synthetic dark val vs Pipsqueak (same 18 checkpoints)",
    )
    save(fig_grp, args.out_dir, "pipsquek_vs_dark_val_grouped", args.dpi)

    # Dark-only highlight: one extra small figure with 3 regimes on both test sets.
    dark_only = dark[dark.training_regime == "Dark-only HAM10000"]
    pips_only = pips[pips.training_regime == "Dark-only HAM10000"]
    if not dark_only.empty and not pips_only.empty:
        import numpy as np

        regimes = ["Light-only HAM10000", "Combined light+dark", "Dark-only HAM10000"]
        regime_labels = ["Light-only", "Combined", "Dark-only"]
        # Use YOLOv8 Aug v2 for a like-for-like (dark-only is that setting).
        synth = [
            lookup(dark, "YOLOv8", "Aug v2", r, "melanoma_recall") for r in regimes
        ]
        real = [
            lookup(pips, "YOLOv8", "Aug v2", r, "melanoma_recall") for r in regimes
        ]
        x = np.arange(len(regimes))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8, 5.5))
        b1 = ax.bar(x - width / 2, synth, width, label="Synthetic dark val", color=SYNTH_COLOR)
        b2 = ax.bar(x + width / 2, real, width, label="Pipsqueak", color=PIPS_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.set_ylabel("Melanoma recall")
        ax.set_ylim(0, 1.08)
        ax.set_title("YOLOv8 Aug v2 — training regime vs real dark skin")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.02,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        fig.tight_layout()
        save(fig, args.out_dir, "pipsquek_vs_dark_val_yolov8_augv2_regimes", args.dpi)

    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
