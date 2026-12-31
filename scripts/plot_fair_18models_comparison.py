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
    p.add_argument(
        "--qwen-csv",
        type=Path,
        default=Path("results/fair_18models_qwen_dark_inference.csv"),
        help="Inference CSV from eval_fair_18models.py --val-extra qwen_dark=...",
    )
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def merge_qwen_dark(summary, qwen_csv: Path):
    import pandas as pd

    if not qwen_csv.is_file():
        return summary, False
    qwen = pd.read_csv(qwen_csv)
    qwen = qwen[qwen.skin_tone.astype(str).str.contains("qwen", case=False, na=False)].copy()
    if qwen.empty:
        return summary, False
    qwen = (
        qwen.groupby(["architecture", "augmentation", "training_regime"], as_index=False)
        .agg(qwen_dark_top1=("top1_accuracy", "mean"))
    )
    merged = summary.merge(qwen, on=["architecture", "augmentation", "training_regime"], how="left")
    extra = qwen.merge(
        summary[["architecture", "augmentation", "training_regime"]],
        on=["architecture", "augmentation", "training_regime"],
        how="left",
        indicator=True,
    )
    extra = extra[extra["_merge"] == "left_only"].drop(columns=["_merge"])
    if not extra.empty:
        merged = pd.concat([merged, extra], ignore_index=True)
    return merged, True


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
    bars_c = ax.bar(
        x + width / 2,
        combined_vals,
        width,
        label="Combined-LAB training (original + CIELAB dark)",
        color=COMBINED_COLOR,
    )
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
    summary, has_qwen = merge_qwen_dark(summary, args.qwen_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if has_qwen:
        summary.to_csv(args.out_dir / "fair_18models_summary_with_qwen_dark.csv", index=False)

    fig_light = grouped_regime_chart(
        summary,
        val_col="light_top1",
        title="Fair comparison on original light validation (HAM10000_classify/val, N=2,003)",
        ylabel="Top-1 accuracy",
    )
    path_light = args.out_dir / "fair_18models_light_val.png"
    fig_light.savefig(path_light, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig_light)

    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))

    if has_qwen:
        fig_dark, ax_dark = plt.subplots(figsize=(16, 7))
        width_d = 0.18
        dark_specs = [
            ("Light-only HAM10000", "dark_top1", LIGHT_COLOR, "Light-only · LAB-dark"),
            ("Combined light+dark", "dark_top1", COMBINED_COLOR, "Combined-LAB · LAB-dark"),
            ("Light-only HAM10000", "qwen_dark_top1", "#72B7B2", "Light-only · Qwen-dark"),
            ("Combined light+dark", "qwen_dark_top1", "#FF9DA6", "Combined-LAB · Qwen-dark"),
        ]
        if summary["training_regime"].eq("Combined Qwen-sharp").any():
            dark_specs.append(
                ("Combined Qwen-sharp", "qwen_dark_top1", "#B279A2", "Combined-Qwen · Qwen-dark")
            )
        n_d = len(dark_specs)
        offsets_d = (np.arange(n_d) - (n_d - 1) / 2) * width_d
        for offset, (regime, col, color, legend_label) in zip(offsets_d, dark_specs):
            vals = []
            for arch in ARCH_ORDER:
                for setting in SETTING_ORDER:
                    row = summary[
                        (summary.architecture == arch)
                        & (summary.augmentation == setting)
                        & (summary.training_regime == regime)
                    ]
                    vals.append(float(row.iloc[0][col]) if not row.empty and pd.notna(row.iloc[0][col]) else 0.0)
            bars = ax_dark.bar(x + offset, vals, width_d, label=legend_label, color=color)
            for bar in bars:
                h = bar.get_height()
                ax_dark.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.008,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=90,
                )
        ax_dark.set_ylabel("Top-1 accuracy")
        ax_dark.set_title(
            "Fair dark validation: LAB (HAM10000_classify_dark) vs Qwen-sharp "
            "(HAM10000_classify_qwen_sharp_dark), N=2,003 each"
        )
        ax_dark.set_xticks(x)
        ax_dark.set_xticklabels(labels, fontsize=9)
        ax_dark.set_ylim(0, 1.12)
        ax_dark.grid(axis="y", alpha=0.3)
        ax_dark.legend(loc="upper right", ncol=2, fontsize=8)
        for sep in [2.5, 5.5]:
            ax_dark.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
        fig_dark.tight_layout()
        path_dark = args.out_dir / "fair_18models_dark_val.png"
        fig_dark.savefig(path_dark, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig_dark)
    else:
        fig_dark = grouped_regime_chart(
            summary,
            val_col="dark_top1",
            title="Fair comparison on LAB-dark validation (HAM10000_classify_dark/val, CIELAB Fitzpatrick VI, N=2,003)",
            ylabel="Top-1 accuracy",
        )
        path_dark = args.out_dir / "fair_18models_dark_val.png"
        fig_dark.savefig(path_dark, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig_dark)

    # Combined comparison: light val + LAB-dark (+ Qwen-dark when available).
    if has_qwen:
        width = 0.13
        bar_specs = [
            ("Light-only HAM10000", "light_top1", LIGHT_COLOR, "Light-only · original light val"),
            ("Light-only HAM10000", "dark_top1", "#72B7B2", "Light-only · LAB-dark val"),
            ("Light-only HAM10000", "qwen_dark_top1", "#54A24B", "Light-only · Qwen-dark val"),
            ("Combined light+dark", "light_top1", COMBINED_COLOR, "Combined-LAB · original light val"),
            ("Combined light+dark", "dark_top1", "#FF9DA6", "Combined-LAB · LAB-dark val"),
            ("Combined light+dark", "qwen_dark_top1", "#B279A2", "Combined-LAB · Qwen-dark val"),
        ]
    else:
        width = 0.2
        bar_specs = [
            ("Light-only HAM10000", "light_top1", LIGHT_COLOR, "Light-only · original light val"),
            ("Light-only HAM10000", "dark_top1", "#72B7B2", "Light-only · LAB-dark val"),
            ("Combined light+dark", "light_top1", COMBINED_COLOR, "Combined-LAB · original light val"),
            ("Combined light+dark", "dark_top1", "#FF9DA6", "Combined-LAB · LAB-dark val"),
        ]
    offsets = (np.arange(len(bar_specs)) - (len(bar_specs) - 1) / 2) * width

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
        "Fair inference on original light val, LAB-dark val, and Qwen-dark val (N=2,003 each)"
        if has_qwen
        else "Fair inference: original light val vs LAB-dark val (N=2,003 each)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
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
            Patch(facecolor=COMBINED_COLOR, label="Combined-LAB training"),
        ],
        loc="upper right",
    )
    fig2.tight_layout()
    path_all = args.out_dir / "fair_18models_all_18_light_val.png"
    fig2.savefig(path_all, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig2)

    # Combined-LAB models: original light val vs LAB-dark vs Qwen-dark.
    comb_light = []
    comb_dark = []
    comb_qwen = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            comb = summary[
                (summary.architecture == arch)
                & (summary.augmentation == setting)
                & (summary.training_regime == "Combined light+dark")
            ].iloc[0]
            comb_light.append(comb.light_top1)
            comb_dark.append(comb.dark_top1)
            comb_qwen.append(comb.qwen_dark_top1 if has_qwen and pd.notna(comb.get("qwen_dark_top1")) else None)

    fig_gap, ax_gap = plt.subplots(figsize=(14, 6))
    if has_qwen:
        width_g = 0.26
        bars_groups = [
            (x - width_g, comb_light, LIGHT_COLOR, "Original light val (HAM10000_classify/val)"),
            (x, comb_dark, COMBINED_COLOR, "LAB-dark val (HAM10000_classify_dark)"),
            (x + width_g, comb_qwen, "#B279A2", "Qwen-dark val (HAM10000_classify_qwen_sharp_dark)"),
        ]
        title_gap = "Combined-LAB models: original light vs LAB-dark vs Qwen-dark val (N=2,003 each)"
    else:
        width_g = 0.36
        bars_groups = [
            (x - width_g / 2, comb_light, LIGHT_COLOR, "Original light val (HAM10000_classify/val)"),
            (x + width_g / 2, comb_dark, COMBINED_COLOR, "LAB-dark val (HAM10000_classify_dark)"),
        ]
        title_gap = "Combined-LAB models: original light val vs LAB-dark val (N=2,003 each)"
    all_gap_bars = []
    for xpos, vals, color, legend_label in bars_groups:
        bars = ax_gap.bar(xpos, vals, width_g, label=legend_label, color=color)
        all_gap_bars.append(bars)
    ax_gap.set_ylabel("Top-1 accuracy")
    ax_gap.set_title(title_gap)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(labels, fontsize=9)
    ax_gap.set_ylim(0, 1.08)
    ax_gap.legend(loc="upper right", fontsize=8)
    ax_gap.grid(axis="y", alpha=0.3)
    for bars in all_gap_bars:
        for bar in bars:
            h = bar.get_height()
            ax_gap.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    for sep in [2.5, 5.5]:
        ax_gap.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig_gap.tight_layout()
    path_gap = args.out_dir / "combined_lab_fair_skin_tone_gap.png"
    fig_gap.savefig(path_gap, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig_gap)

    print(f"Wrote {path_light}")
    print(f"Wrote {path_dark}")
    print(f"Wrote {path_both}")
    print(f"Wrote {path_all}")
    print(f"Wrote {path_gap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
