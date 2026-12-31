#!/usr/bin/env python3
"""One graph per validation set: all trained regimes on that val.

Reads long-form inference CSVs and writes:
  all_models_on_light_val.png
  all_models_on_lab_dark_val.png
  all_models_on_qwen_dark_val.png
  all_models_on_combined_lab_val.png
  all_models_on_combined_qwen_val.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]
REGIMES = [
    ("Light-only HAM10000", "Light-only", "#4C78A8"),
    ("Combined light+dark", "Combined-LAB", "#F58518"),
    ("Combined Qwen-sharp", "Combined-Qwen", "#B279A2"),
]

SPLIT_FIGS = [
    (
        "light",
        "all_models_on_light_val.png",
        "All trained models on original light val (HAM10000_classify/val, N=2,003)",
    ),
    (
        "dark",
        "all_models_on_lab_dark_val.png",
        "All trained models on LAB-dark val (HAM10000_classify_dark/val, N=2,003)",
    ),
    (
        "qwen_dark",
        "all_models_on_qwen_dark_val.png",
        "All trained models on Qwen-dark val (HAM10000_classify_qwen_sharp_dark/val, N=2,003)",
    ),
    (
        "combined_lab",
        "all_models_on_combined_lab_val.png",
        "All trained models on combined-LAB val (HAM10000_classify_combined/val, N=4,006)",
    ),
    (
        "combined_qwen",
        "all_models_on_combined_qwen_val.png",
        "All trained models on combined-Qwen val (HAM10000_classify_qwen_sharp_combined/val, N=4,006)",
    ),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("csvs", nargs="+", type=Path)
    return p.parse_args()


def load_frames(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if "skin_tone" not in df.columns or "top1_accuracy" not in df.columns:
            continue
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No usable inference CSVs")
    df = pd.concat(frames, ignore_index=True)
    df["skin_tone"] = df["skin_tone"].astype(str).str.strip()
    df = df.drop_duplicates(
        subset=["architecture", "augmentation", "training_regime", "skin_tone"],
        keep="last",
    )
    return df


METRICS = [
    ("top1_accuracy", "Top-1 accuracy", "", 1.12),
    ("macro_precision", "Macro precision", "_precision", 1.12),
    ("macro_recall", "Macro recall", "_recall", 1.12),
    ("macro_f1", "Macro F1", "_f1", 1.12),
]


def plot_split(
    df: pd.DataFrame,
    split: str,
    title: str,
    out_path: Path,
    dpi: int,
    *,
    col: str = "top1_accuracy",
    ylabel: str = "Top-1 accuracy",
    ylim: float = 1.12,
) -> bool:
    import matplotlib.pyplot as plt
    import numpy as np

    sub = df[df.skin_tone == split].copy()
    if sub.empty or col not in sub.columns:
        print(f"skip {split} {col}: no rows")
        return False

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    n = len(REGIMES)
    width = 0.24
    offsets = (np.arange(n) - (n - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(14, 6.5))
    for offset, (regime, legend, color) in zip(offsets, REGIMES):
        vals = []
        for arch in ARCH_ORDER:
            for setting in SETTING_ORDER:
                row = sub[
                    (sub.architecture == arch)
                    & (sub.augmentation == setting)
                    & (sub.training_regime == regime)
                ]
                vals.append(float(row.iloc[0][col]) if not row.empty else float("nan"))
        bars = ax.bar(x + offset, vals, width, label=legend, color=color)
        for bar, val in zip(bars, vals):
            if val != val:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, ylim)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return True


def add_f1(df: pd.DataFrame) -> pd.DataFrame:
    p = df["macro_precision"]
    r = df["macro_recall"]
    df = df.copy()
    df["macro_f1"] = (2 * p * r) / (p + r).replace(0, pd.NA)
    df["macro_f1"] = df["macro_f1"].astype(float)
    return df


def main() -> int:
    args = parse_args()
    df = add_f1(load_frames(args.csvs))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for split, fname, title in SPLIT_FIGS:
        stem = fname.replace(".png", "")
        for col, ylabel, suffix, ylim in METRICS:
            if col == "top1_accuracy":
                out_name = fname
                metric_title = title
            else:
                out_name = f"{stem}{suffix}.png"
                metric_title = title.replace("All trained models", f"All trained models — {ylabel.lower()}")
            if plot_split(
                df,
                split,
                metric_title,
                args.out_dir / out_name,
                args.dpi,
                col=col,
                ylabel=ylabel,
                ylim=ylim,
            ):
                n += 1
    print(f"Wrote {n} graphs from {len(df)} rows")
    return 0 if n else 2


if __name__ == "__main__":
    raise SystemExit(main())
