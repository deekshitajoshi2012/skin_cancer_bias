#!/usr/bin/env python3
"""Tabulate class prevalence in HAM10000 train/val splits and emit a CSV + PNG.

Usage:
    python Skin_Cancer_Bias/scripts/class_balance_report.py \
        --classify-root HAM10000_classify \
        --out-csv Skin_Cancer_Bias/results/class_balance.csv \
        --out-png Skin_Cancer_Bias/results/class_balance.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classify-root", required=True, type=Path, help="e.g. HAM10000_classify/")
    p.add_argument("--out-csv", required=True, type=Path)
    p.add_argument("--out-png", required=True, type=Path)
    return p.parse_args()


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def main() -> int:
    args = parse_args()
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError as exc:
        print(f"Missing dependency: {exc.name}. Install Skin_Cancer_Bias/requirements.txt", file=sys.stderr)
        return 1

    rows = []
    for split in ("train", "val"):
        for cls in CLASSES:
            rows.append({"split": split, "class": cls, "n": count_images(args.classify_root / split / cls)})
    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    pivot = df.pivot(index="class", columns="split", values="n").loc[CLASSES]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("images")
    ax.set_title("HAM10000 class prevalence by split")
    ax.set_xlabel("")
    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=150)
    print(f"Wrote {args.out_csv}\nWrote {args.out_png}")
    print(pivot.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
