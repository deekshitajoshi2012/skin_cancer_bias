#!/usr/bin/env python3
"""Check whether any HAM10000 `lesion_id` appears in both train and val splits.

HAM10000 contains multiple images per lesion. If the same lesion appears on
both sides of the split, validation metrics are inflated. This script walks
the classify-style folder layout and joins back to HAM10000_metadata.csv to
verify lesion-level separation.

Usage:
    python Skin_Cancer_Bias/scripts/leakage_check.py \
        --classify-root HAM10000_classify \
        --metadata HAM10000/HAM10000_metadata.csv \
        --out Skin_Cancer_Bias/results/leakage_report.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classify-root", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()


def collect_image_ids(split_dir: Path) -> set[str]:
    ids: set[str] = set()
    if not split_dir.is_dir():
        return ids
    for cls_dir in split_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        for img in cls_dir.iterdir():
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                ids.add(img.stem.split("_v")[0])
    return ids


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError:
        print("Install: pip install -r Skin_Cancer_Bias/requirements.txt", file=sys.stderr)
        return 1

    meta = pd.read_csv(args.metadata).set_index("image_id")
    train_ids = collect_image_ids(args.classify_root / "train")
    val_ids = collect_image_ids(args.classify_root / "val")

    train_lesions = set(meta.reindex(list(train_ids))["lesion_id"].dropna())
    val_lesions = set(meta.reindex(list(val_ids))["lesion_id"].dropna())
    overlap = sorted(train_lesions & val_lesions)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"lesion_id": overlap}).to_csv(args.out, index=False)
    print(f"Train images: {len(train_ids):,}  unique lesions: {len(train_lesions):,}")
    print(f"Val   images: {len(val_ids):,}  unique lesions: {len(val_lesions):,}")
    print(f"Overlapping lesion_ids: {len(overlap)}")
    print(f"Wrote {args.out}")
    return 0 if not overlap else 4


if __name__ == "__main__":
    sys.exit(main())
