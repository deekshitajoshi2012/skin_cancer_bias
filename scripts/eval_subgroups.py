#!/usr/bin/env python3
"""Evaluate a trained YOLO classifier on HAM10000 validation images and
disaggregate metrics by an arbitrary metadata column.

Example
-------
    python Skin_Cancer_Bias/scripts/eval_subgroups.py \
        --weights models/yolov26_ham10000_best.pt \
        --metadata HAM10000/HAM10000_metadata.csv \
        --val-root HAM10000_classify/val \
        --group-by localization \
        --out Skin_Cancer_Bias/results/yolov26_ham10000_by_localization.csv

The script:
  1. Walks `--val-root` (folder-per-class layout) to enumerate validation
     images and their ground-truth class.
  2. Joins each image to its HAM10000 metadata row via `image_id` (the
     stem of the filename).
  3. Runs the classifier on every image and records the predicted class.
  4. Groups predictions by `--group-by` and writes a CSV with per-group
     top-1 accuracy, macro precision, macro recall, and support.

This is intentionally minimal scaffolding; extend it with calibration,
confidence intervals, and per-class breakdowns as the analysis matures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, type=Path, help="Path to a trained .pt classifier")
    p.add_argument("--metadata", required=True, type=Path, help="HAM10000_metadata.csv")
    p.add_argument("--val-root", required=True, type=Path, help="Validation root with <class>/ subfolders")
    p.add_argument("--group-by", required=True, help="Metadata column to disaggregate by (e.g. localization, sex, age)")
    p.add_argument("--out", required=True, type=Path, help="Output CSV path")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None, help="cuda:0 | mps | cpu (auto if omitted)")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import pandas as pd
        from sklearn.metrics import precision_recall_fscore_support
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            f"Missing dependency: {exc.name}.\n"
            "Install with: pip install -r Skin_Cancer_Bias/requirements.txt",
            file=sys.stderr,
        )
        return 1

    meta = pd.read_csv(args.metadata).set_index("image_id")
    if args.group_by not in meta.columns:
        print(f"Column '{args.group_by}' not found in metadata. Available: {list(meta.columns)}", file=sys.stderr)
        return 2

    rows: list[dict] = []
    for cls_dir in sorted(p for p in args.val_root.iterdir() if p.is_dir()):
        true_cls = cls_dir.name
        if true_cls not in CLASSES:
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image_id = img_path.stem.split("_v")[0]
            rows.append(
                {
                    "path": str(img_path),
                    "image_id": image_id,
                    "y_true": true_cls,
                    args.group_by: meta.loc[image_id, args.group_by] if image_id in meta.index else "unknown",
                }
            )

    if not rows:
        print(f"No validation images found under {args.val_root}", file=sys.stderr)
        return 3

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df):,} validation images across {df[args.group_by].nunique()} '{args.group_by}' groups.")

    model = YOLO(str(args.weights))
    preds: list[str] = []
    for path in df["path"]:
        result = model.predict(path, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        preds.append(result.names[int(result.probs.top1)])
    df["y_pred"] = preds

    out_rows: list[dict] = []
    for group_value, sub in df.groupby(args.group_by, dropna=False):
        p, r, _, _ = precision_recall_fscore_support(
            sub["y_true"], sub["y_pred"], labels=CLASSES, average="macro", zero_division=0
        )
        out_rows.append(
            {
                args.group_by: group_value,
                "n": len(sub),
                "top1_accuracy": (sub["y_true"] == sub["y_pred"]).mean(),
                "macro_precision": p,
                "macro_recall": r,
            }
        )

    out_df = pd.DataFrame(out_rows).sort_values("n", ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(out_df.to_string(index=False))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
