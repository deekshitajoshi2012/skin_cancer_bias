#!/usr/bin/env python3
"""Compare all 9 bundled classifiers on light vs dark HAM10000 validation.

Runs each model on:
  * HAM10000_classify/val          (original / lighter skin tone)
  * HAM10000_classify_dark/val     (LAB-recoloured Fitzpatrick VI)

Writes:
  * results/skin_tone_comparison.csv   — one row per (model, skin_tone)
  * results/skin_tone_comparison.md    — readable summary table

Example
-------
    python scripts/eval_skin_tone_comparison.py \\
        --models-dir models \\
        --val-light /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val \\
        --val-dark  /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark/val \\
        --out-csv results/skin_tone_comparison.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Bundled checkpoints in models/ (architecture, training setting, filename).
MODELS: list[tuple[str, str, str]] = [
    ("YOLOv8",  "HAM10000 no-aug", "yolov8_ham10000_best.pt"),
    ("YOLOv8",  "Augmentation v1", "yolov8_aug_v1_best.pt"),
    ("YOLOv8",  "Augmentation v2", "yolov8_aug_v2_best.pt"),
    ("YOLOv11", "HAM10000 no-aug", "yolov11_ham10000_best.pt"),
    ("YOLOv11", "Augmentation v1", "yolov11_aug_v1_best.pt"),
    ("YOLOv11", "Augmentation v2", "yolov11_aug_v2_best.pt"),
    ("YOLOv26", "HAM10000 no-aug", "yolov26_ham10000_best.pt"),
    ("YOLOv26", "Augmentation v1", "yolov26_aug_v1_best.pt"),
    ("YOLOv26", "Augmentation v2", "yolov26_aug_v2_best.pt"),
]

# Paper Table 1 reference (original light-skin validation).
PAPER_LIGHT: dict[tuple[str, str], tuple[float, float, float]] = {
    ("YOLOv8",  "HAM10000 no-aug"): (0.887, 0.810, 0.762),
    ("YOLOv8",  "Augmentation v1"): (0.885, 0.849, 0.765),
    ("YOLOv8",  "Augmentation v2"): (0.833, 0.839, 0.833),
    ("YOLOv11", "HAM10000 no-aug"): (0.883, 0.829, 0.764),
    ("YOLOv11", "Augmentation v1"): (0.887, 0.888, 0.755),
    ("YOLOv11", "Augmentation v2"): (0.835, 0.845, 0.834),
    ("YOLOv26", "HAM10000 no-aug"): (0.905, 0.858, 0.806),
    ("YOLOv26", "Augmentation v1"): (0.825, 0.741, 0.686),
    ("YOLOv26", "Augmentation v2"): (0.856, 0.862, 0.855),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument(
        "--val-light",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val"),
    )
    p.add_argument(
        "--val-dark",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark/val"),
    )
    p.add_argument("--out-csv", type=Path, default=Path("results/skin_tone_comparison.csv"))
    p.add_argument("--out-md", type=Path, default=Path("results/skin_tone_comparison.md"))
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=32)
    return p.parse_args()


def collect_val_paths(val_root: Path) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    for cls_dir in sorted(p for p in val_root.iterdir() if p.is_dir()):
        if cls_dir.name not in CLASSES:
            continue
        for img in sorted(cls_dir.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                rows.append((cls_dir.name, img))
    return rows


def evaluate_split(model, samples: list[tuple[str, Path]], *, imgsz: int, device, batch: int):
    from sklearn.metrics import precision_recall_fscore_support

    y_true: list[str] = []
    y_pred: list[str] = []
    paths = [str(p) for _, p in samples]
    truths = [t for t, _ in samples]

    for i in range(0, len(paths), batch):
        chunk_paths = paths[i : i + batch]
        chunk_true = truths[i : i + batch]
        results = model.predict(
            chunk_paths, imgsz=imgsz, device=device, verbose=False, batch=len(chunk_paths)
        )
        for truth, result in zip(chunk_true, results):
            pred = result.names[int(result.probs.top1)]
            y_true.append(truth)
            y_pred.append(pred)

    top1 = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    macro_p, macro_r, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    return {
        "n": len(y_true),
        "top1_accuracy": float(top1),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
    }


def fmt(x: float) -> str:
    return f"{x:.3f}"


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"Missing dependency: {exc.name}. pip install -r requirements.txt", file=sys.stderr)
        return 1

    light_samples = collect_val_paths(args.val_light)
    dark_samples = collect_val_paths(args.val_dark)
    if not light_samples or not dark_samples:
        print("Empty validation set. Check --val-light / --val-dark paths.", file=sys.stderr)
        return 2
    if len(light_samples) != len(dark_samples):
        print(
            f"Warning: light n={len(light_samples)} vs dark n={len(dark_samples)} "
            "(filenames should match 1:1).",
            file=sys.stderr,
        )

    rows: list[dict] = []
    t0 = time.time()

    for arch, setting, filename in MODELS:
        weights = args.models_dir / filename
        if not weights.exists():
            print(f"Missing weights: {weights}", file=sys.stderr)
            return 3
        print(f"\n=== {arch} | {setting} ===")
        model = YOLO(str(weights))

        for skin_tone, samples in [("light", light_samples), ("dark", dark_samples)]:
            t1 = time.time()
            m = evaluate_split(
                model, samples, imgsz=args.imgsz, device=args.device, batch=args.batch
            )
            elapsed = time.time() - t1
            print(
                f"  {skin_tone:5s}  top1={m['top1_accuracy']:.3f}  "
                f"macro_P={m['macro_precision']:.3f}  macro_R={m['macro_recall']:.3f}  "
                f"({elapsed:.1f}s)"
            )
            rows.append(
                {
                    "architecture": arch,
                    "training_setting": setting,
                    "weights": filename,
                    "skin_tone": skin_tone,
                    "n_val": m["n"],
                    "top1_accuracy": m["top1_accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "elapsed_s": round(elapsed, 2),
                }
            )

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    # Wide comparison table.
    comp_rows: list[dict] = []
    for arch, setting, filename in MODELS:
        light = df[(df.architecture == arch) & (df.training_setting == setting) & (df.skin_tone == "light")].iloc[0]
        dark = df[(df.architecture == arch) & (df.training_setting == setting) & (df.skin_tone == "dark")].iloc[0]
        paper = PAPER_LIGHT.get((arch, setting))
        comp_rows.append(
            {
                "architecture": arch,
                "training_setting": setting,
                "light_top1": light.top1_accuracy,
                "dark_top1": dark.top1_accuracy,
                "delta_top1": dark.top1_accuracy - light.top1_accuracy,
                "light_macro_p": light.macro_precision,
                "dark_macro_p": dark.macro_precision,
                "delta_macro_p": dark.macro_precision - light.macro_precision,
                "light_macro_r": light.macro_recall,
                "dark_macro_r": dark.macro_recall,
                "delta_macro_r": dark.macro_recall - light.macro_recall,
                "paper_top1": paper[0] if paper else None,
            }
        )
    comp = pd.DataFrame(comp_rows)

    md_lines = [
        "# Skin tone bias comparison (validation set)",
        "",
        f"Light val: `{args.val_light}`  ",
        f"Dark val: `{args.val_dark}` (Fitzpatrick VI LAB recolor)  ",
        f"Images per split: {len(light_samples)}  ",
        "",
        "## Summary (light vs dark)",
        "",
        "| Model | Setting | Light Top-1 | Dark Top-1 | Δ Top-1 | Light Macro P | Dark Macro P | Δ Macro P | Light Macro R | Dark Macro R | Δ Macro R |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in comp.iterrows():
        md_lines.append(
            f"| {r.architecture} | {r.training_setting} | "
            f"{fmt(r.light_top1)} | {fmt(r.dark_top1)} | {r.delta_top1:+.3f} | "
            f"{fmt(r.light_macro_p)} | {fmt(r.dark_macro_p)} | {r.delta_macro_p:+.3f} | "
            f"{fmt(r.light_macro_r)} | {fmt(r.dark_macro_r)} | {r.delta_macro_r:+.3f} |"
        )
    md_lines += [
        "",
        "## Paper reference (original light validation, Table 1)",
        "",
        "| Model | Setting | Paper Top-1 |",
        "| --- | --- | ---: |",
    ]
    for (arch, setting), (top1, _, _) in PAPER_LIGHT.items():
        md_lines.append(f"| {arch} | {setting} | {fmt(top1)} |")

    args.out_md.write_text("\n".join(md_lines) + "\n")

    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.out_md}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")
    print("\n" + comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
