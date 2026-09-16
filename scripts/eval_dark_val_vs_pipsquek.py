#!/usr/bin/env python3
"""Compare 18 classifiers on synthetic dark HAM10000 val vs real Pipsqueak.

Reports top-1, melanoma recall, and nevus recall on:
  * HAM10000_classify_dark/val  (LAB-recolored, n≈2,003)
  * Pipsqueak                   (real FST V–VI, n=16)

Also evaluates the dark-only YOLOv8 aug-v2 checkpoint on Pipsqueak.

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/eval_dark_val_vs_pipsquek.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

# Reuse Pipsqueak helpers / 18-model spec list.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipsquek import (  # noqa: E402
    load_images,
    model_specs as pipsquek_model_specs,
    recall,
    write_csv,
)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--val-dark",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark/val"),
    )
    p.add_argument(
        "--pipsquek-dir",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/data/Pipsquek"),
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "models",
    )
    p.add_argument(
        "--combined-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "trained_results",
    )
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


def metrics_from_preds(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    top1 = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else float("nan")
    pred_counts = Counter(y_pred)
    return {
        "n_images": n,
        "n_mel": sum(t == "mel" for t in y_true),
        "n_nv": sum(t == "nv" for t in y_true),
        "top1_accuracy": round(top1, 4),
        "melanoma_recall": round(recall(y_true, y_pred, "mel"), 4),
        "nv_recall": round(recall(y_true, y_pred, "nv"), 4),
        "pred_distribution": " ".join(f"{k}={v}" for k, v in sorted(pred_counts.items())),
    }


def evaluate_folder(
    model,
    samples: list[tuple[str, Path]],
    *,
    imgsz: int,
    device: str | None,
    batch: int,
) -> dict:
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
            y_true.append(truth)
            y_pred.append(result.names[int(result.probs.top1)])
    return metrics_from_preds(y_true, y_pred)


def evaluate_pipsquek_images(
    model,
    images: list[dict],
    *,
    imgsz: int,
    device: str | None,
) -> dict:
    y_true: list[str] = []
    y_pred: list[str] = []
    for img in images:
        result = model.predict(img["path"], imgsz=imgsz, device=device, verbose=False)[0]
        y_true.append(img["true_class"])
        y_pred.append(result.names[int(result.probs.top1)])
    return metrics_from_preds(y_true, y_pred)


def write_comparison_md(
    dark_rows: list[dict],
    pips_rows: list[dict],
    path: Path,
) -> None:
    pips_by_key = {
        (r["architecture"], r["augmentation"], r["training_regime"]): r for r in pips_rows
    }
    lines = [
        "# Synthetic dark HAM10000 val vs real Pipsqueak",
        "",
        "Same 18 checkpoints. Melanoma/nevus recall on:",
        "",
        "- **Synthetic dark:** `HAM10000_classify_dark/val` (LAB recolor, 2,003 images, 223 melanoma)",
        "- **Pipsqueak:** real Fitzpatrick V–VI photos (16 images, 9 melanoma, 7 nevus)",
        "",
        "| Architecture | Aug | Training | Dark val top-1 | Dark val mel R | Pipsqueak top-1 | Pipsqueak mel R | Pipsqueak nv R |",
        "|--------------|-----|----------|---------------:|---------------:|----------------:|----------------:|---------------:|",
    ]
    for r in dark_rows:
        key = (r["architecture"], r["augmentation"], r["training_regime"])
        p = pips_by_key.get(key)
        p_top = f"{p['top1_accuracy']:.3f}" if p else "—"
        p_mel = f"{p['melanoma_recall']:.3f}" if p else "—"
        p_nv = f"{p['nv_recall']:.3f}" if p else "—"
        lines.append(
            f"| {r['architecture']} | {r['augmentation']} | {r['training_regime']} | "
            f"{r['top1_accuracy']:.3f} | {r['melanoma_recall']:.3f} | "
            f"{p_top} | {p_mel} | {p_nv} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    specs = pipsquek_model_specs(args.models_dir.resolve(), args.combined_dir.resolve())
    dark_only = args.combined_dir.resolve() / "ham10000_classify_dark_aug_v2" / "best.pt"
    if dark_only.is_file():
        specs.append(
            {
                "architecture": "YOLOv8",
                "augmentation": "Aug v2",
                "training_regime": "Dark-only HAM10000",
                "weights": str(dark_only),
            }
        )

    for spec in specs:
        if not Path(spec["weights"]).is_file():
            print(f"Missing weights: {spec['weights']}", file=sys.stderr)
            return 2

    dark_samples = collect_val_paths(args.val_dark.resolve())
    pips_images = load_images(args.pipsquek_dir.resolve())
    print(f"Dark val images: {len(dark_samples)}")
    print(
        f"Pipsqueak images: {len(pips_images)}  "
        f"mel={sum(r['true_class']=='mel' for r in pips_images)}  "
        f"nv={sum(r['true_class']=='nv' for r in pips_images)}"
    )

    existing_pips = args.pipsquek_dir.resolve() / "results" / "pipsquek_summary.csv"
    pips_rows: list[dict] = []
    if existing_pips.is_file():
        with existing_pips.open(encoding="utf-8-sig", newline="") as f:
            pips_rows = list(csv.DictReader(f))
        for r in pips_rows:
            r["top1_accuracy"] = float(r["top1_accuracy"])
            r["melanoma_recall"] = float(r["melanoma_recall"])
            r["nv_recall"] = float(r["nv_recall"])

    have_pips = {
        (r["architecture"], r["augmentation"], r["training_regime"]) for r in pips_rows
    }

    dark_rows: list[dict] = []
    t0 = time.time()
    for spec in specs:
        label = f"{spec['architecture']} | {spec['augmentation']} | {spec['training_regime']}"
        print(f"\n=== {label} ===", flush=True)
        model = YOLO(spec["weights"])

        t1 = time.time()
        dark_m = evaluate_folder(
            model, dark_samples, imgsz=args.imgsz, device=args.device, batch=args.batch
        )
        print(
            f"  dark val   top1={dark_m['top1_accuracy']:.3f}  "
            f"mel_R={dark_m['melanoma_recall']:.3f}  nv_R={dark_m['nv_recall']:.3f}  "
            f"({time.time()-t1:.1f}s)",
            flush=True,
        )
        dark_rows.append({**spec, **dark_m})

        key = (spec["architecture"], spec["augmentation"], spec["training_regime"])
        if key not in have_pips:
            t2 = time.time()
            pips_m = evaluate_pipsquek_images(
                model, pips_images, imgsz=args.imgsz, device=args.device
            )
            print(
                f"  pipsqueak  top1={pips_m['top1_accuracy']:.3f}  "
                f"mel_R={pips_m['melanoma_recall']:.3f}  nv_R={pips_m['nv_recall']:.3f}  "
                f"({time.time()-t2:.1f}s)",
                flush=True,
            )
            pips_rows.append({**spec, **pips_m})
            have_pips.add(key)

    out = args.pipsquek_dir.resolve() / "results"
    dark_csv = out / "dark_val_melanoma_metrics.csv"
    pips_csv = out / "pipsquek_summary.csv"
    md = out / "dark_val_vs_pipsquek.md"
    write_csv(dark_csv, dark_rows)
    write_csv(pips_csv, pips_rows)
    write_comparison_md(dark_rows, pips_rows, md)
    print(f"\nWrote {dark_csv}")
    print(f"Wrote {pips_csv}")
    print(f"Wrote {md}")
    print(f"Done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
