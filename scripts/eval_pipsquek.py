#!/usr/bin/env python3
"""Evaluate 18 HAM10000 classifiers on the Pipsqueak dark-skin dataset.

Pipsqueak (Ruga et al., 2025/2026) is 16 melanocytic lesions on Fitzpatrick
V–VI skin: 9 melanoma + 7 nevus. Labels map to HAM10000 classes ``mel`` / ``nv``.

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/eval_pipsquek.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

LABEL_MAP = {"MEL": "mel", "NV": "nv"}

SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]

BASELINE_WEIGHTS: dict[tuple[str, str], str] = {
    ("YOLOv8", "No aug"): "yolov8_ham10000_best.pt",
    ("YOLOv8", "Aug v1"): "yolov8_aug_v1_best.pt",
    ("YOLOv8", "Aug v2"): "yolov8_aug_v2_best.pt",
    ("YOLO11", "No aug"): "yolov11_ham10000_best.pt",
    ("YOLO11", "Aug v1"): "yolov11_aug_v1_best.pt",
    ("YOLO11", "Aug v2"): "yolov11_aug_v2_best.pt",
    ("YOLOv26", "No aug"): "yolov26_ham10000_best.pt",
    ("YOLOv26", "Aug v1"): "yolov26_aug_v1_best.pt",
    ("YOLOv26", "Aug v2"): "yolov26_aug_v2_best.pt",
}

COMBINED_ARCHIVE: dict[tuple[str, str], str] = {
    ("YOLOv8", "No aug"): "ham10000_classify_combined",
    ("YOLOv8", "Aug v1"): "ham10000_classify_combined_aug_v1",
    ("YOLOv8", "Aug v2"): "ham10000_classify_combined_aug_v2",
    ("YOLO11", "No aug"): "ham10000_classify_combined_y11",
    ("YOLO11", "Aug v1"): "ham10000_classify_combined_aug_v1_y11",
    ("YOLO11", "Aug v2"): "ham10000_classify_combined_aug_v2_y11",
    ("YOLOv26", "No aug"): "ham10000_classify_combined_y26",
    ("YOLOv26", "Aug v1"): "ham10000_classify_combined_aug_v1_y26",
    ("YOLOv26", "Aug v2"): "ham10000_classify_combined_aug_v2_y26",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "Pipsquek",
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
    return p.parse_args()


def load_images(data_dir: Path) -> list[dict]:
    labels_path = data_dir / "labels.csv"
    lesions_dir = data_dir / "LESIONS"
    rows: list[dict] = []
    with labels_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            filename = rec["images"].strip()
            raw_label = rec["labels"].strip().upper()
            if raw_label not in LABEL_MAP:
                raise ValueError(f"Unknown Pipsqueak label {raw_label!r} for {filename}")
            img_path = lesions_dir / filename
            if not img_path.is_file():
                raise FileNotFoundError(img_path)
            rows.append(
                {
                    "filename": filename,
                    "path": str(img_path),
                    "true_class": LABEL_MAP[raw_label],
                    "source_dataset": rec["dataset"].strip(),
                }
            )
    rows.sort(key=lambda r: int("".join(ch for ch in r["filename"] if ch.isdigit()) or "0"))
    return rows


def model_specs(models_dir: Path, combined_dir: Path) -> list[dict]:
    specs: list[dict] = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            key = (arch, setting)
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Light-only HAM10000",
                    "weights": str(models_dir / BASELINE_WEIGHTS[key]),
                }
            )
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Combined light+dark",
                    "weights": str(combined_dir / COMBINED_ARCHIVE[key] / "best.pt"),
                }
            )
    return specs


def recall(y_true: list[str], y_pred: list[str], cls: str) -> float:
    n = sum(t == cls for t in y_true)
    if n == 0:
        return float("nan")
    return sum(t == cls and p == cls for t, p in zip(y_true, y_pred)) / n


def evaluate(
    images: list[dict],
    specs: list[dict],
    *,
    imgsz: int,
    device: str | None,
    workers: int = 0,
) -> tuple[list[dict], list[dict]]:
    from ultralytics import YOLO

    inference_rows: list[dict] = []
    summary_rows: list[dict] = []

    for spec in specs:
        print(
            f"  {spec['architecture']:7} {spec['augmentation']:7} {spec['training_regime']}",
            flush=True,
        )
        model = YOLO(spec["weights"])
        y_true: list[str] = []
        y_pred: list[str] = []
        pred_counts: Counter[str] = Counter()

        for img in images:
            result = model.predict(
                img["path"],
                imgsz=imgsz,
                device=device,
                workers=workers,
                verbose=False,
            )[0]
            pred = result.names[int(result.probs.top1)]
            conf = float(result.probs.top1conf)
            y_true.append(img["true_class"])
            y_pred.append(pred)
            pred_counts[pred] += 1
            inference_rows.append(
                {
                    **spec,
                    "filename": img["filename"],
                    "source_dataset": img["source_dataset"],
                    "true_class": img["true_class"],
                    "pred_class": pred,
                    "confidence": round(conf, 4),
                    "correct": pred == img["true_class"],
                }
            )

        n = len(y_true)
        top1 = sum(t == p for t, p in zip(y_true, y_pred)) / n
        summary_rows.append(
            {
                **spec,
                "n_images": n,
                "n_mel": sum(t == "mel" for t in y_true),
                "n_nv": sum(t == "nv" for t in y_true),
                "top1_accuracy": round(top1, 4),
                "melanoma_recall": round(recall(y_true, y_pred, "mel"), 4),
                "nv_recall": round(recall(y_true, y_pred, "nv"), 4),
                "pred_distribution": " ".join(f"{k}={v}" for k, v in sorted(pred_counts.items())),
            }
        )

    return inference_rows, summary_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_summary_md(images: list[dict], summary_rows: list[dict], path: Path) -> None:
    n_mel = sum(r["true_class"] == "mel" for r in images)
    n_nv = sum(r["true_class"] == "nv" for r in images)
    lines = [
        "# Pipsqueak — evaluation on dark-skin melanocytic lesions",
        "",
        f"- **Images:** {len(images)} (all Fitzpatrick V–VI / dark skin)",
        f"- **Melanoma (`mel`):** {n_mel}",
        f"- **Nevus (`nv`):** {n_nv}",
        "- **Source:** Pipsqueak dataset (Ruga et al., 2025/2026)",
        "",
        "## Ground-truth labels",
        "",
        "| File | Class | Source |",
        "|------|-------|--------|",
    ]
    for r in images:
        lines.append(f"| {r['filename']} | {r['true_class']} | {r['source_dataset']} |")

    lines.extend(
        [
            "",
            "## Model results",
            "",
            "| Architecture | Aug | Training | Top-1 | Melanoma recall | NV recall | Predictions |",
            "|--------------|-----|----------|------:|----------------:|----------:|-------------|",
        ]
    )
    for r in summary_rows:
        lines.append(
            f"| {r['architecture']} | {r['augmentation']} | {r['training_regime']} | "
            f"{r['top1_accuracy']:.3f} | {r['melanoma_recall']:.3f} | {r['nv_recall']:.3f} | "
            f"{r['pred_distribution']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    if not (data_dir / "labels.csv").is_file():
        print(f"Pipsqueak labels not found: {data_dir / 'labels.csv'}", file=sys.stderr)
        return 1

    images = load_images(data_dir)
    print(f"Loaded {len(images)} Pipsqueak images from {data_dir}")
    print(
        f"  mel={sum(r['true_class']=='mel' for r in images)}  "
        f"nv={sum(r['true_class']=='nv' for r in images)}"
    )

    specs = model_specs(args.models_dir.resolve(), args.combined_dir.resolve())
    for spec in specs:
        if not Path(spec["weights"]).is_file():
            print(f"Missing weights: {spec['weights']}", file=sys.stderr)
            return 2

    print(f"\nEvaluating {len(specs)} models on {len(images)} images...")
    t0 = time.time()
    inference_rows, summary_rows = evaluate(
        images, specs, imgsz=args.imgsz, device=args.device
    )
    elapsed = time.time() - t0

    out = data_dir / "results"
    inference_csv = out / "pipsquek_inference.csv"
    summary_csv = out / "pipsquek_summary.csv"
    summary_md = out / "pipsquek_summary.md"
    write_csv(inference_csv, inference_rows)
    write_csv(summary_csv, summary_rows)
    write_summary_md(images, summary_rows, summary_md)

    print(f"Wrote {inference_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_md}")
    print(f"Done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
