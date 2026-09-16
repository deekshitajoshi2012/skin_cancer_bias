#!/usr/bin/env python3
"""Sort archive.zip dermatology images by skin tone and evaluate 18 models on dark skin.

Steps
-----
1. Measure skin lightness (CIELAB L* on non-lesion pixels via Otsu mask).
2. Copy images into sorted/light/ and sorted/dark/ (threshold on median L*).
3. Infer HAM10000 class labels from filenames where possible.
4. Run all 18 baseline + combined checkpoints on the dark-skin subset.

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/process_archive_dataset.py \\
        --archive-zip /Users/deeskhitajoshi/Downloads/archive.zip
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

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

# Filename keyword -> HAM10000 class (first match wins).
LABEL_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("actinic_kerat", "actinic_keratose"), "akiec"),
    (("basal_cell", "basalcell", "bcc"), "bcc"),
    (("seborrheic", "bkl", "benign_keratosis"), "bkl"),
    (("dermatofibroma",), "df"),
    (("melanoma", "melanome", "acro_lentiginous"), "mel"),
    (("nevus", "nv"), "nv"),
    (("vascular", "vasc", "hemangioma"), "vasc"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--archive-zip",
        type=Path,
        default=Path("/Users/deeskhitajoshi/Downloads/archive.zip"),
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "archive_dataset",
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
    p.add_argument(
        "--skin-l-threshold",
        type=float,
        default=160.0,
        help="Median skin L* below this -> dark; at/above -> light (OpenCV LAB scale 0-255).",
    )
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def extract_archive(zip_path: Path, raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    return sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def skin_lightness(img_bgr: np.ndarray) -> float:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    blur = cv2.GaussianBlur(L, (0, 0), 3)
    _, lesion = cv2.threshold(blur.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    skin = lesion == 0
    if skin.sum() < 100:
        skin = np.ones_like(L, dtype=bool)
    return float(np.median(L[skin]))


def infer_class(filename: str) -> str:
    stem = filename.lower().replace("-", "_")
    for keywords, cls in LABEL_KEYWORDS:
        if any(k in stem for k in keywords):
            return cls
    return "unknown"


def sort_images(
    images: list[Path],
    out_root: Path,
    threshold: float,
) -> list[dict]:
    light_dir = out_root / "sorted" / "light"
    dark_dir = out_root / "sorted" / "dark"
    light_dir.mkdir(parents=True, exist_ok=True)
    dark_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(img_path)
        L_med = skin_lightness(img)
        skin_tone = "dark" if L_med < threshold else "light"
        dest_dir = dark_dir if skin_tone == "dark" else light_dir
        dest = dest_dir / img_path.name
        shutil.copy2(img_path, dest)
        rows.append(
            {
                "filename": img_path.name,
                "source_path": str(img_path),
                "sorted_path": str(dest),
                "skin_L_median": round(L_med, 1),
                "skin_tone": skin_tone,
                "inferred_class": infer_class(img_path.name),
            }
        )
    rows.sort(key=lambda r: (r["skin_tone"], r["filename"]))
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


def evaluate_dark(
    manifest_rows: list[dict],
    specs: list[dict],
    *,
    imgsz: int,
    device: str | None,
    out_root: Path,
) -> tuple[list[dict], list[dict]]:
    from ultralytics import YOLO

    dark_rows = [r for r in manifest_rows if r["skin_tone"] == "dark"]
    if not dark_rows:
        raise RuntimeError("No dark-skin images found after sorting.")

    inference_rows: list[dict] = []
    summary_rows: list[dict] = []

    for spec in specs:
        model = YOLO(spec["weights"])
        y_true: list[str] = []
        y_pred: list[str] = []

        for row in dark_rows:
            result = model.predict(
                row["sorted_path"], imgsz=imgsz, device=device, verbose=False
            )[0]
            pred = result.names[int(result.probs.top1)]
            conf = float(result.probs.top1conf)
            truth = row["inferred_class"]
            correct = truth != "unknown" and pred == truth
            if truth != "unknown":
                y_true.append(truth)
                y_pred.append(pred)
            inference_rows.append(
                {
                    **spec,
                    "filename": row["filename"],
                    "skin_L_median": row["skin_L_median"],
                    "true_class": truth,
                    "pred_class": pred,
                    "confidence": round(conf, 4),
                    "correct": correct if truth != "unknown" else "",
                }
            )

        labeled = len(y_true)
        top1 = sum(t == p for t, p in zip(y_true, y_pred)) / labeled if labeled else float("nan")
        summary_rows.append(
            {
                **spec,
                "n_dark_images": len(dark_rows),
                "n_labeled": labeled,
                "top1_accuracy_labeled": round(top1, 4) if labeled else "",
            }
        )

    return inference_rows, summary_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_summary_md(manifest_rows: list[dict], summary_rows: list[dict], path: Path) -> None:
    dark = [r for r in manifest_rows if r["skin_tone"] == "dark"]
    light = [r for r in manifest_rows if r["skin_tone"] == "light"]
    lines = [
        "# Archive dataset — skin tone sort & dark-skin evaluation",
        "",
        f"- **Total images:** {len(manifest_rows)}",
        f"- **Light skin:** {len(light)}",
        f"- **Dark skin:** {len(dark)}",
        "",
        "## Sorted dark-skin images",
        "",
        "| File | Skin L* | Inferred class |",
        "|------|---------|----------------|",
    ]
    for r in dark:
        lines.append(f"| {r['filename']} | {r['skin_L_median']} | {r['inferred_class']} |")

    lines.extend(
        [
            "",
            "## Model accuracy on labeled dark-skin images only",
            "",
            "_Note: only filenames mappable to HAM10000 classes count toward accuracy._",
            "",
            "| Architecture | Aug | Training | Labeled n | Top-1 acc |",
            "|--------------|-----|----------|-----------|-----------|",
        ]
    )
    for r in summary_rows:
        acc = r["top1_accuracy_labeled"]
        acc_s = f"{acc:.3f}" if acc != "" else "n/a"
        lines.append(
            f"| {r['architecture']} | {r['augmentation']} | {r['training_regime']} | "
            f"{r['n_labeled']} | {acc_s} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    out_root = args.out_root.resolve()
    raw_dir = out_root / "raw"

    if not args.archive_zip.is_file():
        print(f"Archive not found: {args.archive_zip}", file=sys.stderr)
        return 1

    print(f"Extracting {args.archive_zip} -> {raw_dir}")
    images = extract_archive(args.archive_zip, raw_dir)
    print(f"Found {len(images)} images")

    print(f"Sorting by skin tone (L* threshold = {args.skin_l_threshold})")
    manifest_rows = sort_images(images, out_root, args.skin_l_threshold)
    manifest_csv = out_root / "manifest.csv"
    write_csv(manifest_csv, manifest_rows)
    print(f"Wrote {manifest_csv}")

    n_dark = sum(1 for r in manifest_rows if r["skin_tone"] == "dark")
    n_light = len(manifest_rows) - n_dark
    print(f"  light: {n_light}  dark: {n_dark}")

    if args.skip_eval:
        return 0

    specs = model_specs(args.models_dir.resolve(), args.combined_dir.resolve())
    for spec in specs:
        if not Path(spec["weights"]).is_file():
            print(f"Missing weights: {spec['weights']}", file=sys.stderr)
            return 2

    print(f"\nEvaluating {len(specs)} models on {n_dark} dark-skin images...")
    t0 = time.time()
    inference_rows, summary_rows = evaluate_dark(
        manifest_rows, specs, imgsz=args.imgsz, device=args.device, out_root=out_root
    )
    elapsed = time.time() - t0

    inference_csv = out_root / "results" / "archive_dark_inference.csv"
    summary_csv = out_root / "results" / "archive_dark_summary.csv"
    summary_md = out_root / "results" / "archive_dark_summary.md"
    write_csv(inference_csv, inference_rows)
    write_csv(summary_csv, summary_rows)
    write_summary_md(manifest_rows, summary_rows, summary_md)

    print(f"Wrote {inference_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_md}")
    print(f"Done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
