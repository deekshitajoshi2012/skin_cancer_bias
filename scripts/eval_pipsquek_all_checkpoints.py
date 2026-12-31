#!/usr/bin/env python3
"""Evaluate light-only, Combined LAB, and Combined Qwen-sharp on Pipsqueak.

Reuses ``eval_pipsquek.evaluate`` (top-1, melanoma recall, nv recall; MEL→mel,
NV→nv). Same 16-image Pipsqueak Fitzpatrick V–VI subset.

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/eval_pipsquek_all_checkpoints.py --device cpu --workers 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipsquek import (  # noqa: E402
    ARCH_ORDER,
    BASELINE_WEIGHTS,
    COMBINED_ARCHIVE,
    SETTING_ORDER,
    evaluate,
    load_images,
    write_csv,
)

QWEN_ARCHIVE: dict[tuple[str, str], str] = {
    ("YOLOv8", "No aug"): "ham10000_classify_qwen_sharp_combined_y8_combined_mps",
    ("YOLOv8", "Aug v1"): "ham10000_classify_qwen_sharp_combined_aug_v1_y8_augv1_mps",
    ("YOLOv8", "Aug v2"): "ham10000_classify_qwen_sharp_combined_aug_v2_y8_augv2_mps",
    ("YOLO11", "No aug"): "ham10000_classify_qwen_sharp_combined_y11_combined_mps",
    ("YOLO11", "Aug v1"): "ham10000_classify_qwen_sharp_combined_aug_v1_y11_augv1_mps",
    ("YOLO11", "Aug v2"): "ham10000_classify_qwen_sharp_combined_aug_v2_y11_augv2_mps",
    ("YOLOv26", "No aug"): "ham10000_classify_qwen_sharp_combined_y26_combined_mps",
    ("YOLOv26", "Aug v1"): "ham10000_classify_qwen_sharp_combined_aug_v1_y26_augv1_mps",
    ("YOLOv26", "Aug v2"): "ham10000_classify_qwen_sharp_combined_aug_v2_y26_augv2_mps",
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
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=0)
    return p.parse_args()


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
                    "training_regime": "Combined LAB",
                    "weights": str(combined_dir / COMBINED_ARCHIVE[key] / "best.pt"),
                }
            )
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Combined Qwen-sharp",
                    "weights": str(combined_dir / QWEN_ARCHIVE[key] / "best.pt"),
                }
            )
    return specs


def write_summary_md(images: list[dict], summary_rows: list[dict], skipped: list[str], path: Path) -> None:
    n_mel = sum(r["true_class"] == "mel" for r in images)
    n_nv = sum(r["true_class"] == "nv" for r in images)
    lines = [
        "# Fitzpatrick V–VI — all HAM10000 checkpoints on Pipsqueak",
        "",
        "- **Set:** `data/Pipsquek/` (Pipsqueak / Ruga et al.). No full Fitzpatrick17k tree is in the repo.",
        f"- **Images:** {len(images)} (descriptive only; n=16 is too small for claims)",
        f"- **Classes:** melanoma (`mel`) = {n_mel}; nevus (`nv`) = {n_nv}",
        "- **Source labels:** 15 Fitzpatrick17k + 1 ISIC (see `labels.csv`)",
        "- **Metrics:** same as `eval_pipsquek.py` (top-1, melanoma recall, nv recall)",
        "- **Device:** CPU or MPS (YOLO26 Combined Qwen aug-v2 finished 22 Oct 2026)",
        "",
        "## Skipped",
        "",
    ]
    if skipped:
        for item in skipped:
            lines.append(f"- {item}")
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Model results",
            "",
            "| Training regime | Architecture | Aug | Top-1 | Melanoma recall | NV recall | Predictions |",
            "|-----------------|--------------|-----|------:|----------------:|----------:|-------------|",
        ]
    )
    for r in summary_rows:
        lines.append(
            f"| {r['training_regime']} | {r['architecture']} | {r['augmentation']} | "
            f"{r['top1_accuracy']:.3f} | {r['melanoma_recall']:.3f} | {r['nv_recall']:.3f} | "
            f"{r['pred_distribution']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def write_xlsx(summary_rows: list[dict], images: list[dict], skipped: list[str], paths: list[Path]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter

    n_mel = sum(r["true_class"] == "mel" for r in images)
    n_nv = sum(r["true_class"] == "nv" for r in images)

    wb = Workbook()
    ws = wb.active
    ws.title = "Fitzpatrick_Pipsquek"

    info = [
        ("dataset", "data/Pipsquek/ (Pipsqueak; no full Fitzpatrick17k in repo)"),
        ("n_images", len(images)),
        ("n_mel", n_mel),
        ("n_nv", n_nv),
        ("classes", "mel, nv (HAM10000 labels; source MEL/NV)"),
        ("note", "n=16 is descriptive only"),
        ("skipped", "; ".join(skipped) if skipped else "none"),
        ("device", "cpu"),
    ]
    ws.append(["field", "value"])
    for row in info:
        ws.append(list(row))
    ws.append([])

    headers = [
        "training_regime",
        "architecture",
        "augmentation",
        "n_images",
        "n_mel",
        "n_nv",
        "top1_accuracy",
        "melanoma_recall",
        "nv_recall",
        "pred_distribution",
        "weights",
    ]
    ws.append(headers)
    for r in summary_rows:
        ws.append([r[h] for h in headers])

    ws["A1"].font = Font(bold=True)
    ws["B1"].font = Font(bold=True)
    header_row = 11
    for col in range(1, len(headers) + 1):
        cell = ws.cell(header_row, col)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True)
        ws.column_dimensions[get_column_letter(col)].width = 22
    ws.column_dimensions["J"].width = 36
    ws.column_dimensions["K"].width = 80

    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)
        print(f"Wrote {path}")


def append_drive_sheet(summary_rows: list[dict], images: list[dict], skipped: list[str], xlsx_paths: list[Path]) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Font

    n_mel = sum(r["true_class"] == "mel" for r in images)
    n_nv = sum(r["true_class"] == "nv" for r in images)
    headers = [
        "training_regime",
        "architecture",
        "augmentation",
        "n_images",
        "n_mel",
        "n_nv",
        "top1_accuracy",
        "melanoma_recall",
        "nv_recall",
        "pred_distribution",
        "weights",
        "notes",
    ]
    note = (
        f"Pipsqueak Fitzpatrick V–VI n={len(images)} ({n_mel} mel, {n_nv} nv); "
        "descriptive only. No full Fitzpatrick17k in repo."
    )
    if skipped:
        note += " Skipped: " + "; ".join(skipped)

    for path in xlsx_paths:
        if not path.is_file():
            print(f"Drive workbook missing, skip append: {path}")
            continue
        wb = load_workbook(path)
        sheet_name = "Fitzpatrick_Pipsquek"
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        ws = wb.create_sheet(sheet_name)
        ws.append(["field", "value"])
        ws.append(["dataset", "data/Pipsquek/"])
        ws.append(["n_images", len(images)])
        ws.append(["classes", "mel, nv"])
        ws.append(["device", "cpu"])
        ws.append(["skipped", "; ".join(skipped) if skipped else "none"])
        ws.append([])
        ws.append(headers)
        for cell in ws[8]:
            cell.font = Font(bold=True)
        for r in summary_rows:
            ws.append([r.get(h, note if h == "notes" else None) for h in headers])
        readme = wb["README"] if "README" in wb.sheetnames else None
        if readme is not None:
            already = any(
                row[0] and "Fitzpatrick_Pipsquek" in str(row[0])
                for row in readme.iter_rows(min_col=1, max_col=1, values_only=True)
            )
            if not already:
                readme.append((None,))
                readme.append(
                    (
                        "Fitzpatrick_Pipsquek — Pipsqueak n=16 real Fitzpatrick V–VI "
                        "(9 melanoma, 7 nevus). Light-only + Combined LAB + Combined Qwen-sharp. "
                        "All 27 checkpoints. Descriptive only.",
                    )
                )
        wb.save(path)
        print(f"Appended {sheet_name} to {path}")


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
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
    missing = [s["weights"] for s in specs if not Path(s["weights"]).is_file()]
    if missing:
        for path in missing:
            print(f"Missing weights: {path}", file=sys.stderr)
        return 2

    skipped: list[str] = []
    print(f"\nEvaluating {len(specs)} models on {len(images)} images (device={args.device}, workers={args.workers})...")
    t0 = time.time()
    inference_rows, summary_rows = evaluate(
        images, specs, imgsz=args.imgsz, device=args.device, workers=args.workers
    )
    elapsed = time.time() - t0

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inference_csv = out / "fitzpatrick_all_checkpoints_inference.csv"
    summary_csv = out / "fitzpatrick_all_checkpoints.csv"
    summary_md = out / "fitzpatrick_all_checkpoints.md"
    write_csv(inference_csv, inference_rows)
    write_csv(summary_csv, summary_rows)
    write_summary_md(images, summary_rows, skipped, summary_md)
    print(f"Wrote {inference_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_md}")

    sibling_paths = [
        out / "Fitzpatrick_all_checkpoints.xlsx",
        Path(__file__).resolve().parent.parent.parent / "HAM10000_drive_upload_20" / "Fitzpatrick_all_checkpoints.xlsx",
    ]
    write_xlsx(summary_rows, images, skipped, sibling_paths)
    append_drive_sheet(
        summary_rows,
        images,
        skipped,
        [
            out / "HAM10000_val_results_for_drive.xlsx",
            Path(__file__).resolve().parent.parent.parent
            / "HAM10000_drive_upload_20"
            / "HAM10000_val_results_for_drive.xlsx",
        ],
    )

    print("\nFitzpatrick / Pipsqueak all checkpoints:")
    print(f"{'Regime':<22} {'Arch':<8} {'Aug':<8} {'Top-1':>8} {'Mel R':>8} {'NV R':>8}")
    for r in summary_rows:
        print(
            f"{r['training_regime']:<22} {r['architecture']:<8} {r['augmentation']:<8} "
            f"{r['top1_accuracy']:8.4f} {r['melanoma_recall']:8.4f} {r['nv_recall']:8.4f}"
        )
    print(f"Done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
