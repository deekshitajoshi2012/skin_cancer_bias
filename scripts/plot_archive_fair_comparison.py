#!/usr/bin/env python3
"""Fair-style eval + bar charts for archive.zip (light vs dark skin sort).

Runs all 18 models on archive light and dark subsets separately and writes charts
matching results/fair_18models_*.png style.

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/plot_archive_fair_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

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

LIGHT_COLOR = "#4C78A8"
COMBINED_COLOR = "#F58518"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "archive_dataset" / "manifest.csv",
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
        default=Path(__file__).resolve().parent.parent.parent / "data" / "archive_dataset" / "results",
    )
    p.add_argument(
        "--copy-to",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="Also copy PNG outputs here (Skin_Cancer_Bias/results).",
    )
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def load_manifest(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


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


def predict_subset(model, rows: list[dict], *, imgsz: int, device: str | None) -> list[dict]:
    paths = [row["sorted_path"] for row in rows]
    results = model.predict(paths, imgsz=imgsz, device=device, verbose=False)
    out: list[dict] = []
    for row, result in zip(rows, results):
        pred = result.names[int(result.probs.top1)]
        truth = row["inferred_class"]
        out.append(
            {
                "filename": row["filename"],
                "skin_L_median": row["skin_L_median"],
                "true_class": truth,
                "pred_class": pred,
                "confidence": round(float(result.probs.top1conf), 4),
                "correct": truth != "unknown" and pred == truth,
            }
        )
    return out


def accuracy_from_preds(preds: list[dict]) -> float:
    labeled = [p for p in preds if p["true_class"] != "unknown"]
    if not labeled:
        return float("nan")
    return sum(p["correct"] for p in labeled) / len(labeled)


def run_eval(
    manifest_rows: list[dict],
    specs: list[dict],
    *,
    imgsz: int,
    device: str | None,
) -> tuple[list[dict], list[dict]]:
    from ultralytics import YOLO

    light_rows = [r for r in manifest_rows if r["skin_tone"] == "light"]
    dark_rows = [r for r in manifest_rows if r["skin_tone"] == "dark"]
    if not light_rows or not dark_rows:
        raise RuntimeError("Manifest must contain both light and dark images.")

    n_light = len(light_rows)
    n_dark = len(dark_rows)
    n_light_labeled = sum(1 for r in light_rows if r["inferred_class"] != "unknown")
    n_dark_labeled = sum(1 for r in dark_rows if r["inferred_class"] != "unknown")

    summary_rows: list[dict] = []
    inference_rows: list[dict] = []

    for spec in specs:
        model = YOLO(spec["weights"])
        light_preds = predict_subset(model, light_rows, imgsz=imgsz, device=device)
        dark_preds = predict_subset(model, dark_rows, imgsz=imgsz, device=device)
        light_acc = accuracy_from_preds(light_preds)
        dark_acc = accuracy_from_preds(dark_preds)

        for tone, preds in [("light", light_preds), ("dark", dark_preds)]:
            for pred in preds:
                inference_rows.append({**spec, "skin_tone": tone, **pred})

        summary_rows.append(
            {
                **spec,
                "n_light": n_light,
                "n_dark": n_dark,
                "n_light_labeled": n_light_labeled,
                "n_dark_labeled": n_dark_labeled,
                "light_top1": light_acc,
                "dark_top1": dark_acc,
                "delta_dark_minus_light": dark_acc - light_acc,
            }
        )
        print(
            f"{spec['architecture']} {spec['augmentation']} {spec['training_regime']}: "
            f"light={light_acc:.3f} dark={dark_acc:.3f}"
        )

    return summary_rows, inference_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def grouped_regime_chart(summary, *, val_col: str, title: str, ylabel: str, dpi: int, out_path: Path):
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
    bars_c = ax.bar(x + width / 2, combined_vals, width, label="Combined light+dark training", color=COMBINED_COLOR)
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
            if np.isnan(h):
                continue
            y_text = max(h + 0.01, 0.025)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_text,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold" if h == 0 else "normal",
            )
            if h == 0:
                ax.plot(
                    [bar.get_x(), bar.get_x() + bar.get_width()],
                    [0.005, 0.005],
                    color=bar.get_facecolor(),
                    linewidth=3,
                    solid_capstyle="butt",
                )
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_both_val(
    summary,
    *,
    out_path: Path,
    n_light: int,
    n_dark: int,
    n_light_labeled: int,
    n_dark_labeled: int,
    dpi: int,
):
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{arch}\n{setting}" for arch in ARCH_ORDER for setting in SETTING_ORDER]
    x = np.arange(len(labels))
    width = 0.2
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    bar_specs = [
        ("Light-only HAM10000", "light_top1", LIGHT_COLOR, "Light-only · light images"),
        ("Light-only HAM10000", "dark_top1", "#72B7B2", "Light-only · dark images"),
        ("Combined light+dark", "light_top1", COMBINED_COLOR, "Combined · light images"),
        ("Combined light+dark", "dark_top1", "#FF9DA6", "Combined · dark images"),
    ]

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
            if np.isnan(h):
                continue
            y_text = max(h + 0.008, 0.025)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_text,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
                fontweight="bold" if h == 0 else "normal",
            )
            if h == 0:
                ax.plot(
                    [bar.get_x(), bar.get_x() + bar.get_width()],
                    [0.005, 0.005],
                    color=color,
                    linewidth=3,
                    solid_capstyle="butt",
                )

    ax.set_ylabel("Top-1 accuracy")
    ax.set_title(
        "Fair inference on archive.zip light and dark images "
        f"(same sorted sets for all 18 models; n={n_light} light, n={n_dark} dark; "
        f"labeled n={n_light_labeled}/{n_dark_labeled})"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="gray", linewidth=0.8, alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.copy_to.mkdir(parents=True, exist_ok=True)

    if not args.manifest.is_file():
        print(f"Manifest not found: {args.manifest}. Run process_archive_dataset.py first.", file=sys.stderr)
        return 1

    manifest_rows = load_manifest(args.manifest)
    n_light = sum(1 for r in manifest_rows if r["skin_tone"] == "light")
    n_dark = sum(1 for r in manifest_rows if r["skin_tone"] == "dark")
    n_light_labeled = sum(
        1 for r in manifest_rows if r["skin_tone"] == "light" and r["inferred_class"] != "unknown"
    )
    n_dark_labeled = sum(
        1 for r in manifest_rows if r["skin_tone"] == "dark" and r["inferred_class"] != "unknown"
    )

    summary_csv = args.out_dir / "archive_fair_summary.csv"
    inference_csv = args.out_dir / "archive_fair_inference.csv"

    if not args.skip_eval:
        try:
            from ultralytics import YOLO  # noqa: F401
        except ImportError as exc:
            print(f"Missing dependency: {exc.name}", file=sys.stderr)
            return 1

        specs = model_specs(args.models_dir.resolve(), args.combined_dir.resolve())
        for spec in specs:
            if not Path(spec["weights"]).is_file():
                print(f"Missing weights: {spec['weights']}", file=sys.stderr)
                return 2

        summary_rows, inference_rows = run_eval(
            manifest_rows, specs, imgsz=args.imgsz, device=args.device
        )
        write_csv(summary_csv, summary_rows)
        write_csv(inference_csv, inference_rows)
        print(f"Wrote {summary_csv}")
        print(f"Wrote {inference_csv}")
    elif not summary_csv.is_file():
        print(f"Summary CSV not found: {summary_csv}", file=sys.stderr)
        return 1

    import pandas as pd

    summary = pd.read_csv(summary_csv)
    ylabel = f"Top-1 accuracy (labeled HAM10000 classes; n={n_light_labeled}/{n_dark_labeled})"

    charts = {
        "archive_fair_both_val.png": lambda p: plot_both_val(
            summary,
            out_path=p,
            n_light=n_light,
            n_dark=n_dark,
            n_light_labeled=n_light_labeled,
            n_dark_labeled=n_dark_labeled,
            dpi=args.dpi,
        ),
        "archive_fair_light_val.png": lambda p: grouped_regime_chart(
            summary,
            val_col="light_top1",
            title=f"Archive.zip — light-skin images only (n={n_light}, labeled n={n_light_labeled})",
            ylabel=ylabel,
            dpi=args.dpi,
            out_path=p,
        ),
        "archive_fair_dark_val.png": lambda p: grouped_regime_chart(
            summary,
            val_col="dark_top1",
            title=f"Archive.zip — dark-skin images only (n={n_dark}, labeled n={n_dark_labeled})",
            ylabel=ylabel,
            dpi=args.dpi,
            out_path=p,
        ),
    }

    for name, plot_fn in charts.items():
        out_path = args.out_dir / name
        plot_fn(out_path)
        copy_path = args.copy_to / name
        shutil.copy2(out_path, copy_path)
        print(f"Wrote {out_path}")
        print(f"Copied {copy_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
