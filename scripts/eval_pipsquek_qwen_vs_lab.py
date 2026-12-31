#!/usr/bin/env python3
"""Pipsqueak (real Fitzpatrick V–VI) eval: Combined LAB vs Combined Qwen-sharp.

Reuses ``eval_pipsquek.evaluate`` (top-1, melanoma recall, nv recall; MEL→mel,
NV→nv). Same 16-image Pipsqueak subset as the earlier dark-val comparison.
Does not overwrite the 18-model ``pipsquek_summary.csv``.

Checkpoints (prefer live training_runs ``weights/best.pt``):
  Combined LAB (paper CIELAB, no-aug): YOLOv8 / YOLO11 / YOLO26
  Combined Qwen-sharp:                 YOLOv8 / YOLO11 / YOLO26

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/eval_pipsquek_qwen_vs_lab.py --device mps
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipsquek import evaluate, load_images, write_csv  # noqa: E402

ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLO26"]
LAB_COLOR = "#4C78A8"
QWEN_COLOR = "#F58518"

# (architecture, regime, relative path candidates under bias-root)
WEIGHT_CANDIDATES: dict[str, dict[str, tuple[str, ...]]] = {
    "YOLOv8": {
        "lab": (
            "training_runs_yolov8_combined/ham10000_classify_combined/weights/best.pt",
            "trained_results/ham10000_classify_combined/best.pt",
        ),
        "qwen": (
            "training_runs_yolov8_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y8_combined_mps/weights/best.pt",
            "trained_results/ham10000_classify_qwen_sharp_combined_y8_combined_mps/best.pt",
        ),
    },
    "YOLO11": {
        "lab": (
            "training_runs_yolo11_combined/ham10000_classify_combined_y11/weights/best.pt",
            "trained_results/ham10000_classify_combined_y11/best.pt",
        ),
        "qwen": (
            "training_runs_yolo11_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y11_combined_mps/weights/best.pt",
            "trained_results/ham10000_classify_qwen_sharp_combined_y11_combined_mps/best.pt",
        ),
    },
    "YOLO26": {
        "lab": (
            "training_runs_yolo26_combined/ham10000_classify_combined_y26/weights/best.pt",
            "trained_results/ham10000_classify_combined_y26/best.pt",
        ),
        "qwen": (
            "training_runs_yolo26_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y26_combined_mps/weights/best.pt",
            "trained_results/ham10000_classify_qwen_sharp_combined_y26_combined_mps/best.pt",
        ),
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--bias-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "Pipsquek",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <bias-root>/data/darkened/qwen_vs_lab_combined_compare",
    )
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default="mps")
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def resolve_weight(bias_root: Path, rels: tuple[str, ...]) -> Path:
    for rel in rels:
        path = bias_root / rel
        if path.is_file():
            return path
    raise FileNotFoundError("Missing best.pt; tried:\n  " + "\n  ".join(str(bias_root / r) for r in rels))


def model_specs(bias_root: Path) -> list[dict]:
    specs: list[dict] = []
    for arch in ARCH_ORDER:
        for regime, label in (("lab", "Combined LAB"), ("qwen", "Combined Qwen-sharp")):
            weights = resolve_weight(bias_root, WEIGHT_CANDIDATES[arch][regime])
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": "No aug",
                    "training_regime": label,
                    "weights": str(weights),
                }
            )
    return specs


def lookup(rows: list[dict], arch: str, regime: str, col: str) -> float:
    for r in rows:
        if r["architecture"] == arch and r["training_regime"] == regime:
            return float(r[col])
    raise KeyError((arch, regime, col))


def save(fig, out_dir: Path, stem: str, dpi: int) -> None:
    import matplotlib.pyplot as plt

    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def grouped_bars(
    labels: list[str],
    lab_vals: list[float],
    qwen_vals: list[float],
    *,
    ylabel: str,
    title: str,
    note: str,
):
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    bars_l = ax.bar(x - width / 2, lab_vals, width, label="Combined LAB (paper CIELAB)", color=LAB_COLOR)
    bars_q = ax.bar(x + width / 2, qwen_vals, width, label="Combined Qwen-sharp (synthetic)", color=QWEN_COLOR)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bars in (bars_l, bars_q):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


def two_panel(
    labels: list[str],
    lab_top1: list[float],
    qwen_top1: list[float],
    lab_mel: list[float],
    qwen_mel: list[float],
    *,
    note: str,
):
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), sharey=True)
    panels = [
        (axes[0], lab_top1, qwen_top1, "Top-1 accuracy", "Pipsqueak top-1"),
        (axes[1], lab_mel, qwen_mel, "Melanoma recall", "Pipsqueak melanoma recall"),
    ]
    for ax, lab_vals, qwen_vals, ylabel, title in panels:
        bars_l = ax.bar(x - width / 2, lab_vals, width, label="Combined LAB (paper CIELAB)", color=LAB_COLOR)
        bars_q = ax.bar(x + width / 2, qwen_vals, width, label="Combined Qwen-sharp (synthetic)", color=QWEN_COLOR)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Model")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for bars in (bars_l, bars_q):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.02,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axes[1].legend(loc="upper right", frameon=True, fontsize=8)
    fig.suptitle(
        "Combined LAB vs Combined Qwen-sharp on Pipsqueak (real Fitzpatrick V–VI)",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    return fig


def write_summary_md(images: list[dict], summary_rows: list[dict], path: Path) -> None:
    n_mel = sum(r["true_class"] == "mel" for r in images)
    n_nv = sum(r["true_class"] == "nv" for r in images)
    lines = [
        "# Pipsqueak — Combined LAB vs Combined Qwen-sharp",
        "",
        f"- **Images:** {len(images)} (Pipsqueak / Fitzpatrick V–VI; same subset as prior eval)",
        f"- **Melanoma (`mel`):** {n_mel}",
        f"- **Nevus (`nv`):** {n_nv}",
        "- **Metrics:** same as `eval_pipsquek.py` (top-1, melanoma recall, nv recall)",
        "- **Weights:** Combined LAB (paper CIELAB, no-aug) vs Combined Qwen-sharp `best.pt`",
        "",
        "| Architecture | Training | Top-1 | Melanoma recall | NV recall | Predictions |",
        "|--------------|----------|------:|----------------:|----------:|-------------|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['architecture']} | {r['training_regime']} | "
            f"{r['top1_accuracy']:.3f} | {r['melanoma_recall']:.3f} | {r['nv_recall']:.3f} | "
            f"{r['pred_distribution']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    bias_root = args.bias_root.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir or bias_root / "data" / "darkened" / "qwen_vs_lab_combined_compare").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "labels.csv").is_file():
        print(f"Pipsqueak labels not found: {data_dir / 'labels.csv'}", file=sys.stderr)
        return 1

    images = load_images(data_dir)
    print(f"Loaded {len(images)} Pipsqueak images from {data_dir}")
    print(
        f"  mel={sum(r['true_class']=='mel' for r in images)}  "
        f"nv={sum(r['true_class']=='nv' for r in images)}"
    )

    specs = model_specs(bias_root)
    for spec in specs:
        print(f"  {spec['architecture']:7} {spec['training_regime']}: {spec['weights']}")

    print(f"\nEvaluating {len(specs)} models on {len(images)} images (device={args.device})...")
    t0 = time.time()
    inference_rows, summary_rows = evaluate(
        images, specs, imgsz=args.imgsz, device=args.device
    )
    elapsed = time.time() - t0

    inference_csv = out_dir / "qwen_vs_lab_pipsquek_inference.csv"
    summary_csv = out_dir / "qwen_vs_lab_pipsquek_summary.csv"
    summary_md = out_dir / "qwen_vs_lab_pipsquek_summary.md"
    write_csv(inference_csv, inference_rows)
    write_csv(summary_csv, summary_rows)
    write_summary_md(images, summary_rows, summary_md)
    print(f"Wrote {inference_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_md}")

    note = (
        f"Pipsqueak real Fitzpatrick V–VI (n={len(images)}; "
        f"{sum(r['true_class']=='mel' for r in images)} melanoma, "
        f"{sum(r['true_class']=='nv' for r in images)} nevus). "
        "Same labels/metrics as eval_pipsquek.py. Combined no-aug best.pt."
    )
    lab_top1 = [lookup(summary_rows, a, "Combined LAB", "top1_accuracy") for a in ARCH_ORDER]
    qwen_top1 = [lookup(summary_rows, a, "Combined Qwen-sharp", "top1_accuracy") for a in ARCH_ORDER]
    lab_mel = [lookup(summary_rows, a, "Combined LAB", "melanoma_recall") for a in ARCH_ORDER]
    qwen_mel = [lookup(summary_rows, a, "Combined Qwen-sharp", "melanoma_recall") for a in ARCH_ORDER]

    save(
        grouped_bars(
            ARCH_ORDER,
            lab_top1,
            qwen_top1,
            ylabel="Top-1 accuracy",
            title="Combined LAB vs Combined Qwen-sharp — Pipsqueak top-1",
            note=note,
        ),
        out_dir,
        "qwen_vs_lab_pipsquek_top1",
        args.dpi,
    )
    save(
        grouped_bars(
            ARCH_ORDER,
            lab_mel,
            qwen_mel,
            ylabel="Melanoma recall",
            title="Combined LAB vs Combined Qwen-sharp — Pipsqueak melanoma recall",
            note=note,
        ),
        out_dir,
        "qwen_vs_lab_pipsquek_melanoma_recall",
        args.dpi,
    )
    save(
        two_panel(ARCH_ORDER, lab_top1, qwen_top1, lab_mel, qwen_mel, note=note),
        out_dir,
        "qwen_vs_lab_pipsquek_compare",
        args.dpi,
    )

    print("\nPipsqueak Combined LAB vs Combined Qwen-sharp:")
    print(f"{'Model':<8} {'Regime':<22} {'Top-1':>8} {'Mel R':>8} {'NV R':>8}")
    for r in summary_rows:
        print(
            f"{r['architecture']:<8} {r['training_regime']:<22} "
            f"{r['top1_accuracy']:8.4f} {r['melanoma_recall']:8.4f} {r['nv_recall']:8.4f}"
        )
    print(f"Done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
