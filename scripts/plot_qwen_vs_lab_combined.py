#!/usr/bin/env python3
"""Compare Combined LAB (paper CIELAB) vs Combined Qwen-sharp (synthetic dark).

Reads Ultralytics results.csv for YOLOv8 / YOLO11 / YOLO26. Primary bar metric
is BEST val top-1 (same as plot_light_vs_combined_comparison.py). Also writes
last-epoch top-1, top-5, and per-model epoch curves.

Writes under data/darkened/qwen_vs_lab_combined_compare/:
  qwen_vs_lab_combined_metrics.csv
  qwen_vs_lab_combined_top1_best.{png,pdf}
  qwen_vs_lab_combined_top1_last.{png,pdf}
  qwen_vs_lab_combined_top5_best.{png,pdf}
  qwen_vs_lab_combined_epoch_curves.{png,pdf}

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/plot_qwen_vs_lab_combined.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLO26"]
LAB_COLOR = "#4C78A8"
QWEN_COLOR = "#F58518"

# Prefer live training_runs; fall back to archived trained_results copies.
RUNS: dict[str, dict[str, tuple[str, ...]]] = {
    "YOLOv8": {
        "lab": (
            "training_runs_yolov8_combined/ham10000_classify_combined/results.csv",
            "trained_results/ham10000_classify_combined/results.csv",
        ),
        "qwen": (
            "training_runs_yolov8_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y8_combined_mps/results.csv",
            "trained_results/ham10000_classify_qwen_sharp_combined_y8_combined_mps/results.csv",
        ),
    },
    "YOLO11": {
        "lab": (
            "training_runs_yolo11_combined/ham10000_classify_combined_y11/results.csv",
            "trained_results/ham10000_classify_combined_y11/results.csv",
        ),
        "qwen": (
            "training_runs_yolo11_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y11_combined_mps/results.csv",
            "trained_results/ham10000_classify_qwen_sharp_combined_y11_combined_mps/results.csv",
        ),
    },
    "YOLO26": {
        "lab": (
            "training_runs_yolo26_combined/ham10000_classify_combined_y26/results.csv",
            "trained_results/ham10000_classify_combined_y26/results.csv",
        ),
        "qwen": (
            "training_runs_yolo26_qwen_sharp_combined/ham10000_classify_qwen_sharp_combined_y26_combined_mps/results.csv",
            "trained_results/ham10000_classify_qwen_sharp_combined_y26_combined_mps/results.csv",
        ),
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bias-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <bias-root>/data/darkened/qwen_vs_lab_combined_compare",
    )
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def _field(row: dict[str, str], name: str) -> str:
    if name in row:
        return row[name]
    lookup = {k.strip(): k for k in row}
    return row[lookup[name]]


def resolve_csv(bias_root: Path, rels: tuple[str, ...]) -> Path:
    for rel in rels:
        path = bias_root / rel
        if path.is_file():
            return path
    raise FileNotFoundError("Missing results.csv; tried:\n  " + "\n  ".join(str(bias_root / r) for r in rels))


def load_epoch_series(path: Path) -> dict[int, dict[str, float]]:
    """Last row per epoch (YOLOv8 LAB logs each epoch twice)."""
    by_epoch: dict[int, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            epoch = int(float(_field(row, "epoch")))
            by_epoch[epoch] = {
                "top1": float(_field(row, "metrics/accuracy_top1")),
                "top5": float(_field(row, "metrics/accuracy_top5")),
            }
    if not by_epoch:
        raise ValueError(f"Empty results: {path}")
    return by_epoch


def summarize(series: dict[int, dict[str, float]]) -> dict[str, float | int]:
    best_ep = max(series, key=lambda e: series[e]["top1"])
    last_ep = max(series)
    return {
        "best_top1": series[best_ep]["top1"],
        "best_top1_epoch": best_ep,
        "best_top5": series[best_ep]["top5"],
        "best_top5_any": max(series[e]["top5"] for e in series),
        "last_top1": series[last_ep]["top1"],
        "last_top5": series[last_ep]["top5"],
        "last_epoch": last_ep,
        "n_epochs": len(series),
    }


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
    ymin = min(lab_vals + qwen_vals)
    ymax = max(lab_vals + qwen_vals)
    # Tight y-axis: these runs sit in a ~3 pp band; a 0–1 scale hides the gaps.
    lo = max(0.0, ymin - 0.025)
    hi = min(1.0, ymax + 0.018)
    ax.set_ylim(lo, hi)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bars in (bars_l, bars_q):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + (hi - lo) * 0.012,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def epoch_curves(payload: dict[str, dict[str, dict[int, dict[str, float]]]]):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
    for ax, arch in zip(axes, ARCH_ORDER):
        lab = payload[arch]["lab"]
        qwen = payload[arch]["qwen"]
        lab_x, lab_y = zip(*sorted((e, lab[e]["top1"]) for e in lab))
        qwen_x, qwen_y = zip(*sorted((e, qwen[e]["top1"]) for e in qwen))
        ax.plot(lab_x, lab_y, color=LAB_COLOR, linewidth=1.8, label="Combined LAB")
        ax.plot(qwen_x, qwen_y, color=QWEN_COLOR, linewidth=1.8, label="Combined Qwen-sharp")
        ax.set_title(arch)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 100)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_ylim(0.70, 0.92)
    axes[0].set_ylabel("Validation top-1 accuracy")
    axes[2].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle("Validation top-1 vs epoch: Combined LAB vs Combined Qwen-sharp", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def main() -> int:
    args = parse_args()
    bias_root = args.bias_root.resolve()
    out_dir = (args.out_dir or bias_root / "data" / "darkened" / "qwen_vs_lab_combined_compare").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    series: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    rows: list[dict[str, object]] = []
    for arch in ARCH_ORDER:
        series[arch] = {}
        for regime in ("lab", "qwen"):
            path = resolve_csv(bias_root, RUNS[arch][regime])
            series[arch][regime] = load_epoch_series(path)
            stats = summarize(series[arch][regime])
            rows.append(
                {
                    "architecture": arch,
                    "training_regime": "Combined LAB" if regime == "lab" else "Combined Qwen-sharp",
                    "results_csv": str(path.relative_to(bias_root)),
                    **stats,
                }
            )

    csv_path = out_dir / "qwen_vs_lab_combined_metrics.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    note = (
        "Val sets share the same 4,006 images (original HAM10000 + dark pair). "
        "Dark images differ: paper CIELAB vs Qwen-sharp. Best = max val top-1 in results.csv."
    )

    def col(regime: str, key: str) -> list[float]:
        out = []
        for arch in ARCH_ORDER:
            stats = summarize(series[arch][regime])
            out.append(float(stats[key]))
        return out

    save(
        grouped_bars(
            ARCH_ORDER,
            col("lab", "best_top1"),
            col("qwen", "best_top1"),
            ylabel="Best validation top-1 accuracy",
            title="Combined LAB vs Combined Qwen-sharp — best val top-1",
            note=note,
        ),
        out_dir,
        "qwen_vs_lab_combined_top1_best",
        args.dpi,
    )
    save(
        grouped_bars(
            ARCH_ORDER,
            col("lab", "last_top1"),
            col("qwen", "last_top1"),
            ylabel="Last-epoch validation top-1 accuracy",
            title="Combined LAB vs Combined Qwen-sharp — last-epoch val top-1",
            note=note.replace("Best = max val top-1 in results.csv.", "Last = epoch 100."),
        ),
        out_dir,
        "qwen_vs_lab_combined_top1_last",
        args.dpi,
    )
    save(
        grouped_bars(
            ARCH_ORDER,
            col("lab", "best_top5"),
            col("qwen", "best_top5"),
            ylabel="Val top-5 at best-top-1 epoch",
            title="Combined LAB vs Combined Qwen-sharp — top-5 at best top-1 epoch",
            note=note,
        ),
        out_dir,
        "qwen_vs_lab_combined_top5_best",
        args.dpi,
    )
    save(epoch_curves(series), out_dir, "qwen_vs_lab_combined_epoch_curves", args.dpi)

    print("\nNumbers used (best = max metrics/accuracy_top1; last = final epoch):")
    print(f"{'Model':<8} {'Regime':<22} {'Best top-1':>10} {'@ep':>4} {'Last top-1':>10} {'Best top-5':>10}")
    for row in rows:
        print(
            f"{row['architecture']:<8} {row['training_regime']:<22} "
            f"{row['best_top1']:10.5f} {row['best_top1_epoch']:4d} "
            f"{row['last_top1']:10.5f} {row['best_top5']:10.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
