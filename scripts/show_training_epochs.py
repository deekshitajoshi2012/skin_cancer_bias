#!/usr/bin/env python3
"""Live epoch monitor for YOLOv8 training runs.

Prints completed epochs from results.csv. Use --watch to refresh in place.

Example
-------
    cd Skin_Cancer_Bias
    python scripts/show_training_epochs.py combined_aug_v2
    python scripts/show_training_epochs.py combined_aug_v2 --watch
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

_BIAS_ROOT = Path(__file__).resolve().parent.parent

RUNS: dict[str, Path] = {
    "combined": _BIAS_ROOT / "training_runs_yolov8_combined/ham10000_classify_combined/results.csv",
    "combined_aug_v1": _BIAS_ROOT / "training_runs_yolov8_combined_aug_v1/ham10000_classify_combined_aug_v1/results.csv",
    "combined_aug_v2": _BIAS_ROOT / "training_runs_yolov8_combined_aug_v2/ham10000_classify_combined_aug_v2/results.csv",
    "dark_aug_v2": _BIAS_ROOT / "training_runs_yolov8_dark_aug_v2/ham10000_classify_dark_aug_v2/results.csv",
}


def read_epochs(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def render(path: Path, total_epochs: int = 100) -> str:
    rows = read_epochs(path)
    lines = [
        f"Run: {path.parent.name}",
        f"File: {path}",
        f"Completed: {len(rows)} / {total_epochs} epochs",
        "",
        f"{'Ep':>4}  {'Min':>6}  {'Top-1':>7}  {'Top-5':>7}  {'Train':>8}  {'Val':>8}",
        "-" * 52,
    ]
    prev = 0.0
    for r in rows:
        ep = int(float(r["epoch"]))
        t = float(r["time"])
        dt = (t - prev) / 60 if prev else t / 60
        prev = t
        lines.append(
            f"{ep:4d}  {dt:6.1f}  {float(r['metrics/accuracy_top1']):7.4f}  "
            f"{float(r['metrics/accuracy_top5']):7.4f}  {float(r['train/loss']):8.5f}  "
            f"{float(r['val/loss']):8.5f}"
        )
    if rows:
        lines.extend(
            [
                "-" * 52,
                f"Total: {float(rows[-1]['time']) / 3600:.2f} hr  |  "
                f"Best top-1 so far: {max(float(r['metrics/accuracy_top1']) for r in rows):.4f}  |  "
                f"Latest top-1: {float(rows[-1]['metrics/accuracy_top1']):.4f}",
            ]
        )
    else:
        lines.append("(no epochs logged yet — training may still be in epoch 1)")
    if len(rows) < total_epochs:
        lines.append(f"\n>>> Epoch {len(rows) + 1} in progress… (updates when epoch finishes)")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Show YOLOv8 training epochs from results.csv")
    p.add_argument(
        "run",
        nargs="?",
        default="combined_aug_v2",
        choices=list(RUNS.keys()),
        help="training run name (default: combined_aug_v2)",
    )
    p.add_argument("--watch", "-w", action="store_true", help="refresh every 30 seconds")
    p.add_argument("--interval", type=int, default=30, help="refresh interval seconds (default: 30)")
    p.add_argument("--epochs", type=int, default=100, help="total epochs expected (default: 100)")
    args = p.parse_args()

    path = RUNS[args.run]
    if not args.watch:
        print(render(path, args.epochs))
        return

    try:
        while True:
            os.system("clear")
            print(render(path, args.epochs))
            print(f"\n(refreshing every {args.interval}s — Ctrl+C to stop)")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
