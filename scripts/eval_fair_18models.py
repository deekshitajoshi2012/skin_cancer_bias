#!/usr/bin/env python3
"""Fair comparison: run all 18 checkpoints on the same light and dark val sets.

Baseline (9): ../models/*.pt — trained on light-only HAM10000.
Combined (9): trained_results/*/best.pt — trained on light+dark combined data.

Both groups are evaluated on:
  * HAM10000_classify/val          (light, n≈2,003)
  * HAM10000_classify_dark/val     (synthetic dark, n≈2,003)

Writes:
  results/fair_18models_inference.csv
  results/fair_18models_summary.csv
  results/fair_18models_summary.md

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/eval_fair_18models.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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

COMBINED_QWEN_ARCHIVE: dict[tuple[str, str], str] = {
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
        "--val-light",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val"),
    )
    p.add_argument(
        "--val-dark",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark/val"),
    )
    p.add_argument("--out-csv", type=Path, default=Path("results/fair_18models_inference.csv"))
    p.add_argument("--out-summary-csv", type=Path, default=Path("results/fair_18models_summary.csv"))
    p.add_argument("--out-md", type=Path, default=Path("results/fair_18models_summary.md"))
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Ultralytics predict workers. Use 0 on CPU to avoid competing with a live train job.",
    )
    p.add_argument("--limit", type=int, default=0, help="Max images per val split (0 = all)")
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate only the 9 light-only parent checkpoints (skip combined weights).",
    )
    p.add_argument(
        "--skip-light-dark",
        action="store_true",
        help="Do not evaluate the original light/dark val pair.",
    )
    p.add_argument(
        "--val-extra",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Extra val split, e.g. combined_lab=/path/to/val. Repeatable.",
    )
    p.add_argument(
        "--include-qwen-combined",
        action="store_true",
        help="Also evaluate the 9 combined Qwen-sharp checkpoints.",
    )
    p.add_argument(
        "--only-regime",
        choices=["light-only", "combined-lab", "combined-qwen"],
        default=None,
        help="Evaluate only this training regime (9 checkpoints).",
    )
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


def parse_val_extra(items: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--val-extra must be NAME=PATH, got {item!r}")
        name, path_str = item.split("=", 1)
        name = name.strip()
        path = Path(path_str.strip()).expanduser().resolve()
        if not name:
            raise ValueError(f"--val-extra name is empty: {item!r}")
        parsed.append((name, path))
    return parsed


def evaluate_split(
    model, samples: list[tuple[str, Path]], *, imgsz: int, device, batch: int, workers: int | None
):
    from sklearn.metrics import precision_recall_fscore_support

    y_true: list[str] = []
    y_pred: list[str] = []
    paths = [str(p) for _, p in samples]
    truths = [t for t, _ in samples]

    predict_kwargs = dict(imgsz=imgsz, device=device, verbose=False, batch=batch)
    if workers is not None:
        predict_kwargs["workers"] = workers

    for i in range(0, len(paths), batch):
        chunk_paths = paths[i : i + batch]
        chunk_true = truths[i : i + batch]
        results = model.predict(chunk_paths, **{**predict_kwargs, "batch": len(chunk_paths)})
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


def model_specs(
    bias_root: Path,
    models_dir: Path,
    combined_dir: Path,
    *,
    baseline_only: bool = False,
    include_qwen_combined: bool = False,
    only_regime: str | None = None,
) -> list[dict]:
    specs: list[dict] = []
    want_light = only_regime in (None, "light-only")
    want_lab = only_regime in (None, "combined-lab") and not baseline_only
    want_qwen = only_regime == "combined-qwen" or (
        include_qwen_combined and only_regime is None and not baseline_only
    )
    if only_regime == "light-only":
        want_lab = False
        want_qwen = False
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            key = (arch, setting)
            if want_light:
                specs.append(
                    {
                        "architecture": arch,
                        "augmentation": setting,
                        "training_regime": "Light-only HAM10000",
                        "weights": str(models_dir / BASELINE_WEIGHTS[key]),
                    }
                )
            if want_lab:
                specs.append(
                    {
                        "architecture": arch,
                        "augmentation": setting,
                        "training_regime": "Combined light+dark",
                        "weights": str(combined_dir / COMBINED_ARCHIVE[key] / "best.pt"),
                    }
                )
            if want_qwen:
                specs.append(
                    {
                        "architecture": arch,
                        "augmentation": setting,
                        "training_regime": "Combined Qwen-sharp",
                        "weights": str(combined_dir / COMBINED_QWEN_ARCHIVE[key] / "best.pt"),
                    }
                )
    return specs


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

    bias_root = Path(__file__).resolve().parent.parent
    models_dir = args.models_dir.resolve()
    combined_dir = args.combined_dir.resolve()
    val_light = args.val_light.resolve()
    val_dark = args.val_dark.resolve()
    try:
        extra_vals = parse_val_extra(args.val_extra)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    splits: list[tuple[str, Path, list[tuple[str, Path]]]] = []
    if not args.skip_light_dark:
        light_samples = collect_val_paths(val_light)
        dark_samples = collect_val_paths(val_dark)
        if args.limit > 0:
            light_samples = light_samples[: args.limit]
            dark_samples = dark_samples[: args.limit]
        if not light_samples or not dark_samples:
            print("Empty validation set. Check --val-light / --val-dark paths.", file=sys.stderr)
            return 2
        splits.append(("light", val_light, light_samples))
        splits.append(("dark", val_dark, dark_samples))

    for name, path in extra_vals:
        samples = collect_val_paths(path)
        if args.limit > 0:
            samples = samples[: args.limit]
        if not samples:
            print(f"Empty extra validation set: {name} -> {path}", file=sys.stderr)
            return 2
        splits.append((name, path, samples))

    if not splits:
        print("No validation splits selected. Provide light/dark or --val-extra.", file=sys.stderr)
        return 2

    specs = model_specs(
        bias_root,
        models_dir,
        combined_dir,
        baseline_only=args.baseline_only,
        include_qwen_combined=args.include_qwen_combined,
        only_regime=args.only_regime,
    )
    for spec in specs:
        if not Path(spec["weights"]).is_file():
            print(f"Missing weights: {spec['weights']}", file=sys.stderr)
            return 3

    rows: list[dict] = []
    t0 = time.time()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        label = f"{spec['architecture']} | {spec['augmentation']} | {spec['training_regime']}"
        print(f"\n=== {label} ===", flush=True)
        print(f"    {spec['weights']}", flush=True)
        model = YOLO(spec["weights"])

        for split_name, split_path, samples in splits:
            t1 = time.time()
            m = evaluate_split(
                model,
                samples,
                imgsz=args.imgsz,
                device=args.device,
                batch=args.batch,
                workers=args.workers,
            )
            elapsed = time.time() - t1
            print(
                f"  {split_name:16s}  top1={m['top1_accuracy']:.5f}  "
                f"macro_P={m['macro_precision']:.5f}  macro_R={m['macro_recall']:.5f}  "
                f"n={m['n']}  ({elapsed:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    **spec,
                    "skin_tone": split_name,
                    "val_path": str(split_path),
                    "n_val": m["n"],
                    "top1_accuracy": m["top1_accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "elapsed_s": round(elapsed, 2),
                    "device": args.device or "",
                }
            )
            pd.DataFrame(rows).to_csv(args.out_csv, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)

    has_light_dark = {"light", "dark"}.issubset(set(df.skin_tone.unique()))
    if has_light_dark:
        summary_rows: list[dict] = []
        regimes = ["Light-only HAM10000"]
        if not args.baseline_only:
            regimes.append("Combined light+dark")
        for arch in ARCH_ORDER:
            for setting in SETTING_ORDER:
                for regime in regimes:
                    sub = df[
                        (df.architecture == arch)
                        & (df.augmentation == setting)
                        & (df.training_regime == regime)
                    ]
                    if sub.empty:
                        continue
                    light = sub[sub.skin_tone == "light"].iloc[0]
                    dark = sub[sub.skin_tone == "dark"].iloc[0]
                    summary_rows.append(
                        {
                            "architecture": arch,
                            "augmentation": setting,
                            "training_regime": regime,
                            "light_top1": light.top1_accuracy,
                            "dark_top1": dark.top1_accuracy,
                            "delta_dark_minus_light": dark.top1_accuracy - light.top1_accuracy,
                            "light_macro_p": light.macro_precision,
                            "dark_macro_p": dark.macro_precision,
                            "light_macro_r": light.macro_recall,
                            "dark_macro_r": dark.macro_recall,
                            "weights": light.weights,
                        }
                    )
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(args.out_summary_csv, index=False)
        md_lines = [
            "# Fair 18-model inference comparison",
            "",
            f"Light val: `{val_light}`  ",
            f"Dark val: `{val_dark}`  ",
            f"Images per split: {int(df[df.skin_tone == 'light'].iloc[0].n_val)}  ",
            "",
            "## Summary (same val sets)",
            "",
            "| Architecture | Aug | Training | Light Top-1 | Dark Top-1 | Δ (dark−light) |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
        for _, r in summary.iterrows():
            md_lines.append(
                f"| {r.architecture} | {r.augmentation} | {r.training_regime} | "
                f"{fmt(r.light_top1)} | {fmt(r.dark_top1)} | {r.delta_dark_minus_light:+.3f} |"
            )
        args.out_md.write_text("\n".join(md_lines) + "\n")
        print("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        df.to_csv(args.out_summary_csv, index=False)
        md_lines = [
            "# Light-only checkpoints on extra validation splits",
            "",
            f"Device: `{args.device}`  ",
            f"Batch: {args.batch}  ",
            "",
            "| Architecture | Aug | Split | N | Top-1 | Macro P | Macro R |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for _, r in df.iterrows():
            md_lines.append(
                f"| {r.architecture} | {r.augmentation} | {r.skin_tone} | {int(r.n_val)} | "
                f"{fmt(r.top1_accuracy)} | {fmt(r.macro_precision)} | {fmt(r.macro_recall)} |"
            )
        args.out_md.write_text("\n".join(md_lines) + "\n")

    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.out_summary_csv}")
    print(f"Wrote {args.out_md}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
