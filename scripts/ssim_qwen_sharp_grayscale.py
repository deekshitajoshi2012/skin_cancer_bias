#!/usr/bin/env python3
"""Grayscale SSIM: original HAM10000 vs Qwen-sharp.

Both images are converted to 8-bit grayscale, then SSIM is computed
with an 11×11 Gaussian window (Wang et al.; same constants as scikit-image).

    .venv/bin/python3 scripts/ssim_qwen_sharp_grayscale.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
ORIG = ROOT / "HAM10000_classify"
QWEN = ROOT / "HAM10000_classify_qwen_sharp_dark"
OUT = BIAS / "results" / "qwen_sharp_grayscale_ssim.csv"
EXAMPLES = [
    ("akiec", "ISIC_0024450"),
    ("bcc", "ISIC_0024345"),
    ("bkl", "ISIC_0024338"),
    ("df", "ISIC_0025154"),
    ("mel", "ISIC_0024333"),
    ("nv", "ISIC_0024314"),
    ("vasc", "ISIC_0024662"),
]


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM on uint8 grayscale, data_range=255, Gaussian 11×11 σ=1.5."""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    ksize = 11
    sigma = 1.5
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (ksize, ksize), sigma)
    mu_y = cv2.GaussianBlur(y, (ksize, ksize), sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = cv2.GaussianBlur(x * x, (ksize, ksize), sigma) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, (ksize, ksize), sigma) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, (ksize, ksize), sigma) - mu_xy
    num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / den))


def mean_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = src.astype(np.float64) - src.mean() + ref.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def load_gray(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im


def summarize(vals: list[float]) -> str:
    return f"{statistics.mean(vals):.4f} ± {statistics.pstdev(vals):.4f}  min={min(vals):.4f}  max={max(vals):.4f}  n={len(vals)}"


def main() -> int:
    inputs = sorted(
        p
        for p in ORIG.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and p.parts[-3] in ("train", "val")
    )
    if not inputs:
        print(f"No images under {ORIG}")
        return 2

    rows = []
    by_split: dict[str, list[float]] = defaultdict(list)
    by_class: dict[str, list[float]] = defaultdict(list)
    ssim_raw: list[float] = []
    ssim_matched: list[float] = []

    for i, orig_p in enumerate(inputs, 1):
        rel = orig_p.relative_to(ORIG)
        qwen_p = QWEN / rel
        if not qwen_p.is_file():
            raise FileNotFoundError(qwen_p)
        g0 = load_gray(orig_p)
        g1 = load_gray(qwen_p)
        s = ssim_gray(g0, g1)
        s_m = ssim_gray(g0, mean_match(g1, g0))
        split = orig_p.parts[-3]
        cls = orig_p.parts[-2]
        rows.append(
            {
                "split": split,
                "class": cls,
                "image_id": orig_p.stem,
                "ssim_gray": f"{s:.6f}",
                "ssim_gray_mean_matched": f"{s_m:.6f}",
            }
        )
        ssim_raw.append(s)
        ssim_matched.append(s_m)
        by_split[split].append(s)
        by_class[cls].append(s)
        if i % 1000 == 0:
            print(f"  {i}/{len(inputs)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nGrayscale SSIM  original vs Qwen-sharp")
    print("  all           ", summarize(ssim_raw))
    print("  mean-matched L", summarize(ssim_matched))
    print("  train         ", summarize(by_split["train"]))
    print("  val           ", summarize(by_split["val"]))
    print("\nBy class (raw grayscale SSIM):")
    for cls in sorted(by_class):
        print(f"  {cls:6} {summarize(by_class[cls])}")

    print("\nPaper example lesions (val):")
    print(f"  {'class':6} {'id':14} {'SSIM gray':>10} {'mean-matched':>13}")
    lookup = {(r["class"], r["image_id"]): r for r in rows}
    for cls, isic in EXAMPLES:
        r = lookup.get((cls, isic))
        if r is None:
            print(f"  {cls:6} {isic:14} missing")
            continue
        print(f"  {cls:6} {isic:14} {float(r['ssim_gray']):10.4f} {float(r['ssim_gray_mean_matched']):13.4f}")

    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
