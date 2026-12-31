#!/usr/bin/env python3
"""One HAM10000 image per Pipsqueak photo, mean-shifted to that photo's LAB.

Pipsqueak IMG1–9 are melanoma → 9 HAM val melanomas.
IMG10–16 are nevus → 7 HAM val nevi (including the three Qwen smokes).

    out_LAB = orig_LAB + (μ_FST_i − μ_orig)

Same sharp mean-shift as Qwen-sharp; each Fitzpatrick image is its own target.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "data" / "Pipsquek" / "LESIONS"
OUT = BIAS / "docs" / "figures" / "fstvi_sharp_16pairs"

# Class-matched: FST melanoma→HAM melanoma, FST nevus→HAM nevus.
PAIRS = [
    ("IMG1.jpg", "mel", "ISIC_0024333"),
    ("IMG2.jpg", "mel", "ISIC_0024482"),
    ("IMG3.jpg", "mel", "ISIC_0024545"),
    ("IMG4.jpg", "mel", "ISIC_0024552"),
    ("IMG5.jpg", "mel", "ISIC_0024630"),
    ("IMG6.jpg", "mel", "ISIC_0024729"),
    ("IMG7.jpg", "mel", "ISIC_0024732"),
    ("IMG8.jpg", "mel", "ISIC_0024733"),
    ("IMG9.jpg", "mel", "ISIC_0024756"),
    ("IMG10.jpg", "nv", "ISIC_0024314"),
    ("IMG11.jpg", "nv", "ISIC_0024347"),
    ("IMG12.jpg", "nv", "ISIC_0024354"),
    ("IMG13.jpg", "nv", "ISIC_0024361"),
    ("IMG14.jpg", "nv", "ISIC_0024377"),
    ("IMG15.jpg", "nv", "ISIC_0024378"),
    ("IMG16.jpg", "nv", "ISIC_0024388"),
]


def lab_mean_bgr(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(axis=0)


def sharp_shift(orig_bgr: np.ndarray, target_mean: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_mean = lab.reshape(-1, 3).mean(axis=0)
    out = lab + (target_mean - src_mean)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def font(n: int = 13):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
    except OSError:
        return ImageFont.load_default()


def caption(im: Image.Image, text: str, bar: int = 30) -> Image.Image:
    im = im.convert("RGB")
    canvas = Image.new("RGB", (im.width, im.height + bar), (24, 24, 24))
    canvas.paste(im, (0, bar))
    ImageDraw.Draw(canvas).text((8, 7), text, fill=(255, 255, 255), font=font())
    return canvas


def bgr_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def main() -> None:
    raw = OUT / "raw"
    strips = OUT / "strips"
    raw.mkdir(parents=True, exist_ok=True)
    strips.mkdir(parents=True, exist_ok=True)
    W = 360
    rows = []
    meta_rows = []
    for ref_name, cls, isic in PAIRS:
        ref_p = REF_DIR / ref_name
        ham_p = ROOT / "HAM10000_classify" / "val" / cls / f"{isic}.jpg"
        ref = cv2.imread(str(ref_p), cv2.IMREAD_COLOR)
        orig = cv2.imread(str(ham_p), cv2.IMREAD_COLOR)
        if ref is None or orig is None:
            raise FileNotFoundError(f"{ref_p} or {ham_p}")
        mu_ref = lab_mean_bgr(ref)
        mu_orig = lab_mean_bgr(orig)
        aligned = sharp_shift(orig, mu_ref)
        mu_out = lab_mean_bgr(aligned)
        out_jpg = raw / f"{Path(ref_name).stem}_{cls}_{isic}_aligned.jpg"
        cv2.imwrite(str(out_jpg), aligned, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = orig.shape[:2]
        nh = int(W * h / w)
        rh, rw = ref.shape[:2]
        rnh = int(W * rh / rw)
        panels = [
            caption(bgr_pil(orig).resize((W, nh)), f"HAM {cls} {isic}"),
            caption(bgr_pil(ref).resize((W, rnh)), f"FST ref {ref_name}  L={mu_ref[0]:.0f}"),
            caption(bgr_pil(aligned).resize((W, nh)), f"aligned to {Path(ref_name).stem}"),
        ]
        # match heights
        H = max(p.height for p in panels)
        padded = []
        for p in panels:
            if p.height != H:
                c = Image.new("RGB", (p.width, H), (24, 24, 24))
                c.paste(p, (0, 0))
                p = c
            padded.append(p)
        row = Image.new("RGB", (sum(p.width for p in padded) + 16, H), "white")
        x = 0
        for p in padded:
            row.paste(p, (x, 0))
            x += p.width + 8
        row.save(strips / f"{Path(ref_name).stem}_{cls}_{isic}.jpg", quality=92)
        rows.append(row)
        meta_rows.append(
            {
                "fst_image": ref_name,
                "ham_class": cls,
                "ham_id": isic,
                "fst_L": float(mu_ref[0]),
                "fst_a": float(mu_ref[1]),
                "fst_b": float(mu_ref[2]),
                "orig_L": float(mu_orig[0]),
                "aligned_L": float(mu_out[0]),
                "aligned_path": str(out_jpg),
            }
        )
        print(f"{ref_name} L={mu_ref[0]:.1f}  ->  {cls} {isic}  aligned L={mu_out[0]:.1f}")

    sheet_w = max(r.width for r in rows)
    sheet = Image.new("RGB", (sheet_w, sum(r.height for r in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        if r.width != sheet_w:
            pad = Image.new("RGB", (sheet_w, r.height), "white")
            pad.paste(r, (0, 0))
            r = pad
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet_path = OUT / "all16_ham_aligned_to_each_fst.jpg"
    sheet.save(sheet_path, quality=85)
    with (OUT / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)
    (OUT / "README.json").write_text(
        json.dumps(
            {
                "formula": "out_LAB = orig_LAB + (mean(FST_i) - mean(orig))",
                "n_pairs": 16,
                "pairing": "IMG1-9 melanoma → HAM melanoma; IMG10-16 nevus → HAM nevus",
                "sheet": str(sheet_path),
            },
            indent=2,
        )
        + "\n"
    )
    print("sheet", sheet_path)


if __name__ == "__main__":
    main()
