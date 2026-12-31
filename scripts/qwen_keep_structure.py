#!/usr/bin/env python3
"""Keep Qwen brown color; put original dermoscopy detail back.

Qwen wrinkles/pores live in high-frequency luminance. We take:
  - low-frequency L, a, b from Qwen (overall darkness + hue)
  - high-frequency L from the original HAM10000 photo (hairs, gel, network)

No new model run.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")
ORIG_DIR = ROOT / "HAM10000_classify" / "val" / "nv"
QWEN_DIR = BIAS / "data" / "darkened" / "open_editors_smoke" / "qwen_image_edit_2511"
OUT = BIAS / "data" / "darkened" / "qwen_structure_smoke"


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 28
    canvas = Image.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img.convert("RGB"), (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), text, fill=(255, 255, 255), font=ImageFont.load_default())
    return canvas


def save_row(panels, out_path: Path) -> None:
    labeled = [_label(im, name) for im, name in panels]
    w, h = labeled[0].size
    canvas = Image.new("RGB", (w * len(labeled), h), color="white")
    for i, panel in enumerate(labeled):
        canvas.paste(panel.resize((w, h)), (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def from_lab(lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def sharp_qwen_color(orig_bgr: np.ndarray, qwen_bgr: np.ndarray) -> np.ndarray:
    """Shift original LAB mean to Qwen's mean. Every original pixel stays put — no blur."""
    h, w = orig_bgr.shape[:2]
    qwen_bgr = cv2.resize(qwen_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    o = to_lab(orig_bgr)
    q = to_lab(qwen_bgr)
    out = o + (q.reshape(-1, 3).mean(axis=0) - o.reshape(-1, 3).mean(axis=0))
    return from_lab(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for image_id in IDS:
        orig = cv2.imread(str(ORIG_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
        qwen = cv2.imread(str(QWEN_DIR / f"{image_id}.png"), cv2.IMREAD_COLOR)
        if orig is None or qwen is None:
            raise FileNotFoundError(image_id)
        sharp = sharp_qwen_color(orig, qwen)
        (OUT / "qwen_keep_structure").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / "qwen_keep_structure" / f"{image_id}.jpg"), sharp, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rgb = lambda bgr: Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        save_row(
            [
                (rgb(orig), "original"),
                (rgb(qwen), "Qwen raw (patterns)"),
                (rgb(sharp), "Qwen color, sharp orig"),
            ],
            OUT / "_previews" / f"{image_id}.jpg",
        )
        print("wrote", image_id)
    print("out", OUT)


if __name__ == "__main__":
    main()
