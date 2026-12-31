#!/usr/bin/env python3
"""Build original | full LAB | masked LAB | Qwen-preserve rows for the 3 smoke IDs."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")
INPUT_DIR = ROOT / "HAM10000_classify" / "val" / "nv"
LAB_DIR = ROOT / "HAM10000_classify_dark" / "val" / "nv"
MASKED = BIAS / "data" / "darkened" / "masked_dark_smoke" / "masked_lab"
QWEN = BIAS / "data" / "darkened" / "open_editors_smoke" / "qwen_image_edit_2511"
OUT = BIAS / "data" / "darkened" / "masked_dark_smoke"


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 28
    canvas = Image.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img, (0, bar))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 7), text, fill=(255, 255, 255), font=font)
    return canvas


def save_row(panels, out_path: Path) -> None:
    labeled = [_label(im.convert("RGB"), name) for im, name in panels]
    w, h = labeled[0].size
    canvas = Image.new("RGB", (w * len(labeled), h), color="white")
    for i, panel in enumerate(labeled):
        canvas.paste(panel.resize((w, h)), (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def detect_lesion_mask(img_rgb: Image.Image, *, blur_sigma: int = 9, dilate_radius: int = 12):
    bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    if blur_sigma > 0:
        L = cv2.GaussianBlur(L, (0, 0), sigmaX=float(blur_sigma))
    _, mask = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    if dilate_radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_radius * 2 + 1, dilate_radius * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


def paste_lesion(original: Image.Image, generated: Image.Image, *, feather: int = 21) -> Image.Image:
    gen = generated.resize(original.size)
    hard = detect_lesion_mask(original)
    if feather % 2 == 0:
        feather += 1
    soft = cv2.GaussianBlur(hard, (feather, feather), 0).astype(np.float32) / 255.0
    lesion = np.array(original.convert("RGB"), dtype=np.float32)
    out = np.array(gen.convert("RGB"), dtype=np.float32)
    w = soft[:, :, None]
    blended = lesion * w + out * (1.0 - w)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def main() -> None:
    keep_dir = OUT / "qwen_existing_preserve"
    keep_dir.mkdir(parents=True, exist_ok=True)
    for image_id in IDS:
        orig = Image.open(INPUT_DIR / f"{image_id}.jpg").convert("RGB")
        full_lab = Image.open(LAB_DIR / f"{image_id}.jpg").convert("RGB").resize(orig.size)
        masked = Image.open(MASKED / f"{image_id}.jpg").convert("RGB").resize(orig.size)
        qwen = Image.open(QWEN / f"{image_id}.png").convert("RGB")
        blended = paste_lesion(orig, qwen)
        blended.save(keep_dir / f"{image_id}.jpg", quality=95)
        hard = detect_lesion_mask(orig)
        mask_rgb = Image.fromarray(cv2.cvtColor(hard, cv2.COLOR_GRAY2RGB))
        save_row(
            [
                (orig, "original"),
                (mask_rgb, "Otsu lesion mask"),
                (full_lab, "LAB full (paper)"),
                (masked, "LAB masked"),
                (blended, "Qwen + lesion paste"),
            ],
            OUT / "_compare" / f"{image_id}.jpg",
        )
    print("wrote", OUT / "_compare")


if __name__ == "__main__":
    main()
