#!/usr/bin/env python3
"""Same Qwen-sharp mean-shift, but the colour target is real FST V–VI photos.

Primary target = Pipsqueak IMG10 (darkest / Fitzpatrick VI photo).
Also records the 16-image V–VI mean (too light for VI; L≈131 vs IMG10 L≈90).
Then for each of the seven orig_qwen_lab / panels_clean examples:

    out_LAB = orig_LAB + (μ_VI − μ_orig)

No mask, no blur, no Qwen. Original pixels stay put.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "data" / "Pipsquek" / "LESIONS"
QWEN_SMOKE = BIAS / "data" / "darkened" / "open_editors_smoke" / "qwen_image_edit_2511"
OUT = BIAS / "docs" / "figures" / "orig_fstvi_sharp_lab"
RAW = OUT / "raw"
EXAMPLES = [
    ("akiec", "ISIC_0024450"),
    ("bcc", "ISIC_0024345"),
    ("bkl", "ISIC_0024338"),
    ("df", "ISIC_0025154"),
    ("mel", "ISIC_0024333"),
    ("nv", "ISIC_0024314"),
    ("vasc", "ISIC_0024662"),
]
SMOKE_IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")


def lab_mean(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(axis=0)


def mean_of(paths: list[Path]) -> np.ndarray:
    return np.mean([lab_mean(p) for p in paths], axis=0).astype(np.float32)


def sharp_shift(orig_bgr: np.ndarray, target: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_mean = lab.reshape(-1, 3).mean(axis=0)
    out = lab + (target - src_mean)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def font(n: int = 14):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
    except OSError:
        return ImageFont.load_default()


def caption(im: Image.Image, text: str, bar: int = 32) -> Image.Image:
    im = im.convert("RGB")
    canvas = Image.new("RGB", (im.width, im.height + bar), (24, 24, 24))
    canvas.paste(im, (0, bar))
    ImageDraw.Draw(canvas).text((8, 8), text, fill=(255, 255, 255), font=font())
    return canvas


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def hstack(imgs: list[Image.Image], gap: int = 8) -> Image.Image:
    w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    h = max(i.height for i in imgs)
    canvas = Image.new("RGB", (w, h), "white")
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    fst_paths = sorted(REF_DIR.glob("IMG*.jpg"))
    if len(fst_paths) != 16:
        raise RuntimeError(f"expected 16 Pipsqueak images, got {len(fst_paths)}")
    mu_all16 = mean_of(fst_paths)
    mu_vi = lab_mean(REF_DIR / "IMG10.jpg")
    mu_qwen = mean_of([QWEN_SMOKE / f"{i}.png" for i in SMOKE_IDS])
    meta = {
        "target": "Pipsqueak IMG10 (Fitzpatrick VI)",
        "img10_lab_opencv": [float(x) for x in mu_vi],
        "fst_vvi_n16_lab_opencv": [float(x) for x in mu_all16],
        "qwen_smoke3_lab_opencv": [float(x) for x in mu_qwen],
        "formula": "out_LAB = orig_LAB + (mu_IMG10 - mu_orig)",
        "ref_image": str(REF_DIR / "IMG10.jpg"),
    }
    (OUT / "color_target.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("IMG10 (VI) mean LAB", mu_vi)
    print("all 16 V–VI mean   ", mu_all16)
    print("Qwen-smoke3 LAB    ", mu_qwen)

    W = 420
    rows = []
    for cls, isic in EXAMPLES:
        orig_p = ROOT / "HAM10000_classify" / "val" / cls / f"{isic}.jpg"
        qwen_p = ROOT / "HAM10000_classify_qwen_sharp_dark" / "val" / cls / f"{isic}.jpg"
        lab_p = ROOT / "HAM10000_classify_dark" / "val" / cls / f"{isic}.jpg"
        orig = cv2.imread(str(orig_p), cv2.IMREAD_COLOR)
        fst = sharp_shift(orig, mu_vi)
        raw_path = RAW / f"{cls}_{isic}_fstvi_sharp.jpg"
        cv2.imwrite(str(raw_path), fst, [cv2.IMWRITE_JPEG_QUALITY, 95])
        qwen = cv2.imread(str(qwen_p), cv2.IMREAD_COLOR)
        lab = cv2.imread(str(lab_p), cv2.IMREAD_COLOR)
        h, w = orig.shape[:2]
        nh = int(W * h / w)
        panels = [
            caption(bgr_to_pil(orig).resize((W, nh)), f"{cls} {isic}  Original"),
            caption(bgr_to_pil(qwen).resize((W, nh)), "Qwen-sharp (3-smoke mean)"),
            caption(bgr_to_pil(fst).resize((W, nh)), "FST-VI sharp (IMG10 mean)"),
            caption(bgr_to_pil(lab).resize((W, nh)), "LAB global offset"),
        ]
        row = hstack(panels)
        row.save(OUT / f"{cls}_{isic}_orig_qwen_fstvi_lab.jpg", quality=92)
        rows.append(row)
        print("wrote", raw_path)

    sheet_w = max(r.width for r in rows)
    sheet = Image.new("RGB", (sheet_w, sum(r.height for r in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet_path = OUT / "all7_orig_qwen_fstvi_lab.jpg"
    sheet.save(sheet_path, quality=85)
    print("sheet", sheet_path)


if __name__ == "__main__":
    main()
