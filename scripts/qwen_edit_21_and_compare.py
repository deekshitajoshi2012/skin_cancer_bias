#!/usr/bin/env python3
"""Generate real Qwen-Image-Edit-2511 outputs (21 val images) and compare
them to the paper's Qwen-target mean-shift recolors.

Image 1 = HAM10000 original. Image 2 = real Fitzpatrick V–VI photo
(Pipsqueak IMG10, Fitzpatrick17k nevus). No oil/gel wording in the prompt.

    /Users/deeskhitajoshi/.local/share/uv/tools/mflux/bin/python \\
        scripts/qwen_edit_21_and_compare.py --generate
    /Users/deeskhitajoshi/.local/share/uv/tools/mflux/bin/python \\
        scripts/qwen_edit_21_and_compare.py --compare-only
"""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
OUT = BIAS / "data" / "darkened" / "qwen_edit_21_fstref"
REF = ROOT / "data" / "Pipsquek" / "LESIONS" / "IMG10.jpg"
DOCS = ROOT / "docs" / "images"
SHEET_NAME = "qwen_edit_fstref_vs_target_shift_21.jpg"

JOBS = [
    ("akiec", "ISIC_0024450"),
    ("akiec", "ISIC_0024468"),
    ("akiec", "ISIC_0024522"),
    ("bcc", "ISIC_0024345"),
    ("bcc", "ISIC_0024360"),
    ("bcc", "ISIC_0024431"),
    ("bkl", "ISIC_0024338"),
    ("bkl", "ISIC_0024371"),
    ("bkl", "ISIC_0024422"),
    ("df", "ISIC_0025154"),
    ("df", "ISIC_0025302"),
    ("df", "ISIC_0025373"),
    ("mel", "ISIC_0024333"),
    ("mel", "ISIC_0024482"),
    ("mel", "ISIC_0024545"),
    ("nv", "ISIC_0024314"),
    ("nv", "ISIC_0024347"),
    ("nv", "ISIC_0024354"),
    ("vasc", "ISIC_0024662"),
    ("vasc", "ISIC_0024904"),
    ("vasc", "ISIC_0025578"),
]

PROMPT = (
    "Image 1 is the original dermoscopy photograph. "
    "Image 2 is a real photograph of Fitzpatrick type VI dark-brown melanated skin. "
    "Change the surrounding skin in Image 1 to match the dark-brown skin tone and "
    "natural melanin texture of Image 2, not pink, not red, not purple. "
    "Keep the exact same lesion shape, pigment network, globules, hairs, "
    "camera framing, and lighting. "
    "Do not add a face, eye, eyelashes, portrait, person, text, or watermark. "
    "Photorealistic clinical dermoscopy photograph."
)
NEGATIVE = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, fair skin, pale skin, cartoon, "
    "illustration, painting, text, watermark"
)
WIDTH, HEIGHT = 600, 450
log = logging.getLogger("qwen-edit-21")


def orig_path(cls: str, image_id: str) -> Path:
    return ROOT / "HAM10000_classify" / "val" / cls / f"{image_id}.jpg"


def lab_path(cls: str, image_id: str) -> Path:
    return ROOT / "HAM10000_classify_dark" / "val" / cls / f"{image_id}.jpg"


def sharp_path(cls: str, image_id: str) -> Path:
    return ROOT / "HAM10000_classify_qwen_sharp_dark" / "val" / cls / f"{image_id}.jpg"


def qwen_dst(cls: str, image_id: str) -> Path:
    return OUT / "qwen_raw" / f"{cls}_{image_id}.png"


def attach_low_ram(model, n_images: int, cache_gb: float = 3.0) -> None:
    import mlx.core as mx
    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.common.vae.tiling_config import TilingConfig

    cache_bytes = int(cache_gb * (1000**3))
    if getattr(model, "tiling_config", None) is None:
        model.tiling_config = TilingConfig(vae_decode_tile_size=256)
    saver = MemorySaver(
        model=model,
        keep_transformer=True,
        cache_limit_bytes=cache_bytes,
        num_seeds=max(n_images, 2),
    )
    model.callbacks.register(saver)
    mx.set_cache_limit(cache_bytes)
    mx.clear_cache()


def load_qwen(n_images: int):
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

    log.info("Loading Qwen-Image-Edit-2511 (4-bit)...")
    t0 = time.time()
    model = QwenImageEdit(
        quantize=4,
        model_path="Qwen/Qwen-Image-Edit-2511",
        model_config=ModelConfig.qwen_image_edit(),
    )
    attach_low_ram(model, n_images, cache_gb=3.0)
    log.info("Loaded in %.1fs", time.time() - t0)
    return model


def generate_one(model, src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    image = model.generate_image(
        seed=42,
        prompt=PROMPT,
        image_paths=[str(src), str(REF)],
        num_inference_steps=20,
        width=WIDTH,
        height=HEIGHT,
        guidance=2.5,
        negative_prompt=NEGATIVE,
    )
    image.save(path=dst, overwrite=True)


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 26
    canvas = Image.new("RGB", (w, h + bar), color=(24, 24, 24))
    canvas.paste(img.convert("RGB"), (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), text, fill=(255, 255, 255), font=ImageFont.load_default())
    return canvas


def save_row(panels: list[tuple[Image.Image, str]], out_path: Path) -> None:
    labeled = [_label(im, name) for im, name in panels]
    w, h = labeled[0].size
    canvas = Image.new("RGB", (w * len(labeled), h), color="white")
    for i, panel in enumerate(labeled):
        canvas.paste(panel.resize((w, h)), (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def write_compare_one(cls: str, image_id: str) -> Path | None:
    qwen_p = qwen_dst(cls, image_id)
    if not qwen_p.is_file():
        return None
    orig = Image.open(orig_path(cls, image_id)).convert("RGB")
    ref = Image.open(REF).convert("RGB").resize(orig.size)
    qwen = Image.open(qwen_p).convert("RGB").resize(orig.size)
    sharp = Image.open(sharp_path(cls, image_id)).convert("RGB").resize(orig.size)
    lab = Image.open(lab_path(cls, image_id)).convert("RGB").resize(orig.size)
    out = OUT / "_compare" / f"{cls}_{image_id}.jpg"
    save_row(
        [
            (orig, f"{cls} {image_id}  original"),
            (ref, "Fitzpatrick VI ref (IMG10)"),
            (qwen, "Qwen-Image-Edit (orig+FST VI)"),
            (sharp, "Qwen-target mean-shift"),
            (lab, "LAB global offset"),
        ],
        out,
    )
    return out


def write_contact_sheet() -> Path | None:
    rows = []
    for cls, image_id in JOBS:
        p = OUT / "_compare" / f"{cls}_{image_id}.jpg"
        if p.is_file():
            rows.append(Image.open(p).convert("RGB"))
    if not rows:
        return None
    w, h = rows[0].size
    canvas = Image.new("RGB", (w, h * len(rows)), color="white")
    for i, row in enumerate(rows):
        canvas.paste(row.resize((w, h)), (0, i * h))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / SHEET_NAME
    canvas.save(out, quality=85)
    DOCS.mkdir(parents=True, exist_ok=True)
    canvas.save(DOCS / SHEET_NAME, quality=85)
    return out


def compare_all() -> int:
    n = 0
    for cls, image_id in JOBS:
        if write_compare_one(cls, image_id):
            n += 1
    sheet = write_contact_sheet()
    log.info("compared %d / %d  sheet=%s", n, len(JOBS), sheet)
    return n


def generate() -> int:
    if not REF.is_file():
        raise FileNotFoundError(f"Fitzpatrick VI reference missing: {REF}")
    missing = [(c, i) for c, i in JOBS if not qwen_dst(c, i).is_file()]
    log.info("%d already exist, %d to generate", len(JOBS) - len(missing), len(missing))
    compare_all()
    if not missing:
        return 0

    manifest = OUT / "manifest.csv"
    new = not manifest.exists()
    mf = manifest.open("a", newline="")
    w = csv.writer(mf)
    if new:
        w.writerow(["class", "image_id", "elapsed_s", "status", "error"])

    model = load_qwen(len(missing))
    n_ok = n_err = 0
    try:
        for idx, (cls, image_id) in enumerate(missing, 1):
            src = orig_path(cls, image_id)
            dst = qwen_dst(cls, image_id)
            t0 = time.time()
            try:
                log.info("[%d/%d] generating %s %s", idx, len(missing), cls, image_id)
                generate_one(model, src, dst)
                elapsed = time.time() - t0
                w.writerow([cls, image_id, f"{elapsed:.1f}", "ok", ""])
                n_ok += 1
                log.info("ok %s %s  %.1fs", cls, image_id, elapsed)
                write_compare_one(cls, image_id)
                write_contact_sheet()
            except Exception as exc:  # noqa: BLE001
                elapsed = time.time() - t0
                n_err += 1
                w.writerow([cls, image_id, f"{elapsed:.1f}", "error", str(exc)[:400]])
                log.exception("failed %s %s", cls, image_id)
            mf.flush()
    finally:
        del model
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
        mf.close()
    compare_all()
    log.info("generate finished ok=%d err=%d", n_ok, n_err)
    return 0 if n_err == 0 else 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare-only", action="store_true")
    p.add_argument("--generate", action="store_true")
    return p.parse_args()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(OUT / "run.log"),
        ],
    )
    args = parse_args()
    log.info("Fitzpatrick VI reference: %s", REF)
    log.info("prompt: %s", PROMPT)
    if args.compare_only or not args.generate:
        compare_all()
        if args.compare_only:
            return 0
    if args.generate:
        return generate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
