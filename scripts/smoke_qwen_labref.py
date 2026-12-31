#!/usr/bin/env python3
"""Smoke Qwen-Image-Edit-2511 with original + LAB refs, then paste the lesion.

Run with the mflux interpreter:

    /Users/deeskhitajoshi/.local/share/uv/tools/mflux/bin/python \\
        scripts/smoke_qwen_labref.py
"""

from __future__ import annotations

import gc
import logging
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")
INPUT_DIR = ROOT / "HAM10000_classify" / "val" / "nv"
LAB_DIR = ROOT / "HAM10000_classify_dark" / "val" / "nv"
OUT = BIAS / "data" / "darkened" / "masked_dark_smoke"
WIDTH, HEIGHT = 600, 450

PROMPT = (
    "Image 1 is the original oil-immersion dermoscopy photograph. "
    "Image 2 is a LAB color-shift of the same photo showing the target darker skin tone. "
    "Photorealistic oil-immersion dermoscopy photograph of the SAME skin lesion. "
    "Recolor only the surrounding skin to Fitzpatrick type VI dark-brown surrounding skin, "
    "deep melanin, matching the darker reference. "
    "Keep the exact lesion shape, pigment network / globules, hairs, ink or ruler marks, "
    "and dermoscopic gel texture. "
    "Do not add a face, eye, eyelashes, portrait, person, or any new anatomy. "
    "Do not turn the lesion into an eye. "
    "Clinical dermatology close-up, no text, no illustration, no watermark."
)
NEGATIVE = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, fair skin, pale skin, cartoon, "
    "illustration, painting, text, watermark"
)

log = logging.getLogger("smoke_qwen_labref")


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 28
    canvas = Image.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img, (0, bar))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:  # noqa: BLE001
        font = None
    draw.text((8, 7), text, fill=(255, 255, 255), font=font)
    return canvas


def save_row(panels: list[tuple[Image.Image, str]], out_path: Path) -> None:
    labeled = [_label(im.convert("RGB"), name) for im, name in panels]
    w, h = labeled[0].size
    canvas = Image.new("RGB", (w * len(labeled), h), color="white")
    for i, panel in enumerate(labeled):
        canvas.paste(panel.resize((w, h)), (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def detect_lesion_mask(img_rgb: Image.Image, *, blur_sigma: int = 9, dilate_radius: int = 12):
    import cv2
    import numpy as np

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
    import cv2
    import numpy as np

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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

    raw_dir = OUT / "qwen_labref"
    keep_dir = OUT / "qwen_labref_preserve"
    preview_dir = OUT / "_previews" / "qwen_labref"
    raw_dir.mkdir(parents=True, exist_ok=True)
    keep_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading Qwen-Image-Edit-2511...")
    t0 = time.time()
    model = QwenImageEdit(
        quantize=4,
        model_path="Qwen/Qwen-Image-Edit-2511",
        model_config=ModelConfig.qwen_image_edit(),
    )
    attach_low_ram(model, len(IDS), cache_gb=3.0)
    log.info("Loaded in %.1fs", time.time() - t0)

    n_ok = n_err = 0
    for image_id in IDS:
        src = INPUT_DIR / f"{image_id}.jpg"
        lab = LAB_DIR / f"{image_id}.jpg"
        dst = raw_dir / f"{image_id}.png"
        keep = keep_dir / f"{image_id}.jpg"
        t1 = time.time()
        try:
            image = model.generate_image(
                seed=42,
                prompt=PROMPT,
                image_paths=[str(src), str(lab)],
                num_inference_steps=20,
                width=WIDTH,
                height=HEIGHT,
                guidance=2.5,
                negative_prompt=NEGATIVE,
            )
            image.save(path=dst, overwrite=True)
            orig = Image.open(src).convert("RGB")
            gen = Image.open(dst).convert("RGB")
            blended = paste_lesion(orig, gen)
            keep.parent.mkdir(parents=True, exist_ok=True)
            blended.save(keep, quality=95)
            masked_lab = Image.open(OUT / "masked_lab" / f"{image_id}.jpg").convert("RGB")
            full_lab = Image.open(lab).convert("RGB")
            save_row(
                [
                    (orig, "original"),
                    (full_lab.resize(orig.size), "LAB full"),
                    (masked_lab.resize(orig.size), "LAB masked"),
                    (gen.resize(orig.size), "Qwen orig+LAB"),
                    (blended, "Qwen + lesion paste"),
                ],
                preview_dir / f"{image_id}.jpg",
            )
            elapsed = time.time() - t1
            n_ok += 1
            log.info("ok %s  %.1fs", image_id, elapsed)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed %s: %s", image_id, exc)

    del model
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:  # noqa: BLE001
        pass
    log.info("Finished. ok=%d err=%d", n_ok, n_err)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
