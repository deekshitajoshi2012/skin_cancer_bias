#!/usr/bin/env python3
"""Light Qwen-Edit pass on melanin-OD images, using a real F17k photo as tone ref.

Image 1 = melanin-darkened HAM10000 (lesion already darkened).
Image 2 = Pipsquek IMG10 (real Fitzpatrick17k dark-skin nevus).

No lesion-paste: the lesion should stay dark.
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
ORIG_DIR = ROOT / "HAM10000_classify" / "val" / "nv"
MEL_DIR = BIAS / "data" / "darkened" / "melanin_reinhard_smoke" / "melanin_od"
REF = ROOT / "data" / "Pipsquek" / "LESIONS" / "IMG10.jpg"
OUT = BIAS / "data" / "darkened" / "melanin_reinhard_smoke"
WIDTH, HEIGHT = 600, 450

PROMPT = (
    "Image 1 is an oil-immersion dermoscopy photograph that already has extra "
    "epidermal melanin. Image 2 is a real photograph of a melanocytic lesion on "
    "dark-brown Fitzpatrick V/VI skin. "
    "Keep the EXACT lesion shape, pigment network, hairs, and gel texture from Image 1. "
    "Shift only the skin and lesion colors toward the natural brown melanin of Image 2. "
    "Stay a dermoscopy photo, not a face, not a clinical portrait. "
    "No text, no illustration, no watermark."
)
NEGATIVE = (
    "face, eye, eyelashes, portrait, person, fair skin, pale skin, pink skin, "
    "cartoon, illustration, painting, text, watermark"
)

log = logging.getLogger("smoke_qwen_melanin")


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
    canvas.save(out_path, quality=90)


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

    raw_dir = OUT / "qwen_on_melanin"
    preview_dir = OUT / "_previews_qwen"
    raw_dir.mkdir(parents=True, exist_ok=True)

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
        orig = ORIG_DIR / f"{image_id}.jpg"
        mel = MEL_DIR / f"{image_id}.jpg"
        dst = raw_dir / f"{image_id}.png"
        t1 = time.time()
        try:
            image = model.generate_image(
                seed=42,
                prompt=PROMPT,
                image_paths=[str(mel), str(REF)],
                num_inference_steps=20,
                width=WIDTH,
                height=HEIGHT,
                guidance=2.0,
                negative_prompt=NEGATIVE,
            )
            image.save(path=dst, overwrite=True)
            save_row(
                [
                    (Image.open(orig), "original"),
                    (Image.open(mel), "melanin OD"),
                    (Image.open(REF), "real F17k ref"),
                    (Image.open(dst), "Qwen on melanin"),
                ],
                preview_dir / f"{image_id}.jpg",
            )
            n_ok += 1
            log.info("ok %s  %.1fs", image_id, time.time() - t1)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed %s: %s", image_id, exc)

    del model
    gc.collect()
    log.info("Finished. ok=%d err=%d", n_ok, n_err)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
