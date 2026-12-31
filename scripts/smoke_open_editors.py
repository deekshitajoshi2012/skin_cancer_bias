#!/usr/bin/env python3
"""Smoke 3 HAM10000 val images on 3 local open-weight editors (mflux / MLX).

Models
------
- FLUX.2 klein 4B          (Apache 2.0, 4 steps)
- Qwen-Image-Edit-2511     (Apache 2.0; mflux registry aliases this, we load the 2511 repo)
- FLUX.1 Kontext [dev]     (research / non-commercial, gated on Hugging Face)

Same 3 nv val IDs as prior smokes: ISIC_0024314, ISIC_0024347, ISIC_0024354.

Example
-------
    /Users/deeskhitajoshi/.local/share/uv/tools/mflux/bin/python \\
        scripts/smoke_open_editors.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import sys
import time
import traceback
from argparse import Namespace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("smoke_open_editors")

ROOT = Path(__file__).resolve().parents[2]
IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")

PROMPT = (
    "Change the surrounding skin to Fitzpatrick type VI dark-brown deeply "
    "melanated dermatoscopy skin with natural melanin texture, not pink, "
    "not red, not purple. Keep the exact same lesion shape, pigment network, "
    "globules, hairs, oil-immersion gel texture, camera framing, and lighting. "
    "Do not add a face, eye, eyelashes, portrait, person, text, or watermark. "
    "Photorealistic clinical oil-immersion dermoscopy photograph."
)

NEGATIVE = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, fair skin, pale skin, cartoon, "
    "illustration, painting, text, watermark"
)

# 600x450 HAM10000, snapped down to a multiple of 16 by mflux Config.
WIDTH, HEIGHT = 600, 450


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "HAM10000_classify" / "val" / "nv",
    )
    p.add_argument(
        "--lab-dir",
        type=Path,
        default=ROOT / "HAM10000_classify_dark" / "val" / "nv",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "darkened" / "open_editors_smoke",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quantize", type=int, default=4, choices=(3, 4, 5, 6, 8))
    p.add_argument(
        "--models",
        nargs="+",
        default=["flux2-klein-4b", "qwen-image-edit-2511", "flux1-kontext"],
        choices=["flux2-klein-4b", "qwen-image-edit-2511", "flux1-kontext"],
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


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


def attach_low_ram(model, n_images: int, cache_gb: float = 4.0) -> None:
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


def unload(model) -> None:
    import mlx.core as mx

    del model
    gc.collect()
    mx.clear_cache()
    try:
        mx.reset_peak_memory()
    except Exception:  # noqa: BLE001
        pass


def load_flux2_klein(quantize: int, n_images: int):
    from mflux.models.common.config import ModelConfig
    from mflux.models.flux2.variants import Flux2KleinEdit

    log.info("Loading FLUX.2 klein 4B (4-bit)...")
    t0 = time.time()
    model = Flux2KleinEdit(quantize=quantize, model_config=ModelConfig.flux2_klein_4b())
    attach_low_ram(model, n_images, cache_gb=6.0)
    log.info("Loaded FLUX.2 klein 4B in %.1fs", time.time() - t0)
    return model


def load_qwen_2511(quantize: int, n_images: int):
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

    log.info("Loading Qwen-Image-Edit-2511 (this is the large 20B download)...")
    t0 = time.time()
    model = QwenImageEdit(
        quantize=quantize,
        model_path="Qwen/Qwen-Image-Edit-2511",
        model_config=ModelConfig.qwen_image_edit(),
    )
    attach_low_ram(model, n_images, cache_gb=3.0)
    log.info("Loaded Qwen-Image-Edit-2511 in %.1fs", time.time() - t0)
    return model


def load_kontext(quantize: int, n_images: int):
    from mflux.models.common.config import ModelConfig
    from mflux.models.flux.variants.kontext.flux_kontext import Flux1Kontext

    log.info("Loading FLUX.1 Kontext [dev] (gated Hugging Face repo)...")
    t0 = time.time()
    model = Flux1Kontext(quantize=quantize, model_config=ModelConfig.dev_kontext())
    attach_low_ram(model, n_images, cache_gb=4.0)
    log.info("Loaded FLUX.1 Kontext in %.1fs", time.time() - t0)
    return model


def generate_one(model_key: str, model, src: Path, dst: Path, seed: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if model_key == "flux2-klein-4b":
        image = model.generate_image(
            seed=seed,
            prompt=PROMPT,
            image_paths=[str(src)],
            num_inference_steps=4,
            width=WIDTH,
            height=HEIGHT,
            guidance=1.0,
        )
    elif model_key == "qwen-image-edit-2511":
        image = model.generate_image(
            seed=seed,
            prompt=PROMPT,
            image_paths=[str(src)],
            num_inference_steps=20,
            width=WIDTH,
            height=HEIGHT,
            guidance=2.5,
            negative_prompt=NEGATIVE,
        )
    elif model_key == "flux1-kontext":
        image = model.generate_image(
            seed=seed,
            prompt=PROMPT,
            image_path=str(src),
            num_inference_steps=20,
            width=WIDTH,
            height=HEIGHT,
            guidance=2.5,
        )
    else:
        raise ValueError(model_key)
    image.save(path=dst, overwrite=True)


def write_compare(output_dir: Path, lab_dir: Path, input_dir: Path) -> None:
    keys = [
        ("original", None),
        ("LAB", None),
        ("FLUX.2 klein 4B", "flux2_klein_4b"),
        ("Qwen-Edit-2511", "qwen_image_edit_2511"),
        ("FLUX.1 Kontext", "flux1_kontext"),
    ]
    for image_id in IDS:
        panels = []
        orig = Image.open(input_dir / f"{image_id}.jpg").convert("RGB")
        lab_path = lab_dir / f"{image_id}.jpg"
        lab = Image.open(lab_path).convert("RGB") if lab_path.is_file() else None
        panels.append((orig, "original"))
        if lab is not None:
            panels.append((lab.resize(orig.size), "LAB recolor"))
        for label, folder in keys[2:]:
            if folder is None:
                continue
            cand = None
            for ext in (".png", ".jpg"):
                p = output_dir / folder / f"{image_id}{ext}"
                if p.is_file():
                    cand = p
                    break
            if cand is None:
                continue
            panels.append((Image.open(cand).convert("RGB").resize(orig.size), label))
        if len(panels) >= 3:
            save_row(panels, output_dir / "_compare" / f"{image_id}.jpg")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.csv"
    new_manifest = not manifest_path.exists()
    manifest_f = manifest_path.open("a", newline="")
    writer = csv.writer(manifest_f)
    if new_manifest:
        writer.writerow(["model", "image_id", "input", "output", "elapsed_s", "status", "error"])

    loaders = {
        "flux2-klein-4b": (load_flux2_klein, "flux2_klein_4b", "FLUX.2 klein 4B"),
        "qwen-image-edit-2511": (load_qwen_2511, "qwen_image_edit_2511", "Qwen-Image-Edit-2511"),
        "flux1-kontext": (load_kontext, "flux1_kontext", "FLUX.1 Kontext"),
    }

    n_ok = n_err = n_skip = 0
    for model_key in args.models:
        loader, folder, label = loaders[model_key]
        log.info("=== %s ===", label)
        model = None
        try:
            model = loader(args.quantize, len(IDS))
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to load %s: %s", label, exc)
            for image_id in IDS:
                src = args.input_dir / f"{image_id}.jpg"
                dst = out / folder / f"{image_id}.png"
                writer.writerow([model_key, image_id, str(src), str(dst), "0", "load_error", str(exc)[:500]])
                n_err += 1
            manifest_f.flush()
            continue

        try:
            for image_id in IDS:
                src = args.input_dir / f"{image_id}.jpg"
                dst = out / folder / f"{image_id}.png"
                preview = out / "_previews" / folder / f"{image_id}.jpg"
                if dst.exists() and not args.overwrite:
                    n_skip += 1
                    log.info("skip existing %s", dst)
                    continue
                t1 = time.time()
                try:
                    generate_one(model_key, model, src, dst, args.seed)
                    elapsed = time.time() - t1
                    orig = Image.open(src).convert("RGB")
                    lab_path = args.lab_dir / f"{image_id}.jpg"
                    lab = Image.open(lab_path).convert("RGB") if lab_path.is_file() else None
                    edited = Image.open(dst).convert("RGB").resize(orig.size)
                    panels = [(orig, "original")]
                    if lab is not None:
                        panels.append((lab.resize(orig.size), "LAB recolor"))
                    panels.append((edited, label))
                    save_row(panels, preview)
                    writer.writerow([model_key, image_id, str(src), str(dst), f"{elapsed:.2f}", "ok", ""])
                    n_ok += 1
                    log.info("ok %s %s  %.1fs", label, image_id, elapsed)
                except Exception as exc:  # noqa: BLE001
                    elapsed = time.time() - t1
                    n_err += 1
                    writer.writerow(
                        [model_key, image_id, str(src), str(dst), f"{elapsed:.2f}", "error", str(exc)[:500]]
                    )
                    log.exception("Failed %s %s: %s", label, image_id, exc)
                manifest_f.flush()
        finally:
            if model is not None:
                unload(model)

    write_compare(out, args.lab_dir, args.input_dir)
    manifest_f.close()
    log.info("Finished. ok=%d skip=%d err=%d  out=%s", n_ok, n_skip, n_err, out)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
