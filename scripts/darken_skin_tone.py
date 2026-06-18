#!/usr/bin/env python3
"""Synthetic skin-tone darkening of HAM10000 dermatoscopic images via
Stable Diffusion 1.5 + ControlNet (Canny) in img2img mode.

The pipeline preserves lesion structure through a Canny-edge ControlNet
conditioning signal while a positive prompt nudges the surrounding skin
toward Fitzpatrick V-VI tones. The original image is supplied as the
img2img starting latent (low denoising strength, default 0.35) so colour
and macro composition shift but pigment network / vasculature detail
remains.

READ BEFORE USING:
   scripts/SYNTHETIC_DARKENING_NOTES.md

In short: outputs are useful as a **stress test for spurious colour
reliance** of classifiers, but they do NOT faithfully represent how
lesions present on darker skin in real life and must not be used as a
standalone fairness benchmark.

Example
-------
    # Smoke run over the first 10 validation images of class 'nv'
    python scripts/darken_skin_tone.py \\
        --input-dir /path/to/HAM10000_classify/val/nv \\
        --output-dir data/darkened/nv \\
        --limit 10 \\
        --strength 0.35 \\
        --fitzpatrick V

    # Full HAM10000 validation split, all classes, recursive
    python scripts/darken_skin_tone.py \\
        --input-dir /path/to/HAM10000_classify/val \\
        --output-dir data/darkened/val \\
        --recursive --strength 0.35 --fitzpatrick V

Heads-up: first run downloads ~5 GB of model weights to the Hugging Face
cache. Plan accordingly.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

FITZPATRICK_PROMPTS: dict[str, str] = {
    # Each value describes the *desired* skin tone of the surrounding skin.
    # Lesion-specific language is kept minimal to avoid biasing the model
    # toward inventing new lesion morphology.
    "IV": "dermatoscopic close-up of a skin lesion on light brown skin, "
          "Fitzpatrick type IV, olive complexion, even melanin pigmentation, "
          "natural skin texture",
    "V":  "dermatoscopic close-up of a skin lesion on brown skin, "
          "Fitzpatrick type V, deeply pigmented epidermis, rich melanin, "
          "natural skin texture",
    "VI": "dermatoscopic close-up of a skin lesion on dark brown skin, "
          "Fitzpatrick type VI, very deeply pigmented epidermis, abundant "
          "melanin, natural skin texture",
}
NEGATIVE_PROMPT = (
    "fair skin, pale skin, white skin, light complexion, low quality, "
    "blurry, deformed, cartoon, illustration, painting, text, watermark"
)


@dataclass
class Args:
    input_dir: Path
    output_dir: Path
    recursive: bool
    limit: int | None
    strength: float
    guidance_scale: float
    controlnet_scale: float
    num_inference_steps: int
    fitzpatrick: str
    canny_low: int
    canny_high: int
    seed: int
    device: str
    base_model: str
    controlnet_model: str
    save_preview: bool
    manifest: Path
    overwrite: bool


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input-dir", required=True, type=Path, help="Source folder of images")
    p.add_argument("--output-dir", required=True, type=Path, help="Destination folder for darkened images")
    p.add_argument("--recursive", action="store_true", help="Recurse into class subfolders, preserving structure")
    p.add_argument("--limit", type=int, default=None, help="Process at most N images (smoke runs)")

    p.add_argument("--strength", type=float, default=0.35,
                   help="img2img denoising strength (0=identity, 1=full regen). Default 0.35.")
    p.add_argument("--guidance-scale", type=float, default=6.5,
                   help="Classifier-free guidance scale. Default 6.5.")
    p.add_argument("--controlnet-scale", type=float, default=0.9,
                   help="ControlNet conditioning scale (lower = looser structure). Default 0.9.")
    p.add_argument("--num-inference-steps", type=int, default=28)
    p.add_argument("--fitzpatrick", choices=sorted(FITZPATRICK_PROMPTS), default="V",
                   help="Target Fitzpatrick tone (IV / V / VI). Default V.")

    p.add_argument("--canny-low", type=int, default=80)
    p.add_argument("--canny-high", type=int, default=180)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--device", default=None,
                   help="cuda | mps | cpu (auto-detect if omitted)")
    p.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5",
                   help="HuggingFace SD 1.5 base. Override for SDXL etc.")
    p.add_argument("--controlnet-model", default="lllyasviel/sd-controlnet-canny",
                   help="HuggingFace ControlNet weights (must match base).")

    p.add_argument("--save-preview", action="store_true",
                   help="Also write side-by-side original|edge|darkened previews under output_dir/_previews/")
    p.add_argument("--manifest", type=Path, default=None,
                   help="CSV log of parameters per image. Default: <output-dir>/manifest.csv")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-generate images that already exist in --output-dir")

    ns = p.parse_args()
    return Args(
        input_dir=ns.input_dir,
        output_dir=ns.output_dir,
        recursive=ns.recursive,
        limit=ns.limit,
        strength=ns.strength,
        guidance_scale=ns.guidance_scale,
        controlnet_scale=ns.controlnet_scale,
        num_inference_steps=ns.num_inference_steps,
        fitzpatrick=ns.fitzpatrick,
        canny_low=ns.canny_low,
        canny_high=ns.canny_high,
        seed=ns.seed,
        device=ns.device,
        base_model=ns.base_model,
        controlnet_model=ns.controlnet_model,
        save_preview=ns.save_preview,
        manifest=ns.manifest or (ns.output_dir / "manifest.csv"),
        overwrite=ns.overwrite,
    )


def autodetect_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def iter_inputs(root: Path, recursive: bool) -> Iterator[Path]:
    if not root.exists():
        raise FileNotFoundError(f"--input-dir does not exist: {root}")
    walker = root.rglob("*") if recursive else root.iterdir()
    for p in sorted(walker):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def build_pipeline(args: Args, device: str):
    """Lazy import + load. Heavy: downloads model weights on first call."""
    import torch
    from diffusers import (  # type: ignore
        ControlNetModel,
        StableDiffusionControlNetImg2ImgPipeline,
        UniPCMultistepScheduler,
    )

    dtype = torch.float16 if device == "cuda" else torch.float32

    controlnet = ControlNetModel.from_pretrained(args.controlnet_model, torch_dtype=dtype)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        args.base_model,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    if device == "cuda":
        pipe.enable_xformers_memory_efficient_attention() if hasattr(
            pipe, "enable_xformers_memory_efficient_attention"
        ) else None
        pipe.enable_model_cpu_offload()
    elif device == "mps":
        pipe.enable_attention_slicing()

    return pipe


def make_canny(image, low: int, high: int):
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    arr = np.array(image.convert("RGB"))
    edges = cv2.Canny(arr, low, high)
    edges_rgb = np.repeat(edges[:, :, None], 3, axis=2)
    return PILImage.fromarray(edges_rgb)


def darken_image(pipe, source_img, control_img, args: Args, generator):
    out = pipe(
        prompt=FITZPATRICK_PROMPTS[args.fitzpatrick],
        negative_prompt=NEGATIVE_PROMPT,
        image=source_img,
        control_image=control_img,
        num_inference_steps=args.num_inference_steps,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_scale,
        generator=generator,
    )
    return out.images[0]


def save_preview(original, canny, darkened, out_path: Path) -> None:
    from PIL import Image as PILImage

    w, h = original.size
    canvas = PILImage.new("RGB", (w * 3, h), color="white")
    canvas.paste(original, (0, 0))
    canvas.paste(canny.resize((w, h)), (w, 0))
    canvas.paste(darkened.resize((w, h)), (2 * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    log = logging.getLogger("darken")

    try:
        import torch  # noqa: F401
        from PIL import Image as PILImage
    except ImportError as exc:
        print(
            f"Missing dependency: {exc.name}.\n"
            "Install: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    device = autodetect_device(args.device)
    log.info("Device: %s", device)

    inputs = list(iter_inputs(args.input_dir, args.recursive))
    if args.limit is not None:
        inputs = inputs[: args.limit]
    if not inputs:
        log.error("No images found under %s", args.input_dir)
        return 2
    log.info("Found %d input images.", len(inputs))

    log.info("Loading SD + ControlNet (first call may download ~5 GB)...")
    t0 = time.time()
    pipe = build_pipeline(args, device)
    log.info("Loaded pipeline in %.1fs.", time.time() - t0)

    import torch
    generator = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    new_manifest = not args.manifest.exists()
    manifest_f = args.manifest.open("a", newline="")
    writer = csv.writer(manifest_f)
    if new_manifest:
        writer.writerow(
            [
                "input_path", "output_path", "fitzpatrick", "strength",
                "guidance_scale", "controlnet_scale", "num_inference_steps",
                "canny_low", "canny_high", "seed", "base_model",
                "controlnet_model", "elapsed_s",
            ]
        )

    n_done = n_skip = n_err = 0
    for i, src in enumerate(inputs, 1):
        rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
        dst = args.output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue

        t1 = time.time()
        try:
            original = PILImage.open(src).convert("RGB")
            canny = make_canny(original, args.canny_low, args.canny_high)
            darkened = darken_image(pipe, original, canny, args, generator)
            darkened.save(dst, quality=95)
            if args.save_preview:
                preview_path = args.output_dir / "_previews" / rel.with_suffix(".jpg")
                save_preview(original, canny, darkened, preview_path)
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src), str(dst), args.fitzpatrick, args.strength,
                    args.guidance_scale, args.controlnet_scale,
                    args.num_inference_steps, args.canny_low, args.canny_high,
                    args.seed, args.base_model, args.controlnet_model,
                    f"{elapsed:.2f}",
                ]
            )
            manifest_f.flush()
            n_done += 1
            if i % 10 == 0 or i == len(inputs):
                log.info("[%d/%d] done=%d skip=%d err=%d  last=%.2fs",
                         i, len(inputs), n_done, n_skip, n_err, elapsed)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed on %s: %s", src, exc)

    manifest_f.close()
    log.info("Finished. done=%d skip=%d err=%d  manifest=%s",
             n_done, n_skip, n_err, args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
