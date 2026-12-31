#!/usr/bin/env python3
"""Skin-tone recolour of HAM10000 images via SD 1.5 + ControlNet Recolor.

This is the generative analogue of ``recolor_skin_lab.py``: keep lesion
geometry, change colour. It uses the brightness/recolor ControlNet
(``latentcat/control_v1p_sd15_brightness``, shipped in lllyasviel's
collection as ``ioclab_sd15_recolor``) instead of Canny.

Why not Canny (``darken_skin_tone.py``)
--------------------------------------
Canny only constrains edges. SD 1.5's prior for "skin close-up" is a
face, so high-strength Canny img2img hallucinates eyes / pores. Recolor
ControlNet is conditioned on the luminance map, so it is asked to
*paint colour onto existing brightness*, not invent a new picture.

Still not a substitute for LAB
------------------------------
Low ``--strength`` (default 0.25) is required to stay close to the
source. Outputs are a stress test, not clinical dark-skin dermoscopy.
See ``SYNTHETIC_DARKENING_NOTES.md``.

Example
-------
    # Same 3 images as the Canny smoke run, compared with LAB
    python scripts/recolor_skin_controlnet.py \\
        --input-dir ../HAM10000_classify/val/nv \\
        --output-dir data/darkened/recolor_smoke \\
        --limit 3 --fitzpatrick VI --save-preview \\
        --lab-dir ../HAM10000_classify_dark/val/nv \\
        --canny-dir data/darkened/smoke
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
    "IV": (
        "dermoscopy photograph, oil immersion dermatoscope, skin lesion on "
        "light brown olive skin, Fitzpatrick type IV, even melanin, clinical "
        "dermatology image, same lesion morphology"
    ),
    "V": (
        "dermoscopy photograph, oil immersion dermatoscope, skin lesion on "
        "brown skin, Fitzpatrick type V, rich melanin, clinical dermatology "
        "image, same lesion morphology"
    ),
    "VI": (
        "dermoscopy photograph, oil immersion dermatoscope, skin lesion on "
        "dark brown skin, Fitzpatrick type VI, deep melanin pigmentation, "
        "clinical dermatology image, same lesion morphology"
    ),
}
NEGATIVE_PROMPT = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, makeup, fair skin, pale skin, white "
    "skin, cartoon, illustration, painting, text, watermark, blurry, deformed"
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
    control_mode: str
    seed: int
    device: str | None
    base_model: str
    controlnet_model: str
    preserve_lesion: bool
    mask_blur: int
    mask_dilate: int
    feather: int
    save_preview: bool
    lab_dir: Path | None
    canny_dir: Path | None
    manifest: Path
    overwrite: bool


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--limit", type=int, default=None)

    p.add_argument(
        "--strength",
        type=float,
        default=0.25,
        help="img2img denoising strength. Default 0.25 (stay close to LAB-like identity).",
    )
    p.add_argument("--guidance-scale", type=float, default=5.5)
    p.add_argument("--controlnet-scale", type=float, default=1.0)
    p.add_argument("--num-inference-steps", type=int, default=28)
    p.add_argument(
        "--fitzpatrick",
        choices=sorted(FITZPATRICK_PROMPTS),
        default="VI",
        help="Target Fitzpatrick tone. Default VI (matches HAM10000_classify_dark).",
    )
    p.add_argument(
        "--control-mode",
        choices=("luminance", "intensity"),
        default="luminance",
        help="Recolor preprocessor: CIE L channel (default) or BT.601 gray.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda | mps | cpu")
    p.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    p.add_argument(
        "--controlnet-model",
        default="latentcat/control_v1p_sd15_brightness",
        help="Diffusers-format recolor/brightness ControlNet.",
    )

    p.add_argument(
        "--preserve-lesion",
        action="store_true",
        help="Otsu-mask the lesion and paste original lesion pixels back after generation.",
    )
    p.add_argument("--mask-blur", type=int, default=9)
    p.add_argument("--mask-dilate", type=int, default=12)
    p.add_argument("--feather", type=int, default=21)

    p.add_argument("--save-preview", action="store_true")
    p.add_argument(
        "--lab-dir",
        type=Path,
        default=None,
        help="Optional LAB-recolor folder; with --save-preview writes 4-up comparisons.",
    )
    p.add_argument(
        "--canny-dir",
        type=Path,
        default=None,
        help="Optional Canny-SD folder; with --save-preview writes 4-up comparisons.",
    )
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")

    ns = p.parse_args()
    feather = ns.feather if ns.feather % 2 == 1 else ns.feather + 1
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
        control_mode=ns.control_mode,
        seed=ns.seed,
        device=ns.device,
        base_model=ns.base_model,
        controlnet_model=ns.controlnet_model,
        preserve_lesion=ns.preserve_lesion,
        mask_blur=ns.mask_blur,
        mask_dilate=ns.mask_dilate,
        feather=feather,
        save_preview=ns.save_preview,
        lab_dir=ns.lab_dir,
        canny_dir=ns.canny_dir,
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
        if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:  # noqa: BLE001
                pass
        pipe.enable_model_cpu_offload()
    elif device == "mps":
        pipe.enable_attention_slicing()
    return pipe


def make_recolor_control(image, mode: str):
    """Build the luminance control image the recolor ControlNet expects."""
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    arr = np.array(image.convert("RGB"))
    if mode == "luminance":
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0]
        gray = np.stack([L, L, L], axis=-1)
    else:
        gray = np.array(image.convert("L").convert("RGB"))
    return PILImage.fromarray(gray)


def detect_lesion_mask(img_rgb, *, blur_sigma: int, dilate_radius: int):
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
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (dilate_radius * 2 + 1, dilate_radius * 2 + 1),
        )
        mask = cv2.dilate(mask, k)
    return mask


def paste_lesion(original, generated, args: Args):
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    gen = generated.resize(original.size)
    hard = detect_lesion_mask(
        original, blur_sigma=args.mask_blur, dilate_radius=args.mask_dilate
    )
    soft = cv2.GaussianBlur(hard, (args.feather, args.feather), 0).astype(np.float32) / 255.0
    orig = np.array(original.convert("RGB"), dtype=np.float32)
    out = np.array(gen.convert("RGB"), dtype=np.float32)
    w = soft[:, :, None]
    blended = orig * w + out * (1.0 - w)
    return PILImage.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def recolor_image(pipe, source_img, control_img, args: Args, generator):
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


def _label(img, text: str):
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont

    w, h = img.size
    bar = 28
    canvas = PILImage.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img, (0, bar))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:  # noqa: BLE001
        font = None
    draw.text((8, 7), text, fill=(255, 255, 255), font=font)
    return canvas


def _lookup_sidecar(folder: Path | None, rel: Path, name: str) -> "object | None":
    from PIL import Image as PILImage

    if folder is None:
        return None
    for candidate in (folder / rel, folder / name):
        if candidate.is_file():
            return PILImage.open(candidate).convert("RGB")
    return None


def save_preview(original, control, recolored, out_path: Path) -> None:
    from PIL import Image as PILImage

    w, h = original.size
    panels = [
        _label(original, "original"),
        _label(control.resize((w, h)), "luminance control"),
        _label(recolored.resize((w, h)), "ControlNet recolor"),
    ]
    canvas = PILImage.new("RGB", (w * 3, h + 28), color="white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def save_compare(original, lab, canny, recolored, out_path: Path) -> None:
    from PIL import Image as PILImage

    w, h = original.size

    def _panel(im, title: str):
        if im is None:
            blank = PILImage.new("RGB", (w, h), color=(40, 40, 40))
            return _label(blank, title + " (missing)")
        return _label(im.resize((w, h)), title)

    panels = [
        _panel(original, "original"),
        _panel(lab, "LAB recolor"),
        _panel(canny, "SD Canny"),
        _panel(recolored, "ControlNet recolor"),
    ]
    canvas = PILImage.new("RGB", (w * 4, h + 28), color="white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    log = logging.getLogger("recolor-controlnet")

    try:
        import torch  # noqa: F401
        from PIL import Image as PILImage
    except ImportError as exc:
        print(
            f"Missing dependency: {exc.name}.\nInstall: pip install -r requirements.txt",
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
    log.info("Found %d input images. Target Fitzpatrick %s", len(inputs), args.fitzpatrick)

    log.info("Loading SD 1.5 + recolor ControlNet (first call downloads ~1.4 GB)...")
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
                "input_path",
                "output_path",
                "fitzpatrick",
                "strength",
                "guidance_scale",
                "controlnet_scale",
                "num_inference_steps",
                "control_mode",
                "preserve_lesion",
                "seed",
                "base_model",
                "controlnet_model",
                "elapsed_s",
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
            control = make_recolor_control(original, args.control_mode)
            recolored = recolor_image(pipe, original, control, args, generator)
            recolored = recolored.resize(original.size)
            if args.preserve_lesion:
                recolored = paste_lesion(original, recolored, args)
            recolored.save(dst, quality=95)
            if args.save_preview:
                preview_path = args.output_dir / "_previews" / rel.with_suffix(".jpg")
                save_preview(original, control, recolored, preview_path)
                if args.lab_dir is not None or args.canny_dir is not None:
                    lab = _lookup_sidecar(args.lab_dir, rel, src.name)
                    canny = _lookup_sidecar(args.canny_dir, rel, src.name)
                    compare_path = args.output_dir / "_compare" / rel.with_suffix(".jpg")
                    save_compare(original, lab, canny, recolored, compare_path)
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src),
                    str(dst),
                    args.fitzpatrick,
                    args.strength,
                    args.guidance_scale,
                    args.controlnet_scale,
                    args.num_inference_steps,
                    args.control_mode,
                    int(args.preserve_lesion),
                    args.seed,
                    args.base_model,
                    args.controlnet_model,
                    f"{elapsed:.2f}",
                ]
            )
            manifest_f.flush()
            n_done += 1
            log.info(
                "[%d/%d] done=%d skip=%d err=%d  last=%.2fs",
                i,
                len(inputs),
                n_done,
                n_skip,
                n_err,
                elapsed,
            )
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed on %s: %s", src, exc)

    manifest_f.close()
    log.info(
        "Finished. done=%d skip=%d err=%d  manifest=%s",
        n_done,
        n_skip,
        n_err,
        args.manifest,
    )
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
