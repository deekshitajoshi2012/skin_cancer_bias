#!/usr/bin/env python3
"""Local InstructPix2Pix recolour of HAM10000 (open-source, no API key).

Uses ``timbrooks/instruct-pix2pix`` (Stable Diffusion 1.5 instruction editor)
on CUDA / MPS / CPU. First run downloads ~5 GB of weights into the Hugging
Face cache. After that it is offline.

Default experiment (better than a raw LAB tint): feed the LAB-darkened
image as the model input so tone is already Fitzpatrick VI, then ask
InstructPix2Pix to add realistic melanin texture. Optional
``--preserve-lesion`` pastes the LAB lesion back so diagnostic structure
is not rewritten.

This is still synthetic. It is not real dark-skin dermoscopy.

Example
-------
    # Smoke: one val image per class, LAB-init, lesion preserved
    python scripts/recolor_skin_instructpix2pix.py \\
        --input-dir ../HAM10000_classify/val \\
        --lab-dir ../HAM10000_classify_dark/val \\
        --output-dir data/darkened/ip2p_open_smoke \\
        --recursive --one-per-class --model-input lab --preserve-lesion \\
        --fitzpatrick VI --save-preview

    # Full classify tree (resume-safe; skip files that already exist)
    python scripts/recolor_skin_instructpix2pix.py \\
        --input-dir ../HAM10000_classify \\
        --lab-dir ../HAM10000_classify_dark \\
        --output-dir ../HAM10000_classify_ip2p_dark \\
        --recursive --model-input lab --preserve-lesion --fitzpatrick VI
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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

INSTRUCTIONS: dict[str, str] = {
    "IV": (
        "Make the surrounding skin look like realistic Fitzpatrick type IV "
        "light-brown olive dermatoscopy, natural melanin, not pink and not red. "
        "Keep the exact same dermoscopy lesion, pigment network, hairs, and "
        "oil-immersion texture. Do not add a face, eye, or new anatomy."
    ),
    "V": (
        "Make the surrounding skin look like realistic Fitzpatrick type V "
        "brown dermatoscopy with rich melanin, not pink and not red. "
        "Keep the exact same dermoscopy lesion, pigment network, hairs, and "
        "oil-immersion texture. Do not add a face, eye, or new anatomy."
    ),
    "VI": (
        "Make the surrounding skin look like realistic Fitzpatrick type VI "
        "dark-brown deeply melanated dermatoscopy, natural skin texture, "
        "not pink, not red, not purple, not a face. "
        "Keep the exact same dermoscopy lesion, pigment network, hairs, and "
        "oil-immersion texture. Do not add a face, eye, or new anatomy."
    ),
}


@dataclass
class Args:
    input_dir: Path
    output_dir: Path
    lab_dir: Path | None
    recursive: bool
    limit: int | None
    one_per_class: bool
    model_input: str
    preserve_lesion: bool
    fitzpatrick: str
    model: str
    image_guidance_scale: float
    guidance_scale: float
    num_inference_steps: int
    seed: int
    device: str | None
    save_preview: bool
    jpeg_quality: int
    manifest: Path
    overwrite: bool
    write_meta: bool


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--lab-dir",
        type=Path,
        default=None,
        help="LAB-recolor tree (same relative paths as --input-dir). Used for --model-input lab, --preserve-lesion, and previews.",
    )
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--one-per-class",
        action="store_true",
        help="Keep only the first image in each class folder (smoke runs).",
    )
    p.add_argument(
        "--model-input",
        choices=("original", "lab"),
        default="lab",
        help="Image fed to InstructPix2Pix. 'lab' starts from the already-dark LAB recolor (recommended).",
    )
    p.add_argument(
        "--preserve-lesion",
        action="store_true",
        help="Otsu-mask the lesion on the original and paste the LAB (or original) lesion pixels back after generation.",
    )
    p.add_argument("--fitzpatrick", choices=sorted(INSTRUCTIONS), default="VI")
    p.add_argument("--model", default="timbrooks/instruct-pix2pix")
    p.add_argument(
        "--image-guidance",
        dest="image_guidance_scale",
        type=float,
        default=1.6,
        help="How strongly to keep the model-input image (higher = closer). Default 1.6.",
    )
    p.add_argument("--guidance-scale", type=float, default=8.0)
    p.add_argument("--num-inference-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda | mps | cpu")
    p.add_argument("--save-preview", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--write-meta",
        action="store_true",
        help="Write classes.txt and data.yaml (YOLO classify layout) under --output-dir.",
    )
    ns = p.parse_args()
    if ns.model_input == "lab" and ns.lab_dir is None:
        p.error("--model-input lab requires --lab-dir")
    if ns.preserve_lesion and ns.lab_dir is None and ns.model_input == "lab":
        p.error("--preserve-lesion with --model-input lab requires --lab-dir")
    return Args(
        input_dir=ns.input_dir,
        output_dir=ns.output_dir,
        lab_dir=ns.lab_dir,
        recursive=ns.recursive,
        limit=ns.limit,
        one_per_class=ns.one_per_class,
        model_input=ns.model_input,
        preserve_lesion=ns.preserve_lesion,
        fitzpatrick=ns.fitzpatrick,
        model=ns.model,
        image_guidance_scale=ns.image_guidance_scale,
        guidance_scale=ns.guidance_scale,
        num_inference_steps=ns.num_inference_steps,
        seed=ns.seed,
        device=ns.device,
        save_preview=ns.save_preview,
        jpeg_quality=ns.jpeg_quality,
        manifest=ns.manifest or (ns.output_dir / "manifest.csv"),
        overwrite=ns.overwrite,
        write_meta=ns.write_meta,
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


def select_one_per_class(paths: list[Path], root: Path) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = str(p.parent.relative_to(root))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def detect_lesion_mask(img_rgb, *, blur_sigma: int = 9, dilate_radius: int = 12):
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


def paste_lesion(original, lesion_src, generated, *, feather: int = 21):
    """Keep generated skin; paste lesion_src lesion using a mask from original."""
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    gen = generated.resize(original.size)
    src = lesion_src.resize(original.size)
    hard = detect_lesion_mask(original)
    if feather % 2 == 0:
        feather += 1
    soft = cv2.GaussianBlur(hard, (feather, feather), 0).astype(np.float32) / 255.0
    lesion = np.array(src.convert("RGB"), dtype=np.float32)
    out = np.array(gen.convert("RGB"), dtype=np.float32)
    w = soft[:, :, None]
    blended = lesion * w + out * (1.0 - w)
    return PILImage.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def write_classify_meta(output: Path) -> None:
    (output / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(
        "# HAM10000 → YOLO classification (InstructPix2Pix Fitzpatrick VI).\n"
        "# Open-source local model: timbrooks/instruct-pix2pix.\n"
        f"path: {output.resolve().as_posix()}\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )


def round8(size: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    return (max(8, (w // 8) * 8), max(8, (h // 8) * 8))


def lookup_sidecar(folder: Path | None, rel: Path, name: str):
    from PIL import Image as PILImage

    if folder is None:
        return None
    for candidate in (folder / rel, folder / name):
        if candidate.is_file():
            return PILImage.open(candidate).convert("RGB")
    return None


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


def save_preview(original, edited, lab, out_path: Path) -> None:
    from PIL import Image as PILImage

    w, h = original.size
    panels = [
        _label(original, "original"),
        _label(lab.resize((w, h)), "LAB recolor") if lab is not None else None,
        _label(edited.resize((w, h)), "InstructPix2Pix (open)"),
    ]
    panels = [p for p in panels if p is not None]
    canvas = PILImage.new("RGB", (w * len(panels), h + 28), color="white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def build_pipeline(args: Args, device: str):
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    if device == "mps":
        pipe.enable_attention_slicing()
    return pipe


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    log = logging.getLogger("recolor-ip2p")

    try:
        import torch
        from PIL import Image as PILImage
    except ImportError as exc:
        print(f"Missing dependency: {exc.name}. pip install -r requirements.txt", file=sys.stderr)
        return 1

    device = autodetect_device(args.device)
    log.info("Device: %s", device)

    inputs = list(iter_inputs(args.input_dir, args.recursive))
    if args.one_per_class:
        inputs = select_one_per_class(inputs, args.input_dir)
    if args.limit is not None:
        inputs = inputs[: args.limit]
    if not inputs:
        log.error("No images found under %s", args.input_dir)
        return 2
    log.info(
        "Found %d images. Fitzpatrick %s  model=%s  model-input=%s  preserve-lesion=%s",
        len(inputs),
        args.fitzpatrick,
        args.model,
        args.model_input,
        args.preserve_lesion,
    )

    log.info("Loading InstructPix2Pix (first call downloads ~5 GB)...")
    t0 = time.time()
    pipe = build_pipeline(args, device)
    log.info("Loaded pipeline in %.1fs.", time.time() - t0)

    generator = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(args.seed)
    prompt = INSTRUCTIONS[args.fitzpatrick]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.write_meta:
        write_classify_meta(args.output_dir)
    new_manifest = not args.manifest.exists()
    manifest_f = args.manifest.open("a", newline="")
    writer = csv.writer(manifest_f)
    if new_manifest:
        writer.writerow(
            [
                "input_path",
                "output_path",
                "fitzpatrick",
                "model",
                "model_input",
                "preserve_lesion",
                "image_guidance_scale",
                "guidance_scale",
                "num_inference_steps",
                "seed",
                "elapsed_s",
                "status",
                "error",
            ]
        )

    n_done = n_skip = n_err = 0
    for i, src in enumerate(inputs, 1):
        rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
        dst = (args.output_dir / rel).with_suffix(".jpg")
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue
        t1 = time.time()
        try:
            original = PILImage.open(src).convert("RGB")
            lab = lookup_sidecar(args.lab_dir, rel, src.name)
            if args.model_input == "lab":
                if lab is None:
                    raise FileNotFoundError(f"LAB sidecar missing for {rel}")
                model_src = lab
            else:
                model_src = original
            run_size = round8(original.size)
            source = model_src.resize(run_size)
            out = pipe(
                prompt=prompt,
                image=source,
                num_inference_steps=args.num_inference_steps,
                image_guidance_scale=args.image_guidance_scale,
                guidance_scale=args.guidance_scale,
                generator=generator,
            ).images[0]
            out = out.resize(original.size)
            if args.preserve_lesion:
                lesion_src = lab if lab is not None else original
                out = paste_lesion(original, lesion_src, out)
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.save(dst, quality=args.jpeg_quality)
            if args.save_preview:
                save_preview(original, out, lab, args.output_dir / "_previews" / rel.with_suffix(".jpg"))
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src),
                    str(dst),
                    args.fitzpatrick,
                    args.model,
                    args.model_input,
                    int(args.preserve_lesion),
                    args.image_guidance_scale,
                    args.guidance_scale,
                    args.num_inference_steps,
                    args.seed,
                    f"{elapsed:.2f}",
                    "ok",
                    "",
                ]
            )
            manifest_f.flush()
            n_done += 1
            log.info(
                "[%d/%d] ok=%d skip=%d err=%d  %s  %.1fs",
                i,
                len(inputs),
                n_done,
                n_skip,
                n_err,
                rel,
                elapsed,
            )
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            writer.writerow(
                [
                    str(src),
                    str(dst),
                    args.fitzpatrick,
                    args.model,
                    args.model_input,
                    int(args.preserve_lesion),
                    args.image_guidance_scale,
                    args.guidance_scale,
                    args.num_inference_steps,
                    args.seed,
                    f"{time.time() - t1:.2f}",
                    "error",
                    str(exc)[:500],
                ]
            )
            manifest_f.flush()
            log.exception("Failed on %s: %s", src, exc)

    manifest_f.close()
    log.info("Finished. ok=%d skip=%d err=%d  manifest=%s", n_done, n_skip, n_err, args.manifest)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
