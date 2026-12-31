#!/usr/bin/env python3
"""Batch-recolour HAM10000 with Gemini 3 Pro Image Preview (Nano Banana Pro).

This is the API equivalent of the Cursor ``GenerateImage`` smoke run:
each call sends the original dermoscopy photo plus the LAB dark-skin
reference and asks the model to keep the lesion while shifting surrounding
skin toward Fitzpatrick VI.

This is NOT a substitute for ``HAM10000_classify_dark/`` (LAB). Outputs
often leave oil-immersion dermoscopy and become clinical close-ups.
Use as a generative probe, not as clinical fairness data.

Setup
-----
    pip install google-genai Pillow
    export GEMINI_API_KEY=...          # or GOOGLE_API_KEY

Smoke (same 3 nv val images as the Cursor run):

    python scripts/recolor_skin_gemini.py \\
        --input-dir ../HAM10000_classify/val/nv \\
        --lab-dir ../HAM10000_classify_dark/val/nv \\
        --output-dir data/darkened/gemini_smoke \\
        --limit 3 --fitzpatrick VI

Full classify layout (resume-safe; skips files that already exist):

    python scripts/recolor_skin_gemini.py \\
        --input-dir ../HAM10000_classify \\
        --lab-dir ../HAM10000_classify_dark \\
        --output-dir ../HAM10000_classify_gemini_dark \\
        --recursive --fitzpatrick VI --sleep 1.0

Cost / time (ballpark, Google list price ~$0.13 per 1K/2K image):
    10,015 images → on the order of $1,000+ and many hours.
    Start with --limit 3, then val-only, then the full tree.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

FITZPATRICK_PROMPTS: dict[str, str] = {
    "IV": "Fitzpatrick type IV light-brown / olive surrounding skin",
    "V": "Fitzpatrick type V brown surrounding skin, rich melanin",
    "VI": "Fitzpatrick type VI dark-brown surrounding skin, deep melanin",
}


@dataclass
class Args:
    input_dir: Path
    output_dir: Path
    lab_dir: Path | None
    recursive: bool
    limit: int | None
    fitzpatrick: str
    model: str
    aspect_ratio: str
    image_size: str
    sleep: float
    max_retries: int
    jpeg_quality: int
    api_key: str | None
    manifest: Path
    overwrite: bool
    dry_run: bool


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input-dir", required=True, type=Path, help="Original HAM10000 classify folder")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--lab-dir",
        type=Path,
        default=None,
        help="Optional LAB-recolor tree (same relative paths). Passed as the second reference.",
    )
    p.add_argument("--recursive", action="store_true", help="Walk class subfolders, preserving structure")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fitzpatrick", choices=sorted(FITZPATRICK_PROMPTS), default="VI")
    p.add_argument(
        "--model",
        default="gemini-3-pro-image-preview",
        help="Gemini image model id (default: gemini-3-pro-image-preview)",
    )
    p.add_argument("--aspect-ratio", default="4:3", help="HAM10000 is 600x450 (4:3)")
    p.add_argument(
        "--image-size",
        default="1K",
        choices=("1K", "2K", "4K"),
        help="Output resolution. 1K is closest to the Cursor smoke files and cheapest.",
    )
    p.add_argument("--sleep", type=float, default=1.0, help="Seconds to wait between successful calls")
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument(
        "--api-key",
        default=None,
        help="Defaults to $GEMINI_API_KEY or $GOOGLE_API_KEY",
    )
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    ns = p.parse_args()
    return Args(
        input_dir=ns.input_dir,
        output_dir=ns.output_dir,
        lab_dir=ns.lab_dir,
        recursive=ns.recursive,
        limit=ns.limit,
        fitzpatrick=ns.fitzpatrick,
        model=ns.model,
        aspect_ratio=ns.aspect_ratio,
        image_size=ns.image_size,
        sleep=ns.sleep,
        max_retries=ns.max_retries,
        jpeg_quality=ns.jpeg_quality,
        api_key=ns.api_key,
        manifest=ns.manifest or (ns.output_dir / "manifest.csv"),
        overwrite=ns.overwrite,
        dry_run=ns.dry_run,
    )


def iter_inputs(root: Path, recursive: bool) -> Iterator[Path]:
    if not root.exists():
        raise FileNotFoundError(f"--input-dir does not exist: {root}")
    walker = root.rglob("*") if recursive else root.iterdir()
    for p in sorted(walker):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def resolve_api_key(explicit: str | None) -> str:
    key = explicit or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit(
            "No API key. Set GEMINI_API_KEY or GOOGLE_API_KEY, or pass --api-key."
        )
    return key


def build_prompt(fitzpatrick: str, has_lab: bool) -> str:
    tone = FITZPATRICK_PROMPTS[fitzpatrick]
    lab_line = (
        "Image 1 is the original oil-immersion dermoscopy photograph. "
        "Image 2 is a LAB color-shift of the same photo showing the target darker skin tone. "
        if has_lab
        else "The attached image is the original oil-immersion dermoscopy photograph. "
    )
    return (
        f"{lab_line}"
        "Photorealistic oil-immersion dermoscopy photograph of the SAME skin lesion. "
        f"Recolor only the surrounding skin to {tone}, matching the darker reference if present. "
        "Keep the exact lesion shape, pigment network / globules, hairs, ink or ruler marks, "
        "and dermoscopic gel texture. "
        "Do not add a face, eye, eyelashes, portrait, person, or any new anatomy. "
        "Do not turn the lesion into an eye. "
        "Clinical dermatology close-up, no text, no illustration, no watermark."
    )


def lookup_lab(lab_dir: Path | None, rel: Path, name: str) -> Path | None:
    if lab_dir is None:
        return None
    for candidate in (lab_dir / rel, lab_dir / name):
        if candidate.is_file():
            return candidate
    return None


def extract_image_bytes(response) -> tuple[bytes, str]:
    """Return (image_bytes, mime_type) from a generate_content response."""
    parts = []
    if getattr(response, "parts", None):
        parts.extend(response.parts)
    try:
        parts.extend(response.candidates[0].content.parts)
    except Exception:  # noqa: BLE001
        pass

    texts: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if text:
            texts.append(text)
        inline = getattr(part, "inline_data", None) or getattr(part, "inlineData", None)
        if inline is None:
            continue
        data = getattr(inline, "data", None)
        mime = getattr(inline, "mime_type", None) or getattr(inline, "mimeType", None) or "image/png"
        if data is None:
            continue
        if isinstance(data, str):
            import base64

            data = base64.b64decode(data)
        return data, mime

    as_image = getattr(response, "parts", None)
    if as_image:
        for part in response.parts:
            if hasattr(part, "as_image"):
                try:
                    img = part.as_image()
                    buf = BytesIO()
                    img.save(buf, format="PNG")
                    return buf.getvalue(), "image/png"
                except Exception:  # noqa: BLE001
                    pass

    note = " ".join(texts).strip() or "no image part in response"
    raise RuntimeError(f"Gemini returned no image: {note[:500]}")


def is_retryable(exc: BaseException) -> bool:
    msg = str(exc).lower()
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    return any(s in msg for s in ("429", "resource exhausted", "unavailable", "deadline", "503", "502", "timeout"))


def generate_one(client, model: str, prompt: str, images: list, args: Args):
    from google.genai import types

    safety = [
        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
    ]
    image_config_kwargs: dict = {"aspect_ratio": args.aspect_ratio}
    try:
        image_config_kwargs["image_size"] = args.image_size
        image_config = types.ImageConfig(**image_config_kwargs)
    except TypeError:
        image_config = types.ImageConfig(aspect_ratio=args.aspect_ratio)

    config_kwargs = dict(
        response_modalities=["TEXT", "IMAGE"],
        image_config=image_config,
        safety_settings=safety,
    )
    try:
        config = types.GenerateContentConfig(**config_kwargs)
    except TypeError:
        config = types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
            image_config=image_config,
        )

    last_exc: BaseException | None = None
    delay = 2.0
    for attempt in range(1, args.max_retries + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=[prompt, *images],
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= args.max_retries or not is_retryable(exc):
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
    assert last_exc is not None
    raise last_exc


def save_jpeg(raw: bytes, dest: Path, original_size: tuple[int, int], quality: int) -> None:
    from PIL import Image as PILImage

    img = PILImage.open(BytesIO(raw)).convert("RGB")
    if original_size and img.size != original_size:
        img = img.resize(original_size, PILImage.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="JPEG", quality=quality)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    log = logging.getLogger("recolor-gemini")

    try:
        from PIL import Image as PILImage
    except ImportError:
        print("Missing Pillow. pip install Pillow", file=sys.stderr)
        return 1

    inputs = list(iter_inputs(args.input_dir, args.recursive))
    if args.limit is not None:
        inputs = inputs[: args.limit]
    if not inputs:
        log.error("No images found under %s", args.input_dir)
        return 2

    log.info(
        "Queued %d images. model=%s fitzpatrick=%s lab=%s",
        len(inputs),
        args.model,
        args.fitzpatrick,
        args.lab_dir or "(none)",
    )

    if args.dry_run:
        for src in inputs[:20]:
            rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
            log.info("would process %s", rel)
        if len(inputs) > 20:
            log.info("... and %d more", len(inputs) - 20)
        return 0

    try:
        from google import genai
    except ImportError:
        print("Missing google-genai. pip install google-genai", file=sys.stderr)
        return 1

    client = genai.Client(api_key=resolve_api_key(args.api_key))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    new_manifest = not args.manifest.exists()
    manifest_f = args.manifest.open("a", newline="")
    writer = csv.writer(manifest_f)
    if new_manifest:
        writer.writerow(
            [
                "input_path",
                "lab_path",
                "output_path",
                "fitzpatrick",
                "model",
                "aspect_ratio",
                "image_size",
                "elapsed_s",
                "status",
                "error",
            ]
        )

    n_done = n_skip = n_err = 0
    t_all = time.time()
    for i, src in enumerate(inputs, 1):
        rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
        dst = (args.output_dir / rel).with_suffix(".jpg")
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue

        lab_path = lookup_lab(args.lab_dir, rel, src.name)
        t1 = time.time()
        try:
            original = PILImage.open(src).convert("RGB")
            refs = [original]
            if lab_path is not None:
                refs.append(PILImage.open(lab_path).convert("RGB"))
            prompt = build_prompt(args.fitzpatrick, has_lab=lab_path is not None)
            response = generate_one(client, args.model, prompt, refs, args)
            raw, _mime = extract_image_bytes(response)
            save_jpeg(raw, dst, original.size, args.jpeg_quality)
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src),
                    str(lab_path) if lab_path else "",
                    str(dst),
                    args.fitzpatrick,
                    args.model,
                    args.aspect_ratio,
                    args.image_size,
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
            if args.sleep > 0:
                time.sleep(args.sleep)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src),
                    str(lab_path) if lab_path else "",
                    str(dst),
                    args.fitzpatrick,
                    args.model,
                    args.aspect_ratio,
                    args.image_size,
                    f"{elapsed:.2f}",
                    "error",
                    str(exc)[:500],
                ]
            )
            manifest_f.flush()
            log.exception("Failed on %s: %s", src, exc)

    manifest_f.close()
    log.info(
        "Finished in %.1f min. ok=%d skip=%d err=%d  manifest=%s",
        (time.time() - t_all) / 60.0,
        n_done,
        n_skip,
        n_err,
        args.manifest,
    )
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
