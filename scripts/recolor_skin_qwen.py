#!/usr/bin/env python3
"""Batch-recolour HAM10000 with Qwen-Image-Edit (DashScope).

Same recipe as ``recolor_skin_gemini.py`` / the Cursor smoke run: send the
original dermoscopy photo plus the LAB dark-skin reference, and ask the
model to keep the lesion while shifting surrounding skin toward
Fitzpatrick VI.

Default model: ``qwen-image-edit-plus`` (1–3 input images). You can pass
``--model qwen-image-3.0-pro`` for the newer Qwen-Image 3 editor.

DeepSeek is not an option here: DeepSeek-V3/R1 have no image-edit API.
Janus-Pro is text-to-image at 384×384 and cannot take a HAM10000 photo
as a structure-preserving reference.

This is NOT a substitute for ``HAM10000_classify_dark/`` (LAB).

Setup
-----
    pip install Pillow
    export DASHSCOPE_API_KEY=sk-...     # https://www.alibabacloud.com/help/en/model-studio/

Smoke (same 3 nv val images):

    python scripts/recolor_skin_qwen.py \\
        --input-dir ../HAM10000_classify/val/nv \\
        --lab-dir ../HAM10000_classify_dark/val/nv \\
        --output-dir data/darkened/qwen_smoke \\
        --limit 3 --fitzpatrick VI

Full classify tree (resume-safe):

    python scripts/recolor_skin_qwen.py \\
        --input-dir ../HAM10000_classify \\
        --lab-dir ../HAM10000_classify_dark \\
        --output-dir ../HAM10000_classify_qwen_dark \\
        --recursive --fitzpatrick VI --sleep 1.0

Orig + one Fitzpatrick VI target photo (Pipsqueak IMG10):

    python scripts/recolor_skin_qwen.py \\
        --input-dir ../HAM10000_classify \\
        --output-dir ../HAM10000_classify_qwen_fstref \\
        --ref-image ../data/Pipsquek/LESIONS/IMG10.jpg \\
        --recursive --fitzpatrick VI --sleep 1.0
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

ENDPOINTS = {
    "intl": "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    "cn": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
}

FITZPATRICK_PROMPTS: dict[str, str] = {
    "IV": "Fitzpatrick type IV light-brown / olive surrounding skin",
    "V": "Fitzpatrick type V brown surrounding skin, rich melanin",
    "VI": "Fitzpatrick type VI dark-brown surrounding skin, deep melanin",
}

NEGATIVE_PROMPT = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, fair skin, pale skin, cartoon, "
    "illustration, painting, text, watermark"
)


@dataclass
class Args:
    input_dir: Path
    output_dir: Path
    lab_dir: Path | None
    ref_image: Path | None
    recursive: bool
    limit: int | None
    fitzpatrick: str
    model: str
    size: str | None
    region: str
    prompt_extend: bool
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
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--lab-dir", type=Path, default=None)
    p.add_argument(
        "--ref-image",
        type=Path,
        default=None,
        help="Single Fitzpatrick VI target photo sent as Image 2 for every sample.",
    )
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fitzpatrick", choices=sorted(FITZPATRICK_PROMPTS), default="VI")
    p.add_argument(
        "--model",
        default="qwen-image-edit-plus",
        help="DashScope image-edit model. Also: qwen-image-3.0-pro, qwen-image-edit-max",
    )
    p.add_argument(
        "--size",
        default="1024*768",
        help="width*height. HAM10000 is 4:3. Pass empty string to let the model choose.",
    )
    p.add_argument("--region", choices=("intl", "cn"), default="intl")
    p.add_argument("--no-prompt-extend", action="store_true", help="Disable DashScope prompt rewriting")
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--api-key", default=None, help="Defaults to $DASHSCOPE_API_KEY")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    ns = p.parse_args()
    size = ns.size.strip() if ns.size else None
    if size == "":
        size = None
    return Args(
        input_dir=ns.input_dir,
        output_dir=ns.output_dir,
        lab_dir=ns.lab_dir,
        ref_image=ns.ref_image,
        recursive=ns.recursive,
        limit=ns.limit,
        fitzpatrick=ns.fitzpatrick,
        model=ns.model,
        size=size,
        region=ns.region,
        prompt_extend=not ns.no_prompt_extend,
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
    key = explicit or os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise SystemExit(
            "No API key. Set DASHSCOPE_API_KEY or pass --api-key.\n"
            "Create one at Alibaba Cloud Model Studio / Qwen Cloud.\n"
            "DeepSeek chat models cannot edit images; use this Qwen script instead."
        )
    return key


def build_prompt(fitzpatrick: str, *, has_lab: bool, has_ref: bool) -> str:
    if has_ref:
        return (
            "Image 1 is the original dermoscopy photograph. "
            "Image 2 is a real photograph of Fitzpatrick type VI dark-brown melanated skin. "
            "Change the surrounding skin in Image 1 to match the dark-brown skin tone and "
            "natural melanin texture of Image 2, not pink, not red, not purple. "
            "Keep the exact same lesion shape, pigment network, globules, hairs, "
            "camera framing, and lighting. "
            "Do not add a face, eye, eyelashes, portrait, person, text, or watermark. "
            "Photorealistic clinical dermoscopy photograph."
        )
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


def file_to_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }.get(suffix, "image/jpeg")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def dashscope_edit(url: str, api_key: str, model: str, content: list, args: Args) -> dict:
    parameters: dict = {
        "n": 1,
        "watermark": False,
        "negative_prompt": NEGATIVE_PROMPT,
        "prompt_extend": args.prompt_extend,
    }
    if args.size:
        parameters["size"] = args.size
    payload = {
        "model": model,
        "input": {"messages": [{"role": "user", "content": content}]},
        "parameters": parameters,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    last_exc: BaseException | None = None
    delay = 2.0
    for attempt in range(1, args.max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            if data.get("code") and str(data.get("status_code", 200)) not in {"200", ""}:
                raise RuntimeError(f"{data.get('code')}: {data.get('message')}")
            return data
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"HTTP {exc.code}: {err_body[:400]}")
            retryable = exc.code in {408, 429, 500, 502, 503, 504}
            if attempt >= args.max_retries or not retryable:
                raise last_exc from exc
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc).lower()
            retryable = any(s in msg for s in ("429", "timeout", "unavailable", "503", "502"))
            if attempt >= args.max_retries or not retryable:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
    assert last_exc is not None
    raise last_exc


def first_image_url(data: dict) -> str:
    try:
        content = data["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected DashScope response: {json.dumps(data)[:500]}") from exc
    for item in content:
        if isinstance(item, dict) and item.get("image"):
            return item["image"]
    raise RuntimeError(f"No image URL in response: {json.dumps(data)[:500]}")


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SkinCancer_2026-qwen-recolor"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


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
    log = logging.getLogger("recolor-qwen")

    try:
        from PIL import Image as PILImage  # noqa: F401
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
        "Queued %d images. model=%s fitzpatrick=%s lab=%s endpoint=%s",
        len(inputs),
        args.model,
        args.fitzpatrick,
        args.lab_dir or "(none)",
        args.region,
    )

    if args.dry_run:
        for src in inputs[:20]:
            rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
            log.info("would process %s", rel)
        if len(inputs) > 20:
            log.info("... and %d more", len(inputs) - 20)
        return 0

    api_key = resolve_api_key(args.api_key)
    endpoint = ENDPOINTS[args.region]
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
                "size",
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
            from PIL import Image as PILImage

            original = PILImage.open(src).convert("RGB")
            content = [{"image": file_to_data_url(src)}]
            if args.ref_image is not None:
                content.append({"image": file_to_data_url(args.ref_image)})
            elif lab_path is not None:
                content.append({"image": file_to_data_url(lab_path)})
            content.append(
                {
                    "text": build_prompt(
                        args.fitzpatrick,
                        has_lab=lab_path is not None,
                        has_ref=args.ref_image is not None,
                    )
                }
            )
            data = dashscope_edit(endpoint, api_key, args.model, content, args)
            img_url = first_image_url(data)
            raw = download_bytes(img_url)
            save_jpeg(raw, dst, original.size, args.jpeg_quality)
            elapsed = time.time() - t1
            writer.writerow(
                [
                    str(src),
                    str(lab_path) if lab_path else "",
                    str(dst),
                    args.fitzpatrick,
                    args.model,
                    args.size or "",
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
                    args.size or "",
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
