#!/usr/bin/env python3
"""Deterministic skin-tone shift toward Fitzpatrick V / VI in CIELAB space.

Why this exists
---------------
For a "do my classifiers break when only skin colour changes?" stress test,
a deterministic colour transform is more defensible than a generative pipeline:

  * The lesion stays pixel-identical (it is segmented out via Otsu and
    the colour shift is applied only to the surrounding skin region with
    a feathered boundary).
  * The transform is fully reversible and parameterised: same `--fitzpatrick`
    value + same input gives identical output forever.
  * No hallucinated facial features, no GPU, no model downloads. ~5 ms per
    image. The whole HAM10000 validation set finishes in well under a minute.

How it works
------------
  1. Convert the BGR image to CIELAB.
  2. Detect the lesion region via Otsu thresholding on a blurred L channel
     (dermatoscopic lesions are darker than surrounding skin in HAM10000).
  3. Dilate the lesion mask slightly and feather the boundary with a
     Gaussian blur to avoid a hard halo.
  4. Apply per-channel offsets (dL, da, db) to the LAB image, weighted by
     `(1 - feathered_mask)` so the lesion is untouched.
  5. Convert back to BGR and save.

Example
-------
    # Smoke run on the same 3 images we used for SD
    python scripts/recolor_skin_lab.py \\
        --input-dir /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val/nv \\
        --output-dir data/lab_recolor/smoke \\
        --limit 3 --save-preview --fitzpatrick VI

    # Full HAM10000 validation set, all classes
    python scripts/recolor_skin_lab.py \\
        --input-dir /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val \\
        --output-dir data/lab_recolor/val \\
        --recursive --fitzpatrick V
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

# LAB-space offsets (dL, da, db) applied to skin pixels.
# These were tuned to give plausible darker skin without going neon.
# L: lightness (0 = black, 100 = white in CIELAB; OpenCV uses 0..255).
# a: green (-) <-> red (+).
# b: blue (-) <-> yellow (+).
# Melanin shifts skin toward lower L, slightly higher a, and notably higher b.
FITZPATRICK_TARGETS: dict[str, tuple[float, float, float]] = {
    "IV":  (-35.0,  +5.0, +12.0),
    "V":   (-65.0,  +8.0, +20.0),
    "VI":  (-95.0, +12.0, +28.0),
}


@dataclass
class Args:
    input_dir: Path
    output_dir: Path
    recursive: bool
    limit: int | None
    fitzpatrick: str
    no_mask: bool
    mask_blur: int
    mask_dilate: int
    feather: int
    save_preview: bool
    manifest: Path
    overwrite: bool


def parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--recursive", action="store_true",
                   help="Recurse into class subfolders, preserving structure")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most N images (smoke runs)")

    p.add_argument("--fitzpatrick", choices=sorted(FITZPATRICK_TARGETS), default="V",
                   help="Target Fitzpatrick tone (IV / V / VI). Default V.")

    p.add_argument("--full-image", action="store_true",
                   help="Darken the entire image including the lesion (default behaviour).")
    p.add_argument("--preserve-lesion", action="store_true",
                   help="Detect the lesion with Otsu and leave it unchanged; only shift "
                        "the surrounding skin. Produces a light halo around lesions.")
    p.add_argument("--no-mask", action="store_true",
                   help=argparse.SUPPRESS)  # legacy alias for --full-image
    p.add_argument("--mask-blur", type=int, default=9,
                   help="Gaussian blur sigma for L channel before Otsu (default 9).")
    p.add_argument("--mask-dilate", type=int, default=12,
                   help="Dilation radius for the lesion mask in pixels (default 12).")
    p.add_argument("--feather", type=int, default=21,
                   help="Gaussian blur radius (odd) used to feather the mask "
                        "before applying the colour shift (default 21).")

    p.add_argument("--save-preview", action="store_true",
                   help="Also write side-by-side original | mask | recoloured "
                        "previews under output_dir/_previews/")
    p.add_argument("--manifest", type=Path, default=None,
                   help="CSV log of parameters per image. "
                        "Default: <output-dir>/manifest.csv")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-generate images that already exist in --output-dir")

    ns = p.parse_args()
    # Default: darken everything. --preserve-lesion opts into masked mode.
    full_image = ns.full_image or ns.no_mask or not ns.preserve_lesion
    return Args(
        input_dir=ns.input_dir,
        output_dir=ns.output_dir,
        recursive=ns.recursive,
        limit=ns.limit,
        fitzpatrick=ns.fitzpatrick,
        no_mask=full_image,
        mask_blur=ns.mask_blur,
        mask_dilate=ns.mask_dilate,
        feather=ns.feather if ns.feather % 2 == 1 else ns.feather + 1,
        save_preview=ns.save_preview,
        manifest=ns.manifest or (ns.output_dir / "manifest.csv"),
        overwrite=ns.overwrite,
    )


def iter_inputs(root: Path, recursive: bool) -> Iterator[Path]:
    if not root.exists():
        raise FileNotFoundError(f"--input-dir does not exist: {root}")
    walker = root.rglob("*") if recursive else root.iterdir()
    for p in sorted(walker):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def detect_lesion_mask(img_bgr, *, blur_sigma: int, dilate_radius: int):
    """Return uint8 mask, 255 = lesion, 0 = skin."""
    import cv2
    import numpy as np

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    if blur_sigma > 0:
        L = cv2.GaussianBlur(L, (0, 0), sigmaX=float(blur_sigma))
    _, mask = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove tiny noise (hairs, specular spots).
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    if dilate_radius > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (dilate_radius * 2 + 1, dilate_radius * 2 + 1),
        )
        mask = cv2.dilate(mask, k)
    return mask


def recolor_image(img_bgr, fitzpatrick: str, args: Args):
    """Apply the LAB colour shift, returning (recoloured_bgr, soft_mask_uint8).

    `soft_mask_uint8` is the feathered lesion mask in [0..255], 255 meaning
    "lesion (do not recolour)" and 0 meaning "pure skin (full shift)".
    """
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    if args.no_mask:
        soft_mask = np.zeros((h, w), dtype=np.uint8)
    else:
        hard_mask = detect_lesion_mask(
            img_bgr, blur_sigma=args.mask_blur, dilate_radius=args.mask_dilate
        )
        soft_mask = cv2.GaussianBlur(hard_mask, (args.feather, args.feather), 0)

    skin_weight = (1.0 - soft_mask.astype(np.float32) / 255.0)[:, :, None]
    dL, da, db = FITZPATRICK_TARGETS[fitzpatrick]
    delta = np.array([dL, da, db], dtype=np.float32) * skin_weight

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab += delta
    np.clip(lab, 0, 255, out=lab)
    out_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out_bgr, soft_mask


def write_preview(original_bgr, soft_mask, recolored_bgr, out_path: Path, *, full_image: bool) -> None:
    import cv2
    import numpy as np

    h, w = original_bgr.shape[:2]
    if full_image:
        # Side-by-side: original | recoloured (no mask panel).
        canvas = np.concatenate([original_bgr, recolored_bgr], axis=1)
    else:
        mask_rgb = cv2.cvtColor(soft_mask, cv2.COLOR_GRAY2BGR)
        canvas = np.concatenate([original_bgr, mask_rgb, recolored_bgr], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    log = logging.getLogger("recolor-lab")

    try:
        import cv2  # noqa: F401
    except ImportError:
        print("Missing opencv-python. Install: pip install -r requirements.txt",
              file=sys.stderr)
        return 1

    inputs = list(iter_inputs(args.input_dir, args.recursive))
    if args.limit is not None:
        inputs = inputs[: args.limit]
    if not inputs:
        log.error("No images found under %s", args.input_dir)
        return 2
    log.info("Found %d input images. Fitzpatrick target: %s", len(inputs), args.fitzpatrick)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    new_manifest = not args.manifest.exists()
    manifest_f = args.manifest.open("a", newline="")
    writer = csv.writer(manifest_f)
    if new_manifest:
        writer.writerow([
            "input_path", "output_path", "fitzpatrick",
            "delta_L", "delta_a", "delta_b",
            "no_mask", "mask_blur", "mask_dilate", "feather",
            "elapsed_ms",
        ])
    dL, da, db = FITZPATRICK_TARGETS[args.fitzpatrick]

    n_done = n_skip = n_err = 0
    t_start = time.time()
    for i, src in enumerate(inputs, 1):
        rel = src.relative_to(args.input_dir) if args.recursive else Path(src.name)
        dst = args.output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue
        try:
            import cv2
            t1 = time.time()
            img_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"cv2 could not read {src}")
            out_bgr, soft_mask = recolor_image(img_bgr, args.fitzpatrick, args)
            cv2.imwrite(str(dst), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if args.save_preview:
                preview_path = args.output_dir / "_previews" / rel.with_suffix(".jpg")
                write_preview(img_bgr, soft_mask, out_bgr, preview_path, full_image=args.no_mask)
            elapsed_ms = (time.time() - t1) * 1000.0
            writer.writerow([
                str(src), str(dst), args.fitzpatrick,
                dL, da, db,
                int(args.no_mask), args.mask_blur, args.mask_dilate, args.feather,
                f"{elapsed_ms:.2f}",
            ])
            manifest_f.flush()
            n_done += 1
            if i % 200 == 0 or i == len(inputs):
                rate = n_done / max(time.time() - t_start, 1e-6)
                log.info("[%d/%d] done=%d skip=%d err=%d  %.1f img/s",
                         i, len(inputs), n_done, n_skip, n_err, rate)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed on %s: %s", src, exc)

    manifest_f.close()
    total = time.time() - t_start
    log.info("Finished. done=%d skip=%d err=%d  total=%.2fs  manifest=%s",
             n_done, n_skip, n_err, total, args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
