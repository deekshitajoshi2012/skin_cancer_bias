#!/usr/bin/env python3
"""Augmentation v1 for a YOLO *classification* folder layout (dark or light).

For every image under <source>/train/<class>/ and val/<class>/, writes:
  - the original
  - six deterministic variants (same transforms as build_augmentation_v1.py)

Example
-------
    python scripts/build_classify_aug_v1.py \\
        --source /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark \\
        --output /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark_aug_v1
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageEnhance

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _as_rgb(im: Image.Image) -> Image.Image:
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def _aug_spec_v1() -> list[tuple[str, Callable[[Image.Image], Image.Image]]]:
    def rot(im: Image.Image, deg: float) -> Image.Image:
        return im.rotate(deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(128, 128, 128))

    return [
        ("hflip", lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        ("vflip", lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)),
        ("rot8", lambda im: rot(im, 8.0)),
        ("rot_m8", lambda im: rot(im, -8.0)),
        ("brighter", lambda im: ImageEnhance.Brightness(im).enhance(1.12)),
        ("dimmer", lambda im: ImageEnhance.Brightness(im).enhance(0.88)),
    ]


def _write_image(path: Path, im: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        im.save(path, quality=95, optimize=True)
    else:
        im.save(path)


def process_split(source: Path, output: Path, split: str) -> tuple[int, int]:
    n_src = n_aug = 0
    aug_spec = _aug_spec_v1()
    split_in = source / split
    if not split_in.is_dir():
        return (0, 0)

    for cls_dir in sorted(p for p in split_in.iterdir() if p.is_dir()):
        if cls_dir.name not in CLASS_NAMES:
            continue
        out_cls = output / split / cls_dir.name
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            stem, ext = img_path.stem, img_path.suffix.lower()
            im = _as_rgb(Image.open(img_path))
            _write_image(out_cls / f"{stem}{ext}", im)
            for tag, fn in aug_spec:
                try:
                    aug_im = _as_rgb(fn(im.copy()))
                except Exception:
                    aug_im = _as_rgb(fn(im))
                _write_image(out_cls / f"{stem}_v1_{tag}{ext}", aug_im)
                n_aug += 1
            n_src += 1
    return n_src, n_aug


def write_meta(output: Path) -> None:
    (output / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(
        f"# Classification layout — augmentation v1 on dark skin. See build_classify_aug_v1.py\n"
        f"path: {output.resolve()}\n"
        f"train: train\n"
        f"val: val\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clear", action="store_true", help="Remove existing train/val under --output first")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if args.clear and output.exists():
        for split in ("train", "val"):
            d = output / split
            if d.is_dir():
                shutil.rmtree(d)
    tr_s, tr_a = process_split(source, output, "train")
    va_s, va_a = process_split(source, output, "val")
    write_meta(output)
    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"train: {tr_s} originals + {tr_a} augmented")
    print(f"val:   {va_s} originals + {va_a} augmented")


if __name__ == "__main__":
    main()
