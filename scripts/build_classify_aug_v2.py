#!/usr/bin/env python3
"""Augmentation v2 (class-balanced to nv) for YOLO *classification* folder layout.

Within each split (train / val), minority classes receive synthetic copies until
each class matches the *nv* count. *nv* keeps originals only. Uses the same
v2 transform pool as build_augmentation_v2_balance.py.

Example
-------
    python scripts/build_classify_aug_v2.py \\
        --source /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark \\
        --output /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark_aug_v2
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageEnhance

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BOOST_CLASSES = ["df", "vasc", "akiec", "bcc", "mel", "bkl"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _as_rgb(im: Image.Image) -> Image.Image:
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def _aug_transforms_v2() -> list[Callable[[Image.Image], Image.Image]]:
    def rot(im: Image.Image, deg: float) -> Image.Image:
        return im.rotate(deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(128, 128, 128))

    return [
        lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        lambda im: rot(im, 12.0),
        lambda im: rot(im, -12.0),
        lambda im: ImageEnhance.Contrast(im).enhance(1.18),
        lambda im: ImageEnhance.Contrast(im).enhance(0.82),
        lambda im: ImageEnhance.Brightness(im).enhance(1.1),
        lambda im: ImageEnhance.Brightness(im).enhance(0.9),
        lambda im: ImageEnhance.Sharpness(im).enhance(1.35),
        lambda im: ImageEnhance.Sharpness(im).enhance(0.75),
        lambda im: ImageEnhance.Color(im).enhance(1.2),
        lambda im: ImageEnhance.Color(im).enhance(0.8),
    ]


def _write_jpg(path: Path, im: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=95, optimize=True)


def list_images(cls_dir: Path) -> list[Path]:
    return sorted(
        p for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "_v2bal_" not in p.stem
    )


def process_split(source: Path, output: Path, split: str, transforms: list) -> dict[str, int]:
    split_in = source / split
    counts: dict[str, int] = defaultdict(int)
    if not split_in.is_dir():
        return counts

    nv_dir = split_in / "nv"
    if not nv_dir.is_dir():
        raise SystemExit(f"No nv folder in {split_in}")
    target = len(list_images(nv_dir))
    if target == 0:
        raise SystemExit(f"No nv images in {nv_dir}")

    # nv: copy originals only
    out_nv = output / split / "nv"
    out_nv.mkdir(parents=True, exist_ok=True)
    for img in list_images(nv_dir):
        shutil.copy2(img, out_nv / img.name)
        counts["nv"] += 1

    for cls in BOOST_CLASSES:
        cls_dir = split_in / cls
        out_cls = output / split / cls
        out_cls.mkdir(parents=True, exist_ok=True)
        if not cls_dir.is_dir():
            continue
        originals = list_images(cls_dir)
        for img in originals:
            shutil.copy2(img, out_cls / img.name)
            counts[cls] += 1
        need = target - len(originals)
        if need < 0:
            raise RuntimeError(f"{split}/{cls}: {len(originals)} > nv target {target}")
        for j in range(need):
            src = originals[j % len(originals)]
            im = _as_rgb(Image.open(src))
            aug = _as_rgb(transforms[j % len(transforms)](im))
            out_name = f"{src.stem}_v2bal_{j:06d}.jpg"
            _write_jpg(out_cls / out_name, aug)
            counts[cls] += 1

    return dict(counts)


def write_meta(output: Path) -> None:
    (output / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(
        f"# Classification layout — augmentation v2 (balanced) on dark skin.\n"
        f"path: {output.resolve()}\n"
        f"train: train\n"
        f"val: val\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clear", action="store_true")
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
    transforms = _aug_transforms_v2()
    tr = process_split(source, output, "train", transforms)
    va = process_split(source, output, "val", transforms)
    write_meta(output)
    print(f"Source: {source}")
    print(f"Output: {output}")
    print("train counts:", tr)
    print("val counts:", va)


if __name__ == "__main__":
    main()
