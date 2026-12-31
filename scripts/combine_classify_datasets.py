#!/usr/bin/env python3
"""Combine two YOLO classification folder layouts into one dataset.

Copies images from --light and --dark into --output, preserving train/val
and per-class subfolders. Dark images are renamed with a `_dark` suffix
before the extension to avoid collisions (e.g. ISIC_0024306.jpg →
ISIC_0024306_dark.jpg). Light images keep their original filenames.

Example
-------
    python scripts/combine_classify_datasets.py \\
        --light /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify \\
        --dark  /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_dark \\
        --output /Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify_combined
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--light", type=Path, required=True, help="Original / light-skin classify root")
    p.add_argument("--dark", type=Path, required=True, help="Dark-skin classify root")
    p.add_argument("--output", type=Path, required=True, help="Combined output root")
    p.add_argument("--dark-suffix", default="_dark", help="Suffix inserted before extension for dark copies")
    p.add_argument("--clear", action="store_true", help="Remove existing train/val under --output first")
    p.add_argument(
        "--hardlink",
        action="store_true",
        help="Hardlink images instead of copying (same filesystem; falls back to copy2).",
    )
    return p.parse_args()


def place_image(src: Path, dst: Path, *, hardlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def list_images(cls_dir: Path) -> list[Path]:
    return sorted(
        p for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def copy_split(
    source: Path,
    output: Path,
    split: str,
    *,
    dark_suffix: str | None,
    hardlink: bool = False,
) -> dict[str, int]:
    counts: dict[str, int] = {c: 0 for c in CLASS_NAMES}
    split_in = source / split
    if not split_in.is_dir():
        return counts

    for cls in CLASS_NAMES:
        cls_dir = split_in / cls
        if not cls_dir.is_dir():
            continue
        out_cls = output / split / cls
        out_cls.mkdir(parents=True, exist_ok=True)
        for img in list_images(cls_dir):
            if dark_suffix is None:
                dst_name = img.name
            else:
                dst_name = f"{img.stem}{dark_suffix}{img.suffix.lower()}"
            place_image(img, out_cls / dst_name, hardlink=hardlink)
            counts[cls] += 1
    return counts


def write_meta(output: Path, light: Path, dark: Path) -> None:
    (output / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(
        f"# Combined light + dark HAM10000 classify layout. See combine_classify_datasets.py\n"
        f"path: {output.resolve()}\n"
        f"train: train\n"
        f"val: val\n"
        f"# light source: {light.resolve()}\n"
        f"# dark source:  {dark.resolve()}\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    light = args.light.resolve()
    dark = args.dark.resolve()
    output = args.output.resolve()

    if args.clear and output.exists():
        for split in ("train", "val"):
            d = output / split
            if d.is_dir():
                shutil.rmtree(d)

    tr_light = copy_split(light, output, "train", dark_suffix=None, hardlink=args.hardlink)
    va_light = copy_split(light, output, "val", dark_suffix=None, hardlink=args.hardlink)
    tr_dark = copy_split(dark, output, "train", dark_suffix=args.dark_suffix, hardlink=args.hardlink)
    va_dark = copy_split(dark, output, "val", dark_suffix=args.dark_suffix, hardlink=args.hardlink)
    write_meta(output, light, dark)

    def total(d: dict[str, int]) -> int:
        return sum(d.values())

    print(f"Light source: {light}")
    print(f"Dark source:  {dark}")
    print(f"Output:       {output}")
    print(f"train: light={total(tr_light)}  dark={total(tr_dark)}  combined={total(tr_light)+total(tr_dark)}")
    print(f"val:   light={total(va_light)}  dark={total(va_dark)}  combined={total(va_light)+total(va_dark)}")
    print(f"Total images: {total(tr_light)+total(tr_dark)+total(va_light)+total(va_dark)}")


if __name__ == "__main__":
    main()
