#!/usr/bin/env python3
"""Build a full HAM10000 classify tree with the '3rd panel' look.

Stage 1 already ran on 3 nv smokes (Qwen-Image-Edit-2511). Those outputs
are used only as a *color target*: their mean CIELAB is the brown Qwen
produces. Running Qwen on all 10,015 images is not feasible on this Mac
(~55 min/image).

Stage 2 (this script) is the same math as qwen_keep_structure.sharp_qwen_color:
for every original pixel,

    out_LAB = orig_LAB + (mean(Qwen_LAB) - mean(orig_LAB))

with a single shared Qwen mean measured from the 3 smoke edits.
Every original pixel stays put (sharp dermoscopy). No blur, no mask.

    python scripts/build_ham10000_qwen_sharp.py
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
QWEN_SMOKE_IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")
QWEN_SMOKE_DIR = BIAS / "data" / "darkened" / "open_editors_smoke" / "qwen_image_edit_2511"


def qwen_target_mean(paths: list[Path]) -> np.ndarray:
    labs = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
        labs.append(lab.mean(axis=0))
    return np.mean(labs, axis=0).astype(np.float32)


def sharp_shift(orig_bgr: np.ndarray, target_mean: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_mean = lab.reshape(-1, 3).mean(axis=0)
    out = lab + (target_mean - src_mean)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 28
    canvas = Image.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img.convert("RGB"), (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), text, fill=(255, 255, 255), font=ImageFont.load_default())
    return canvas


def save_preview(original_bgr, edited_bgr, out_path: Path) -> None:
    rgb = lambda bgr: Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    panels = [_label(rgb(original_bgr), "original"), _label(rgb(edited_bgr), "Qwen color, sharp orig")]
    w, h = panels[0].size
    canvas = Image.new("RGB", (w * 2, h), color="white")
    canvas.paste(panels[0], (0, 0))
    canvas.paste(panels[1].resize((w, h)), (w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def write_meta(output: Path, target_mean: np.ndarray) -> None:
    (output / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(
        "# HAM10000 → YOLO classification (Qwen-mean CIELAB shift, original pixels).\n"
        "# Stage 1: Qwen-Image-Edit-2511 on 3 nv smokes, used only as a LAB color target.\n"
        f"# Qwen target mean LAB (OpenCV): L={target_mean[0]:.3f} a={target_mean[1]:.3f} b={target_mean[2]:.3f}\n"
        "# Stage 2: out = orig_LAB + (qwen_mean - orig_mean). No blur, no generative rewrite.\n"
        f"path: {output.resolve().as_posix()}\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=ROOT / "HAM10000_classify")
    p.add_argument("--output-dir", type=Path, default=ROOT / "HAM10000_classify_qwen_sharp_dark")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("qwen-sharp-dark")
    args = parse_args()

    qwen_paths = [QWEN_SMOKE_DIR / f"{i}.png" for i in QWEN_SMOKE_IDS]
    target = qwen_target_mean(qwen_paths)
    log.info("Qwen color target LAB mean = %s  (from %s)", target, [p.name for p in qwen_paths])

    inputs = sorted(
        p
        for p in args.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.parts[-3] in ("train", "val")
    )
    if not inputs:
        log.error("No train/val images under %s", args.input_dir)
        return 2
    log.info("Found %d images under %s", len(inputs), args.input_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_meta(args.output_dir, target)
    manifest = args.output_dir / "manifest.csv"
    new_manifest = not manifest.exists()
    mf = manifest.open("a", newline="")
    writer = csv.writer(mf)
    if new_manifest:
        writer.writerow(
            [
                "input_path",
                "output_path",
                "split",
                "cls",
                "qwen_target_L",
                "qwen_target_a",
                "qwen_target_b",
                "orig_L",
                "orig_a",
                "orig_b",
                "status",
            ]
        )

    previewed = set()
    n_done = n_skip = n_err = 0
    t0 = time.time()
    for i, src in enumerate(inputs, 1):
        rel = src.relative_to(args.input_dir)
        dst = (args.output_dir / rel).with_suffix(".jpg")
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue
        try:
            orig = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if orig is None:
                raise RuntimeError(f"could not read {src}")
            orig_mean = cv2.cvtColor(orig, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3).mean(axis=0)
            out = sharp_shift(orig, target)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            split = rel.parts[0]
            cls = rel.parts[1] if len(rel.parts) > 2 else ""
            writer.writerow(
                [
                    str(src),
                    str(dst),
                    split,
                    cls,
                    f"{target[0]:.4f}",
                    f"{target[1]:.4f}",
                    f"{target[2]:.4f}",
                    f"{orig_mean[0]:.4f}",
                    f"{orig_mean[1]:.4f}",
                    f"{orig_mean[2]:.4f}",
                    "ok",
                ]
            )
            if cls and cls not in previewed and split == "val":
                save_preview(orig, out, args.output_dir / "_previews" / cls / src.name)
                previewed.add(cls)
            n_done += 1
            if i % 500 == 0 or i == len(inputs):
                mf.flush()
                rate = n_done / max(time.time() - t0, 1e-6)
                log.info("[%d/%d] done=%d skip=%d err=%d  %.1f img/s", i, len(inputs), n_done, n_skip, n_err, rate)
        except Exception as exc:  # noqa: BLE001
            n_err += 1
            log.exception("Failed %s: %s", src, exc)
            writer.writerow([str(src), str(dst), "", "", "", "", "", "", "", "", f"error:{exc}"[:300]])
            mf.flush()

    mf.close()
    log.info("Finished. done=%d skip=%d err=%d  out=%s", n_done, n_skip, n_err, args.output_dir)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
