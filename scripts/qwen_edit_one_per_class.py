#!/usr/bin/env python3
"""Generate the three missing class examples (df, mel, vasc) with the same
FST-VI Qwen recipe, then write a 7-class orig vs Qwen sheet."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import qwen_edit_21_and_compare as q21  # noqa: E402

ONE = [
    ("akiec", "ISIC_0024450", "fstref"),
    ("bcc", "ISIC_0024345", "fstref"),
    ("bkl", "ISIC_0024338", "fstref"),
    ("df", "ISIC_0025154", "fstref"),
    ("mel", "ISIC_0024333", "fstref"),
    ("nv", "ISIC_0024314", "smoke"),
    ("vasc", "ISIC_0024662", "fstref"),
]
SMOKE = q21.BIAS / "data" / "darkened" / "open_editors_smoke" / "qwen_image_edit_2511"
SHEET = (
    q21.BIAS
    / "docs"
    / "figures"
    / "qwen_real_edits_11"
    / "one_per_class_orig_vs_qwen.jpg"
)
log = logging.getLogger("qwen-one-per-class")


def qwen_file(cls: str, image_id: str, kind: str) -> Path:
    if kind == "smoke":
        return SMOKE / f"{image_id}.png"
    return q21.qwen_dst(cls, image_id)


def compose() -> Path:
    rows = []
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
    W = 440
    for cls, image_id, kind in ONE:
        src = q21.orig_path(cls, image_id)
        qp = qwen_file(cls, image_id, kind)
        if not qp.is_file():
            log.warning("missing Qwen %s %s", cls, image_id)
            continue
        orig = Image.open(src).convert("RGB")
        qwen = Image.open(qp).convert("RGB").resize(orig.size, Image.Resampling.LANCZOS)
        h = int(W * orig.height / orig.width)
        orig_r = orig.resize((W, h))
        qwen_r = qwen.resize((W, h))
        bar = 30
        row = Image.new("RGB", (W * 2 + 8, h + bar), (20, 20, 20))
        row.paste(orig_r, (0, bar))
        row.paste(qwen_r, (W + 8, bar))
        draw = ImageDraw.Draw(row)
        draw.text((8, 7), f"{cls} {image_id}  original", fill="white", font=font)
        tag = "Qwen + FST VI ref" if kind == "fstref" else "Qwen text-only smoke"
        draw.text((W + 16, 7), tag, fill="white", font=font)
        rows.append(row)
    if not rows:
        raise SystemExit("no rows")
    w = max(r.width for r in rows)
    canvas = Image.new("RGB", (w, sum(r.height for r in rows) + 6 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height + 6
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(SHEET, quality=90)
    log.info("sheet %s  rows=%d", SHEET, len(rows))
    return SHEET


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    missing = []
    for cls, image_id, kind in ONE:
        if kind == "smoke":
            continue
        dst = q21.qwen_dst(cls, image_id)
        if not dst.is_file():
            missing.append((cls, image_id))
    compose()
    if not missing:
        return 0
    log.info("generating %d missing: %s", len(missing), missing)
    model = q21.load_qwen(len(missing))
    try:
        for cls, image_id in missing:
            src = q21.orig_path(cls, image_id)
            dst = q21.qwen_dst(cls, image_id)
            log.info("generating %s %s", cls, image_id)
            q21.generate_one(model, src, dst)
            q21.write_compare_one(cls, image_id)
            compose()
            log.info("ok %s %s", cls, image_id)
    finally:
        del model
    compose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
