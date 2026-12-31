#!/usr/bin/env python3
"""Panel: 16 Pipsqueak photos + true labels + 27-model predictions.

Light-only, Combined LAB, and Combined Qwen-sharp (3 x 3 x 3).

    python scripts/plot_pipsquek_prediction_panel.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
LESIONS = ROOT / "data" / "Pipsquek" / "LESIONS"
INFER_FILES = [
    ROOT / "data" / "Pipsquek" / "results" / "pipsquek_inference.csv",
    ROOT / "data" / "Pipsquek" / "results" / "pipsquek_qwen_inference.csv",
]
OUT = BIAS / "docs" / "figures" / "pipsquek_predictions"

ARCHS = ["YOLOv8", "YOLO11", "YOLOv26"]
AUGS = ["No aug", "Aug v1", "Aug v2"]
REGIMES = ["Light-only HAM10000", "Combined LAB", "Combined Qwen-sharp"]
ARCH_SHORT = {"YOLOv8": "YOLOv8", "YOLO11": "YOLO11", "YOLOv26": "YOLOv26"}
AUG_SHORT = {"No aug": "none", "Aug v1": "v1", "Aug v2": "v2"}
REGIME_SHORT = {
    "Light-only HAM10000": "Light",
    "Combined LAB": "LAB",
    "Combined Qwen-sharp": "Qwen",
}
REGIME_ALIASES = {
    "Combined light+dark": "Combined LAB",
    "Combined LAB": "Combined LAB",
    "Light-only HAM10000": "Light-only HAM10000",
    "Combined Qwen-sharp": "Combined Qwen-sharp",
}

IMG = 168
CELL_W = 70
CELL_H = 36
LAB_W = 54
GAP = 8
OK = (34, 122, 74)
BAD = (185, 48, 48)
MEL = (176, 96, 16)
NV = (32, 92, 148)
BG = (248, 248, 246)
INK = (28, 28, 28)
MUTED = (90, 90, 90)
WHITE = (255, 255, 255)
HEADER = (36, 36, 36)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "Helvetica.ttc"
    path = Path("/System/Library/Fonts") / name
    try:
        return ImageFont.truetype(str(path), size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default()


def load_rows() -> dict[str, dict]:
    by: dict[str, dict] = {}
    for path in INFER_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                regime = REGIME_ALIASES.get(r["training_regime"], r["training_regime"])
                rec = by.setdefault(
                    r["filename"],
                    {
                        "filename": r["filename"],
                        "true": r["true_class"],
                        "source": r["source_dataset"],
                        "preds": {},
                    },
                )
                key = (r["architecture"], r["augmentation"], regime)
                rec["preds"][key] = {
                    "pred": r["pred_class"],
                    "conf": float(r["confidence"]),
                    "ok": r["correct"] in ("True", "true", "1"),
                }
    return dict(sorted(by.items(), key=lambda kv: int("".join(c for c in kv[0] if c.isdigit()))))


def thumb(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return ImageOps.fit(im, (IMG, IMG), Image.Resampling.LANCZOS)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def centered(draw: ImageDraw.ImageDraw, xy, wh, text: str, fnt, fill) -> None:
    x, y = xy
    w, h = wh
    tw, th = text_size(draw, text, fnt)
    draw.text((x + (w - tw) / 2, y + (h - th) / 2 - 1), text, fill=fill, font=fnt)


def main() -> None:
    data = load_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    f_title = font(22, True)
    f_sub = font(13)
    f_head = font(12, True)
    f_small = font(11)
    f_tiny = font(10)
    f_cell = font(12, True)
    f_conf = font(10)

    n_cols = len(ARCHS) * len(AUGS)
    grid_w = LAB_W + n_cols * CELL_W
    left_w = IMG + 16
    content_w = left_w + GAP + grid_w
    margin = 20
    title_h = 72
    head_h = 44
    row_h = IMG + 44
    sep_h = 18
    n_mel = sum(1 for v in data.values() if v["true"] == "mel")
    height = (
        margin
        + title_h
        + head_h
        + len(data) * row_h
        + 2 * sep_h
        + margin
        + 28
    )
    width = margin * 2 + content_w

    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)

    title = "Pipsqueak Fitzpatrick V–VI  ·  true labels and 27 HAM10000 classifiers"
    draw.text((margin, 14), title, fill=INK, font=f_title)
    draw.text(
        (margin, 42),
        "Green = prediction matches true class (mel or nv).  Red = wrong.  "
        "Light = original HAM10000.  LAB = combined light+dark.  Qwen = combined Qwen-sharp.  n=16, descriptive only.",
        fill=MUTED,
        font=f_sub,
    )

    y0 = margin + title_h
    gx = margin + left_w + GAP
    # architecture headers
    for ai, arch in enumerate(ARCHS):
        x = gx + LAB_W + ai * 3 * CELL_W
        draw.rectangle([x, y0, x + 3 * CELL_W - 1, y0 + 20], fill=HEADER)
        centered(draw, (x, y0), (3 * CELL_W, 20), ARCH_SHORT[arch], f_head, WHITE)
        for aj, aug in enumerate(AUGS):
            cx = x + aj * CELL_W
            centered(draw, (cx, y0 + 20), (CELL_W, 22), AUG_SHORT[aug], f_small, INK)

    y = y0 + head_h
    drew_sep = False
    draw.rectangle([margin, y, width - margin, y + sep_h - 4], fill=(230, 230, 226))
    draw.text((margin + 6, y + 1), "Melanoma  (IMG1–9)", fill=MEL, font=f_small)
    y += sep_h
    for fn, rec in data.items():
        if rec["true"] == "nv" and not drew_sep:
            draw.rectangle([margin, y, width - margin, y + sep_h - 4], fill=(230, 230, 226))
            draw.text((margin + 6, y + 1), "Nevus  (IMG10–16)", fill=NV, font=f_small)
            y += sep_h
            drew_sep = True

        photo = thumb(LESIONS / fn)
        canvas.paste(photo, (margin, y))
        true = rec["true"]
        n_ok = sum(1 for p in rec["preds"].values() if p["ok"])
        n_tot = len(rec["preds"])
        badge = "TRUE  melanoma" if true == "mel" else "TRUE  nevus"
        badge_c = MEL if true == "mel" else NV
        draw.rectangle([margin, y + IMG, margin + IMG, y + IMG + 22], fill=badge_c)
        centered(draw, (margin, y + IMG), (IMG, 22), badge, f_small, WHITE)
        draw.text(
            (margin, y + IMG + 24),
            f"{fn}   {n_ok}/{n_tot} models correct   {rec['source']}",
            fill=MUTED,
            font=f_tiny,
        )

        for ri, regime in enumerate(REGIMES):
            ry = y + 28 + ri * CELL_H
            lx = gx
            draw.rectangle([lx, ry, lx + LAB_W - 2, ry + CELL_H - 2], fill=(220, 220, 216))
            centered(draw, (lx, ry), (LAB_W - 2, CELL_H - 2), REGIME_SHORT[regime], f_tiny, INK)
            for ai, arch in enumerate(ARCHS):
                for aj, aug in enumerate(AUGS):
                    cell = rec["preds"].get((arch, aug, regime))
                    cx = gx + LAB_W + (ai * 3 + aj) * CELL_W
                    if cell is None:
                        fill = (200, 200, 200)
                        pred, conf, ok = "—", "", False
                    else:
                        fill = OK if cell["ok"] else BAD
                        pred, conf, ok = cell["pred"], f"{cell['conf']:.2f}", cell["ok"]
                    draw.rectangle([cx + 1, ry, cx + CELL_W - 2, ry + CELL_H - 2], fill=fill)
                    centered(
                        draw,
                        (cx, ry + 1),
                        (CELL_W, 18),
                        pred,
                        f_cell,
                        WHITE,
                    )
                    if conf:
                        centered(
                            draw,
                            (cx, ry + 16),
                            (CELL_W, 16),
                            conf,
                            f_conf,
                            (240, 240, 240),
                        )

        y += row_h

    draw.text(
        (margin, height - 24),
        "Source: pipsquek_inference.csv + pipsquek_qwen_inference.csv   "
        "Images: data/Pipsquek/LESIONS/",
        fill=MUTED,
        font=f_tiny,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "pipsquek_16_true_labels_27models.jpg"
    canvas.save(path, quality=92)
    print(f"Wrote {path}  {canvas.size[0]}x{canvas.size[1]}")

    # Compact 4×4: photo, true-label colour, majority in green/red.
    tile = 220
    cap = 52
    grid = Image.new("RGB", (4 * tile + 5 * GAP, 4 * (tile + cap) + 5 * GAP + 40), BG)
    gdraw = ImageDraw.Draw(grid)
    gdraw.text((GAP, 8), "Pipsqueak 16  ·  true label  ·  majority of 27 models", fill=INK, font=f_title)
    items = list(data.items())
    for i, (fn, rec) in enumerate(items):
        r, c = divmod(i, 4)
        x = GAP + c * (tile + GAP)
        y = 40 + GAP + r * (tile + cap + GAP)
        im = ImageOps.fit(Image.open(LESIONS / fn).convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
        grid.paste(im, (x, y))
        counts: dict[str, int] = defaultdict(int)
        for p in rec["preds"].values():
            counts[p["pred"]] += 1
        maj, n_maj = max(counts.items(), key=lambda kv: kv[1])
        n_ok = sum(1 for p in rec["preds"].values() if p["ok"])
        true = rec["true"]
        true_c = MEL if true == "mel" else NV
        maj_c = OK if maj == true else BAD
        true_s = "melanoma" if true == "mel" else "nevus"
        gdraw.rectangle([x, y + tile, x + tile, y + tile + 24], fill=true_c)
        gdraw.text((x + 6, y + tile + 5), f"{fn}   true {true_s}", fill=WHITE, font=f_small)
        gdraw.rectangle([x, y + tile + 24, x + tile, y + tile + cap], fill=maj_c)
        gdraw.text(
            (x + 6, y + tile + 30),
            f"majority {maj} ({n_maj}/{len(rec['preds'])})   {n_ok}/{len(rec['preds'])} correct",
            fill=WHITE,
            font=f_tiny,
        )
    overview = OUT / "pipsquek_16_overview_majority.jpg"
    grid.save(overview, quality=90)
    print(f"Wrote {overview}  {grid.size[0]}x{grid.size[1]}")

    # Landscape 4×4 with the 27-cell grid under each photo (Light / LAB / Qwen).
    cw, ch = 40, 22
    photo = 168
    lab_w = 36
    grid_w = lab_w + 9 * cw
    tile_w = max(photo, grid_w)
    tile_h = photo + 24 + 14 + 3 * ch
    pad = 12
    page_w = 4 * tile_w + 5 * pad
    page_h = 64 + 4 * (tile_h + pad) + pad
    page = Image.new("RGB", (page_w, page_h), BG)
    pd = ImageDraw.Draw(page)
    pd.text((pad, 8), "Pipsqueak Fitzpatrick V–VI  ·  each photo with true label and all 27 predictions", fill=INK, font=f_title)
    pd.text(
        (pad, 34),
        "Orange bar = true melanoma.  Blue bar = true nevus.  Green cell = correct.  Red cell = wrong.  "
        "Grid rows: Light, LAB, Qwen.  Grid columns per architecture: none, v1, v2.",
        fill=MUTED,
        font=f_sub,
    )

    for i, (fn, rec) in enumerate(items):
        r, c = divmod(i, 4)
        x0 = pad + c * (tile_w + pad)
        y0 = 58 + r * (tile_h + pad)
        im = ImageOps.fit(Image.open(LESIONS / fn).convert("RGB"), (photo, photo), Image.Resampling.LANCZOS)
        page.paste(im, (x0 + (tile_w - photo) // 2, y0))
        true = rec["true"]
        n_ok = sum(1 for p in rec["preds"].values() if p["ok"])
        true_c = MEL if true == "mel" else NV
        true_s = "melanoma" if true == "mel" else "nevus"
        by = y0 + photo
        pd.rectangle([x0, by, x0 + tile_w, by + 24], fill=true_c)
        pd.text((x0 + 6, by + 5), f"{fn}   TRUE {true_s}   {n_ok}/{len(rec['preds'])} correct", fill=WHITE, font=f_small)
        gy = by + 24
        for ai, arch in enumerate(ARCHS):
            centered(pd, (x0 + lab_w + ai * 3 * cw, gy), (3 * cw, 14), ARCH_SHORT[arch], f_tiny, INK)
        gy += 14
        for ri, regime in enumerate(REGIMES):
            centered(
                pd,
                (x0, gy + ri * ch),
                (lab_w, ch),
                REGIME_SHORT[regime],
                f_tiny,
                INK,
            )
            for ai, arch in enumerate(ARCHS):
                for aj, aug in enumerate(AUGS):
                    cell = rec["preds"].get((arch, aug, regime))
                    cx = x0 + lab_w + (ai * 3 + aj) * cw
                    cy = gy + ri * ch
                    fill = (200, 200, 200) if cell is None else (OK if cell["ok"] else BAD)
                    pred = "—" if cell is None else cell["pred"]
                    pd.rectangle([cx + 1, cy, cx + cw - 1, cy + ch - 1], fill=fill)
                    centered(pd, (cx, cy), (cw, ch), pred, f_tiny, WHITE)
    landscape = OUT / "pipsquek_16_panel_true_and_preds.jpg"
    page.save(landscape, quality=92)
    print(f"Wrote {landscape}  {page.size[0]}x{page.size[1]}")


if __name__ == "__main__":
    main()
