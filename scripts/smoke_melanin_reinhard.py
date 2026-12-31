#!/usr/bin/env python3
"""Smoke whole-image darkening that also recolors the lesion.

Methods (all keep HAM10000 geometry; none are real dark-skin dermoscopy):

  1. Melanin optical-density add — extra eumelanin absorption in log-RGB.
  2. Melanin/hemoglobin FastICA — scale the melanin-like independent component.
  3. Reinhard transfer — match LAB mean/std to real Fitzpatrick17k photos
     (Pipsquek IMG10 + IMG12, the darkest nv examples).

Example
-------
    python scripts/smoke_melanin_reinhard.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import FastICA

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
IDS = ("ISIC_0024314", "ISIC_0024347", "ISIC_0024354")
INPUT_DIR = ROOT / "HAM10000_classify" / "val" / "nv"
PAPER_LAB = ROOT / "HAM10000_classify_dark" / "val" / "nv"
PIPS = ROOT / "data" / "Pipsquek" / "LESIONS"
OUT = BIAS / "data" / "darkened" / "melanin_reinhard_smoke"

# Relative eumelanin extinction at ~650/550/450 nm (R, G, B).
# Higher in blue so added pigment goes brown, not grey.
MELANIN_OD = np.array([0.50, 0.82, 1.22], dtype=np.float32)
MELANIN_AMOUNT = 1.05

# Darkest real Pipsquek nv photos (clinical, not dermoscopy — still real melanin).
REINHARD_REFS = (PIPS / "IMG10.jpg", PIPS / "IMG12.jpg")


def _label(img: Image.Image, text: str) -> Image.Image:
    w, h = img.size
    bar = 28
    canvas = Image.new("RGB", (w, h + bar), color=(20, 20, 20))
    canvas.paste(img.convert("RGB"), (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), text, fill=(255, 255, 255), font=ImageFont.load_default())
    return canvas


def save_row(panels: list[tuple[Image.Image, str]], out_path: Path) -> None:
    labeled = [_label(im, name) for im, name in panels]
    w, h = labeled[0].size
    canvas = Image.new("RGB", (w * len(labeled), h), color="white")
    for i, panel in enumerate(labeled):
        canvas.paste(panel.resize((w, h)), (i * w, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def bgr_to_rgb(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def melanin_od_add(bgr: np.ndarray, amount: float = MELANIN_AMOUNT) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = np.clip(rgb, 1e-4, 1.0)
    od = -np.log(rgb)
    od = od + amount * MELANIN_OD[None, None, :]
    out = np.clip(np.exp(-od), 0.0, 1.0)
    return cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def melanin_ica(bgr: np.ndarray, scale: float = 1.85) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = np.clip(rgb, 1e-4, 1.0)
    h, w = rgb.shape[:2]
    od = -np.log(rgb).reshape(-1, 3)
    ica = FastICA(n_components=2, random_state=0, max_iter=800, whiten="unit-variance")
    sources = ica.fit_transform(od)
    mix = ica.mixing_  # (3, 2)
    # Melanin absorbs more in B than R.
    blue_over_red = np.abs(mix[2]) / (np.abs(mix[0]) + 1e-6)
    m_idx = int(np.argmax(blue_over_red))
    # Flip so *increasing* the source darkens (positive correlation with OD).
    od_mean = od.mean(axis=1)
    if np.corrcoef(sources[:, m_idx], od_mean)[0, 1] < 0:
        sources[:, m_idx] *= -1
        mix[:, m_idx] *= -1
        ica.mixing_ = mix
    sources_scaled = sources.copy()
    sources_scaled[:, m_idx] *= scale
    rec = np.clip(np.exp(-ica.inverse_transform(sources_scaled).reshape(h, w, 3)), 0.0, 1.0)
    if rec.mean() > rgb.mean():
        sources_scaled = sources.copy()
        sources_scaled[:, m_idx] *= (2.0 - scale) if scale < 2 else 0.4
        rec = np.clip(np.exp(-ica.inverse_transform(sources_scaled).reshape(h, w, 3)), 0.0, 1.0)
    return cv2.cvtColor((rec * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def lab_stats(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean = lab.reshape(-1, 3).mean(axis=0)
    std = lab.reshape(-1, 3).std(axis=0)
    std = np.maximum(std, 1.0)
    return mean, std


def reinhard(src_bgr: np.ndarray, tgt_mean: np.ndarray, tgt_std: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean, std = lab_stats(src_bgr)
    lab = (lab - mean) * (tgt_std / std) + tgt_mean
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def pooled_target_stats(paths) -> tuple[np.ndarray, np.ndarray]:
    labs = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        labs.append(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3))
    stacked = np.concatenate(labs, axis=0)
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1.0)
    return mean, std


def main() -> None:
    tgt_mean, tgt_std = pooled_target_stats(REINHARD_REFS)
    print(f"Reinhard target from {[p.name for p in REINHARD_REFS]}  mean={tgt_mean} std={tgt_std}")

    for image_id in IDS:
        src = cv2.imread(str(INPUT_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
        paper = cv2.imread(str(PAPER_LAB / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
        if src is None or paper is None:
            raise FileNotFoundError(image_id)

        od = melanin_od_add(src)
        ica = melanin_ica(src)
        rh = reinhard(src, tgt_mean, tgt_std)
        od_rh = reinhard(od, tgt_mean, tgt_std)

        for name, img in (
            ("melanin_od", od),
            ("melanin_ica", ica),
            ("reinhard_f17k", rh),
            ("melanin_then_reinhard", od_rh),
        ):
            dst = OUT / name / f"{image_id}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        save_row(
            [
                (bgr_to_rgb(src), "original"),
                (bgr_to_rgb(paper), "LAB full (paper)"),
                (bgr_to_rgb(od), "melanin OD"),
                (bgr_to_rgb(ica), "melanin ICA"),
                (bgr_to_rgb(rh), "Reinhard F17k"),
                (bgr_to_rgb(od_rh), "melanin then Reinhard"),
            ],
            OUT / "_previews" / f"{image_id}.jpg",
        )
        print("wrote", image_id)

    print("out", OUT)


if __name__ == "__main__":
    main()
