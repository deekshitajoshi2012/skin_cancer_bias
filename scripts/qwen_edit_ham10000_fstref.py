#!/usr/bin/env python3
"""Real Qwen-Image-Edit-2511 darkening for every HAM10000_classify image.

Image 1 = original lesion. Image 2 = Pipsqueak IMG10 (Fitzpatrick V–VI).
Same prompt and editor settings as qwen_edit_21_and_compare.py.

Resume-safe. Writes YOLO-classify tree:

    HAM10000_classify_qwen_fstref/{train,val}/<class>/*.jpg

Local mflux on M1 is ~55 min/image (~382 days for 10,015). Prefer DashScope:

    python scripts/recolor_skin_qwen.py \\
        --input-dir ../HAM10000_classify --output-dir ../HAM10000_classify_qwen_fstref \\
        --recursive --ref-image ../data/Pipsquek/LESIONS/IMG10.jpg --fitzpatrick VI

    /Users/deeskhitajoshi/.local/share/uv/tools/mflux/bin/python \\
        scripts/qwen_edit_ham10000_fstref.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
INPUT = ROOT / "HAM10000_classify"
OUT = ROOT / "HAM10000_classify_qwen_fstref"
REF = ROOT / "data" / "Pipsquek" / "LESIONS" / "IMG10.jpg"
SMOKE21 = BIAS / "data" / "darkened" / "qwen_edit_21_fstref" / "qwen_raw"

PROMPT = (
    "Image 1 is the original dermoscopy photograph. "
    "Image 2 is a real photograph of Fitzpatrick type VI dark-brown melanated skin. "
    "Change the surrounding skin in Image 1 to match the dark-brown skin tone and "
    "natural melanin texture of Image 2, not pink, not red, not purple. "
    "Keep the exact same lesion shape, pigment network, globules, hairs, "
    "camera framing, and lighting. "
    "Do not add a face, eye, eyelashes, portrait, person, text, or watermark. "
    "Photorealistic clinical dermoscopy photograph."
)
NEGATIVE = (
    "face, facial features, eye, eyes, iris, eyelashes, eyelid, lips, nose, "
    "mouth, person, portrait, selfie, fair skin, pale skin, cartoon, "
    "illustration, painting, text, watermark"
)
WIDTH, HEIGHT = 600, 450
log = logging.getLogger("qwen-fstref-10k")


def iter_jobs(split: str):
    splits = ("val", "train") if split == "all" else (split,)
    for sp in splits:
        root = INPUT / sp
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for src in sorted(cls_dir.glob("*.jpg")):
                rel = Path(sp) / cls_dir.name / src.name
                yield sp, cls_dir.name, src, OUT / rel


def attach_low_ram(model, cache_gb: float = 3.0) -> None:
    import mlx.core as mx
    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.common.vae.tiling_config import TilingConfig

    cache_bytes = int(cache_gb * (1000**3))
    if getattr(model, "tiling_config", None) is None:
        model.tiling_config = TilingConfig(vae_decode_tile_size=256)
    saver = MemorySaver(
        model=model,
        keep_transformer=True,
        cache_limit_bytes=cache_bytes,
        num_seeds=2,
    )
    model.callbacks.register(saver)
    mx.set_cache_limit(cache_bytes)
    mx.clear_cache()


def load_qwen():
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

    log.info("Loading Qwen-Image-Edit-2511 (4-bit)...")
    t0 = time.time()
    model = QwenImageEdit(
        quantize=4,
        model_path="Qwen/Qwen-Image-Edit-2511",
        model_config=ModelConfig.qwen_image_edit(),
    )
    attach_low_ram(model)
    log.info("Loaded in %.1fs", time.time() - t0)
    return model


def save_jpeg(src_img: Path | Image.Image, dst: Path, orig_size: tuple[int, int]) -> None:
    im = src_img if isinstance(src_img, Image.Image) else Image.open(src_img)
    im = im.convert("RGB").resize(orig_size, Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=95)


def try_reuse_smoke(cls: str, stem: str, dst: Path, orig_size: tuple[int, int]) -> bool:
    png = SMOKE21 / f"{cls}_{stem}.png"
    if png.is_file():
        save_jpeg(png, dst, orig_size)
        return True
    return False


def generate_one(model, src: Path, dst: Path, orig_size: tuple[int, int]) -> None:
    image = model.generate_image(
        seed=42,
        prompt=PROMPT,
        image_paths=[str(src), str(REF)],
        num_inference_steps=20,
        width=WIDTH,
        height=HEIGHT,
        guidance=2.5,
        negative_prompt=NEGATIVE,
    )
    tmp = dst.with_suffix(".png")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    image.save(path=tmp, overwrite=True)
    save_jpeg(tmp, dst, orig_size)
    tmp.unlink(missing_ok=True)


def write_dataset_files() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classes = INPUT / "classes.txt"
    if classes.is_file():
        shutil.copy2(classes, OUT / "classes.txt")
    (OUT / "data.yaml").write_text(
        "# HAM10000 → YOLO classification (real Qwen-Image-Edit-2511, orig + FST VI ref).\n"
        f"# Target: {REF}\n"
        f"path: {OUT}\n"
        "train: train\n"
        "val: val\n"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("all", "val", "train"), default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    write_dataset_files()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(OUT / "run.log"),
        ],
    )
    if not REF.is_file():
        log.error("Missing Fitzpatrick VI reference: %s", REF)
        return 2
    jobs = list(iter_jobs(args.split))
    if args.limit is not None:
        jobs = jobs[: args.limit]
    log.info(
        "%d images  split=%s  out=%s  ref=%s",
        len(jobs),
        args.split,
        OUT,
        REF,
    )
    log.info("prompt: %s", PROMPT)
    if args.dry_run:
        for _, _, src, dst in jobs[:12]:
            log.info("would %s -> %s", src, dst)
        return 0

    manifest = OUT / "manifest.csv"
    new = not manifest.exists()
    mf = manifest.open("a", newline="")
    w = csv.writer(mf)
    if new:
        w.writerow(["split", "class", "image_id", "elapsed_s", "status", "error"])

    n_skip = n_reuse = n_ok = n_err = 0
    pending = []
    for split, cls, src, dst in jobs:
        if dst.is_file() and not args.overwrite:
            n_skip += 1
            continue
        orig_size = Image.open(src).size
        if not args.overwrite and try_reuse_smoke(cls, src.stem, dst, orig_size):
            n_reuse += 1
            w.writerow([split, cls, src.stem, "0", "reuse_21", ""])
            continue
        pending.append((split, cls, src, dst, orig_size))
    mf.flush()
    log.info("skip=%d reuse_21=%d to_generate=%d", n_skip, n_reuse, len(pending))
    if not pending:
        mf.close()
        return 0

    model = load_qwen()
    try:
        for idx, (split, cls, src, dst, orig_size) in enumerate(pending, 1):
            t0 = time.time()
            try:
                log.info("[%d/%d] %s %s %s", idx, len(pending), split, cls, src.stem)
                generate_one(model, src, dst, orig_size)
                elapsed = time.time() - t0
                n_ok += 1
                w.writerow([split, cls, src.stem, f"{elapsed:.1f}", "ok", ""])
                log.info("ok %s %s  %.1fs", cls, src.stem, elapsed)
            except Exception as exc:  # noqa: BLE001
                n_err += 1
                elapsed = time.time() - t0
                w.writerow([split, cls, src.stem, f"{elapsed:.1f}", "error", str(exc)[:400]])
                log.exception("failed %s %s", cls, src.stem)
            mf.flush()
    finally:
        del model
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
        mf.close()
    log.info("finished ok=%d reuse=%d skip=%d err=%d", n_ok, n_reuse, n_skip, n_err)
    return 0 if n_err == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
