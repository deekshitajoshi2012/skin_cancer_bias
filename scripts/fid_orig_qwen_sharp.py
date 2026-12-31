#!/usr/bin/env python3
"""FID (pytorch-fid, Inception-v3 2048-d) original HAM10000 vs Qwen-sharp.

Walks train/val recursively (pytorch-fid's own glob is not recursive).

    .venv/bin/python3 scripts/fid_orig_qwen_sharp.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from pytorch_fid.fid_score import calculate_activation_statistics, calculate_frechet_distance
from pytorch_fid.inception import InceptionV3

ROOT = Path(__file__).resolve().parents[2]
BIAS = Path(__file__).resolve().parents[1]
ORIG = ROOT / "HAM10000_classify"
QWEN = ROOT / "HAM10000_classify_qwen_sharp_dark"
OUT = BIAS / "results" / "fid_orig_vs_qwen_sharp.json"
NPZ = BIAS / "results" / "fid_orig_vs_qwen_sharp_stats.npz"
EXTS = {".jpg", ".jpeg", ".png"}


def list_images(root: Path) -> list[str]:
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS and p.parts[-3] in ("train", "val")
    )
    return [str(p) for p in files]


def main() -> int:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    orig = list_images(ORIG)
    qwen = list_images(QWEN)
    orig_rel = [str(Path(p).relative_to(ORIG)) for p in orig]
    qwen_rel = [str(Path(p).relative_to(QWEN)) for p in qwen]
    if orig_rel != qwen_rel:
        missing = set(orig_rel) ^ set(qwen_rel)
        raise SystemExit(f"File lists differ: {len(orig)} orig, {len(qwen)} qwen, {len(missing)} unmatched")

    print(f"FID original vs Qwen-sharp  n={len(orig)}  device={device}", flush=True)
    dims = 2048
    batch_size = 32
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    t0 = time.time()
    print("Inception features: original...", flush=True)
    m1, s1 = calculate_activation_statistics(orig, model, batch_size, dims, device, num_workers=0)
    print("Inception features: Qwen-sharp...", flush=True)
    m2, s2 = calculate_activation_statistics(qwen, model, batch_size, dims, device, num_workers=0)
    fid = float(calculate_frechet_distance(m1, s1, m2, s2))
    elapsed = time.time() - t0

    payload = {
        "metric": "FID",
        "implementation": "pytorch-fid 0.3.0 (Inception-v3 pool3, 2048-d)",
        "path_a": str(ORIG),
        "path_b": str(QWEN),
        "n_images": len(orig),
        "fid": fid,
        "device": device,
        "batch_size": batch_size,
        "elapsed_sec": round(elapsed, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    np.savez(NPZ, mu_orig=m1, sigma_orig=s1, mu_qwen=m2, sigma_qwen=s2)
    print(f"FID = {fid:.4f}", flush=True)
    print(f"Wrote {OUT}  ({elapsed:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
