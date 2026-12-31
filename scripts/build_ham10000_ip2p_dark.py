#!/usr/bin/env python3
"""Build HAM10000_classify_ip2p_dark/ with open-source InstructPix2Pix.

Wraps recolor_skin_instructpix2pix.py so the full paired dark split uses:
  * LAB-darkened images as the model input (tone already Fitzpatrick VI)
  * InstructPix2Pix (timbrooks/instruct-pix2pix) for realistic melanin texture
  * optional lesion paste-back from the LAB image

Resume-safe: existing output files are skipped unless you pass --overwrite
through to the inner script.

Examples
--------
    # Smoke: 7 val images (one per class) + side-by-side previews
    python scripts/build_ham10000_ip2p_dark.py --smoke

    # Full 10,015-image classify tree (many hours on Apple MPS)
    python scripts/build_ham10000_ip2p_dark.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BIAS_ROOT = _HERE.parent
_PROJECT = _BIAS_ROOT.parent
_INNER = _HERE / "recolor_skin_instructpix2pix.py"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--input-dir",
        type=Path,
        default=_PROJECT / "HAM10000_classify",
    )
    p.add_argument(
        "--lab-dir",
        type=Path,
        default=_PROJECT / "HAM10000_classify_dark",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT / "HAM10000_classify_ip2p_dark",
    )
    p.add_argument("--smoke", action="store_true", help="One val image per class + previews")
    p.add_argument("--fitzpatrick", default="VI", choices=("IV", "V", "VI"))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Extra flags forwarded to recolor_skin_instructpix2pix.py")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cmd = [
        sys.executable,
        str(_INNER),
        "--input-dir",
        str(args.input_dir / "val" if args.smoke else args.input_dir),
        "--lab-dir",
        str(args.lab_dir / "val" if args.smoke else args.lab_dir),
        "--output-dir",
        str(_BIAS_ROOT / "data/darkened/ip2p_open_smoke" if args.smoke else args.output_dir),
        "--recursive",
        "--model-input",
        "lab",
        "--preserve-lesion",
        "--fitzpatrick",
        args.fitzpatrick,
        "--write-meta",
    ]
    if args.smoke:
        cmd += ["--one-per-class", "--save-preview"]
    if args.overwrite:
        cmd.append("--overwrite")
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd.extend(extra)
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
