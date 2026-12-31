#!/usr/bin/env python3
"""Train YOLOv8 → YOLO11 → YOLO26 classify on HAM10000_classify_qwen_sharp_dark.

Data: ../HAM10000_classify_qwen_sharp_dark/  (10,015 images, sharp Qwen-mean LAB shift)

Outputs under Skin_Cancer_Bias/:
  training_runs_yolov8_qwen_sharp_dark/ham10000_classify_qwen_sharp_dark_y8/
  training_runs_yolo11_qwen_sharp_dark/ham10000_classify_qwen_sharp_dark_y11/
  training_runs_yolo26_qwen_sharp_dark/ham10000_classify_qwen_sharp_dark_y26/
  trained_results/<run_name>/  (best/last, results, confusion matrices)

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    caffeinate -dims python scripts/train_qwen_sharp_dark_v8_v11_v26.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_BIAS_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BIAS_ROOT.parent
_YOLO_V8 = _REPO_ROOT / "scripts" / "yolo_v8"
if str(_YOLO_V8) not in sys.path:
    sys.path.insert(0, str(_YOLO_V8))

from common_classify import build_parser, train_classify  # noqa: E402

DEFAULT_DATA_YAML = _REPO_ROOT / "HAM10000_classify_qwen_sharp_dark" / "data.yaml"
DEFAULT_RUN_STEM = "ham10000_classify_qwen_sharp_dark"


def build_stages(stem: str) -> tuple[dict, ...]:
    short = stem.removeprefix("ham10000_classify_")
    return (
        {
            "run_name": f"{stem}_y8",
            "model": _REPO_ROOT / "yolov8n-cls.pt",
            "fallback": "yolov8n-cls.pt",
            "train_root": _BIAS_ROOT / f"training_runs_yolov8_{short}",
        },
        {
            "run_name": f"{stem}_y11",
            "model": _REPO_ROOT / "yolo11n-cls.pt",
            "fallback": "yolo11n-cls.pt",
            "train_root": _BIAS_ROOT / f"training_runs_yolo11_{short}",
        },
        {
            "run_name": f"{stem}_y26",
            "model": _REPO_ROOT / "yolo26n-cls.pt",
            "fallback": "yolo26n-cls.pt",
            "train_root": _BIAS_ROOT / f"training_runs_yolo26_{short}",
        },
    )


def main() -> None:
    parser = build_parser(__doc__ or "Train YOLOv8/11/26 on Qwen-sharp dark HAM10000")
    parser.add_argument(
        "--name-suffix",
        default="",
        help="Appended to each run_name (e.g. _mps) so CPU checkpoints are kept.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help="Path to classify data.yaml (dataset root is its parent).",
    )
    parser.add_argument(
        "--run-stem",
        default=DEFAULT_RUN_STEM,
        help="Run-name prefix, e.g. ham10000_classify_qwen_sharp_combined.",
    )
    parser.set_defaults(save_period=0, batch=32)
    args = parser.parse_args()
    data_yaml = args.data.expanduser().resolve()

    if not data_yaml.is_file():
        sys.exit(f"Missing dataset config: {data_yaml}")

    # --resume applies only to the first unfinished stage.
    resume_once = bool(args.resume or args.resume_from)

    for i, stage in enumerate(build_stages(args.run_stem), 1):
        run_name = stage["run_name"] + (args.name_suffix or "")
        model = stage["model"]
        args.model = str(model) if model.is_file() else stage["fallback"]
        args.train_root = stage["train_root"]
        archive = _BIAS_ROOT / "trained_results" / run_name
        last_pt = stage["train_root"] / run_name / "weights" / "last.pt"
        best_pt = archive / "best.pt"

        if best_pt.is_file() and not resume_once:
            print(f"[{i}/3] skip {run_name}: already has {best_pt}", flush=True)
            continue

        if resume_once:
            resume_once = False
        else:
            args.resume = False
            args.resume_from = None

        print(f"[{i}/3] {run_name}", flush=True)
        print(f"  model:      {args.model}", flush=True)
        print(f"  dataset:    {data_yaml.parent}", flush=True)
        print(f"  train root: {args.train_root}", flush=True)
        print(f"  archive:    {archive}", flush=True)
        if last_pt.is_file() and args.resume:
            print(f"  resume:     {last_pt}", flush=True)
        train_classify(data_yaml, run_name, args, archive_dir=archive)

    print("All three trainings finished.", flush=True)


if __name__ == "__main__":
    main()
