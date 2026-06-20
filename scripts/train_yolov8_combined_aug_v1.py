#!/usr/bin/env python3
"""Train YOLOv8 classification on HAM10000_classify_combined_aug_v1 (light + dark, aug v1).

Data: ../HAM10000_classify_combined_aug_v1/
  train: 112,168 images  |  val: 28,042 images

Outputs (isolated under Skin_Cancer_Bias/):
  training_runs_yolov8_combined_aug_v1/ham10000_classify_combined_aug_v1/
    weights/best.pt, last.pt
    results.csv, results.png
    confusion_matrix.png, confusion_matrix_normalized.png
  trained_results/ham10000_classify_combined_aug_v1/
    mirror of best.pt, last.pt, results.csv, results.png, confusion matrices

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/train_yolov8_combined_aug_v1.py

    # keep Mac awake during long run (~15-20 hours on M1)
    caffeinate -dims python scripts/train_yolov8_combined_aug_v1.py

    # resume after interrupt
    python scripts/train_yolov8_combined_aug_v1.py --resume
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

RUN_NAME = "ham10000_classify_combined_aug_v1"
DATA_YAML = _REPO_ROOT / "HAM10000_classify_combined_aug_v1" / "data.yaml"
TRAIN_ROOT = _BIAS_ROOT / "training_runs_yolov8_combined_aug_v1"
ARCHIVE_DIR = _BIAS_ROOT / "trained_results" / RUN_NAME
DEFAULT_MODEL = _REPO_ROOT / "yolov8n-cls.pt"


def main() -> None:
    parser = build_parser(__doc__ or "Train YOLOv8 on combined aug v1 light+dark HAM10000")
    parser.set_defaults(train_root=TRAIN_ROOT, save_period=0)
    if DEFAULT_MODEL.is_file():
        parser.set_defaults(model=str(DEFAULT_MODEL))
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        sys.exit(f"Missing dataset config: {DATA_YAML}")

    print(f"Dataset:    {DATA_YAML.parent}")
    print(f"Train root: {TRAIN_ROOT}")
    print(f"Archive:    {ARCHIVE_DIR}")
    train_classify(
        DATA_YAML,
        RUN_NAME,
        args,
        archive_dir=ARCHIVE_DIR,
    )


if __name__ == "__main__":
    main()
