#!/usr/bin/env python3
"""Grad-CAM for 5 validation images × 18 HAM10000 classifiers.

Uses the last backbone block (layer index 8, C2f) before the Classify head.

Writes:
  results/gradcam/<image_stem>/<regime>_<arch>_<aug>.png
  results/gradcam/grids/<image_stem>_all_models.png  (5× grid per image)
  results/gradcam/index.csv

Example
-------
    cd Skin_Cancer_Bias
    source ../.venv/bin/activate
    python scripts/run_gradcam_18models.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SETTING_ORDER = ["No aug", "Aug v1", "Aug v2"]
ARCH_ORDER = ["YOLOv8", "YOLO11", "YOLOv26"]
TARGET_LAYER_IDX = 8  # last C2f before Classify

BASELINE_WEIGHTS = {
    ("YOLOv8", "No aug"): "yolov8_ham10000_best.pt",
    ("YOLOv8", "Aug v1"): "yolov8_aug_v1_best.pt",
    ("YOLOv8", "Aug v2"): "yolov8_aug_v2_best.pt",
    ("YOLO11", "No aug"): "yolov11_ham10000_best.pt",
    ("YOLO11", "Aug v1"): "yolov11_aug_v1_best.pt",
    ("YOLO11", "Aug v2"): "yolov11_aug_v2_best.pt",
    ("YOLOv26", "No aug"): "yolov26_ham10000_best.pt",
    ("YOLOv26", "Aug v1"): "yolov26_aug_v1_best.pt",
    ("YOLOv26", "Aug v2"): "yolov26_aug_v2_best.pt",
}

COMBINED_ARCHIVE = {
    ("YOLOv8", "No aug"): "ham10000_classify_combined",
    ("YOLOv8", "Aug v1"): "ham10000_classify_combined_aug_v1",
    ("YOLOv8", "Aug v2"): "ham10000_classify_combined_aug_v2",
    ("YOLO11", "No aug"): "ham10000_classify_combined_y11",
    ("YOLO11", "Aug v1"): "ham10000_classify_combined_aug_v1_y11",
    ("YOLO11", "Aug v2"): "ham10000_classify_combined_aug_v2_y11",
    ("YOLOv26", "No aug"): "ham10000_classify_combined_y26",
    ("YOLOv26", "Aug v1"): "ham10000_classify_combined_aug_v1_y26",
    ("YOLOv26", "Aug v2"): "ham10000_classify_combined_aug_v2_y26",
}

DEFAULT_SAMPLES = [
    ("mel", "ISIC_0027419.jpg"),
    ("bcc", "ISIC_0024335.jpg"),
    ("akiec", "ISIC_0024450.jpg"),
    ("nv", "ISIC_0029303.jpg"),
    ("bkl", "ISIC_0025030.jpg"),
]


def slug(s: str) -> str:
    return s.lower().replace(" ", "_").replace("+", "and")


def preprocess_bgr(img_bgr: np.ndarray, imgsz: int = 224) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = imgsz / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    pad[:nh, :nw] = resized
    x = pad.astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    return x


def forward_logits(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if isinstance(out, (tuple, list)):
        # Ultralytics Classify returns (probs, logits)
        logits = out[1] if len(out) > 1 else out[0]
    else:
        logits = out
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    return logits


def gradcam(model: torch.nn.Module, x: torch.Tensor, layer_idx: int, class_idx: int) -> np.ndarray:
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _gin, gout):
        gradients.append(gout[0])

    handle_f = model.model[layer_idx].register_forward_hook(fwd_hook)
    handle_b = model.model[layer_idx].register_full_backward_hook(bwd_hook)

    model.zero_grad(set_to_none=True)
    logits = forward_logits(model, x)
    score = logits[0, class_idx]
    score.backward()

    handle_f.remove()
    handle_b.remove()

    acts = activations[0][0]
    grads = gradients[0][0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0))
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (224, 224))
    return cam


def overlay(img_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    out = (alpha * heat + (1 - alpha) * rgb).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def annotate(img_bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    out = img_bgr.copy()
    y = 18
    for line in lines:
        cv2.putText(out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        y += 16
    return out


def model_specs(bias_root: Path, models_dir: Path, combined_dir: Path) -> list[dict]:
    specs = []
    for arch in ARCH_ORDER:
        for setting in SETTING_ORDER:
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Light-only",
                    "weights": str(models_dir / BASELINE_WEIGHTS[(arch, setting)]),
                    "tag": f"baseline_{slug(arch)}_{slug(setting)}",
                }
            )
            specs.append(
                {
                    "architecture": arch,
                    "augmentation": setting,
                    "training_regime": "Combined",
                    "weights": str(combined_dir / COMBINED_ARCHIVE[(arch, setting)] / "best.pt"),
                    "tag": f"combined_{slug(arch)}_{slug(setting)}",
                }
            )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val-light",
        type=Path,
        default=Path("/Users/deeskhitajoshi/SkinCancer_2026/HAM10000_classify/val"),
        help="Validation root (folder-per-class). Also used when --image is omitted.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Single image path (overrides DEFAULT_SAMPLES). Class inferred from parent folder name.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/gradcam"))
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    bias_root = Path(__file__).resolve().parent.parent
    models_dir = bias_root.parent / "models"
    combined_dir = bias_root / "trained_results"
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    samples = []
    if args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(args.image)
        true_cls = args.image.parent.name
        if true_cls not in CLASSES:
            raise ValueError(f"Could not infer class from parent folder: {args.image.parent}")
        samples.append((true_cls, args.image))
    else:
        for cls, fname in DEFAULT_SAMPLES:
            p = args.val_light / cls / fname
            if not p.is_file():
                alt = sorted((args.val_light / cls).glob("*.jpg"))[0]
                p = alt
            samples.append((cls, p))

    specs = model_specs(bias_root, models_dir, combined_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid_dir = args.out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    import matplotlib.pyplot as plt

    for true_cls, img_path in samples:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(img_path)
        stem = img_path.stem
        img_out_dir = args.out_dir / stem
        img_out_dir.mkdir(parents=True, exist_ok=True)

        # Save original reference
        cv2.imwrite(str(img_out_dir / "00_original.jpg"), cv2.resize(img_bgr, (224, 224)))

        grid_paths: list[Path] = []
        for spec in specs:
            yolo = YOLO(spec["weights"])
            net = yolo.model.to(device)
            net.train()
            for param in net.parameters():
                param.requires_grad_(True)
            x = preprocess_bgr(img_bgr, args.imgsz).to(device)

            with torch.enable_grad():
                logits = forward_logits(net, x)
                pred_idx = int(logits.argmax(dim=1).item())
            pred_cls = CLASSES[pred_idx]

            with torch.enable_grad():
                cam = gradcam(net, x, TARGET_LAYER_IDX, pred_idx)
            vis = overlay(img_bgr, cam)
            title = [
                f"{spec['architecture']} {spec['augmentation']}",
                f"{spec['training_regime']}",
                f"true:{true_cls} pred:{pred_cls}",
            ]
            vis = annotate(vis, title)
            out_path = img_out_dir / f"{spec['tag']}.png"
            cv2.imwrite(str(out_path), vis)
            grid_paths.append(out_path)
            rows.append(
                {
                    "image": str(img_path),
                    "true_class": true_cls,
                    "architecture": spec["architecture"],
                    "augmentation": spec["augmentation"],
                    "training_regime": spec["training_regime"],
                    "pred_class": pred_cls,
                    "correct": pred_cls == true_cls,
                    "output": str(out_path),
                }
            )
            print(f"Wrote {out_path}")

        # 6×6 grid (18 models + original)
        fig, axes = plt.subplots(3, 6, figsize=(18, 9))
        orig = cv2.cvtColor(cv2.imread(str(img_out_dir / "00_original.jpg")), cv2.COLOR_BGR2RGB)
        axes[0, 0].imshow(orig)
        axes[0, 0].set_title("Original", fontsize=7)
        axes[0, 0].axis("off")
        for ax, gp in zip(axes.flat[1:], grid_paths):
            im = cv2.cvtColor(cv2.imread(str(gp)), cv2.COLOR_BGR2RGB)
            ax.imshow(im)
            ax.set_title(gp.stem.replace("_", " "), fontsize=5)
            ax.axis("off")
        fig.suptitle(f"Grad-CAM — {stem} (true: {true_cls})", fontsize=12)
        fig.tight_layout()
        grid_path = grid_dir / f"{stem}_all_18_models.png"
        fig.savefig(grid_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {grid_path}")

    index = args.out_dir / "index.csv"
    with index.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {index}")


if __name__ == "__main__":
    main()
