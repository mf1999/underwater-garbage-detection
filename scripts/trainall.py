"""
Sequential training script for underwater garbage detection benchmarking.

Models:
  - YOLO26 Nano   (yolo26n.pt, 640x640)
  - YOLO26 Medium (yolo26m.pt, 640x640)
  - RF-DETR Nano  (RFDETRNano,  384x384)
  - RF-DETR Small (RFDETRSmall, 512x512)

Datasets:
  - SeaClear (YOLO format + COCO format)
  - TrashCan (YOLO format + COCO format)

Settings:
  - No augmentations (including albumentations pipeline, fully disabled)
  - Max 200 epochs
  - Early stopping: patience=10
  - Single GPU, batch=4, grad_accum=4 (effective=16 for RF-DETR)
"""

import torch
from pathlib import Path


from ultralytics import YOLO
from rfdetr import RFDETRNano, RFDETRSmall

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\matej\PycharmProjects\underwater-garbage-detection")

YOLO_DATASETS = {
    "seaclear": BASE / "datasets" / "yolo" / "seaclear" / "dataset.yaml",
    "trashcan": BASE / "datasets" / "yolo" / "trashcan" / "dataset.yaml",
}

COCO_DATASETS = {
    "seaclear": BASE / "datasets" / "coco" / "seaclear",
    "trashcan": BASE / "datasets" / "coco" / "trashcan",
}

RUNS_DIR = BASE / "runs"

# ── Shared settings ──────────────────────────────────────────────────────────
MAX_EPOCHS = 200
PATIENCE   = 10
BATCH      = 4
GRAD_ACCUM = 4    # RF-DETR only — effective batch = 4 * 4 = 16
DEVICE     = 0 if torch.cuda.is_available() else "cpu"

# ── YOLO26 augmentation overrides (all off) ──────────────────────────────────
NO_AUG = dict(
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.0, scale=0.0,
    shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.0,
    mosaic=0.0, mixup=0.0,
    copy_paste=0.0, erasing=0.0,
    auto_augment="",
    augmentations=[],  # replaces default albumentations pipeline with nothing
)


def train_yolo(model_name: str, dataset_name: str):
    tag = f"yolo26_{model_name}_{dataset_name}"
    print(f"\n{'='*60}")
    print(f"  Training: {tag}")
    print(f"{'='*60}\n")

    model = YOLO(f"yolo26{model_name[0]}.pt")  # yolo26n.pt or yolo26m.pt
    model.train(
        data=str(YOLO_DATASETS[dataset_name]),
        epochs=MAX_EPOCHS,
        imgsz=640,
        batch=BATCH,
        device=DEVICE,
        patience=PATIENCE,
        project=str(RUNS_DIR),
        name=tag,
        exist_ok=True,
        **NO_AUG,
    )
    print(f"\n✓ Done: {tag}\n")


def train_rfdetr(model_cls, model_name: str, resolution: int, dataset_name: str):
    tag = f"rfdetr_{model_name}_{dataset_name}"
    print(f"\n{'='*60}")
    print(f"  Training: {tag}")
    print(f"{'='*60}\n")

    output_dir = str(RUNS_DIR / tag)
    model = model_cls(resolution=resolution)
    model.train(
        dataset_dir=str(COCO_DATASETS[dataset_name]),
        epochs=MAX_EPOCHS,
        batch_size=BATCH,
        grad_accum_steps=GRAD_ACCUM,
        lr=1e-4,
        output_dir=output_dir,
        early_stopping=True,
        early_stopping_patience=PATIENCE,
        do_aug=False,
    )
    print(f"\n✓ Done: {tag}\n")


if __name__ == "__main__":
    print(f"Device: {'CUDA ' + str(DEVICE) if DEVICE != 'cpu' else 'CPU'}")
    print(f"Max epochs: {MAX_EPOCHS}, Early stopping patience: {PATIENCE}")

    for dataset in ["seaclear", "trashcan"]:
        # ── YOLO26 Nano ──────────────────────────────────────────────────────
        train_yolo("nano", dataset)

        # ── YOLO26 Medium ────────────────────────────────────────────────────
        train_yolo("medium", dataset)

        # ── RF-DETR Nano (384x384) ───────────────────────────────────────────
        train_rfdetr(RFDETRNano, "nano", 384, dataset)

        # ── RF-DETR Small (512x512) ──────────────────────────────────────────
        train_rfdetr(RFDETRSmall, "small", 512, dataset)

    print("\nAll training runs complete.")