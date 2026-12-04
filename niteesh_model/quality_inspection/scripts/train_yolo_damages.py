"""
Train / Fine-tune YOLOv8 on the configured car damage dataset.
Supports RTX 3050 4GB GPU acceleration, CPU fallback, checkpointing, and validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolo" / "yolo_cardd_damage.pt"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = PROJECT_ROOT.parent / "yolov8n.pt"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = Path("yolov8n.pt")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TrainYOLODamages")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on car damage defects")
    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "yolo_cardd_damages.yaml"),
        help="Path to car damages dataset YAML",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
        help="Pretrained YOLO backbone (yolov8n.pt recommended for RTX 3050 4GB VRAM)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (8 fits within 4GB VRAM)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image resolution",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Compute device ('0' for GPU, 'cpu' for CPU fallback)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "models" / "yolo"),
        help="Destination directory for model weights",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="train_damages",
        help="Ultralytics run name; use a new name when fine-tuning an existing checkpoint",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="yolo_cardd_damage.pt",
        help="Checkpoint filename to write inside --output-dir",
    )

    args = parser.parse_args()
    data_yaml = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_yaml.exists():
        logger.error(f"Dataset YAML not found: {data_yaml}")
        sys.exit(1)

    import yaml

    with open(data_yaml, "r", encoding="utf-8") as f:
        dataset_config = yaml.safe_load(f) or {}
    dataset_root = Path(dataset_config.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()
    for split in ("train", "val"):
        split_path = Path(dataset_config[split])
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.exists():
            logger.error("Dataset %s split not found: %s", split, split_path)
            sys.exit(1)
    class_names = dataset_config.get("names", {})

    logger.info("=" * 70)
    logger.info("   YOLOv8 FINE-TUNING: CAR DAMAGE DEFECTS (%s CLASSES)", len(class_names))
    logger.info("=" * 70)
    logger.info(f"Dataset Config:      {data_yaml}")
    logger.info(f"Pretrained Model:    {args.model}")
    logger.info(f"Epochs:              {args.epochs}")
    logger.info(f"Batch Size:          {args.batch}")
    logger.info(f"Image Resolution:    {args.imgsz}")
    logger.info(f"Compute Device:      {args.device}")
    logger.info(f"Output Checkpoints:  {output_dir}")
    logger.info("-" * 70)

    # 1. Initialize Model
    model = YOLO(args.model)

    # 2. Train Model
    t0 = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=0,  # Safe on Windows
        project=str(PROJECT_ROOT / "results" / "runs" / "car_damages"),
        name=args.run_name,
        exist_ok=True,
        verbose=True,
        save=True,
        plots=True,
    )
    train_time = time.time() - t0

    # 3. Save Production Checkpoint
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    last_pt = Path(results.save_dir) / "weights" / "last.pt"
    target_best = output_dir / args.output_name

    if best_pt.exists():
        shutil.copy2(best_pt, target_best)
        logger.info(f"Saved optimal checkpoint: {target_best}")
    elif last_pt.exists():
        shutil.copy2(last_pt, target_best)
        logger.info(f"Saved last checkpoint: {target_best}")

    # 4. Log Training Metrics
    metrics_summary = {
        "model_name": Path(args.output_name).stem,
        "backbone": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "image_size": args.imgsz,
        "device": args.device,
        "training_time_seconds": round(train_time, 2),
        "save_dir": str(results.save_dir),
        "target_checkpoint": str(target_best),
        "dataset_yaml": str(data_yaml.resolve()),
        "class_names": class_names,
    }

    metrics_log_path = PROJECT_ROOT / "results" / "metrics" / f"{Path(args.output_name).stem}_training.json"
    metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    logger.info(f"Training summary saved to: {metrics_log_path}")
    print("\n[SUCCESS] YOLO Car Damages fine-tuning completed.")


if __name__ == "__main__":
    main()
