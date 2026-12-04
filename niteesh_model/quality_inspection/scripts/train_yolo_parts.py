"""
Train / Fine-tune YOLOv8 Model on 21 Car Part Classes (Automotive Component ROI).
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TrainYOLOParts")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on Car Parts (21 Classes)")
    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "yolo_car_parts.yaml"),
        help="Path to car parts dataset YAML",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLO backbone (yolov8n.pt recommended for RTX 3050 4GB VRAM)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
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

    args = parser.parse_args()
    data_yaml = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_yaml.exists():
        logger.error(f"Dataset YAML not found: {data_yaml}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("   YOLOv8 FINE-TUNING: CAR PARTS (21 CLASSES)")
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
        project=str(PROJECT_ROOT / "results" / "runs" / "car_parts"),
        name="train_parts",
        exist_ok=True,
        verbose=True,
        save=True,
        plots=True,
    )
    train_time = time.time() - t0

    # 3. Save Production Checkpoint
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    last_pt = Path(results.save_dir) / "weights" / "last.pt"
    target_best = output_dir / "yolo_car_parts.pt"

    if best_pt.exists():
        shutil.copy2(best_pt, target_best)
        logger.info(f"Saved optimal checkpoint: {target_best}")
    elif last_pt.exists():
        shutil.copy2(last_pt, target_best)
        logger.info(f"Saved last checkpoint: {target_best}")

    # 4. Log Training Metrics
    metrics_summary = {
        "model_name": "yolo_car_parts",
        "backbone": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "image_size": args.imgsz,
        "device": args.device,
        "training_time_seconds": round(train_time, 2),
        "save_dir": str(results.save_dir),
        "target_checkpoint": str(target_best),
    }

    metrics_log_path = PROJECT_ROOT / "results" / "metrics" / "yolo_car_parts_training.json"
    metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    logger.info(f"Training summary saved to: {metrics_log_path}")
    print("\n[SUCCESS] YOLO Car Parts fine-tuning completed.")


if __name__ == "__main__":
    main()
