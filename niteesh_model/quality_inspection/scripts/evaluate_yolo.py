"""
Industrial Model Evaluation CLI for YOLO Automotive Models.
Evaluates trained YOLO Car Parts and Car Damages checkpoints on independent test sets.
Reports Precision, Recall, F1, mAP@50, mAP@50-95, per-class metrics, latency, FPS, and memory.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("EvaluateYOLO")


def evaluate_model_on_test(
    model_path: Path,
    data_yaml: Path,
    model_name: str,
    imgsz: int = 320,
    device: str = "cpu",
    conf: float = 0.001,
) -> dict:
    logger.info("=" * 75)
    logger.info(f"  EVALUATING MODEL ON INDEPENDENT TEST SET: [{model_name.upper()}]")
    logger.info("=" * 75)
    logger.info(f"Model Checkpoint:  {model_path}")
    logger.info(f"Dataset YAML:      {data_yaml}")
    logger.info(f"Image Resolution:  {imgsz}")
    logger.info(f"Compute Device:    {device}")
    logger.info("-" * 75)

    model = YOLO(str(model_path))

    # Profile memory before evaluation
    process = psutil.Process()
    ram_before = process.memory_info().rss / (1024 * 1024)

    # Measure inference benchmark over test set
    t0 = time.perf_counter()
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        conf=conf,
        workers=0,
        project=str(PROJECT_ROOT / "results" / "runs" / "eval"),
        name=model_name,
        exist_ok=True,
        verbose=True,
        save=True,
        plots=True,
    )
    total_time = time.perf_counter() - t0

    # Memory after
    ram_after = process.memory_info().rss / (1024 * 1024)
    vram_mb = 0.0
    if torch.cuda.is_available() and device != "cpu":
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    # Extract overall metrics
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = float(2 * precision * recall / (precision + recall + 1e-8))

    # Latency and FPS
    speed_dict = metrics.speed  # {'preprocess': ms, 'inference': ms, 'loss': ms, 'postprocess': ms}
    mean_latency_ms = float(speed_dict.get("preprocess", 0) + speed_dict.get("inference", 0) + speed_dict.get("postprocess", 0))
    fps = float(1000.0 / max(mean_latency_ms, 1e-3))

    # Per-class metrics
    class_names = metrics.names
    per_class_results = []
    for cls_idx in range(len(class_names)):
        cls_name = class_names[cls_idx]
        p_cls = float(metrics.box.p[cls_idx]) if cls_idx < len(metrics.box.p) else 0.0
        r_cls = float(metrics.box.r[cls_idx]) if cls_idx < len(metrics.box.r) else 0.0
        f1_cls = float(2 * p_cls * r_cls / (p_cls + r_cls + 1e-8))
        map50_cls = float(metrics.box.ap50[cls_idx]) if cls_idx < len(metrics.box.ap50) else 0.0
        map_cls = float(metrics.box.ap[cls_idx]) if cls_idx < len(metrics.box.ap) else 0.0

        per_class_results.append({
            "class_id": cls_idx,
            "class_name": cls_name,
            "precision": round(p_cls, 4),
            "recall": round(r_cls, 4),
            "f1_score": round(f1_cls, 4),
            "map50": round(map50_cls, 4),
            "map50_95": round(map_cls, 4),
        })

    report = {
        "model_name": model_name,
        "checkpoint": str(model_path),
        "split": "test",
        "confidence_threshold": conf,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        },
        "performance": {
            "preprocess_latency_ms": round(float(speed_dict.get("preprocess", 0)), 2),
            "inference_latency_ms": round(float(speed_dict.get("inference", 0)), 2),
            "postprocess_latency_ms": round(float(speed_dict.get("postprocess", 0)), 2),
            "total_latency_ms": round(mean_latency_ms, 2),
            "fps": round(fps, 1),
            "ram_usage_mb": round(ram_after, 2),
            "vram_usage_mb": round(vram_mb, 2),
            "device": device,
        },
        "per_class": per_class_results,
        "save_dir": str(metrics.save_dir),
    }

    print("\n" + "-" * 75)
    print(f"OVERALL TEST RESULTS: {model_name.upper()}")
    print("-" * 75)
    print(f"  * Precision:       {precision:.4f}")
    print(f"  * Recall:          {recall:.4f}")
    print(f"  * F1-Score:        {f1:.4f}")
    print(f"  * mAP@50:          {map50:.4f}")
    print(f"  * mAP@50-95:       {map50_95:.4f}")
    print(f"  * Mean Latency:    {mean_latency_ms:.1f} ms  ({fps:.1f} FPS)")
    print(f"  * RAM Usage:       {ram_after:.1f} MB  (VRAM: {vram_mb:.1f} MB)")
    print("-" * 75)
    print("PER-CLASS BREAKDOWN (Top / Key Classes):")
    for item in sorted(per_class_results, key=lambda x: x["map50"], reverse=True)[:10]:
        print(f"  - {item['class_name']:20s}: P={item['precision']:.3f}, R={item['recall']:.3f}, F1={item['f1_score']:.3f}, mAP50={item['map50']:.3f}")
    print("=" * 75)

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO Models on Test Sets")
    parser.add_argument(
        "--target",
        type=str,
        default="all",
        choices=["parts", "damages", "all"],
        help="Which model to evaluate",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Image resolution",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Device",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Minimum detection confidence for the evaluation operating point",
    )

    args = parser.parse_args()
    results_all = {}

    if args.target in ["parts", "all"]:
        parts_ckpt = PROJECT_ROOT / "models" / "yolo" / "yolo_car_parts.pt"
        parts_yaml = PROJECT_ROOT / "configs" / "yolo_car_parts.yaml"
        if parts_ckpt.exists() and parts_yaml.exists():
            rep = evaluate_model_on_test(parts_ckpt, parts_yaml, "yolo_car_parts", args.imgsz, args.device, args.conf)
            results_all["yolo_car_parts"] = rep
        else:
            logger.warning(f"Parts model or config not found: {parts_ckpt}")

    if args.target in ["damages", "all"]:
        damages_ckpt = PROJECT_ROOT / "models" / "yolo" / "yolo_cardd_damage.pt"
        damages_yaml = PROJECT_ROOT / "configs" / "yolo_cardd_damages.yaml"
        if damages_ckpt.exists() and damages_yaml.exists():
            rep = evaluate_model_on_test(damages_ckpt, damages_yaml, "yolo_car_damages", args.imgsz, args.device, args.conf)
            results_all["yolo_car_damages"] = rep
        else:
            logger.warning(f"Damages model or config not found: {damages_ckpt}")

    # Save structured audit JSON
    out_json = PROJECT_ROOT / "results" / "metrics" / "yolo_test_evaluation.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_all, f, indent=2)
    logger.info(f"Evaluation audit written to: {out_json}")


if __name__ == "__main__":
    main()
