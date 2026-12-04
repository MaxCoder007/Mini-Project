"""
Automotive Visual Quality Inspection (Damage Defect Detection & Localization).
Runs inference using the fine-tuned damage defect model and generates quality verdict.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roi.yolo_roi import YOLODamageDetector
from src.events.quality_event import QualityCVEvent
from src.postprocessing.decision_engine import QualityDecision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("QualityInspectionCLI")


def inspect_quality(image_path: str | Path, damage_weights: str | Path, conf_threshold: float = 0.40, output_path: str | Path = None):
    img_path = Path(image_path)
    if not img_path.exists():
        logger.error(f"Image not found: {img_path}")
        sys.exit(1)

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None:
        logger.error(f"Failed to decode image: {img_path}")
        sys.exit(1)

    h, w = image_bgr.shape[:2]
    logger.info(f"Loaded image: {img_path.name} ({w}x{h})")

    # Initialize Quality Damage Detector
    detector = YOLODamageDetector(weights_path=damage_weights, conf_threshold=conf_threshold)

    t0 = time.perf_counter()
    damages = detector.detect_damages(image_bgr)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Determine Quality Decision
    high_count = sum(1 for d in damages if d.get("severity") == "high")
    med_count = sum(1 for d in damages if d.get("severity") == "medium")

    if high_count > 0 or med_count >= 2:
        decision = QualityDecision.FAIL
        severity = "high"
    elif med_count == 1:
        decision = QualityDecision.REVIEW
        severity = "medium"
    else:
        decision = QualityDecision.PASS
        severity = "low"

    # Primary defect bounding box (if any)
    primary_bbox = damages[0]["bbox_xywh"] if damages else []

    # Create Quality CV Event
    event = QualityCVEvent.from_inference(
        camera_id="cam_inspection",
        product_id=img_path.stem,
        anomaly_score=float(len(damages)),
        decision=decision,
        bbox=primary_bbox,
        metadata={
            "detected_damages": damages,
            "damage_count": len(damages),
            "damage_types": list({d["class_name"] for d in damages}),
            "damage_severity": severity,
            "latency_ms": round(latency_ms, 2),
            "image_resolution": [w, h],
        },
    )
    event.severity = severity

    # Save visualization overlay
    vis = image_bgr.copy()
    color_map = {
        "high": (0, 0, 255),     # Red
        "medium": (0, 165, 255),  # Orange
        "low": (0, 255, 255),     # Yellow
    }

    for dmg in damages:
        x1, y1, x2, y2 = dmg["xyxy"]
        col = color_map.get(dmg.get("severity", "low"), (0, 0, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        label = f"{dmg['class_name']} {dmg['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(vis, label, (x1 + 2, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    if output_path is None:
        output_path = PROJECT_ROOT / "results" / "visualizations" / f"{img_path.stem}_quality_inspection.jpg"

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), vis)
    event.evidence_path = str(out_p)

    report_path = out_p.with_suffix(".json")
    report = {
        "image": str(img_path.resolve()),
        "model": str(Path(damage_weights).resolve()),
        "confidence_threshold": conf_threshold,
        "image_size": 640,
        "device": detector.device,
        "decision": decision.value,
        "severity": severity,
        "detection_count": len(damages),
        "inference_latency_ms": round(latency_ms, 2),
        "detections": [
            {
                "class_name": damage["class_name"],
                "confidence": damage["conf"],
                "bbox_xyxy": list(damage["xyxy"]),
                "severity": damage["severity"],
            }
            for damage in damages
        ],
        "visualization": str(out_p.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print summary
    print("\n" + "=" * 65)
    print("           AUTOMOTIVE QUALITY INSPECTION REPORT")
    print("=" * 65)
    print(f"Target Image:      {img_path.name}")
    print(f"Resolution:        {w} x {h}")
    print(f"Quality Verdict:   {decision.value}")
    print(f"Severity:          {severity.upper()}")
    print(f"Defects Detected:  {len(damages)}")
    print(f"Inference Latency: {latency_ms:.1f} ms ({1000.0/max(latency_ms, 0.01):.1f} FPS)")
    print("-" * 65)
    if damages:
        print("Detected Defects:")
        for idx, d in enumerate(damages, 1):
            print(f"  [{idx}] {d['class_name']:<15} | Conf: {d['conf']:.2f} | Severity: {d['severity']} | Box: {d['xyxy']}")
    else:
        print("No defects detected. Surface nominal.")
    print("-" * 65)
    print(f"Evidence Image:    {out_p}")
    print(f"Detection Report:  {report_path}")
    print("=" * 65 + "\n")

    return event


def main():
    parser = argparse.ArgumentParser(description="Run automotive quality inspection for damages and defects.")
    parser.add_argument("--image", type=str, required=True, help="Input image path to inspect")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "models" / "yolo" / "yolo_cardd_damage.pt"),
        help="Path to trained YOLO damage weights",
    )
    parser.add_argument("--conf", type=float, default=0.40, help="Confidence threshold (default: 0.40, tuned for damage recall/precision balance)")
    parser.add_argument("--output", type=str, default=None, help="Output visualization path")
    args = parser.parse_args()

    inspect_quality(args.image, args.weights, args.conf, args.output)


if __name__ == "__main__":
    main()
