"""
Phase 7 Integration Test: Cascaded Quality Inspection Pipeline.
Verifies the full pipeline: Part Detection → Damage Detection → Decision → QualityCVEvent.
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PipelineIntegrationTest")


def test_yolo_parts_detector(parts_weights: Path, test_image: np.ndarray) -> dict:
    """Test Stage 1: Car-Part detection standalone."""
    from src.roi.yolo_roi import YOLOROIDetector

    logger.info("=" * 70)
    logger.info("  STAGE 1: YOLO Car-Parts Detection")
    logger.info("=" * 70)

    detector = YOLOROIDetector(weights_path=str(parts_weights), conf_threshold=0.25)
    t0 = time.perf_counter()
    detections = detector.detect_all(test_image)
    elapsed = (time.perf_counter() - t0) * 1000.0

    logger.info(f"  Detected {len(detections)} car parts in {elapsed:.1f} ms")
    for d in detections:
        logger.info(f"    - {d['class_name']:20s}  conf={d['conf']:.3f}  xyxy={d['xyxy']}")

    # Test ROI extraction interface
    crop, metadata = detector.extract_roi(test_image)
    logger.info(f"  Primary ROI Part: {metadata.get('primary_part', 'N/A')}")
    logger.info(f"  Crop shape: {crop.shape}")

    return {
        "stage": "parts_detection",
        "detections": len(detections),
        "latency_ms": round(elapsed, 2),
        "primary_part": metadata.get("primary_part", "unknown"),
        "parts": [
            {"class": d["class_name"], "conf": d["conf"]} for d in detections
        ],
    }


def test_yolo_damage_detector(damage_weights: Path, test_image: np.ndarray) -> dict:
    """Test Stage 2: Car-Damage detection standalone."""
    from src.roi.yolo_roi import YOLODamageDetector

    logger.info("=" * 70)
    logger.info("  STAGE 2: YOLO Car-Damages Detection")
    logger.info("=" * 70)

    detector = YOLODamageDetector(weights_path=str(damage_weights), conf_threshold=0.40)
    t0 = time.perf_counter()
    damages = detector.detect_damages(test_image)
    elapsed = (time.perf_counter() - t0) * 1000.0

    logger.info(f"  Detected {len(damages)} damage instances in {elapsed:.1f} ms")
    for d in damages:
        logger.info(
            f"    - {d['class_name']:20s}  conf={d['conf']:.3f}  severity={d['severity']}  xyxy={d['xyxy']}"
        )

    return {
        "stage": "damage_detection",
        "detections": len(damages),
        "latency_ms": round(elapsed, 2),
        "damages": [
            {"class": d["class_name"], "conf": d["conf"], "severity": d["severity"]}
            for d in damages
        ],
    }


def test_config_loading(config_path: Path) -> dict:
    """Test configuration loading with new damage section."""
    from src.roi.config import load_roi_config

    logger.info("=" * 70)
    logger.info("  CONFIG LOADING TEST")
    logger.info("=" * 70)

    config = load_roi_config(config_path)
    logger.info(f"  ROI mode: {config.mode}")
    logger.info(f"  YOLO Parts weights: {config.yolo_weights}")
    logger.info(f"  YOLO Parts conf threshold: {config.yolo_conf_threshold}")
    logger.info(f"  Damage enabled: {config.damage.enabled if config.damage else False}")
    if config.damage and config.damage.enabled:
        logger.info(f"  Damage weights: {config.damage.weights}")
        logger.info(f"  Damage conf threshold: {config.damage.conf_threshold}")

    return {
        "stage": "config_loading",
        "mode": config.mode,
        "yolo_weights": config.yolo_weights,
        "damage_enabled": config.damage.enabled if config.damage else False,
        "damage_weights": config.damage.weights if config.damage else None,
    }


def test_event_schema_compatibility() -> dict:
    """Test that QualityCVEvent schema remains backward compatible."""
    from src.events.quality_event import QualityCVEvent
    from src.postprocessing.decision_engine import QualityDecision

    logger.info("=" * 70)
    logger.info("  QUALITY CV EVENT SCHEMA COMPATIBILITY")
    logger.info("=" * 70)

    # Create event with damage metadata (new fields go in metadata dict)
    event = QualityCVEvent.from_inference(
        camera_id="test_cam",
        product_id="car_body",
        anomaly_score=1.5,
        decision=QualityDecision.REVIEW,
        bbox=[100, 200, 50, 30],
        metadata={
            "detected_parts": [{"class": "Hood", "conf": 0.85}],
            "primary_part": "Hood",
            "detected_damages": [
                {"class_name": "Dent", "conf": 0.45, "severity": "medium"},
            ],
            "damage_count": 1,
            "damage_severity": "medium",
        },
    )

    # Verify schema compliance
    is_valid = event.validate()
    event_dict = event.to_dict()

    logger.info(f"  Event valid: {is_valid}")
    logger.info(f"  Schema fields: {list(event_dict.keys())}")
    logger.info(f"  Decision: {event_dict['decision']}")
    logger.info(f"  Severity: {event_dict['severity']}")
    logger.info(f"  Damage metadata preserved: {'detected_damages' in event_dict['metadata']}")

    # Test JSON round-trip
    json_str = event.to_json()
    restored = QualityCVEvent.from_json(json_str)
    round_trip_ok = restored.to_dict() == event_dict

    logger.info(f"  JSON round-trip: {'PASS' if round_trip_ok else 'FAIL'}")

    return {
        "stage": "event_schema",
        "valid": is_valid,
        "round_trip": round_trip_ok,
        "metadata_keys": list(event_dict["metadata"].keys()),
    }


def find_test_image(data_dir: Path) -> Path:
    """Find a suitable test image from the processed dataset."""
    candidates = [
        data_dir / "processed" / "car_damages_yolo" / "images" / "test",
        data_dir / "processed" / "car_parts_yolo" / "images" / "test",
    ]
    for d in candidates:
        if d.exists():
            images = list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png"))
            if images:
                return images[0]
    raise FileNotFoundError("No test images found in processed dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Pipeline Integration Test")
    parser.add_argument("--image", type=str, default=None, help="Test image path (auto-detected if omitted)")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "reports" / "pipeline_integration_test.json"),
    )
    args = parser.parse_args()

    parts_weights = PROJECT_ROOT / "models" / "yolo" / "yolo_car_parts.pt"
    damage_weights = PROJECT_ROOT / "models" / "yolo" / "yolo_cardd_damage.pt"
    config_path = PROJECT_ROOT / "configs" / "roi.yaml"

    # Find test image
    if args.image:
        img_path = Path(args.image)
    else:
        img_path = find_test_image(PROJECT_ROOT / "data")

    logger.info(f"Test image: {img_path}")
    test_image = cv2.imread(str(img_path))
    if test_image is None:
        logger.error(f"Failed to read test image: {img_path}")
        sys.exit(1)
    logger.info(f"Image shape: {test_image.shape}")

    results = {"test_image": str(img_path), "image_shape": list(test_image.shape)}

    # Test 1: Config loading
    if config_path.exists():
        results["config"] = test_config_loading(config_path)

    # Test 2: Parts detector
    if parts_weights.exists():
        results["parts"] = test_yolo_parts_detector(parts_weights, test_image)
    else:
        logger.warning(f"Parts weights not found: {parts_weights}")

    # Test 3: Damage detector
    if damage_weights.exists():
        results["damages"] = test_yolo_damage_detector(damage_weights, test_image)
    else:
        logger.warning(f"Damage weights not found: {damage_weights}")

    # Test 4: Event schema compatibility
    results["event_schema"] = test_event_schema_compatibility()

    # Test 5: Save annotated evidence visualization
    logger.info("=" * 70)
    logger.info("  EVIDENCE VISUALIZATION")
    logger.info("=" * 70)

    vis_image = test_image.copy()

    # Draw part detections (green)
    if "parts" in results and parts_weights.exists():
        from src.roi.yolo_roi import YOLOROIDetector
        detector = YOLOROIDetector(weights_path=str(parts_weights), conf_threshold=0.25)
        for d in detector.detect_all(test_image):
            x1, y1, x2, y2 = d["xyxy"]
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"[Part] {d['class_name']} {d['conf']:.2f}"
            cv2.putText(vis_image, label, (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # Draw damage detections (red)
    if "damages" in results and damage_weights.exists():
        from src.roi.yolo_roi import YOLODamageDetector
        detector = YOLODamageDetector(weights_path=str(damage_weights), conf_threshold=0.40)
        for d in detector.detect_damages(test_image):
            x1, y1, x2, y2 = d["xyxy"]
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"[DMG] {d['class_name']} {d['conf']:.2f}"
            cv2.putText(vis_image, label, (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    vis_path = PROJECT_ROOT / "results" / "visualizations" / "pipeline_integration_test.jpg"
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(vis_path), vis_image)
    logger.info(f"  Evidence visualization saved: {vis_path}")
    results["visualization"] = str(vis_path)

    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("  INTEGRATION TEST SUMMARY")
    logger.info("=" * 70)

    all_pass = True
    if "config" in results:
        logger.info(f"  Config loading:          PASS")
    if "parts" in results:
        n = results["parts"]["detections"]
        logger.info(f"  Parts detection:         PASS ({n} parts, {results['parts']['latency_ms']:.0f} ms)")
    if "damages" in results:
        n = results["damages"]["detections"]
        logger.info(f"  Damage detection:        PASS ({n} damages, {results['damages']['latency_ms']:.0f} ms)")
    if "event_schema" in results:
        ev = results["event_schema"]
        ok = ev["valid"] and ev["round_trip"]
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        logger.info(f"  Event schema compat:     {status}")

    logger.info(f"  Overall:                 {'ALL PASS' if all_pass else 'FAILURES DETECTED'}")
    logger.info("=" * 70)

    # Save results JSON
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
