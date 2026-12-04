"""
tests/test_detector.py
-----------------------
Unit tests for the YOLO FireSmokeDetector class and inference result contract.
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection.fire_smoke_detector import FireSmokeDetector


class TestFireSmokeDetector(unittest.TestCase):
    """Test suite for the FireSmokeDetector pipeline."""

    def setUp(self):
        self.detector = FireSmokeDetector(
            model_path=str(PROJECT_ROOT / "models" / "best.pt"),
            confidence_threshold=0.25,
            frame_window=5,
            required_detections=3,
        )

    def test_initial_detector_state(self):
        """Verifies detector initializes with expected defaults."""
        self.assertEqual(self.detector.confidence_threshold, 0.25)
        self.assertEqual(self.detector.image_size, 640)
        self.assertEqual(self.detector.temporal_filter.frame_window, 5)
        self.assertEqual(self.detector.temporal_filter.required_detections, 3)

    def test_missing_model_error_handling(self):
        """Verifies graceful handling when model path does not exist."""
        bad_detector = FireSmokeDetector(model_path="non_existent_model.pt")
        success = bad_detector.load_model()
        self.assertFalse(success)
        self.assertEqual(bad_detector.status, "MODEL ERROR")
        self.assertIsNotNone(bad_detector.last_error)
        self.assertTrue(
            "not found" in bad_detector.last_error.lower()
            or "ultralytics" in bad_detector.last_error.lower()
        )

    def test_detect_structure_without_crash_when_unloaded(self):
        """Verifies that detect() returns valid structured dictionary even if model is not loaded."""
        bad_detector = FireSmokeDetector(model_path="missing.pt")
        result = bad_detector.detect(None)

        self.assertIsInstance(result, dict)
        self.assertIn("status", result)
        self.assertIn("fire_detected", result)
        self.assertIn("smoke_detected", result)
        self.assertIn("confidence", result)
        self.assertIn("fire_confidence", result)
        self.assertIn("smoke_confidence", result)
        self.assertIn("object_count", result)
        self.assertIn("detections", result)
        self.assertIn("timestamp", result)
        self.assertEqual(result["status"], "MODEL ERROR")
        self.assertEqual(result["object_count"], 0)

    def test_temporal_filter_integration(self):
        """Verifies the detector's internal temporal stats reflect sliding window."""
        stats = self.detector.temporal_filter.get_stats()
        self.assertEqual(stats["window_size"], 5)
        self.assertEqual(stats["required_detections"], 3)

    def test_load_model_and_detect_blank_frame(self):
        """Verifies weights load cleanly and blank BGR frame yields NORMAL and no platform event."""
        import numpy as np

        self.assertTrue(self.detector.load_model())
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.detector.detect(blank)
        self.assertEqual(result["status"], "NORMAL")
        self.assertIsNone(self.detector.to_platform_event(result, camera_id="cam_01"))

    def test_to_platform_event_mapping(self):
        """Verifies confirmed fire/smoke result maps to unified platform event schema."""
        sample_result = {
            "status": "FIRE DETECTED",
            "fire_confirmed": True,
            "smoke_confirmed": False,
            "confidence": 0.87,
            "fire_confidence": 0.87,
            "smoke_confidence": 0.0,
            "object_count": 1,
            "detections": [{"class": "fire", "confidence": 0.87, "bbox": [10, 20, 100, 120]}],
            "timestamp": "2026-12-04 22:10:00",
            "inference_time_ms": 15.2,
            "temporal_stats": {},
        }
        event = self.detector.to_platform_event(sample_result, camera_id="cam_02", evidence_path="evidence/e1.jpg")
        self.assertIsNotNone(event)
        self.assertEqual(event["role"], "safety")
        self.assertEqual(event["event_type"], "FIRE_DETECTED")
        self.assertEqual(event["severity"], "HIGH")
        self.assertEqual(event["camera_id"], "cam_02")
        self.assertEqual(event["bbox"], [10, 20, 100, 120])
        self.assertEqual(event["evidence_path"], "evidence/e1.jpg")


if __name__ == "__main__":
    unittest.main()
