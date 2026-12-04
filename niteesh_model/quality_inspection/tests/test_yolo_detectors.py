"""
Unit tests for YOLO ROI Detector and YOLO Damage Detector.
Tests both standalone detection and the pipeline adapter interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roi.yolo_roi import YOLOROIDetector, YOLODamageDetector


# ---------------------------------------------------------------------------
# Helper: skip if weights not available
# ---------------------------------------------------------------------------
def _skip_if_no_weights(path: Path, label: str):
    if not path.exists():
        pytest.skip(f"{label} weights not found at {path}")


# ===========================================================================
# YOLOROIDetector Tests
# ===========================================================================
class TestYOLOROIDetector:
    """Tests for YOLOROIDetector (car-parts Stage 1)."""

    def test_init_missing_weights(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            detector = YOLOROIDetector(weights_path=tmp_path / "missing.pt")
            detector.detect_all(np.zeros((100, 100, 3), dtype=np.uint8))

    def test_class_names_loaded(self, parts_weights_path):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        detector = YOLOROIDetector(weights_path=str(parts_weights_path))
        names = detector.class_names
        assert isinstance(names, dict)
        assert len(names) == 21  # 21 car-part classes

    def test_detect_all_returns_list(self, parts_weights_path, dummy_bgr_image):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        detector = YOLOROIDetector(
            weights_path=str(parts_weights_path),
            conf_threshold=0.10,
        )
        detections = detector.detect_all(dummy_bgr_image)
        assert isinstance(detections, list)
        # Each detection should be a dict with required keys
        for d in detections:
            assert "class_id" in d
            assert "class_name" in d
            assert "conf" in d
            assert "xyxy" in d
            assert "bbox_xywh" in d
            assert len(d["xyxy"]) == 4
            assert len(d["bbox_xywh"]) == 4

    def test_detect_all_sorted_by_confidence(self, parts_weights_path, test_image_from_dataset):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        if test_image_from_dataset is None:
            pytest.skip("No test image available")
        img = cv2.imread(str(test_image_from_dataset))
        if img is None:
            pytest.skip("Could not read test image")

        detector = YOLOROIDetector(
            weights_path=str(parts_weights_path),
            conf_threshold=0.20,
        )
        detections = detector.detect_all(img)
        if len(detections) > 1:
            confs = [d["conf"] for d in detections]
            assert confs == sorted(confs, reverse=True), "Detections should be sorted by conf descending"

    def test_detect_box_returns_tuple(self, parts_weights_path, dummy_bgr_image):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        detector = YOLOROIDetector(weights_path=str(parts_weights_path))
        box = detector.detect_box(dummy_bgr_image)
        assert isinstance(box, tuple)
        assert len(box) == 4
        x1, y1, x2, y2 = box
        assert x2 > x1
        assert y2 > y1

    def test_extract_roi_returns_crop_and_metadata(self, parts_weights_path, dummy_bgr_image):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        detector = YOLOROIDetector(weights_path=str(parts_weights_path))
        crop, metadata = detector.extract_roi(dummy_bgr_image)
        assert isinstance(crop, np.ndarray)
        assert crop.ndim == 3
        assert isinstance(metadata, dict)
        assert "mode" in metadata
        assert metadata["mode"] in ("yolo", "yolo_fallback")
        assert "crop_box_xyxy" in metadata
        assert "detected_parts" in metadata

    def test_fallback_returns_full_frame(self, parts_weights_path, small_bgr_image):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        # With very high threshold, expect no detections → fallback
        detector = YOLOROIDetector(
            weights_path=str(parts_weights_path),
            conf_threshold=0.999,
        )
        box = detector.detect_box(small_bgr_image)
        h, w = small_bgr_image.shape[:2]
        assert box == (0, 0, w, h)

    def test_crop_backward_compat(self, parts_weights_path, dummy_bgr_image):
        _skip_if_no_weights(parts_weights_path, "car-parts")
        detector = YOLOROIDetector(weights_path=str(parts_weights_path))
        crop, xyxy = detector.crop(dummy_bgr_image)
        assert isinstance(crop, np.ndarray)
        assert len(xyxy) == 4


# ===========================================================================
# YOLODamageDetector Tests
# ===========================================================================
class TestYOLODamageDetector:
    """Tests for YOLODamageDetector (car-damages Stage 2)."""

    def test_init_missing_weights(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            detector = YOLODamageDetector(weights_path=tmp_path / "missing.pt")
            detector.detect_damages(np.zeros((100, 100, 3), dtype=np.uint8))

    def test_detect_damages_returns_list(self, damage_weights_path, dummy_bgr_image):
        _skip_if_no_weights(damage_weights_path, "car-damages")
        detector = YOLODamageDetector(
            weights_path=str(damage_weights_path),
            conf_threshold=0.10,
        )
        damages = detector.detect_damages(dummy_bgr_image)
        assert isinstance(damages, list)
        for d in damages:
            assert "class_id" in d
            assert "class_name" in d
            assert "conf" in d
            assert "severity" in d
            assert d["severity"] in ("low", "medium", "high")
            assert "xyxy" in d
            assert "bbox_xywh" in d

    def test_detect_on_real_image(self, damage_weights_path, test_image_from_dataset):
        _skip_if_no_weights(damage_weights_path, "car-damages")
        if test_image_from_dataset is None:
            pytest.skip("No test image available")
        img = cv2.imread(str(test_image_from_dataset))
        if img is None:
            pytest.skip("Could not read test image")

        detector = YOLODamageDetector(
            weights_path=str(damage_weights_path),
            conf_threshold=0.20,
        )
        damages = detector.detect_damages(img)
        assert isinstance(damages, list)
        # At least verify structure (may or may not detect damages on this image)
        if damages:
            confs = [d["conf"] for d in damages]
            assert confs == sorted(confs, reverse=True)

    def test_severity_classification(self, damage_weights_path, test_image_from_dataset):
        _skip_if_no_weights(damage_weights_path, "car-damages")
        if test_image_from_dataset is None:
            pytest.skip("No test image available")
        img = cv2.imread(str(test_image_from_dataset))
        if img is None:
            pytest.skip("Could not read test image")

        detector = YOLODamageDetector(
            weights_path=str(damage_weights_path),
            conf_threshold=0.10,
        )
        damages = detector.detect_damages(img)
        for d in damages:
            if d["class_name"] in ("Broken part", "Missing part") or d["conf"] > 0.60:
                assert d["severity"] == "high"
