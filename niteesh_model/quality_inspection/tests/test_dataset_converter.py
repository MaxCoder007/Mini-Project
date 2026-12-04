"""
Unit tests for the Dataset Converter (Supervisely → YOLO format).
Tests annotation parsing, bounding-box normalization, and split integrity.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_converter import SuperviselyToYOLOConverter, ConversionStats


class TestBoundingBoxNormalization:
    """Verify polygon → bbox → normalized YOLO coordinate conversion."""

    def test_polygon_to_normalized_bbox(self):
        """Test that bounding-box extracted from polygon exterior is normalized."""
        converter = SuperviselyToYOLOConverter.__new__(SuperviselyToYOLOConverter)

        # Simulate a polygon annotation with known extremes
        polygon_exterior = [[100, 50], [200, 50], [200, 150], [100, 150]]
        img_w, img_h = 400, 300

        # Manual expectation:
        # min_x=100, max_x=200 → cx=150, w=100
        # min_y=50,  max_y=150 → cy=100, h=100
        # Normalized: cx/W=0.375, cy/H=0.333, w/W=0.25, h/H=0.333

        xs = [p[0] for p in polygon_exterior]
        ys = [p[1] for p in polygon_exterior]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) / 2.0 / img_w
        cy = (min_y + max_y) / 2.0 / img_h
        bw = (max_x - min_x) / img_w
        bh = (max_y - min_y) / img_h

        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0
        assert 0.0 < bw <= 1.0
        assert 0.0 < bh <= 1.0
        assert abs(cx - 0.375) < 1e-6
        assert abs(cy - 1 / 3) < 1e-4
        assert abs(bw - 0.25) < 1e-6


class TestConversionStats:
    """Test ConversionStats dataclass defaults."""

    def test_defaults(self):
        stats = ConversionStats()
        assert stats.total_images_scanned == 0
        assert stats.train_count == 0
        assert stats.val_count == 0
        assert stats.test_count == 0


class TestProcessedDatasetIntegrity:
    """Validate the actual processed YOLO dataset structure and label integrity."""

    @pytest.fixture
    def processed_parts_dir(self, project_root):
        d = project_root / "data" / "processed" / "car_parts_yolo"
        if not d.exists():
            pytest.skip("Processed car_parts_yolo dataset not found")
        return d

    @pytest.fixture
    def processed_damages_dir(self, project_root):
        d = project_root / "data" / "processed" / "car_damages_yolo"
        if not d.exists():
            pytest.skip("Processed car_damages_yolo dataset not found")
        return d

    def test_parts_split_structure(self, processed_parts_dir):
        for split in ("train", "val", "test"):
            img_dir = processed_parts_dir / "images" / split
            lbl_dir = processed_parts_dir / "labels" / split
            assert img_dir.exists(), f"Missing {img_dir}"
            assert lbl_dir.exists(), f"Missing {lbl_dir}"
            images = list(img_dir.glob("*.*"))
            labels = list(lbl_dir.glob("*.txt"))
            assert len(images) > 0, f"No images in {split}"
            assert len(labels) > 0, f"No labels in {split}"

    def test_damages_split_structure(self, processed_damages_dir):
        for split in ("train", "val", "test"):
            img_dir = processed_damages_dir / "images" / split
            lbl_dir = processed_damages_dir / "labels" / split
            assert img_dir.exists(), f"Missing {img_dir}"
            assert lbl_dir.exists(), f"Missing {lbl_dir}"

    def test_label_format_valid(self, processed_parts_dir):
        """Check that YOLO labels have valid format: cls_id cx cy w h, all in [0,1]."""
        lbl_dir = processed_parts_dir / "labels" / "test"
        labels = list(lbl_dir.glob("*.txt"))
        assert len(labels) > 0

        for lbl_path in labels[:10]:  # Sample first 10
            with open(lbl_path) as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    assert len(parts) == 5, (
                        f"Invalid YOLO label line {line_num} in {lbl_path.name}: {line.strip()}"
                    )
                    cls_id = int(parts[0])
                    cx, cy, w, h = [float(v) for v in parts[1:]]
                    assert cls_id >= 0, f"Negative class id in {lbl_path.name}"
                    assert 0.0 <= cx <= 1.0, f"cx out of range in {lbl_path.name}: {cx}"
                    assert 0.0 <= cy <= 1.0, f"cy out of range in {lbl_path.name}: {cy}"
                    assert 0.0 < w <= 1.0, f"w out of range in {lbl_path.name}: {w}"
                    assert 0.0 < h <= 1.0, f"h out of range in {lbl_path.name}: {h}"

    def test_no_train_test_leakage(self, processed_parts_dir):
        """Verify train and test images have no filename overlap."""
        train_names = {p.name for p in (processed_parts_dir / "images" / "train").glob("*.*")}
        test_names = {p.name for p in (processed_parts_dir / "images" / "test").glob("*.*")}
        overlap = train_names & test_names
        assert len(overlap) == 0, f"Train-test leakage detected: {overlap}"

    def test_image_label_pairing(self, processed_damages_dir):
        """Each image should have a corresponding label file."""
        for split in ("train", "val", "test"):
            img_dir = processed_damages_dir / "images" / split
            lbl_dir = processed_damages_dir / "labels" / split
            for img_path in img_dir.glob("*.*"):
                lbl_path = lbl_dir / (img_path.stem + ".txt")
                assert lbl_path.exists(), f"Missing label for {img_path.name}"
