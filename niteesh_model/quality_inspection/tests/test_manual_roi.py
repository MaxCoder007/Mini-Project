"""
Unit tests for the ManualROISelector and ManualROICropper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roi.config import ROIRectangle
from src.roi.manual_roi import ManualROICropper, ManualROISelector, ROICropResult


class TestManualROICropper:
    """Tests for ManualROICropper."""

    def test_crop_returns_correct_shape(self, dummy_bgr_image):
        rect = ROIRectangle(x=10, y=20, width=100, height=80)
        cropper = ManualROICropper(rect)
        result = cropper.crop(dummy_bgr_image)
        assert isinstance(result, ROICropResult)
        assert result.crop_bgr.shape == (80, 100, 3)
        assert result.crop_box_xyxy == (10, 20, 110, 100)
        assert result.offset_xy == (10, 20)

    def test_full_frame_crop(self, dummy_bgr_image):
        h, w = dummy_bgr_image.shape[:2]
        rect = ROIRectangle(x=0, y=0, width=w, height=h)
        cropper = ManualROICropper(rect)
        result = cropper.crop(dummy_bgr_image)
        assert result.crop_bgr.shape == dummy_bgr_image.shape

    def test_invalid_input_rejected(self):
        rect = ROIRectangle(x=0, y=0, width=10, height=10)
        cropper = ManualROICropper(rect)
        with pytest.raises(ValueError, match="Expected BGR"):
            cropper.crop(np.zeros((10, 10), dtype=np.uint8))  # Grayscale

    def test_paste_heatmap(self):
        heatmap = np.ones((20, 30), dtype=np.float32)
        full = ManualROICropper.paste_heatmap_to_full_frame(
            full_shape=(100, 200),
            roi_heatmap=heatmap,
            crop_box_xyxy=(50, 40, 80, 60),
        )
        assert full.shape == (100, 200)
        assert full[40:60, 50:80].mean() > 0
        assert full[0:40, :].sum() == 0  # Outside ROI


class TestManualROISelector:
    """Tests for ManualROISelector pipeline adapter."""

    def test_extract_roi_default(self, small_bgr_image):
        selector = ManualROISelector()
        crop, meta = selector.extract_roi(small_bgr_image)
        assert isinstance(crop, np.ndarray)
        assert isinstance(meta, dict)
        assert meta["mode"] == "manual"
        assert "crop_box_xyxy" in meta

    def test_extract_roi_with_config(self, dummy_bgr_image):
        config = {
            "manual": {"x": 10, "y": 10, "width": 50, "height": 50, "coord_mode": "absolute"}
        }
        selector = ManualROISelector(config=config)
        crop, meta = selector.extract_roi(dummy_bgr_image)
        assert crop.shape == (50, 50, 3)
        assert meta["crop_box_xyxy"] == [10, 10, 60, 60]
