"""
Unit tests for ROI configuration loading — including the new DamageConfig.
"""

from __future__ import annotations

import sys
import textwrap
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roi.config import DamageConfig, ROIConfig, ROIRectangle, load_roi_config


class TestROIRectangle:
    """Tests for ROIRectangle bounding-box resolution."""

    def test_absolute_coords(self):
        rect = ROIRectangle(x=10, y=20, width=100, height=80, coord_mode="absolute")
        x1, y1, x2, y2 = rect.resolve(image_width=640, image_height=480)
        assert (x1, y1, x2, y2) == (10, 20, 110, 100)

    def test_absolute_clamp(self):
        rect = ROIRectangle(x=600, y=400, width=200, height=200, coord_mode="absolute")
        x1, y1, x2, y2 = rect.resolve(image_width=640, image_height=480)
        assert x2 <= 640
        assert y2 <= 480

    def test_zero_size_prevented(self):
        rect = ROIRectangle(x=639, y=479, width=0, height=0, coord_mode="absolute")
        x1, y1, x2, y2 = rect.resolve(image_width=640, image_height=480)
        assert x2 > x1
        assert y2 > y1


class TestROIConfigFromDict:
    """Tests for ROIConfig.from_dict parsing with damage section."""

    def test_minimal_dict(self):
        cfg = ROIConfig.from_dict({})
        assert cfg.mode == "manual"
        assert cfg.damage is not None
        assert cfg.damage.enabled is False

    def test_yolo_mode_with_damage(self):
        data = {
            "product_id_default": "car_body",
            "roi": {
                "mode": "yolo",
                "yolo": {
                    "weights": "models/yolo/yolo_car_parts.pt",
                    "class_filter": None,
                    "conf_threshold": 0.30,
                },
            },
            "damage": {
                "enabled": True,
                "weights": "models/yolo/yolo_car_damages.pt",
                "conf_threshold": 0.15,
            },
        }
        cfg = ROIConfig.from_dict(data)
        assert cfg.mode == "yolo"
        assert cfg.yolo_weights == "models/yolo/yolo_car_parts.pt"
        assert cfg.yolo_conf_threshold == 0.30
        assert cfg.damage is not None
        assert cfg.damage.enabled is True
        assert cfg.damage.weights == "models/yolo/yolo_car_damages.pt"
        assert cfg.damage.conf_threshold == 0.15

    def test_damage_disabled_by_default(self):
        data = {"roi": {"mode": "manual"}}
        cfg = ROIConfig.from_dict(data)
        assert cfg.damage.enabled is False
        assert cfg.damage.weights is None


class TestLoadROIConfigFromFile:
    """Test loading config from actual YAML file."""

    def test_load_updated_roi_yaml(self, roi_config_path):
        if not roi_config_path.exists():
            pytest.skip("roi.yaml not found")
        cfg = load_roi_config(roi_config_path)
        assert cfg.mode == "yolo"
        assert cfg.yolo_weights is not None
        assert "yolo_car_parts" in cfg.yolo_weights
        assert cfg.damage is not None
        assert cfg.damage.enabled is True
        assert cfg.damage.weights is not None
        assert "yolo_car_damages" in cfg.damage.weights

    def test_load_nonexistent_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_roi_config(tmp_path / "nonexistent.yaml")
