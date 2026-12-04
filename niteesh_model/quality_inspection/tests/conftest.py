"""
Shared pytest fixtures for quality_inspection test suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def project_root() -> Path:
    """Quality inspection project root directory."""
    return PROJECT_ROOT


@pytest.fixture
def dummy_bgr_image() -> np.ndarray:
    """Create a synthetic 480x640 BGR image for testing."""
    rng = np.random.RandomState(42)
    return rng.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def small_bgr_image() -> np.ndarray:
    """Create a small 64x64 BGR image for fast tests."""
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)


@pytest.fixture
def parts_weights_path(project_root) -> Path:
    """Path to trained car-parts YOLO weights."""
    return project_root / "models" / "yolo" / "yolo_car_parts.pt"


@pytest.fixture
def damage_weights_path(project_root) -> Path:
    """Path to trained car-damages YOLO weights."""
    return project_root / "models" / "yolo" / "yolo_car_damages.pt"


@pytest.fixture
def roi_config_path(project_root) -> Path:
    """Path to updated ROI config YAML."""
    return project_root / "configs" / "roi.yaml"


@pytest.fixture
def test_image_from_dataset(project_root) -> Path | None:
    """Return path to first available test-split image, or None."""
    candidates = [
        project_root / "data" / "processed" / "car_damages_yolo" / "images" / "test",
        project_root / "data" / "processed" / "car_parts_yolo" / "images" / "test",
    ]
    for d in candidates:
        if d.exists():
            images = list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png"))
            if images:
                return images[0]
    return None
