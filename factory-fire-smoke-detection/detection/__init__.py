"""
detection package
-----------------
Provides YOLOv8 fire and smoke detection, inference pipeline, and temporal confirmation.
"""

from .fire_smoke_detector import FireSmokeDetector
from .temporal_confirmation import TemporalConfirmation

__all__ = ["FireSmokeDetector", "TemporalConfirmation"]
