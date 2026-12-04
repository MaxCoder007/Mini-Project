"""Region-of-interest extraction for component-level inspection."""

from .config import DamageConfig, ROIConfig, ROIRectangle, load_roi_config
from .manual_roi import ManualROICropper, ManualROISelector, ROICropResult
from .yolo_roi import YOLODamageDetector, YOLOROIDetector

__all__ = [
    "DamageConfig",
    "ROIConfig",
    "ROIRectangle",
    "load_roi_config",
    "ManualROICropper",
    "ManualROISelector",
    "ROICropResult",
    "YOLODamageDetector",
    "YOLOROIDetector",
]
