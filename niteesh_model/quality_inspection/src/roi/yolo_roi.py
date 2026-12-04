"""
YOLO-based ROI detection and Damage Detection for Automotive Quality Inspection.
Provides component localization (car parts) and defect localization (car damages).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.roi.config import ROIRectangle

logger = logging.getLogger("YOLOROI")


class YOLOROIDetector:
    """
    Detect automotive product/component bounding boxes using Ultralytics YOLO weights.
    Falls back to full-frame manual rectangle when YOLO is unavailable or finds no boxes.
    """

    def __init__(
        self,
        weights_path: str | Path,
        class_filter: Optional[int | str] = None,
        conf_threshold: float = 0.25,
        fallback_rectangle: Optional[ROIRectangle] = None,
        device: str = "cpu",
    ):
        self.weights_path = str(weights_path)
        self.class_filter = class_filter
        self.conf_threshold = conf_threshold
        self.fallback_rectangle = fallback_rectangle
        self.device = device
        self._model = None
        self._class_names: Dict[int, str] = {}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for YOLO ROI mode. Install with: pip install ultralytics"
            ) from exc
        
        if not Path(self.weights_path).exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")
            
        self._model = YOLO(self.weights_path)
        self._class_names = self._model.names if hasattr(self._model, "names") else {}
        logger.info(
            "Loaded YOLO ROI detector weights: %s (%d classes)", 
            self.weights_path, len(self._class_names)
        )

    @property
    def class_names(self) -> Dict[int, str]:
        self._load_model()
        return self._class_names

    def detect_all(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect all components in the image.
        Returns a list of dicts with keys:
          - class_id: int
          - class_name: str
          - conf: float
          - xyxy: Tuple[int, int, int, int]
          - bbox_xywh: List[int] [x, y, w, h]
        """
        self._load_model()
        assert self._model is not None

        results = self._model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            verbose=False,
            device=self.device,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: List[Dict[str, Any]] = []
        for box in boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            name = self._class_names.get(cls_id, f"class_{cls_id}")

            if self.class_filter is not None:
                if isinstance(self.class_filter, int) and cls_id != self.class_filter:
                    continue
                if isinstance(self.class_filter, str) and name.lower() != self.class_filter.lower():
                    continue

            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
            x1, y1, x2, y2 = xyxy
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            detections.append({
                "class_id": cls_id,
                "class_name": name,
                "conf": round(conf, 4),
                "xyxy": (x1, y1, x2, y2),
                "bbox_xywh": [x1, y1, w, h],
            })

        # Sort descending by confidence
        detections.sort(key=lambda d: d["conf"], reverse=True)
        return detections

    def detect_box(self, image_bgr: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Return best detection box as (x1, y1, x2, y2) in pixel coordinates.
        Maintains full backward compatibility.
        """
        detections = self.detect_all(image_bgr)
        if not detections:
            return self._fallback_box(image_bgr)
        return detections[0]["xyxy"]

    def _fallback_box(self, image_bgr: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = image_bgr.shape[:2]
        if self.fallback_rectangle is not None:
            return self.fallback_rectangle.resolve(w, h)
        logger.warning("YOLO ROI found no detections; using full frame.")
        return 0, 0, w, h

    def crop(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Crop best detection box or fallback rectangle."""
        x1, y1, x2, y2 = self.detect_box(image_bgr)
        crop = image_bgr[y1:y2, x1:x2].copy()
        return crop, (x1, y1, x2, y2)

    def extract_roi(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Adapter matching the pipeline ROI extraction interface."""
        detections = self.detect_all(image_bgr)
        if detections:
            best = detections[0]
            x1, y1, x2, y2 = best["xyxy"]
            crop = image_bgr[y1:y2, x1:x2].copy()
            metadata = {
                "mode": "yolo",
                "detected_parts": detections,
                "primary_part": best["class_name"],
                "primary_conf": best["conf"],
                "crop_box_xyxy": [x1, y1, x2, y2],
                "offset_xy": [x1, y1],
            }
            return crop, metadata

        # Fallback
        x1, y1, x2, y2 = self._fallback_box(image_bgr)
        crop = image_bgr[y1:y2, x1:x2].copy()
        metadata = {
            "mode": "yolo_fallback",
            "detected_parts": [],
            "primary_part": "unknown",
            "primary_conf": 0.0,
            "crop_box_xyxy": [x1, y1, x2, y2],
            "offset_xy": [x1, y1],
        }
        return crop, metadata


class YOLODamageDetector:
    """
    Detect automotive damages (scratches, dents, broken parts, missing parts)
    using fine-tuned YOLO damages model weights.
    """

    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.40,
        device: str = "cpu",
    ):
        self.weights_path = str(weights_path)
        self.conf_threshold = conf_threshold
        self.device = device
        self._model = None
        self._class_names: Dict[int, str] = {}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for YOLO damage detector. Install with: pip install ultralytics"
            ) from exc

        if not Path(self.weights_path).exists():
            raise FileNotFoundError(f"YOLO damage weights not found: {self.weights_path}")

        self._model = YOLO(self.weights_path)
        self._class_names = self._model.names if hasattr(self._model, "names") else {}
        logger.info(
            "Loaded YOLO Damage detector weights: %s (%d classes)", 
            self.weights_path, len(self._class_names)
        )

    def detect_damages(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect damage defect instances in the input image or cropped component.
        Returns a list of dicts:
          - class_id: int
          - class_name: str
          - conf: float
          - xyxy: Tuple[int, int, int, int]
          - bbox_xywh: List[int] [x, y, w, h]
          - severity: str ("low", "medium", "high")
        """
        self._load_model()
        assert self._model is not None

        results = self._model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            imgsz=640,
            verbose=False,
            device=self.device,
        )
        if not results:
            return []

        # Keep the normal full-frame pass for large defects, then add a tiled
        # pass for scratches and strong dents. Resizing a whole-car image to
        # 640 px erases fine marks; overlapping 480 px crops preserve detail.
        tile_class_thresholds = {
            int(class_id): min(self.conf_threshold, 0.15)
            for class_id, class_name in self._class_names.items()
            if str(class_name).casefold() == "scratch"
        }
        tile_class_thresholds.update({
            int(class_id): max(self.conf_threshold, 0.50)
            for class_id, class_name in self._class_names.items()
            if str(class_name).casefold() == "dent"
        })
        candidates: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        for box in results[0].boxes or []:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = tuple(float(v) for v in box.xyxy[0].cpu().numpy())
            candidates.append((cls_id, conf, xyxy))

        height, width = image_bgr.shape[:2]
        tile_size = 480
        if tile_class_thresholds and width > tile_size and height > tile_size:
            stride = int(tile_size * 0.65)

            def tile_starts(length: int) -> List[int]:
                starts = list(range(0, max(1, length - tile_size + 1), stride))
                starts.append(length - tile_size)
                return sorted(set(starts))

            tiles: List[np.ndarray] = []
            offsets: List[Tuple[int, int]] = []
            for top in tile_starts(height):
                for left in tile_starts(width):
                    tiles.append(image_bgr[top:top + tile_size, left:left + tile_size])
                    offsets.append((left, top))

            tile_batches = self._model.predict(
                source=tiles,
                conf=min(self.conf_threshold, 0.15),
                imgsz=640,
                batch=min(8, len(tiles)),
                verbose=False,
                device=self.device,
            )
            for tile_result, (left, top) in zip(tile_batches, offsets):
                if tile_result.boxes is None:
                    continue
                for box in tile_result.boxes:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    if cls_id not in tile_class_thresholds or conf < tile_class_thresholds[cls_id]:
                        continue
                    local = [float(v) for v in box.xyxy[0].cpu().numpy()]
                    # Ignore crop-truncated boxes; another overlapping tile
                    # can usually see the complete defect.
                    if min(local[0], local[1]) <= 2 or max(local[2], local[3]) >= tile_size - 2:
                        continue
                    candidates.append((
                        cls_id,
                        conf,
                        (local[0] + left, local[1] + top, local[2] + left, local[3] + top),
                    ))

        # Suppress duplicate boxes from overlapping tiles, including the case
        # where one crop predicts a tight box inside a larger full-frame box.
        candidates.sort(key=lambda item: item[1], reverse=True)
        kept: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        for candidate in candidates:
            cls_id, _, box_a = candidate
            ax1, ay1, ax2, ay2 = box_a
            area_a = max(1.0, ax2 - ax1) * max(1.0, ay2 - ay1)
            duplicate = False
            for kept_cls, _, box_b in kept:
                if cls_id != kept_cls:
                    continue
                bx1, by1, bx2, by2 = box_b
                intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
                    0.0, min(ay2, by2) - max(ay1, by1)
                )
                area_b = max(1.0, bx2 - bx1) * max(1.0, by2 - by1)
                union = area_a + area_b - intersection
                if intersection / max(union, 1.0) >= 0.45 or intersection / min(area_a, area_b) >= 0.75:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)

        high_severity_classes = {"broken part", "missing part", "lamp_broken", "glass_shatter"}
        medium_severity_classes = {"dent", "cracked", "scratch", "paint chip", "flaking", "corrosion"}

        damages: List[Dict[str, Any]] = []
        for cls_id, conf, coords in kept:
            name = self._class_names.get(cls_id, f"damage_{cls_id}")
            x1, y1, x2, y2 = (int(round(v)) for v in coords)
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            if name.casefold() in high_severity_classes or conf > 0.60:
                severity = "high"
            elif name.casefold() in medium_severity_classes or conf > 0.35:
                severity = "medium"
            else:
                severity = "low"

            damages.append({
                "class_id": cls_id,
                "class_name": name,
                "conf": round(conf, 4),
                "xyxy": (x1, y1, x2, y2),
                "bbox_xywh": [x1, y1, w, h],
                "severity": severity,
            })

        # Sort descending by confidence
        damages.sort(key=lambda d: d["conf"], reverse=True)
        return damages
