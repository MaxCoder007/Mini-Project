"""
detection/fire_smoke_detector.py
--------------------------------
Performs real-time YOLOv8 inference for fire and smoke detection.
Draws visual bounding boxes, HUD telemetry, and delegates to TemporalConfirmation
to achieve early flame sensitivity while maintaining robust false-positive rejection.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    YOLO_AVAILABLE = False

from .temporal_confirmation import TemporalConfirmation

logger = logging.getLogger("detection.fire_smoke_detector")


class FireSmokeDetector:
    """
    Fire and smoke object detector using Ultralytics YOLOv8.
    """

    def __init__(
        self,
        model_path: str = "models/best.pt",
        confidence_threshold: float = 0.25,
        frame_window: int = 5,
        required_detections: int = 3,
        image_size: int = 640,
    ):
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)

        self.temporal_filter = TemporalConfirmation(
            frame_window=frame_window,
            required_detections=required_detections,
        )

        self.model: Optional[Any] = None
        self.status: str = "INITIALIZING"
        self.last_error: Optional[str] = None
        self.class_names: Dict[int, str] = {}
        self._inference_times: List[float] = []

    def load_model(self) -> bool:
        """
        Loads the YOLO weights from the configured path.
        Returns True on success, False if loading fails.
        """
        if not YOLO_AVAILABLE:
            self.status = "MODEL ERROR"
            self.last_error = "Ultralytics package is not installed. Install via pip install ultralytics"
            logger.error(self.last_error)
            return False

        if not self.model_path.exists():
            self.status = "MODEL ERROR"
            self.last_error = (
                f"Model file not found at: {self.model_path}. "
                "Run 'python scripts/download_model.py' to download the weights."
            )
            logger.error(self.last_error)
            return False

        try:
            logger.info(f"Loading YOLO fire/smoke model from {self.model_path}...")
            self.model = YOLO(str(self.model_path))

            # Inspect model classes
            if hasattr(self.model, "names") and isinstance(self.model.names, dict):
                self.class_names = self.model.names
            else:
                # Default mapping for nobita111222/fire-smoke-yolov8n
                self.class_names = {0: "smoke", 1: "fire"}

            self.status = "LOADED"
            self.last_error = None
            logger.info(f"Model loaded successfully. Classes: {self.class_names}")
            return True

        except Exception as exc:
            self.status = "MODEL ERROR"
            self.last_error = f"Failed to load YOLO model: {exc}"
            logger.error(self.last_error, exc_info=True)
            self.model = None
            return False

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Runs YOLO inference on the input frame, filters by confidence,
        applies temporal smoothing, and returns detection results with annotated frame.
        """
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")

        # If model is not loaded, return error state
        if self.model is None:
            annotated = self._render_status_badge(
                frame.copy() if frame is not None else None,
                "MODEL ERROR",
                (30, 30, 220),
            )
            return {
                "status": "MODEL ERROR",
                "fire_detected": False,
                "smoke_detected": False,
                "fire_confirmed": False,
                "smoke_confirmed": False,
                "confidence": 0.0,
                "fire_confidence": 0.0,
                "smoke_confidence": 0.0,
                "object_count": 0,
                "detections": [],
                "timestamp": timestamp_str,
                "inference_time_ms": 0.0,
                "annotated_frame": annotated,
                "temporal_stats": self.temporal_filter.get_stats(),
                "error": self.last_error,
            }

        start_time = time.time()
        detections: List[Dict[str, Any]] = []
        raw_fire_detected = False
        raw_smoke_detected = False
        peak_fire_conf = 0.0
        peak_smoke_conf = 0.0

        try:
            # Predict with configured confidence and input size
            results = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                imgsz=self.image_size,
                verbose=False,
            )

            if results and len(results) > 0:
                result = results[0]
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        xyxy = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())

                        # Identify label
                        label_name = self.class_names.get(cls_id, str(cls_id)).lower()

                        if "fire" in label_name or cls_id == 1:
                            target_class = "fire"
                            raw_fire_detected = True
                            if conf > peak_fire_conf:
                                peak_fire_conf = conf
                        elif "smoke" in label_name or cls_id == 0:
                            target_class = "smoke"
                            raw_smoke_detected = True
                            if conf > peak_smoke_conf:
                                peak_smoke_conf = conf
                        else:
                            target_class = label_name

                        detections.append(
                            {
                                "class": target_class,
                                "confidence": round(conf, 4),
                                "confidence_percent": round(conf * 100, 1),
                                "bbox": [
                                    int(xyxy[0]),
                                    int(xyxy[1]),
                                    int(xyxy[2]),
                                    int(xyxy[3]),
                                ],
                            }
                        )

            inference_duration = (time.time() - start_time) * 1000.0
            self._record_inference_time(inference_duration)

            # Apply temporal confirmation sliding window
            fire_confirmed, smoke_confirmed, confirmed_status = (
                self.temporal_filter.update(raw_fire_detected, raw_smoke_detected)
            )

            # Draw visual detections and HUD
            annotated_frame = self._draw_annotations(
                frame=frame,
                detections=detections,
                status=confirmed_status,
                inference_ms=inference_duration,
            )

            max_confidence = max(peak_fire_conf, peak_smoke_conf)

            return {
                "status": confirmed_status,
                "fire_detected": raw_fire_detected,
                "smoke_detected": raw_smoke_detected,
                "fire_confirmed": fire_confirmed,
                "smoke_confirmed": smoke_confirmed,
                "confidence": round(max_confidence, 4),
                "fire_confidence": round(peak_fire_conf, 4),
                "smoke_confidence": round(peak_smoke_conf, 4),
                "object_count": len(detections),
                "detections": detections,
                "timestamp": timestamp_str,
                "inference_time_ms": round(inference_duration, 1),
                "annotated_frame": annotated_frame,
                "temporal_stats": self.temporal_filter.get_stats(),
                "error": None,
            }

        except Exception as exc:
            logger.error(f"Inference error: {exc}", exc_info=True)
            self.status = "DETECTION ENGINE ERROR"
            annotated = self._render_status_badge(
                frame.copy() if frame is not None else None,
                "INFERENCE ERROR",
                (30, 30, 220),
            )
            return {
                "status": "DETECTION ENGINE ERROR",
                "fire_detected": False,
                "smoke_detected": False,
                "fire_confirmed": False,
                "smoke_confirmed": False,
                "confidence": 0.0,
                "fire_confidence": 0.0,
                "smoke_confidence": 0.0,
                "object_count": 0,
                "detections": [],
                "timestamp": timestamp_str,
                "inference_time_ms": 0.0,
                "annotated_frame": annotated,
                "temporal_stats": self.temporal_filter.get_stats(),
                "error": str(exc),
            }

    def _draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        status: str,
        inference_ms: float,
    ) -> np.ndarray:
        """
        Draws industrial-style bounding boxes, labels, and HUD overlays.
        """
        if frame is None or cv2 is None:
            return frame

        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # Draw each detected bounding box
        for item in detections:
            cls = item["class"]
            conf_pct = item["confidence_percent"]
            x1, y1, x2, y2 = item["bbox"]

            # Clamp coordinates to frame dimensions
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if cls == "fire":
                box_color = (30, 30, 245)      # Bright Red (BGR)
                badge_bg = (15, 15, 160)
                label_text = f"FIRE {conf_pct:.1f}%"
            elif cls == "smoke":
                box_color = (0, 175, 255)      # Vivid Amber / Orange (BGR)
                badge_bg = (0, 100, 180)
                label_text = f"SMOKE {conf_pct:.1f}%"
            else:
                box_color = (0, 230, 180)      # Cyan fallback
                badge_bg = (0, 130, 100)
                label_text = f"{cls.upper()} {conf_pct:.1f}%"

            # Draw outer rectangle
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

            # Draw corner accents for high-tech HUD look
            corner_len = min(20, max(5, (x2 - x1) // 4), max(5, (y2 - y1) // 4))
            # Top-left
            cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), box_color, 4)
            cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), box_color, 4)
            # Top-right
            cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), box_color, 4)
            cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), box_color, 4)
            # Bottom-left
            cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), box_color, 4)
            cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), box_color, 4)
            # Bottom-right
            cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), box_color, 4)
            cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), box_color, 4)

            # Badge background for text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            badge_x2 = min(w, x1 + tw + 12)

            cv2.rectangle(canvas, (x1, badge_y1), (badge_x2, badge_y2), badge_bg, -1)
            cv2.rectangle(canvas, (x1, badge_y1), (badge_x2, badge_y2), box_color, 1)
            cv2.putText(
                canvas,
                label_text,
                (x1 + 6, y1 - 4),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        # Draw top status banner
        if status == "FIRE + SMOKE DETECTED":
            status_color = (25, 25, 240)    # Crimson red
            status_text = "CRITICAL: FIRE + SMOKE DETECTED"
        elif status == "FIRE DETECTED":
            status_color = (30, 30, 245)    # Red
            status_text = "ALERT: FIRE DETECTED"
        elif status == "SMOKE DETECTED":
            status_color = (0, 165, 255)    # Amber
            status_text = "WARNING: SMOKE DETECTED"
        else:
            status_color = (0, 200, 100)    # Green
            status_text = "SYSTEM NORMAL - NO THREAT"

        # Top HUD Bar
        cv2.rectangle(canvas, (0, 0), (w, 32), (10, 14, 22), -1)
        cv2.line(canvas, (0, 32), (w, 32), (30, 42, 60), 1)

        # Status badge
        cv2.circle(canvas, (16, 16), 6, status_color, -1)
        cv2.putText(
            canvas,
            status_text,
            (32, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            1,
            cv2.LINE_AA,
        )

        # Right-aligned HUD metrics (Inference latency, object count)
        right_info = f"Safety Fire/Smoke YOLOv8 | {inference_ms:.1f}ms | Conf: {self.confidence_threshold:.2f}"
        (rw, rh), _ = cv2.getTextSize(right_info, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(
            canvas,
            right_info,
            (w - rw - 12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (160, 180, 200),
            1,
            cv2.LINE_AA,
        )

        return canvas

    def _render_status_badge(
        self, frame: Optional[np.ndarray], message: str, color: Tuple[int, int, int]
    ) -> Optional[np.ndarray]:
        """Renders an error or notification overlay on a frame."""
        if frame is None or cv2 is None:
            return frame
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (0, 0), (w, 32), (10, 14, 22), -1)
        cv2.putText(
            canvas,
            message,
            (20, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        return canvas

    def _record_inference_time(self, ms: float):
        self._inference_times.append(ms)
        if len(self._inference_times) > 50:
            self._inference_times.pop(0)

    def get_avg_inference_ms(self) -> float:
        if not self._inference_times:
            return 0.0
        return sum(self._inference_times) / len(self._inference_times)

    def to_platform_event(
        self,
        result: Dict[str, Any],
        camera_id: str = "cam_01",
        evidence_path: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Convert a confirmed detection result into the Multi-Role Smart Factory
        standardized event schema. Returns None when status is NORMAL or error.
        """
        status = result.get("status", "NORMAL")
        if status in ("NORMAL", "MODEL ERROR", "DETECTION ENGINE ERROR"):
            return None

        if result.get("fire_confirmed") and result.get("smoke_confirmed"):
            event_type = "FIRE_SMOKE_DETECTED"
            severity = "HIGH"
        elif result.get("fire_confirmed"):
            event_type = "FIRE_DETECTED"
            severity = "HIGH"
        elif result.get("smoke_confirmed"):
            event_type = "SMOKE_DETECTED"
            severity = "MEDIUM"
        else:
            return None

        detections = result.get("detections", [])
        primary_bbox = (
            max(detections, key=lambda d: d.get("confidence", 0.0)).get("bbox", [])
            if detections
            else []
        )

        return {
            "camera_id": camera_id,
            "role": "safety",
            "task": "fire_smoke_detection",
            "event_type": event_type,
            "severity": severity,
            "confidence": float(result.get("confidence", 0.0)),
            "timestamp": result.get("timestamp", ""),
            "bbox": primary_bbox,
            "track_id": None,
            "evidence_path": evidence_path,
            "metadata": {
                "fire_confidence": result.get("fire_confidence", 0.0),
                "smoke_confidence": result.get("smoke_confidence", 0.0),
                "object_count": result.get("object_count", 0),
                "detections": detections,
                "inference_time_ms": result.get("inference_time_ms", 0.0),
                "temporal_stats": result.get("temporal_stats", {}),
            },
        }
