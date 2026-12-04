"""
End-to-End Quality Inspection Pipeline.
Integrates ROI detection, YOLO part/damage detection, anomaly detection,
decision engine, temporal filtering, and event generation.
Provides a unified interface for the Quality Inspector role in the multi-role Smart Factory system.

Pipeline Architecture (Cascaded Two-Stage + Anomaly):
  Input Frame
    ↓
  Stage 1: Car-Part Detection (YOLO Parts) → component bounding boxes
    ↓
  Stage 2: Damage Detection (YOLO Damages) → defect bounding boxes per component
    ↓
  Quality Decision Engine (PASS / REVIEW / FAIL)
    ↓
  Evidence Generation + QualityCVEvent
    ↓
  Member 3 Integration
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.events.quality_event import QualityCVEvent, QualityEventLogger
from src.inference.inferencer import PatchCoreInferencer
from src.postprocessing.decision_engine import DecisionEngine, QualityDecision
from src.postprocessing.localizer import DefectLocalizer
from src.postprocessing.temporal_filter import TemporalFilter, TemporalFilterConfig
from src.roi.manual_roi import ManualROICropper, ManualROISelector, ROICropResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("QualityInspectionPipeline")


# ---------------------------------------------------------------------------
# Lightweight ROI inspection pipeline (used by run_roi_inspection.py CLI)
# ---------------------------------------------------------------------------
class ROIInspectionResult:
    """Result container for single-frame ROI-constrained inspection."""

    def __init__(
        self,
        product_id: str,
        roi_box_xyxy: Tuple[int, int, int, int],
        anomaly_score: float,
        anomaly_map_full: np.ndarray,
        latency_ms: float,
        fps: float,
    ):
        self.product_id = product_id
        self.roi_box_xyxy = roi_box_xyxy
        self.anomaly_score = anomaly_score
        self.anomaly_map_full = anomaly_map_full
        self.latency_ms = latency_ms
        self.fps = fps


class ROIInspectionPipeline:
    """
    Lightweight pipeline: ROI crop → PatchCore inference → full-frame heatmap.
    Used by the ``run_roi_inspection.py`` CLI script.
    """

    def __init__(self, inferencer: PatchCoreInferencer, roi_config):
        from src.roi.config import ROIConfig

        self.inferencer = inferencer
        if isinstance(roi_config, ROIConfig):
            rect = roi_config.manual
        else:
            rect = roi_config
        from src.roi.config import ROIRectangle

        if rect is None:
            rect = ROIRectangle(x=0, y=0, width=256, height=256)
        self.cropper = ManualROICropper(rect)

    def inspect(
        self,
        image_bgr: np.ndarray,
        product_id: Optional[str] = None,
    ) -> ROIInspectionResult:
        crop_res = self.cropper.crop(image_bgr)
        t0 = time.perf_counter()
        result = self.inferencer.predict(crop_res.crop_bgr)
        elapsed = (time.perf_counter() - t0) * 1000

        anomaly_map = result["anomaly_map"]
        full_map = ManualROICropper.paste_heatmap_to_full_frame(
            image_bgr.shape[:2], anomaly_map, crop_res.crop_box_xyxy,
        )
        return ROIInspectionResult(
            product_id=product_id or "unknown",
            roi_box_xyxy=crop_res.crop_box_xyxy,
            anomaly_score=result["anomaly_score"],
            anomaly_map_full=full_map,
            latency_ms=elapsed,
            fps=1000.0 / max(elapsed, 0.01),
        )


# ---------------------------------------------------------------------------
# Full Quality Inspection Pipeline (used by API + production)
# ---------------------------------------------------------------------------
class QualityInspectionPipeline:
    """
    Complete quality inspection pipeline for automotive components.

    Pipeline stages:
    1. ROI extraction (manual or YOLO car-part detection)
    2. Damage detection (YOLO car-damage detection, optional)
    3. Anomaly detection (PatchCore/EfficientAD/PaDiM)
    4. Decision engine (PASS/REVIEW/FAIL)
    5. Temporal validation (for video streams)
    6. Event generation (standardized CVEvent schema)
    7. Evidence saving (images, heatmaps)
    """

    def __init__(
        self,
        model_checkpoint: str | Path,
        decision_calibration_path: Optional[str | Path] = None,
        roi_config: Optional[Dict[str, Any]] = None,
        temporal_config: Optional[TemporalFilterConfig] = None,
        output_dir: str | Path = "results/inspections",
        enable_temporal: bool = False,
        # --- New: YOLO car-damage integration ---
        damage_weights: Optional[str | Path] = None,
        damage_conf_threshold: float = 0.40,
        parts_weights: Optional[str | Path] = None,
        parts_conf_threshold: float = 0.25,
        use_yolo_parts: bool = False,
        device: str = "cpu",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize anomaly detection model
        logger.info(f"Loading anomaly detection model from: {model_checkpoint}")
        self.inferencer = PatchCoreInferencer(checkpoint_path=model_checkpoint)

        # Initialize decision engine
        if decision_calibration_path:
            logger.info(f"Loading decision calibration from: {decision_calibration_path}")
            self.decision_engine = DecisionEngine.load_calibration(decision_calibration_path)
        else:
            logger.warning("No decision calibration provided. Using default thresholds.")
            self.decision_engine = DecisionEngine()
            # Set conservative defaults
            self.decision_engine.set_thresholds(
                pass_threshold=1.0,
                fail_threshold=2.0,
                method="default",
            )

        # Initialize ROI selector (manual or YOLO parts)
        self.roi_config = roi_config or {}
        self.use_yolo_parts = use_yolo_parts
        self.parts_detector = None
        if use_yolo_parts and parts_weights:
            try:
                from src.roi.yolo_roi import YOLOROIDetector
                self.parts_detector = YOLOROIDetector(
                    weights_path=parts_weights,
                    conf_threshold=parts_conf_threshold,
                    device=device,
                )
                logger.info(f"YOLO Car-Parts detector enabled: {parts_weights}")
            except Exception as exc:
                logger.warning(f"Failed to initialize YOLO parts detector: {exc}. Falling back to manual ROI.")
                self.parts_detector = None

        self.roi_selector = ManualROISelector(config=self.roi_config)

        # Initialize YOLO damage detector (optional Stage 2)
        self.damage_detector = None
        if damage_weights:
            try:
                from src.roi.yolo_roi import YOLODamageDetector
                self.damage_detector = YOLODamageDetector(
                    weights_path=damage_weights,
                    conf_threshold=damage_conf_threshold,
                    device=device,
                )
                logger.info(f"YOLO Car-Damages detector enabled: {damage_weights}")
            except Exception as exc:
                logger.warning(f"Failed to initialize YOLO damage detector: {exc}")
                self.damage_detector = None

        # Initialize defect localizer
        self.localizer = DefectLocalizer()

        # Initialize temporal filter (for video streams)
        self.enable_temporal = enable_temporal
        if enable_temporal:
            self.temporal_filter = TemporalFilter(config=temporal_config)
        else:
            self.temporal_filter = None

        # Initialize event logger
        self.event_logger = QualityEventLogger(self.output_dir / "events")

        # Create evidence directories
        self.evidence_dir = self.output_dir / "evidence"
        self.heatmap_dir = self.output_dir / "heatmaps"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.heatmap_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Quality Inspection Pipeline initialized successfully")

    # ------------------------------------------------------------------
    # Stage 1: ROI extraction
    # ------------------------------------------------------------------
    def _extract_roi(self, image_array: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Extract ROI using YOLO parts detector (if enabled) or manual fallback."""
        if self.parts_detector is not None:
            return self.parts_detector.extract_roi(image_array)
        return self.roi_selector.extract_roi(image_array)

    # ------------------------------------------------------------------
    # Stage 2: Damage detection
    # ------------------------------------------------------------------
    def _detect_damages(
        self,
        roi_crop: np.ndarray,
        roi_offset: Tuple[int, int] = (0, 0),
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Run YOLO damage detection on the ROI crop.
        Returns (damages_list, worst_severity).
        Bounding boxes are mapped back to full-frame coordinates.
        """
        if self.damage_detector is None:
            return [], "unknown"

        damages = self.damage_detector.detect_damages(roi_crop)

        # Remap damage bounding boxes from ROI-local to full-frame coordinates
        ox, oy = roi_offset
        for d in damages:
            rx1, ry1, rx2, ry2 = d["xyxy"]
            d["xyxy_fullframe"] = (rx1 + ox, ry1 + oy, rx2 + ox, ry2 + oy)
            d["bbox_xywh_fullframe"] = [
                rx1 + ox, ry1 + oy,
                d["bbox_xywh"][2], d["bbox_xywh"][3],
            ]

        # Determine worst severity across all damages
        if not damages:
            return [], "unknown"

        severity_order = {"high": 3, "medium": 2, "low": 1, "unknown": 0}
        worst = max(damages, key=lambda d: severity_order.get(d.get("severity", "unknown"), 0))
        return damages, worst.get("severity", "unknown")

    # ------------------------------------------------------------------
    # Quality decision logic with damage awareness
    # ------------------------------------------------------------------
    def _make_decision(
        self,
        anomaly_score: float,
        damages: List[Dict[str, Any]],
    ) -> Tuple[QualityDecision, str]:
        """
        Fuse anomaly score + damage detections into a unified quality decision.
        Returns (decision, severity).
        """
        # Base decision from anomaly detection
        decision = self.decision_engine.decide(anomaly_score)

        # Upgrade decision based on detected damages
        if damages:
            high_count = sum(1 for d in damages if d.get("severity") == "high")
            med_count = sum(1 for d in damages if d.get("severity") == "medium")

            if high_count > 0:
                decision = QualityDecision.FAIL
            elif med_count >= 2:
                decision = QualityDecision.FAIL
            elif med_count >= 1 and decision == QualityDecision.PASS:
                decision = QualityDecision.REVIEW

        # Severity mapping
        severity_map = {
            QualityDecision.PASS: "low",
            QualityDecision.REVIEW: "medium",
            QualityDecision.FAIL: "high",
        }
        severity = severity_map.get(decision, "unknown")
        return decision, severity

    # ------------------------------------------------------------------
    # Single-image inspection (primary API)
    # ------------------------------------------------------------------
    def inspect_image(
        self,
        image: Union[str, Path, np.ndarray],
        camera_id: str = "default",
        product_id: str = "unknown",
        save_evidence: bool = True,
    ) -> QualityCVEvent:
        """
        Inspect a single image and generate a quality event.

        Pipeline:
          Input → Part Detection (Stage 1) → ROI Crop
          → Damage Detection (Stage 2)
          → Anomaly Detection (Stage 3)
          → Decision Engine → Evidence → QualityCVEvent

        Args:
            image: Image path or numpy array
            camera_id: Camera identifier
            product_id: Product/component identifier
            save_evidence: Whether to save evidence images

        Returns:
            QualityCVEvent with inspection results
        """
        t_start = time.perf_counter()

        # Load image if path provided
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            image_array = cv2.imread(str(image_path))
            if image_array is None:
                raise ValueError(f"Failed to load image: {image_path}")
        else:
            image_array = image
            image_path = None

        # STAGE 1: ROI extraction (car-part localization)
        roi_crop, roi_metadata = self._extract_roi(image_array)
        roi_offset = tuple(roi_metadata.get("offset_xy", [0, 0]))

        # STAGE 2: Damage detection on the ROI crop
        damages, damage_severity = self._detect_damages(roi_crop, roi_offset)

        # STAGE 3: Anomaly detection on the ROI crop
        inference_result = self.inferencer.predict(roi_crop)
        anomaly_score = inference_result["anomaly_score"]
        anomaly_map = inference_result["anomaly_map"]

        # Defect localization from anomaly map
        bbox = self.localizer.extract_bbox(
            anomaly_map,
            threshold=self.decision_engine.thresholds.pass_threshold if self.decision_engine.thresholds else 0.5,
        )

        # DECISION ENGINE: Fuse anomaly score + damage detections
        decision, severity = self._make_decision(anomaly_score, damages)

        t_elapsed = (time.perf_counter() - t_start) * 1000

        # Build enriched metadata
        metadata = {
            "roi_metadata": roi_metadata,
            "inference_latency_ms": inference_result["latency_ms"],
            "total_pipeline_latency_ms": round(t_elapsed, 2),
            "device": inference_result["device"],
            "original_shape": inference_result["original_shape"],
        }

        # Add part detection metadata
        if roi_metadata.get("mode") == "yolo":
            metadata["detected_parts"] = roi_metadata.get("detected_parts", [])
            metadata["primary_part"] = roi_metadata.get("primary_part", "unknown")
            metadata["primary_part_conf"] = roi_metadata.get("primary_conf", 0.0)

        # Add damage detection metadata
        if damages:
            metadata["detected_damages"] = damages
            metadata["damage_count"] = len(damages)
            metadata["damage_severity"] = damage_severity
            damage_classes = list({d["class_name"] for d in damages})
            metadata["damage_types"] = damage_classes
        else:
            metadata["detected_damages"] = []
            metadata["damage_count"] = 0

        # Generate event
        event = QualityCVEvent.from_inference(
            camera_id=camera_id,
            product_id=product_id,
            anomaly_score=anomaly_score,
            decision=decision,
            bbox=bbox,
            metadata=metadata,
        )
        # Override severity from our fused decision
        event.severity = severity

        # Save evidence
        if save_evidence:
            evidence_filename = f"{event.event_id}_evidence.png"
            heatmap_filename = f"{event.event_id}_heatmap.png"

            evidence_path = self.evidence_dir / evidence_filename
            heatmap_path = self.heatmap_dir / heatmap_filename

            # Save evidence image with bbox overlay and damage annotations
            self._save_evidence_image(roi_crop, bbox, evidence_path, damages)

            # Save heatmap
            self._save_heatmap(anomaly_map, heatmap_path)

            event.evidence_path = str(evidence_path)
            event.heatmap_path = str(heatmap_path)

        # Log event
        self.event_logger.log_event(event)

        logger.info(
            f"Inspection complete: {decision.value} (anomaly={anomaly_score:.4f}, "
            f"damages={len(damages)}) for product {product_id}"
        )

        return event

    # ------------------------------------------------------------------
    # Video frame inspection (temporal filtering)
    # ------------------------------------------------------------------
    def inspect_video_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float,
        camera_id: str = "default",
        product_id: str = "unknown",
        save_evidence: bool = True,
    ) -> Tuple[Optional[QualityCVEvent], List[QualityCVEvent]]:
        """
        Inspect a video frame with temporal validation.

        Args:
            frame: Video frame as numpy array
            frame_idx: Frame number in video
            timestamp: Frame timestamp in seconds
            camera_id: Camera identifier
            product_id: Product identifier
            save_evidence: Whether to save evidence

        Returns:
            (new_event, events_to_emit): New event if triggered, and list of events to emit
        """
        if not self.enable_temporal:
            logger.warning("Temporal filtering not enabled. Use inspect_image for single frames.")
            event = self.inspect_image(frame, camera_id, product_id, save_evidence)
            return event, [event]

        # Stage 1: ROI extraction
        roi_crop, roi_metadata = self._extract_roi(frame)
        roi_offset = tuple(roi_metadata.get("offset_xy", [0, 0]))

        # Stage 2: Damage detection
        damages, damage_severity = self._detect_damages(roi_crop, roi_offset)

        # Stage 3: Anomaly detection
        inference_result = self.inferencer.predict(roi_crop)
        anomaly_score = inference_result["anomaly_score"]
        anomaly_map = inference_result["anomaly_map"]

        # Decision engine
        decision, severity = self._make_decision(anomaly_score, damages)

        # Defect localization
        bbox = self.localizer.extract_bbox(
            anomaly_map,
            threshold=self.decision_engine.thresholds.pass_threshold if self.decision_engine.thresholds else 0.5,
        )

        # Temporal filtering
        temporal_event, _ = self.temporal_filter.process_frame(
            frame_idx=frame_idx,
            timestamp=timestamp,
            anomaly_score=anomaly_score,
            decision=decision.value,
            bbox=bbox if bbox else None,
            camera_id=camera_id,
            metadata={
                "roi_metadata": roi_metadata,
                "inference_latency_ms": inference_result["latency_ms"],
                "detected_damages": damages,
                "damage_count": len(damages),
                "damage_severity": damage_severity,
            },
        )

        events_to_emit = []

        # If temporal event triggered, convert to CVEvent
        if temporal_event:
            # Save evidence for triggered events
            evidence_path = ""
            heatmap_path = ""

            if save_evidence:
                evidence_filename = f"{temporal_event.event_id}_evidence.png"
                heatmap_filename = f"{temporal_event.event_id}_heatmap.png"

                evidence_path = self.evidence_dir / evidence_filename
                heatmap_path = self.heatmap_dir / heatmap_filename

                self._save_evidence_image(roi_crop, bbox, evidence_path, damages)
                self._save_heatmap(anomaly_map, heatmap_path)

            cv_event = QualityCVEvent.from_temporal_event(
                temporal_event=temporal_event,
                evidence_path=str(evidence_path),
                heatmap_path=str(heatmap_path),
                product_id=product_id,
            )

            self.event_logger.log_event(cv_event)
            events_to_emit.append(cv_event)

            logger.info(
                f"Temporal event triggered: {cv_event.decision} "
                f"(persistence: {len(temporal_event.anomaly_scores)} frames)"
            )

        return None, events_to_emit

    # ------------------------------------------------------------------
    # Evidence rendering
    # ------------------------------------------------------------------
    def _save_evidence_image(
        self,
        image: np.ndarray,
        bbox: List[int],
        filepath: Path,
        damages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Save evidence image with bounding box overlay and damage annotations."""
        vis_image = image.copy()

        # Draw anomaly bounding box (red)
        if bbox and len(bbox) == 4:
            x, y, w, h = bbox
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Draw damage detections (color-coded by severity)
        if damages:
            color_map = {
                "high": (0, 0, 255),     # Red
                "medium": (0, 165, 255),  # Orange
                "low": (0, 255, 255),     # Yellow
            }
            for dmg in damages:
                x1, y1, x2, y2 = dmg["xyxy"]
                color = color_map.get(dmg.get("severity", "low"), (255, 255, 0))
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

                label = f"{dmg['class_name']} {dmg['conf']:.2f}"
                font_scale = 0.4
                thickness = 1
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.rectangle(vis_image, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
                cv2.putText(
                    vis_image, label, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness,
                )

        cv2.imwrite(str(filepath), vis_image)

    def _save_heatmap(self, anomaly_map: np.ndarray, filepath: Path) -> None:
        """Save anomaly heatmap as color visualization."""
        # Normalize to 0-255
        heatmap_norm = cv2.normalize(anomaly_map, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_uint8 = heatmap_norm.astype(np.uint8)

        # Apply colormap
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        cv2.imwrite(str(filepath), heatmap_color)

    def get_inspection_stats(self) -> Dict[str, Any]:
        """Get statistics about inspections performed."""
        events = self.event_logger.load_events()

        decision_counts = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
        severity_counts = {"low": 0, "medium": 0, "high": 0, "unknown": 0}

        for event in events:
            decision_counts[event.decision] += 1
            severity_counts[event.severity] += 1

        return {
            "total_inspections": len(events),
            "decision_distribution": decision_counts,
            "severity_distribution": severity_counts,
        }
