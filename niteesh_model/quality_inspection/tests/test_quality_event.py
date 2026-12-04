"""
Unit tests for the QualityCVEvent schema compatibility.
Ensures backward compatibility with Member 3 (Production Manager) after
adding damage detection metadata.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.events.quality_event import QualityCVEvent, QualityEventLogger
from src.postprocessing.decision_engine import QualityDecision


class TestQualityCVEventSchema:
    """Tests for the QualityCVEvent schema with new damage metadata."""

    def test_required_fields_present(self):
        event = QualityCVEvent()
        d = event.to_dict()
        required = [
            "event_id", "camera_id", "role", "task", "timestamp",
            "product_id", "anomaly_score", "decision", "severity",
            "bbox", "metadata",
        ]
        for field in required:
            assert field in d, f"Missing required field: {field}"

    def test_role_is_quality(self):
        event = QualityCVEvent()
        assert event.role == "quality"

    def test_from_inference_basic(self):
        event = QualityCVEvent.from_inference(
            camera_id="cam1",
            product_id="hood_42",
            anomaly_score=0.5,
            decision=QualityDecision.PASS,
        )
        assert event.camera_id == "cam1"
        assert event.decision == "PASS"
        assert event.severity == "low"
        assert event.anomaly_score == 0.5

    def test_from_inference_with_damage_metadata(self):
        """Verify new damage fields fit in existing metadata dict without schema breakage."""
        meta = {
            "detected_parts": [{"class_name": "Hood", "conf": 0.94, "xyxy": (63, 140, 387, 235)}],
            "primary_part": "Hood",
            "primary_part_conf": 0.94,
            "detected_damages": [
                {"class_name": "Dent", "conf": 0.45, "severity": "medium", "xyxy": (100, 150, 200, 190)},
            ],
            "damage_count": 1,
            "damage_severity": "medium",
            "damage_types": ["Dent"],
            "total_pipeline_latency_ms": 42.5,
        }
        event = QualityCVEvent.from_inference(
            camera_id="cam1",
            product_id="car_body",
            anomaly_score=1.5,
            decision=QualityDecision.REVIEW,
            bbox=[100, 150, 100, 40],
            metadata=meta,
        )

        assert event.decision == "REVIEW"
        assert event.severity == "medium"
        assert event.metadata["damage_count"] == 1
        assert event.metadata["primary_part"] == "Hood"
        assert len(event.metadata["detected_damages"]) == 1

    def test_validate_pass(self):
        event = QualityCVEvent.from_inference(
            camera_id="test",
            product_id="test",
            anomaly_score=0.0,
            decision=QualityDecision.PASS,
        )
        assert event.validate() is True

    def test_validate_fail_bad_decision(self):
        event = QualityCVEvent()
        event.decision = "INVALID"
        assert event.validate() is False

    def test_json_round_trip(self):
        event = QualityCVEvent.from_inference(
            camera_id="cam1",
            product_id="panel_A",
            anomaly_score=2.5,
            decision=QualityDecision.FAIL,
            bbox=[10, 20, 30, 40],
            metadata={"detected_damages": [{"class_name": "Broken part", "severity": "high"}]},
        )
        json_str = event.to_json()
        restored = QualityCVEvent.from_json(json_str)
        assert restored.to_dict() == event.to_dict()

    def test_json_round_trip_preserves_metadata_types(self):
        event = QualityCVEvent.from_inference(
            camera_id="c1",
            product_id="p1",
            anomaly_score=1.0,
            decision=QualityDecision.REVIEW,
            metadata={"damage_count": 3, "damage_types": ["Dent", "Scratch"]},
        )
        json_str = event.to_json()
        restored = QualityCVEvent.from_json(json_str)
        assert restored.metadata["damage_count"] == 3
        assert isinstance(restored.metadata["damage_types"], list)


class TestQualityEventLogger:
    """Tests for QualityEventLogger JSONL persistence."""

    def test_log_and_load(self, tmp_path):
        logger = QualityEventLogger(tmp_path / "events")
        event = QualityCVEvent.from_inference(
            camera_id="test",
            product_id="test",
            anomaly_score=0.0,
            decision=QualityDecision.PASS,
        )
        logger.log_event(event)
        events = logger.load_events()
        assert len(events) == 1
        assert events[0].event_id == event.event_id

    def test_clear_log(self, tmp_path):
        logger = QualityEventLogger(tmp_path / "events")
        event = QualityCVEvent.from_inference(
            camera_id="test",
            product_id="test",
            anomaly_score=0.0,
            decision=QualityDecision.PASS,
        )
        logger.log_event(event)
        logger.clear_log()
        events = logger.load_events()
        assert len(events) == 0
