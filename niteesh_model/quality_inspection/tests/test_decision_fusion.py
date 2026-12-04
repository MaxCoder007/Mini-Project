"""
Unit tests for the decision fusion logic in QualityInspectionPipeline.
Tests the _make_decision method that fuses anomaly score + damage detections.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.postprocessing.decision_engine import QualityDecision


def _make_decision(anomaly_score: float, damages: list, pass_threshold=1.0, fail_threshold=2.0):
    """
    Standalone replica of QualityInspectionPipeline._make_decision for unit testing
    without needing a PatchCore checkpoint.
    """
    # Base decision from anomaly score
    if anomaly_score < pass_threshold:
        decision = QualityDecision.PASS
    elif anomaly_score >= fail_threshold:
        decision = QualityDecision.FAIL
    else:
        decision = QualityDecision.REVIEW

    # Upgrade based on damage detections
    if damages:
        high_count = sum(1 for d in damages if d.get("severity") == "high")
        med_count = sum(1 for d in damages if d.get("severity") == "medium")

        if high_count > 0:
            decision = QualityDecision.FAIL
        elif med_count >= 2:
            decision = QualityDecision.FAIL
        elif med_count >= 1 and decision == QualityDecision.PASS:
            decision = QualityDecision.REVIEW

    severity_map = {
        QualityDecision.PASS: "low",
        QualityDecision.REVIEW: "medium",
        QualityDecision.FAIL: "high",
    }
    return decision, severity_map.get(decision, "unknown")


class TestDecisionFusion:
    """Exhaustive tests for the decision fusion logic."""

    def test_clean_part_passes(self):
        decision, severity = _make_decision(0.5, [])
        assert decision == QualityDecision.PASS
        assert severity == "low"

    def test_anomaly_only_review(self):
        decision, severity = _make_decision(1.5, [])
        assert decision == QualityDecision.REVIEW
        assert severity == "medium"

    def test_anomaly_only_fail(self):
        decision, severity = _make_decision(3.0, [])
        assert decision == QualityDecision.FAIL
        assert severity == "high"

    def test_one_high_damage_forces_fail(self):
        damages = [{"class_name": "Broken part", "severity": "high", "conf": 0.4}]
        decision, severity = _make_decision(0.5, damages)
        assert decision == QualityDecision.FAIL
        assert severity == "high"

    def test_two_medium_damages_forces_fail(self):
        damages = [
            {"class_name": "Dent", "severity": "medium", "conf": 0.35},
            {"class_name": "Scratch", "severity": "medium", "conf": 0.30},
        ]
        decision, severity = _make_decision(0.5, damages)
        assert decision == QualityDecision.FAIL

    def test_one_medium_damage_upgrades_pass_to_review(self):
        damages = [{"class_name": "Dent", "severity": "medium", "conf": 0.35}]
        decision, severity = _make_decision(0.5, damages)
        assert decision == QualityDecision.REVIEW
        assert severity == "medium"

    def test_one_medium_damage_keeps_review(self):
        damages = [{"class_name": "Dent", "severity": "medium", "conf": 0.35}]
        decision, _ = _make_decision(1.5, damages)  # Already REVIEW from score
        assert decision == QualityDecision.REVIEW

    def test_low_severity_damage_no_change(self):
        damages = [{"class_name": "Paint chip", "severity": "low", "conf": 0.22}]
        decision, _ = _make_decision(0.5, damages)
        assert decision == QualityDecision.PASS

    def test_mixed_severities(self):
        damages = [
            {"class_name": "Scratch", "severity": "low", "conf": 0.2},
            {"class_name": "Broken part", "severity": "high", "conf": 0.5},
        ]
        decision, _ = _make_decision(0.3, damages)
        assert decision == QualityDecision.FAIL

    def test_empty_damages_with_high_anomaly(self):
        decision, _ = _make_decision(5.0, [])
        assert decision == QualityDecision.FAIL
