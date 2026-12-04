"""
tests/test_temporal_confirmation.py
-----------------------------------
Unit tests for the temporal confirmation sliding window filter.
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection.temporal_confirmation import TemporalConfirmation


class TestTemporalConfirmation(unittest.TestCase):
    """Test suite for sliding window confirmation logic."""

    def setUp(self):
        # 5-frame sliding window, 3 detections required
        self.filter = TemporalConfirmation(frame_window=5, required_detections=3)

    def test_invalid_parameters(self):
        """Verifies that required_detections > frame_window raises ValueError."""
        with self.assertRaises(ValueError):
            TemporalConfirmation(frame_window=3, required_detections=5)

    def test_initial_state_is_normal(self):
        """Verifies initial state is NORMAL with no detections."""
        fire_conf, smoke_conf, status = self.filter.update(False, False)
        self.assertFalse(fire_conf)
        self.assertFalse(smoke_conf)
        self.assertEqual(status, "NORMAL")

    def test_single_frame_does_not_trigger_alert(self):
        """Ensures a single noisy frame is filtered out (false-positive rejection)."""
        fire_conf, smoke_conf, status = self.filter.update(True, False)
        self.assertFalse(fire_conf)
        self.assertFalse(smoke_conf)
        self.assertEqual(status, "NORMAL")

    def test_fire_confirmation(self):
        """Verifies that 3 fire detections in a 5-frame window triggers FIRE DETECTED."""
        # Frame 1: Fire
        self.filter.update(True, False)
        # Frame 2: Fire
        self.filter.update(True, False)
        # Frame 3: Fire -> Now 3 detections reached
        fire_conf, smoke_conf, status = self.filter.update(True, False)

        self.assertTrue(fire_conf)
        self.assertFalse(smoke_conf)
        self.assertEqual(status, "FIRE DETECTED")

    def test_smoke_confirmation(self):
        """Verifies that 3 smoke detections triggers SMOKE DETECTED."""
        self.filter.update(False, True)
        self.filter.update(False, True)
        fire_conf, smoke_conf, status = self.filter.update(False, True)

        self.assertFalse(fire_conf)
        self.assertTrue(smoke_conf)
        self.assertEqual(status, "SMOKE DETECTED")

    def test_dual_fire_and_smoke_confirmation(self):
        """Verifies that 3 fire AND 3 smoke triggers FIRE + SMOKE DETECTED."""
        for _ in range(3):
            self.filter.update(True, True)

        fire_conf, smoke_conf, status = self.filter.update(True, True)
        self.assertTrue(fire_conf)
        self.assertTrue(smoke_conf)
        self.assertEqual(status, "FIRE + SMOKE DETECTED")

    def test_clearance_back_to_normal(self):
        """Verifies that once fire clears for enough frames, status returns to NORMAL."""
        # Trigger fire
        for _ in range(3):
            self.filter.update(True, False)

        # Clear fire with 3 normal frames
        self.filter.update(False, False)
        self.filter.update(False, False)
        fire_conf, smoke_conf, status = self.filter.update(False, False)

        # In last 5 frames: [True, False, False, False, False] -> only 1 fire, below threshold of 3
        self.assertFalse(fire_conf)
        self.assertEqual(status, "NORMAL")

    def test_reset(self):
        """Verifies buffer reset functionality."""
        self.filter.update(True, True)
        self.filter.reset()
        stats = self.filter.get_stats()
        self.assertEqual(stats["fire_buffer_count"], 0)
        self.assertEqual(stats["smoke_buffer_count"], 0)


if __name__ == "__main__":
    unittest.main()
