"""
detection/temporal_confirmation.py
----------------------------------
Temporal confirmation mechanism to stabilize sensitive object detections.
Maintains a rolling sliding window of frame detection outcomes to filter out
isolated false positives while preserving sensitivity to small fires and early flames.
"""

from collections import deque
from typing import Dict, Tuple


class TemporalConfirmation:
    """
    Applies sliding window temporal confirmation to fire and smoke detections.

    Example:
        FRAME_WINDOW = 5
        REQUIRED_DETECTIONS = 3
        Requires at least 3 detections out of the last 5 frames to confirm an emergency.
    """

    def __init__(self, frame_window: int = 5, required_detections: int = 3):
        if required_detections > frame_window:
            raise ValueError(
                f"required_detections ({required_detections}) cannot exceed frame_window ({frame_window})"
            )
        self.frame_window = max(1, frame_window)
        self.required_detections = max(1, required_detections)

        self._fire_history = deque(maxlen=self.frame_window)
        self._smoke_history = deque(maxlen=self.frame_window)

    def update(
        self, raw_fire_detected: bool, raw_smoke_detected: bool
    ) -> Tuple[bool, bool, str]:
        """
        Record instantaneous frame detection results and return confirmed states.

        Returns:
            Tuple[fire_confirmed (bool), smoke_confirmed (bool), status_string (str)]
        """
        self._fire_history.append(bool(raw_fire_detected))
        self._smoke_history.append(bool(raw_smoke_detected))

        fire_count = sum(self._fire_history)
        smoke_count = sum(self._smoke_history)

        fire_confirmed = fire_count >= self.required_detections
        smoke_confirmed = smoke_count >= self.required_detections

        if fire_confirmed and smoke_confirmed:
            status = "FIRE + SMOKE DETECTED"
        elif fire_confirmed:
            status = "FIRE DETECTED"
        elif smoke_confirmed:
            status = "SMOKE DETECTED"
        else:
            status = "NORMAL"

        return fire_confirmed, smoke_confirmed, status

    def get_stats(self) -> Dict[str, int]:
        """Return diagnostic metrics of current window buffer."""
        return {
            "fire_buffer_count": sum(self._fire_history),
            "smoke_buffer_count": sum(self._smoke_history),
            "window_size": self.frame_window,
            "required_detections": self.required_detections,
            "history_length": len(self._fire_history),
        }

    def reset(self):
        """Clears the temporal window."""
        self._fire_history.clear()
        self._smoke_history.clear()
