"""
logging_system/event_logger.py
------------------------------
Lightweight local event logging system for factory fire and smoke alerts.
Stores events in a structured JSONL (JSON Lines) file and retains an in-memory
buffer for instantaneous dashboard API queries.
"""

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("logging_system.event_logger")


class EventLogger:
    """
    Manages non-blocking append-only JSONL logging for significant system events.
    Avoids disk I/O thrashing by logging only state transitions and periodic alert heartbeats.
    """

    def __init__(self, log_path: str = "logs/events.jsonl", max_memory_events: int = 100):
        self.log_file = Path(log_path)
        self.max_memory_events = max_memory_events
        self._memory_events: deque = deque(maxlen=max_memory_events)
        self._lock = threading.Lock()

        # State transition tracking
        self.last_logged_status: Optional[str] = None
        self.last_logged_time: float = 0.0
        self.repeat_interval_sec: float = 10.0  # re-log continuous emergency every 10s

        # Ensure directory exists and load initial history
        self._init_storage()

    def _init_storage(self):
        """Ensures parent directory exists and pre-loads recent events if file exists."""
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            if self.log_file.exists():
                lines = []
                with open(self.log_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            lines.append(line)
                # Keep last N lines
                for l in lines[-self.max_memory_events:]:
                    try:
                        self._memory_events.append(json.loads(l))
                    except json.JSONDecodeError:
                        pass
        except Exception as e:
            logger.warning(f"Could not initialize event log storage: {e}")

    def should_log(self, current_status: str) -> bool:
        """Determines if the current detection status represents a meaningful event to log."""
        now = time.time()

        # If status transitioned (e.g., NORMAL -> FIRE DETECTED, or FIRE -> NORMAL)
        if current_status != self.last_logged_status:
            return True

        # If an active alert continues for longer than repeat_interval_sec
        if current_status != "NORMAL" and (now - self.last_logged_time) >= self.repeat_interval_sec:
            return True

        return False

    def log_event(
        self,
        status: str,
        confidence: float,
        fire_confidence: float = 0.0,
        smoke_confidence: float = 0.0,
        object_count: int = 0,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Logs an event if a transition occurred or threshold was met.
        Returns the logged event dictionary, or None if skipped.
        """
        with self._lock:
            if not force and not self.should_log(status):
                return None

            now = time.time()
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

            # Determine normalized event type
            if "FIRE" in status and "SMOKE" in status:
                event_type = "fire+smoke"
            elif "FIRE" in status:
                event_type = "fire"
            elif "SMOKE" in status:
                event_type = "smoke"
            elif "NORMAL" in status:
                event_type = "normal"
            else:
                event_type = "system"

            event_record = {
                "timestamp": timestamp,
                "type": event_type,
                "status": status,
                "confidence": round(float(confidence), 4),
                "confidence_percent": round(float(confidence) * 100, 1),
                "fire_confidence": round(float(fire_confidence), 4),
                "smoke_confidence": round(float(smoke_confidence), 4),
                "object_count": int(object_count),
            }

            # Update memory buffer
            self._memory_events.append(event_record)
            self.last_logged_status = status
            self.last_logged_time = now

            # Append to JSONL file
            try:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event_record) + "\n")
            except Exception as e:
                logger.error(f"Failed to write event to {self.log_file}: {e}")

            return event_record

    def get_recent_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Returns the most recent events, newest first."""
        with self._lock:
            events = list(self._memory_events)
            events.reverse()
            return events[:limit]
