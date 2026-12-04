"""
logging_system package
----------------------
Handles lightweight local event logging to JSONL files for fire and smoke alerts.
"""

from .event_logger import EventLogger

__all__ = ["EventLogger"]
