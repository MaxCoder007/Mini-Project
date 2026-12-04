# Fire & Smoke Hazard Specialist Module (`safety` role sub-detector)

Lightweight YOLOv8n fire and smoke detection module pruned for integration into the **Multi-Role Computer Vision AI Platform for Smart Factory Monitoring**.

## Kept Components

- `models/best.pt` — Trained YOLOv8n weights (`{0: 'smoke', 1: 'fire'}`).
- `detection/fire_smoke_detector.py` — `FireSmokeDetector` OpenCV BGR frame detector + `to_platform_event()` unified event adapter.
- `detection/temporal_confirmation.py` — Sliding-window temporal persistence filter (`frame_window=5`, `required_detections=3`) to suppress single-frame false positives.
- `logging_system/event_logger.py` — Transition-based JSONL logger with cooldown suppression.
- `tests/` — Unit tests for detector contract, platform event conversion, and temporal filtering.

## Usage in the Multi-Role Platform

```python
from detection.fire_smoke_detector import FireSmokeDetector

detector = FireSmokeDetector(
    model_path="models/best.pt",
    confidence_threshold=0.25,
    frame_window=5,
    required_detections=3,
)
detector.load_model()

result = detector.detect(frame_bgr)
event = detector.to_platform_event(result, camera_id="cam_01")
```

## Run Tests

```powershell
python -m pytest -v
```
