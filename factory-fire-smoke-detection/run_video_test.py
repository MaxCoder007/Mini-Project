#!/usr/bin/env python3
"""
Factory Scenario Video Generator & End-to-End Model Test Runner
for the Safety Fire & Smoke Hazard Specialist Module.

1. Synthesizes a 12-second (288 frames @ 24 FPS, 1280x720) factory CCTV video
   transitioning through:
     - Phase 1 (0.0s - 3.0s): Normal robotic assembly floor operation
     - Phase 2 (3.0s - 6.0s): Overheat smoke plume emerging from assembly cell
     - Phase 3 (6.0s - 9.5s): Active fire + dense smoke hazard
     - Phase 4 (9.5s - 12.0s): Suppression & clearance back to normal
2. Runs `FireSmokeDetector` (`models/best.pt` + `TemporalConfirmation`),
   `EventLogger`, and `to_platform_event()` across every frame.
3. Saves annotated video, keyframe strip, unified platform JSONL events,
   and JSON/Markdown test reports under `output/`.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from detection.fire_smoke_detector import FireSmokeDetector
from logging_system.event_logger import EventLogger

WIDTH, HEIGHT = 1280, 720
FPS = 24.0
TOTAL_FRAMES = 288  # 12.0 seconds


def _open_writer(path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Failed to create VideoWriter for {path}")


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def build_factory_scenario_video(scenes_dir: Path, output_video_path: Path) -> List[Dict[str, Any]]:
    """Build a realistic 12-second animated CCTV factory scenario MP4 video."""
    normal = cv2.resize(cv2.imread(str(scenes_dir / "factory_normal.jpg")), (WIDTH, HEIGHT)).astype(np.float32)
    smoke = cv2.resize(cv2.imread(str(scenes_dir / "factory_smoke.jpg")), (WIDTH, HEIGHT)).astype(np.float32)
    fire_smoke = cv2.resize(cv2.imread(str(scenes_dir / "factory_fire_smoke.jpg")), (WIDTH, HEIGHT)).astype(np.float32)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_writer(output_video_path, FPS, (WIDTH, HEIGHT))
    rng = np.random.RandomState(42)
    manifest: List[Dict[str, Any]] = []

    for idx in range(TOTAL_FRAMES):
        t_sec = idx / FPS

        if idx < 72:
            # Phase 1: Normal operation (0.0s - 3.0s)
            frame = normal.copy()
            phase = "normal"
        elif idx < 144:
            # Phase 2: Smoke emergence (3.0s - 6.0s)
            alpha = _smoothstep((idx - 72) / 24.0)
            frame = (1.0 - alpha) * normal + alpha * smoke
            # Subtle smoke plume shimmer
            if alpha > 0.3:
                pulse = 1.0 + 0.03 * np.sin(idx * 0.45)
                frame = np.clip(frame * pulse, 0, 255)
            phase = "smoke_hazard"
        elif idx < 228:
            # Phase 3: Active fire + smoke (6.0s - 9.5s)
            alpha = _smoothstep((idx - 144) / 18.0)
            frame = (1.0 - alpha) * smoke + alpha * fire_smoke
            # Subtle flame flicker modulation in the assembly cell region
            flicker = 1.0 + 0.045 * np.sin(idx * 0.9) + 0.025 * np.cos(idx * 1.7)
            roi_mask = np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)
            roi_mask[160:420, 560:840, 0] = 1.0
            frame = np.clip(frame * (1.0 - roi_mask) + (frame * flicker) * roi_mask, 0, 255)
            phase = "fire_and_smoke"
        else:
            # Phase 4: Suppression & return to normal (9.5s - 12.0s)
            alpha = _smoothstep((idx - 228) / 22.0)
            frame = (1.0 - alpha) * fire_smoke + alpha * normal
            phase = "suppressed_normal"

        # Add subtle CCTV camera sensor noise
        noise = rng.normal(0.0, 1.4, (HEIGHT, WIDTH, 3)).astype(np.float32)
        frame_u8 = np.clip(frame + noise, 0, 255).astype(np.uint8)

        # Subtle authentic bottom-left camera timestamp strip (non-intrusive)
        cv2.rectangle(frame_u8, (14, HEIGHT - 34), (330, HEIGHT - 10), (15, 18, 24), -1)
        cv2.putText(
            frame_u8,
            f"CAM-04 | AREA-4 ROBOTIC CELL | {t_sec:05.2f}s",
            (22, HEIGHT - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (205, 215, 225),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame_u8)
        manifest.append({"frame": idx, "timestamp_s": round(t_sec, 3), "expected_phase": phase})

    writer.release()
    return manifest


def main() -> None:
    print("=" * 72)
    print(" SAFETY FIRE & SMOKE DETECTOR - FACTORY SCENARIO VIDEO TEST")
    print("=" * 72)

    scenes_dir = BASE_DIR / "samples" / "scenes"
    scenario_video_path = BASE_DIR / "samples" / "factory_fire_smoke_scenario.mp4"
    output_dir = BASE_DIR / "output"
    media_dir = output_dir / "media"
    events_dir = output_dir / "events"
    evidence_dir = output_dir / "evidence"
    for d in (media_dir, events_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clear previous logs for clean test output
    legacy_log = events_dir / "legacy_events.jsonl"
    platform_log = events_dir / "safety_platform_events.jsonl"
    for p in (legacy_log, platform_log):
        if p.exists():
            p.unlink()

    # 1. Generate animated scenario video
    print(f"\n[1/3] Building factory scenario video: {scenario_video_path}")
    manifest = build_factory_scenario_video(scenes_dir, scenario_video_path)
    shutil.copy2(scenario_video_path, media_dir / scenario_video_path.name)
    print(f"      Created {len(manifest)} frames ({WIDTH}x{HEIGHT} @ {FPS:.0f} FPS, {len(manifest)/FPS:.1f}s)")

    # 2. Initialize FireSmokeDetector + EventLogger
    print("\n[2/3] Loading FireSmokeDetector (models/best.pt)...")
    detector = FireSmokeDetector(
        model_path=str(BASE_DIR / "models" / "best.pt"),
        confidence_threshold=0.25,
        frame_window=5,
        required_detections=3,
        image_size=640,
    )
    if not detector.load_model():
        raise RuntimeError(f"Failed to load model: {detector.last_error}")

    logger_legacy = EventLogger(log_path=str(legacy_log))

    # 3. Run inference frame-by-frame
    print("\n[3/3] Running inference & temporal confirmation across video...")
    cap = cv2.VideoCapture(str(scenario_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {scenario_video_path}")

    annotated_video_path = media_dir / "factory_fire_smoke_annotated.mp4"
    writer = _open_writer(annotated_video_path, FPS, (WIDTH, HEIGHT))

    status_counts: Counter[str] = Counter()
    raw_class_counts: Counter[str] = Counter()
    frame_records: List[Dict[str, Any]] = []
    platform_events: List[Dict[str, Any]] = []
    last_platform_type: str | None = None
    keyframes: Dict[str, np.ndarray] = {}
    keyframe_targets = {36: "phase1_normal", 118: "phase2_smoke", 190: "phase3_fire_smoke", 270: "phase4_cleared"}

    t0 = time.perf_counter()

    for idx in range(len(manifest)):
        ok, frame = cap.read()
        if not ok:
            break

        res = detector.detect(frame)
        status = res["status"]
        status_counts[status] += 1
        for det in res["detections"]:
            raw_class_counts[det["class"]] += 1

        # Log legacy state transitions
        logger_legacy.log_event(
            status=status,
            confidence=res["confidence"],
            fire_confidence=res["fire_confidence"],
            smoke_confidence=res["smoke_confidence"],
            object_count=res["object_count"],
        )

        # Emit unified platform event on confirmed state transitions
        p_event = detector.to_platform_event(res, camera_id="CAM-04")
        if p_event is not None and p_event["event_type"] != last_platform_type:
            ev_img = evidence_dir / f"event_{len(platform_events)+1:02d}_{p_event['event_type'].lower()}_f{idx:03d}.jpg"
            cv2.imwrite(str(ev_img), res["annotated_frame"])
            p_event["evidence_path"] = str(ev_img)
            platform_events.append(p_event)
            with open(platform_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(p_event) + "\n")
            last_platform_type = p_event["event_type"]
            print(
                f"      [EVENT] Frame {idx:03d} ({idx/FPS:05.2f}s) -> {p_event['event_type']} "
                f"(severity={p_event['severity']}, conf={p_event['confidence']:.2f})"
            )
        elif p_event is None:
            last_platform_type = None

        ann = res["annotated_frame"]
        writer.write(ann)

        if idx in keyframe_targets:
            keyframes[keyframe_targets[idx]] = ann.copy()

        frame_records.append(
            {
                "frame": idx,
                "timestamp_s": manifest[idx]["timestamp_s"],
                "expected_phase": manifest[idx]["expected_phase"],
                "confirmed_status": status,
                "fire_detected": res["fire_detected"],
                "smoke_detected": res["smoke_detected"],
                "fire_confirmed": res["fire_confirmed"],
                "smoke_confirmed": res["smoke_confirmed"],
                "fire_confidence": res["fire_confidence"],
                "smoke_confidence": res["smoke_confidence"],
                "inference_time_ms": res["inference_time_ms"],
            }
        )

    cap.release()
    writer.release()
    wall_s = time.perf_counter() - t0
    avg_inf_ms = detector.get_avg_inference_ms()

    # Build 2x2 keyframe visual strip
    strip_path = media_dir / "scenario_keyframes_strip.png"
    ordered_keys = ["phase1_normal", "phase2_smoke", "phase3_fire_smoke", "phase4_cleared"]
    tiles = [cv2.resize(keyframes[k], (640, 360)) for k in ordered_keys if k in keyframes]
    if len(tiles) == 4:
        top = np.hstack([tiles[0], tiles[1]])
        bot = np.hstack([tiles[2], tiles[3]])
        cv2.imwrite(str(strip_path), np.vstack([top, bot]))

    # Compute phase-level summary
    phase_breakdown: Dict[str, Counter[str]] = {}
    for rec in frame_records:
        ph = rec["expected_phase"]
        phase_breakdown.setdefault(ph, Counter())[rec["confirmed_status"]] += 1

    summary = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": str(BASE_DIR / "models" / "best.pt"),
        "model_classes": detector.class_names,
        "confidence_threshold": detector.confidence_threshold,
        "temporal_config": {
            "frame_window": detector.temporal_filter.frame_window,
            "required_detections": detector.temporal_filter.required_detections,
        },
        "video": {
            "path": str(scenario_video_path),
            "annotated_path": str(annotated_video_path),
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "total_frames": len(frame_records),
            "duration_seconds": round(len(frame_records) / FPS, 2),
        },
        "performance": {
            "total_wall_time_seconds": round(wall_s, 2),
            "effective_fps": round(len(frame_records) / max(wall_s, 1e-6), 2),
            "mean_inference_ms": round(avg_inf_ms, 2),
        },
        "confirmed_status_distribution": dict(status_counts),
        "raw_detections_by_class": dict(raw_class_counts),
        "phase_breakdown": {k: dict(v) for k, v in phase_breakdown.items()},
        "platform_events_emitted": len(platform_events),
        "platform_events": platform_events,
    }

    summary_json_path = output_dir / "video_test_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = output_dir / "VIDEO_TEST_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 🔥 Safety Fire & Smoke Factory Scenario Test Report\n\n")
        f.write(f"**Execution Timestamp:** {summary['execution_timestamp']}  \n")
        f.write(f"**Model:** `models/best.pt` (`{detector.class_names}`)  \n")
        f.write(f"**Temporal Confirmation:** `{detector.temporal_filter.required_detections}/{detector.temporal_filter.frame_window}` sliding window  \n")
        f.write(f"**Scenario Video:** `{scenario_video_path.name}` ({WIDTH}x{HEIGHT} @ {FPS:.0f} FPS, {len(frame_records)} frames / {len(frame_records)/FPS:.1f}s)  \n")
        f.write(f"**Wall Time:** {wall_s:.2f}s ({summary['performance']['effective_fps']:.1f} FPS, mean model inference {avg_inf_ms:.1f} ms/frame)  \n\n")

        f.write("## 📊 Phase-by-Phase Confirmed State Breakdown\n\n")
        f.write("| Scenario Phase | Time Window | Confirmed Status Counts |\n")
        f.write("|---|---|---|\n")
        windows = {
            "normal": "0.0s – 3.0s (frames 0–71)",
            "smoke_hazard": "3.0s – 6.0s (frames 72–143)",
            "fire_and_smoke": "6.0s – 9.5s (frames 144–227)",
            "suppressed_normal": "9.5s – 12.0s (frames 228–287)",
        }
        for ph, cts in phase_breakdown.items():
            ct_str = ", ".join(f"{k}: {v}" for k, v in cts.items())
            f.write(f"| `{ph}` | {windows.get(ph, '')} | {ct_str} |\n")

        f.write("\n## 🚨 Unified Platform Safety Events Emitted\n\n")
        f.write("| # | Event Type | Severity | Confidence | Timestamp | Evidence |\n")
        f.write("|---:|---|---|---:|---|---|\n")
        for idx_ev, ev in enumerate(platform_events, 1):
            ev_name = Path(ev["evidence_path"]).name
            f.write(
                f"| {idx_ev} | `{ev['event_type']}` | **{ev['severity']}** | {ev['confidence']:.2f} | "
                f"{ev['timestamp']} | [{ev_name}](evidence/{ev_name}) |\n"
            )

        f.write("\n## 🎬 Generated Artifacts\n\n")
        f.write("- **Input Factory Scenario Video:** [`factory_fire_smoke_scenario.mp4`](media/factory_fire_smoke_scenario.mp4)\n")
        f.write("- **Annotated Detection Video:** [`factory_fire_smoke_annotated.mp4`](media/factory_fire_smoke_annotated.mp4)\n")
        f.write("- **4-Phase Visual Keyframe Grid:** [`scenario_keyframes_strip.png`](media/scenario_keyframes_strip.png)\n")
        f.write("- **Platform Events JSONL:** [`safety_platform_events.jsonl`](events/safety_platform_events.jsonl)\n")
        f.write("- **Full JSON Summary:** [`video_test_summary.json`](video_test_summary.json)\n")

    print("\n" + "=" * 72)
    print(f" TEST COMPLETE! Wall time: {wall_s:.2f}s | Events emitted: {len(platform_events)}")
    print(f" Annotated Video: {annotated_video_path}")
    print(f" Report: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
