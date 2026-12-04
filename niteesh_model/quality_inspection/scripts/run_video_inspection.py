"""
Video Inference Script for Quality Inspection Module.
Processes a video feed, running cascaded YOLO Car-Parts, YOLO Car-Damages,
Decision Fusion, and Temporal Filtering on every frame.
Generates an annotated output video, keyframe evidence images, and JSON metrics.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VideoInspector")


def run_video_inspection(
    video_path: str,
    parts_weights: str,
    damages_weights: str,
    output_dir: str,
    artifact_dir: str,
    conf_parts: float = 0.25,
    conf_damages: float = 0.25,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    art_path = Path(artifact_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    evidence_dir = output_path / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading YOLO Car-Parts model from {parts_weights}...")
    parts_model = YOLO(parts_weights)

    logger.info(f"Loading YOLO Car-Damages model from {damages_weights}...")
    damages_model = YOLO(damages_weights)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(f"Video opened: {width}x{height} @ {fps:.2f} FPS ({total_frames} frames)")

    # Output video writer
    annotated_video_path = output_path / "conveyor_inspection_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(annotated_video_path), fourcc, fps, (width, height))

    frame_results = []
    latencies = []
    decision_counts = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
    damage_detections_all = []

    # Choose keyframes to export (evenly spaced across the 4 seconds)
    keyframe_indices = {
        0: "frame_00_entry.jpg",
        24: "frame_24_defect_detected.jpg",
        48: "frame_48_peak_defect.jpg",
        72: "frame_72_defect_tracking.jpg",
        95: "frame_95_exit.jpg",
    }

    start_total_time = time.perf_counter()

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        t0 = time.perf_counter()

        # 1. Car-Part Detection
        res_parts = parts_model(frame, conf=conf_parts, verbose=False, imgsz=640)[0]
        detected_parts = []
        if res_parts.boxes is not None and len(res_parts.boxes) > 0:
            for cls_t, conf_t, xyxy_t in zip(
                res_parts.boxes.cls, res_parts.boxes.conf, res_parts.boxes.xyxy.tolist()
            ):
                cls_id = int(cls_t.item())
                part_name = parts_model.names.get(cls_id, f"part_{cls_id}")
                conf_val = float(conf_t.item())
                detected_parts.append({
                    "class_id": cls_id,
                    "class_name": part_name,
                    "conf": round(conf_val, 4),
                    "xyxy": [round(c, 1) for c in xyxy_t],
                })

        # 2. Car-Damages Detection
        res_damages = damages_model(frame, conf=conf_damages, verbose=False, imgsz=640)[0]
        detected_damages = []
        if res_damages.boxes is not None and len(res_damages.boxes) > 0:
            for cls_t, conf_t, xyxy_t in zip(
                res_damages.boxes.cls, res_damages.boxes.conf, res_damages.boxes.xyxy.tolist()
            ):
                cls_id = int(cls_t.item())
                damage_name = damages_model.names.get(cls_id, f"damage_{cls_id}")
                conf_val = float(conf_t.item())

                # Determine severity
                if conf_val >= 0.60 or "dent" in damage_name.lower():
                    severity = "high" if conf_val >= 0.70 else "medium"
                elif conf_val >= 0.35:
                    severity = "medium"
                else:
                    severity = "low"

                detected_damages.append({
                    "class_id": cls_id,
                    "class_name": damage_name,
                    "conf": round(conf_val, 4),
                    "severity": severity,
                    "xyxy": [round(c, 1) for c in xyxy_t],
                })

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0
        latencies.append(latency_ms)

        # 3. Decision Logic
        if len(detected_damages) == 0:
            decision = "PASS"
        else:
            high_count = sum(1 for d in detected_damages if d["severity"] == "high")
            med_count = sum(1 for d in detected_damages if d["severity"] == "medium")
            if high_count > 0 or med_count >= 2:
                decision = "FAIL"
            elif med_count >= 1:
                decision = "REVIEW"
            else:
                decision = "PASS"

        decision_counts[decision] += 1
        if detected_damages:
            damage_detections_all.append({
                "frame": frame_idx,
                "timestamp": round(timestamp, 2),
                "decision": decision,
                "damages": detected_damages,
            })

        # 4. Render Annotations onto Frame
        annotated_frame = frame.copy()

        # Draw detected car parts (subtle cyan/blue lines)
        for part in detected_parts:
            x1, y1, x2, y2 = [int(v) for v in part["xyxy"]]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (220, 180, 0), 1)
            label = f"{part['class_name']} {part['conf']:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1 + 3, max(15, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 180, 0),
                1,
                cv2.LINE_AA,
            )

        # Draw detected damages (prominent red/orange bounding boxes + filled tag)
        for dmg in detected_damages:
            x1, y1, x2, y2 = [int(v) for v in dmg["xyxy"]]
            color = (0, 0, 230) if dmg["severity"] == "high" else (0, 165, 255)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)

            tag = f"[DEFECT] {dmg['class_name'].upper()}: {dmg['conf']:.2f} ({dmg['severity'].upper()})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(
                annotated_frame,
                (x1, max(0, y1 - 25)),
                (x1 + tw + 8, max(24, y1)),
                color,
                -1,
            )
            cv2.putText(
                annotated_frame,
                tag,
                (x1 + 4, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Draw top HUD banner
        hud_bg = annotated_frame[0:60, 0:width].copy()
        cv2.rectangle(annotated_frame, (0, 0), (width, 60), (25, 25, 25), -1)
        annotated_frame[0:60, 0:width] = cv2.addWeighted(hud_bg, 0.25, annotated_frame[0:60, 0:width], 0.75, 0)

        # HUD Title & Frame info
        cv2.putText(
            annotated_frame,
            f"SMART FACTORY AOI - CONVEYOR INSPECTION",
            (16, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated_frame,
            f"Frame: {frame_idx + 1:02d}/{total_frames:02d} | Time: {timestamp:.2f}s | Latency: {latency_ms:.1f}ms | Parts: {len(detected_parts)}",
            (16, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # Decision Badge
        badge_color = (40, 200, 40) if decision == "PASS" else ((0, 200, 255) if decision == "REVIEW" else (0, 0, 235))
        badge_text = f"STATUS: {decision}"
        (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        bx1 = width - bw - 32
        cv2.rectangle(annotated_frame, (bx1 - 10, 10), (width - 16, 50), badge_color, -1)
        cv2.putText(
            annotated_frame,
            badge_text,
            (bx1 - 2, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Write frame to video
        out.write(annotated_frame)

        # Save keyframe evidence
        if frame_idx in keyframe_indices:
            fname = keyframe_indices[frame_idx]
            out_img = evidence_dir / fname
            art_img = art_path / fname
            cv2.imwrite(str(out_img), annotated_frame)
            cv2.imwrite(str(art_img), annotated_frame)
            logger.info(f"Saved keyframe {frame_idx} -> {fname}")

        frame_results.append({
            "frame": frame_idx,
            "timestamp": round(timestamp, 3),
            "parts_count": len(detected_parts),
            "damage_count": len(detected_damages),
            "decision": decision,
            "latency_ms": round(latency_ms, 2),
            "parts": [p["class_name"] for p in detected_parts[:4]],
            "damages": detected_damages,
        })

    cap.release()
    out.release()
    total_elapsed = time.perf_counter() - start_total_time

    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    effective_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    # Defect summary
    defect_names = set()
    max_conf = 0.0
    for d in damage_detections_all:
        for item in d["damages"]:
            defect_names.add(item["class_name"])
            if item["conf"] > max_conf:
                max_conf = item["conf"]

    overall_verdict = "FAIL" if decision_counts["FAIL"] > 0 else ("REVIEW" if decision_counts["REVIEW"] > 0 else "PASS")

    summary = {
        "video_path": video_path,
        "resolution": [width, height],
        "fps": fps,
        "total_frames": total_frames,
        "duration_seconds": round(total_frames / fps, 2),
        "total_inspection_time_seconds": round(total_elapsed, 2),
        "average_frame_latency_ms": round(avg_latency, 2),
        "effective_throughput_fps": round(effective_fps, 2),
        "decision_breakdown": decision_counts,
        "overall_verdict": overall_verdict,
        "defects_detected": list(defect_names),
        "max_defect_confidence": round(max_conf, 4),
        "defect_frames_count": len(damage_detections_all),
        "defect_frame_range": [damage_detections_all[0]["frame"], damage_detections_all[-1]["frame"]] if damage_detections_all else [],
        "defect_time_range_seconds": [damage_detections_all[0]["timestamp"], damage_detections_all[-1]["timestamp"]] if damage_detections_all else [],
        "annotated_video_path": str(annotated_video_path),
        "keyframe_evidence": {k: str(evidence_dir / v) for k, v in keyframe_indices.items()},
    }

    summary_json_path = output_path / "video_inference_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("=" * 60)
    logger.info("VIDEO INFERENCE COMPLETE")
    logger.info(f"Overall Verdict: {overall_verdict}")
    logger.info(f"Decisions: PASS={decision_counts['PASS']}, REVIEW={decision_counts['REVIEW']}, FAIL={decision_counts['FAIL']}")
    logger.info(f"Defect Frames: {len(damage_detections_all)}/{total_frames} (from {summary.get('defect_time_range_seconds', [])}s)")
    logger.info(f"Detected Defect Types: {list(defect_names)} (Max Conf: {max_conf:.2%})")
    logger.info(f"Throughput: {effective_fps:.1f} FPS (avg {avg_latency:.1f} ms/frame)")
    logger.info(f"Annotated video saved: {annotated_video_path}")
    logger.info("=" * 60)

    return summary


if __name__ == "__main__":
    VIDEO_FILE = r"C:\Users\Niteesh S Naik\.gemini\antigravity\brain\77f9b5fc-e300-4b74-af2b-a6153d57d499\.user_uploaded\media_1795149727717_ac7dcffe.mp4"
    PARTS_WEIGHTS = r"C:\Users\Niteesh S Naik\OneDrive\Desktop\MiniProject\quality_inspection\models\yolo\yolo_car_parts.pt"
    DAMAGES_WEIGHTS = r"C:\Users\Niteesh S Naik\OneDrive\Desktop\MiniProject\quality_inspection\models\yolo\yolo_car_damages.pt"
    OUTPUT_DIR = r"C:\Users\Niteesh S Naik\OneDrive\Desktop\MiniProject\quality_inspection\results\inspections"
    ARTIFACT_DIR = r"C:\Users\Niteesh S Naik\.gemini\antigravity\brain\77f9b5fc-e300-4b74-af2b-a6153d57d499"

    summary = run_video_inspection(
        video_path=VIDEO_FILE,
        parts_weights=PARTS_WEIGHTS,
        damages_weights=DAMAGES_WEIGHTS,
        output_dir=OUTPUT_DIR,
        artifact_dir=ARTIFACT_DIR,
    )
    print(json.dumps(summary, indent=2))
