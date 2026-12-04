"""Run batched YOLO damage inference on every frame of a video."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate a video with car-damage detections.")
    parser.add_argument("--video", required=True, type=Path, help="Input video")
    parser.add_argument(
        "--weights", type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "yolo" / "yolo_cardd_damage.pt",
    )
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if not args.weights.is_file():
        parser.error(f"Model weights not found: {args.weights}")
    if not 0 <= args.conf <= 1 or args.batch < 1:
        parser.error("--conf must be between 0 and 1 and --batch must be positive")

    project_root = Path(__file__).resolve().parents[1]
    output = args.output or (
        project_root / "results" / "inspections" / f"{args.video.stem}_inspected.mp4"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = output.with_suffix(".json")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        parser.error(f"Could not create output video: {output}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model = YOLO(str(args.weights))
    palette = {
        "dent": (0, 165, 255),
        "scratch": (0, 0, 255),
        "crack": (255, 100, 0),
        "glass_shatter": (255, 0, 255),
        "lamp_broken": (0, 255, 255),
        "tire_flat": (255, 255, 0),
    }
    counts: Counter[str] = Counter()
    frame_reports: list[dict] = []
    processed = 0
    started = time.perf_counter()

    while True:
        batch_frames = []
        for _ in range(args.batch):
            ok, frame = cap.read()
            if not ok:
                break
            batch_frames.append(frame)
        if not batch_frames:
            break

        predictions = model.predict(
            source=batch_frames,
            imgsz=args.imgsz,
            conf=args.conf,
            batch=args.batch,
            device=args.device,
            verbose=False,
        )
        for frame, prediction in zip(batch_frames, predictions):
            detections = []
            boxes = prediction.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls.item())
                    class_name = prediction.names.get(class_id, f"class_{class_id}")
                    confidence = float(box.conf.item())
                    x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy[0].tolist()]
                    color = palette.get(class_name, (0, 255, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} {confidence:.2f}"
                    (text_w, text_h), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                    )
                    label_top = max(0, y1 - text_h - 7)
                    cv2.rectangle(frame, (x1, label_top), (x1 + text_w + 6, y1), color, -1)
                    cv2.putText(
                        frame, label, (x1 + 3, max(text_h + 1, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA,
                    )
                    detections.append({
                        "class_name": class_name,
                        "confidence": round(confidence, 4),
                        "bbox_xyxy": [x1, y1, x2, y2],
                    })
                    counts[class_name] += 1

            processed += 1
            cv2.rectangle(frame, (12, 12), (350, 48), (20, 20, 20), -1)
            cv2.putText(
                frame, f"Quality inspection | frame {processed}/{expected_frames}",
                (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
            )
            writer.write(frame)
            frame_reports.append({"frame": processed - 1, "detections": detections})

        logging.info("Processed %d/%d frames", processed, expected_frames)

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - started
    report = {
        "input_video": str(args.video.resolve()),
        "model": str(args.weights.resolve()),
        "confidence_threshold": args.conf,
        "image_size": args.imgsz,
        "device": args.device,
        "video": {"width": width, "height": height, "fps": fps, "duration_seconds": processed / fps},
        "frames_processed": processed,
        "inference_wall_time_seconds": round(elapsed, 2),
        "mean_processing_fps": round(processed / max(elapsed, 1e-9), 3),
        "detection_counts_by_class": dict(counts),
        "frames": frame_reports,
        "output_video": str(output.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logging.info("Annotated video: %s", output)
    logging.info("Detection report: %s", report_path)
    logging.info("Detection counts by class: %s", dict(counts))
    logging.info("Processed %d frames in %.1f seconds", processed, elapsed)


if __name__ == "__main__":
    main()
