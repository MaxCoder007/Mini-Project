#!/usr/bin/env python3
"""
Portable Inference Interface for Construction-PPE YOLO11n Model.

Smart Factory Monitoring - Construction-PPE Detection Component.
Supports image, video, webcam, and directory inference with configurable
parameters, annotated media rendering, and YOLO-format label export.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

try:
    from Dhanush_model.ppe_temporal import PPETemporalManager
except ImportError:
    from ppe_temporal import PPETemporalManager

PPE_NEGATIVE_CLASSES = ("no_helmet", "no_goggle", "no_gloves", "no_boots")


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".flv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference using the Construction-PPE YOLO11n model."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        type=str,
        help="Path to input image, video, directory, or camera index (e.g. 0)."
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=None,
        help="Path to trained YOLO11n checkpoint (default: model/best.pt relative to package)."
    )
    parser.add_argument(
        "-c", "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)."
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45)."
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Inference image resolution (default: 1280)."
    )
    parser.add_argument(
        "-d", "--device",
        type=str,
        default=None,
        help="Computation device ('cuda', 'cpu', '0', etc.). Default: auto-select."
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default="output",
        help="Directory to save output files (default: output)."
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        default=True,
        help="Save annotated images/videos with bounding boxes (default: True)."
    )
    parser.add_argument(
        "--no-save-annotated",
        action="store_false",
        dest="save_annotated",
        help="Disable saving annotated media."
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        default=False,
        help="Save YOLO-format label text files with confidence scores."
    )
    parser.add_argument(
        "--class-mapping",
        type=str,
        default=None,
        help="Path to class mapping JSON (default: config/class_mapping.json)."
    )
    parser.add_argument(
        "--confirm-window",
        type=int,
        default=5,
        help="Sliding window length for temporal PPE confirmation (default: 5)."
    )
    parser.add_argument(
        "--confirm-min",
        type=int,
        default=3,
        help="Minimum negative hits inside confirm-window to confirm alert (default: 3)."
    )
    parser.add_argument(
        "--cooldown-frames",
        type=int,
        default=120,
        help="Per-track, per-class alert cooldown in frames (default: 120)."
    )
    parser.add_argument(
        "--iou-track",
        type=float,
        default=0.20,
        help="IoU / spatial similarity threshold for PPE subject tracking across frames (default: 0.20)."
    )
    parser.add_argument(
        "--no-temporal",
        action="store_true",
        default=False,
        help="Disable temporal confirmation and cooldown filtering (raw frame decisions)."
    )
    return parser.parse_args()


def resolve_device(requested_device: str | None) -> str:
    if requested_device is not None and requested_device.strip():
        return requested_device.strip()
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def load_class_mapping(mapping_path: Path, model_names: dict) -> dict[int, str]:
    if mapping_path.is_file():
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {int(k): str(v) for k, v in data.items()}
        except Exception as e:
            print(f"[Warning] Failed to load {mapping_path}: {e}. Using model default names.")
    return {int(k): str(v) for k, v in model_names.items()}


def process_image(
    image_path: Path,
    model: YOLO,
    class_map: dict[int, str],
    output_dir: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    save_annotated: bool,
    save_txt: bool,
    counts: Counter
) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[Error] Could not read image: {image_path}")
        return

    results = model.predict(
        source=img,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    labels_to_save = []
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls.item())
            score = float(box.conf.item())
            counts[cls_id] += 1
            if save_txt:
                xywhn = box.xywhn[0].tolist()
                labels_to_save.append(
                    f"{cls_id} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f} {score:.4f}"
                )

    if save_annotated:
        annotated_img = result.plot()
        out_media_dir = output_dir / "media"
        out_media_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_media_dir / image_path.name
        cv2.imwrite(str(out_path), annotated_img)

    if save_txt:
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        txt_path = labels_dir / f"{image_path.stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            for line in labels_to_save:
                f.write(line + "\n")


def process_video_or_stream(
    source: str | int,
    model: YOLO,
    class_map: dict[int, str],
    output_dir: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    save_annotated: bool,
    save_txt: bool,
    counts: Counter,
    is_webcam: bool = False,
    temporal_manager: PPETemporalManager | None = None,
) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Error] Unable to open video source: {source}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else -1

    writer = None
    if save_annotated:
        out_media_dir = output_dir / "media"
        out_media_dir.mkdir(parents=True, exist_ok=True)
        stem = f"webcam_{source}" if is_webcam else Path(str(source)).stem
        out_path = out_media_dir / f"{stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            # Fallback codec if mp4v is not supported by environment
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    labels_dir = output_dir / "labels" if save_txt else None
    if labels_dir:
        labels_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    source_name = f"webcam_{source}" if is_webcam else Path(str(source)).stem

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )
            result = results[0]
            boxes = result.boxes

            labels_to_save = []
            raw_dets = []
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls.item())
                    score = float(box.conf.item())
                    counts[cls_id] += 1
                    cls_name = class_map.get(cls_id, str(cls_id))
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    raw_dets.append({"class_name": cls_name, "confidence": score, "bbox": [x1, y1, x2, y2]})
                    if save_txt:
                        xywhn = box.xywhn[0].tolist()
                        labels_to_save.append(
                            f"{cls_id} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f} {score:.4f}"
                        )

            stab_res = None
            if temporal_manager is not None:
                stab_res = temporal_manager.update(raw_dets, PPE_NEGATIVE_CLASSES, frame_index=frame_idx)
                for alert_det in stab_res["alert_hits"]:
                    print(
                        f"[PPE ALERT] Frame {frame_idx} | Track #{alert_det['track_id']} | "
                        f"{alert_det['class_name']} ({alert_det['confirm_count']}/{alert_det['confirm_window']} frames, "
                        f"conf={alert_det['confidence']:.2f})"
                    )

            if save_annotated and writer is not None:
                if stab_res is not None:
                    annotated_frame = frame.copy()
                    for det in stab_res["detections"]:
                        dx1, dy1, dx2, dy2 = [int(round(v)) for v in det["bbox"]]
                        tid_tag = f"#{det['track_id']} " if det.get("track_id") is not None else ""
                        if det.get("confirmed"):
                            col = (35, 45, 245)
                            lbl = f"[{'COOLDOWN' if det.get('in_cooldown') else 'CONFIRMED'}] {tid_tag}{det['class_name']} {det['confidence']*100:.0f}%"
                        elif det.get("confirm_count") is not None:
                            col = (0, 165, 255)
                            lbl = f"[VERIFY {det['confirm_count']}/{det['confirm_window']}] {tid_tag}{det['class_name']} {det['confidence']*100:.0f}%"
                        else:
                            col = (60, 210, 110)
                            lbl = f"{tid_tag}{det['class_name']} {det['confidence']*100:.0f}%"
                        cv2.rectangle(annotated_frame, (dx1, dy1), (dx2, dy2), col, 2)
                        cv2.putText(annotated_frame, lbl, (dx1, max(18, dy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                else:
                    annotated_frame = result.plot()
                writer.write(annotated_frame)

            if save_txt and labels_dir:
                txt_path = labels_dir / f"{source_name}_frame_{frame_idx:06d}.txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    for line in labels_to_save:
                        f.write(line + "\n")

            if frame_idx % 50 == 0:
                if total_expected > 0:
                    print(f"Processed {frame_idx}/{total_expected} frames...")
                else:
                    print(f"Processed {frame_idx} frames...")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return frame_idx


def print_summary(
    counts: Counter,
    class_map: dict[int, str],
    total_frames: int | None,
    output_dir: Path,
    save_annotated: bool,
    save_txt: bool,
    temporal_manager: PPETemporalManager | None = None,
) -> None:
    print("\n" + "=" * 50)
    print("        CONSTRUCTION-PPE INFERENCE SUMMARY        ")
    print("=" * 50)
    if total_frames is not None:
        print(f"Total video frames processed: {total_frames}")

    print("\n--- Per-Class Detection Counts ---")
    total_detections = sum(counts.values())
    for cls_id in sorted(class_map.keys()):
        cls_name = class_map[cls_id]
        count = counts[cls_id]
        print(f"  [{cls_id:2d}] {cls_name:12s} : {count:6d}")
    print(f"  Total detections : {total_detections:6d}")

    if temporal_manager is not None:
        print("\n--- Temporal Confirmation & Cooldown Summary ---")
        print(f"  Confirmed Alert Events  : {temporal_manager.confirmed_event_count}")
        print(f"  Transients Suppressed   : {temporal_manager.suppressed_transient_count}")
        print(f"  Cooldown Suppressed     : {temporal_manager.suppressed_cooldown_count}")

    print("\n--- Output Locations ---")
    if save_annotated:
        print(f"  Annotated media : {output_dir / 'media'}")
    if save_txt:
        print(f"  Prediction labels: {output_dir / 'labels'}")
    print("=" * 50 + "\n")


def main() -> None:
    args = parse_args()
    package_root = Path(__file__).resolve().parent

    model_path = Path(args.model) if args.model else (package_root / "model" / "best.pt")
    if not model_path.is_file():
        print(f"[Error] Model checkpoint not found at: {model_path}")
        print("Please verify the package integrity or specify -m / --model.")
        sys.exit(1)

    mapping_path = (
        Path(args.class_mapping)
        if args.class_mapping
        else (package_root / "config" / "class_mapping.json")
    )

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("Loading Construction-PPE YOLO11n Model")
    print("=" * 50)
    print(f"Checkpoint : {model_path}")
    print(f"Device     : {device}")
    print(f"Image Size : {args.imgsz}")
    print(f"Confidence : {args.conf}")
    print(f"NMS IoU    : {args.iou}")
    print(f"Output Dir : {output_dir}")

    try:
        model = YOLO(str(model_path))
    except Exception as e:
        print(f"[Error] Failed to load model from {model_path}: {e}")
        sys.exit(1)

    class_map = load_class_mapping(mapping_path, model.names)

    counts = Counter()
    total_frames = None
    temporal_mgr = (
        None
        if args.no_temporal
        else PPETemporalManager(
            window_size=args.confirm_window,
            min_confirmations=args.confirm_min,
            cooldown_frames=args.cooldown_frames,
            iou_threshold=args.iou_track,
        )
    )

    input_str = args.input.strip()

    # Check for webcam input
    if input_str.isdigit():
        cam_idx = int(input_str)
        print(f"\nProcessing Webcam stream index: {cam_idx} (Press Ctrl+C to stop)...")
        total_frames = process_video_or_stream(
            source=cam_idx,
            model=model,
            class_map=class_map,
            output_dir=output_dir,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=device,
            save_annotated=args.save_annotated,
            save_txt=args.save_txt,
            counts=counts,
            is_webcam=True,
            temporal_manager=temporal_mgr,
        )
    else:
        input_path = Path(input_str)
        if not input_path.exists():
            print(f"[Error] Input path does not exist: {input_path}")
            sys.exit(1)

        if input_path.is_dir():
            print(f"\nProcessing directory: {input_path}")
            image_files = [p for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
            video_files = [p for p in input_path.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS]
            if not image_files and not video_files:
                print(f"[Warning] No supported image or video files found in: {input_path}")
                sys.exit(0)

            for img_p in image_files:
                process_image(
                    image_path=img_p,
                    model=model,
                    class_map=class_map,
                    output_dir=output_dir,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=device,
                    save_annotated=args.save_annotated,
                    save_txt=args.save_txt,
                    counts=counts,
                    temporal_manager=temporal_mgr,
                )
            for vid_p in video_files:
                frames_done = process_video_or_stream(
                    source=str(vid_p),
                    model=model,
                    class_map=class_map,
                    output_dir=output_dir,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=device,
                    save_annotated=args.save_annotated,
                    save_txt=args.save_txt,
                    counts=counts,
                    temporal_manager=temporal_mgr,
                )
                total_frames = (total_frames or 0) + frames_done

        elif input_path.suffix.lower() in IMAGE_EXTENSIONS:
            print(f"\nProcessing image: {input_path}")
            process_image(
                image_path=input_path,
                model=model,
                class_map=class_map,
                output_dir=output_dir,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                save_annotated=args.save_annotated,
                save_txt=args.save_txt,
                counts=counts,
                temporal_manager=temporal_mgr,
            )
        elif input_path.suffix.lower() in VIDEO_EXTENSIONS:
            print(f"\nProcessing video: {input_path}")
            total_frames = process_video_or_stream(
                source=str(input_path),
                model=model,
                class_map=class_map,
                output_dir=output_dir,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                save_annotated=args.save_annotated,
                save_txt=args.save_txt,
                counts=counts,
                temporal_manager=temporal_mgr,
            )
        else:
            print(f"[Error] Unsupported input file format: {input_path.suffix}")
            print(f"Supported image formats: {', '.join(sorted(IMAGE_EXTENSIONS))}")
            print(f"Supported video formats: {', '.join(sorted(VIDEO_EXTENSIONS))}")
            sys.exit(1)

    print_summary(
        counts=counts,
        class_map=class_map,
        total_frames=total_frames,
        output_dir=output_dir,
        save_annotated=args.save_annotated,
        save_txt=args.save_txt,
        temporal_manager=temporal_mgr,
    )


if __name__ == "__main__":
    main()
