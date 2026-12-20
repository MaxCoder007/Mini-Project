"""Generate a 10-second two-worker PPE sample video (Worker 1 with helmet, Worker 2 without helmet)."""

from pathlib import Path

import cv2
import numpy as np


def generate_two_workers_video(
    output_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: float = 24.0,
) -> Path:
    base_dir = Path(__file__).resolve().parent
    src_img_path = base_dir / "samples" / "scenes" / "two_workers_ppe.jpg"
    if not src_img_path.exists():
        raise FileNotFoundError(f"Source scene image not found: {src_img_path}")

    out_path = Path(output_path) if output_path else (base_dir / "samples" / "two_workers_helmet_vs_no_helmet.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(src_img_path))
    if img is None:
        raise RuntimeError(f"Could not decode image: {src_img_path}")
    h, w = img.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    def render_smooth_segment(num_frames: int, start_box, end_box):
        # box format: (cx_norm, cy_norm, crop_w_norm) preserving 16:9 aspect ratio
        frames = []
        aspect = width / float(height)
        for i in range(num_frames):
            t = i / max(1, num_frames - 1)
            s = 0.5 * (1.0 - np.cos(t * np.pi))

            cx = start_box[0] + s * (end_box[0] - start_box[0])
            cy = start_box[1] + s * (end_box[1] - start_box[1])
            w_frac = start_box[2] + s * (end_box[2] - start_box[2])

            crop_w = max(64, min(w, int(round(w * w_frac))))
            crop_h = max(64, min(h, int(round(crop_w / aspect))))
            crop_w = min(w, int(round(crop_h * aspect)))

            x1 = max(0, min(w - crop_w, int(round(cx * w - crop_w * 0.5))))
            y1 = max(0, min(h - crop_h, int(round(cy * h - crop_h * 0.5))))

            crop = img[y1 : y1 + crop_h, x1 : x1 + crop_w]
            frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)
            frames.append(frame)
        return frames

    all_frames = []
    # Segment 1 (120 frames / 5s): Gentle horizontal push into medium upper-body view keeping both workers clear
    all_frames.extend(render_smooth_segment(120, (0.49, 0.34, 0.62), (0.51, 0.32, 0.56)))
    # Segment 2 (120 frames / 5s): Smooth reverse pull-back slightly showing both workers' full upper gear
    all_frames.extend(render_smooth_segment(120, (0.51, 0.32, 0.56), (0.49, 0.35, 0.64)))

    try:
        for frm in all_frames:
            writer.write(frm)
    finally:
        writer.release()

    print(f"Generated {len(all_frames)}-frame video: {out_path} ({width}x{height} @ {fps}fps)")
    return out_path


if __name__ == "__main__":
    generate_two_workers_video()
