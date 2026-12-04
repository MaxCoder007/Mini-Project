import cv2
import numpy as np
from pathlib import Path

def generate_overhead_video(
    output_path: str = "samples/overhead_industrial_violations.mp4",
    width: int = 1280,
    height: int = 720,
    fps: float = 24.0
):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))

    img_dir = Path(r"C:\Users\heman\.gemini\antigravity\brain\70024c22-1485-4efc-a780-389a85e7e67f")
    img1_path = img_dir / "industrial_cctv_no_ppe_1_1795020406490.jpg"
    img2_path = img_dir / "industrial_assembly_no_ppe_2_1795020432159.jpg"

    img1 = cv2.imread(str(img1_path))
    img2 = cv2.imread(str(img2_path))

    def render_surveillance_pan(img, num_frames, start_crop, end_crop):
        """
        Simulates slow industrial CCTV / PTZ camera movement over an overhead view.
        start_crop / end_crop: (center_x_ratio, center_y_ratio, zoom_scale)
        """
        h, w, _ = img.shape
        frames = []
        for i in range(num_frames):
            alpha = i / max(1, num_frames - 1)
            # smooth cosine interpolation
            s = 0.5 * (1 - np.cos(alpha * np.pi))

            cx_r = start_crop[0] + s * (end_crop[0] - start_crop[0])
            cy_r = start_crop[1] + s * (end_crop[1] - start_crop[1])
            zoom = start_crop[2] + s * (end_crop[2] - start_crop[2])

            crop_h = int(h * zoom)
            crop_w = int(w * zoom)

            cx = int(cx_r * w)
            cy = int(cy_r * h)

            x1 = max(0, min(w - crop_w, cx - crop_w // 2))
            y1 = max(0, min(h - crop_h, cy - crop_h // 2))

            crop = img[y1:y1 + crop_h, x1:x1 + crop_w]
            frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)
            frames.append(frame)
        return frames

    all_frames = []

    # Scene 1: Overhead CCTV view of 3 steel fabrication workers (120 frames = 5 seconds)
    # Slow surveillance camera sweep from left workstation to center/right
    all_frames.extend(
        render_surveillance_pan(
            img1,
            num_frames=120,
            start_crop=(0.42, 0.48, 0.88),
            end_crop=(0.58, 0.52, 0.82)
        )
    )

    # Scene 2: Catwalk overhead view of assembly line workers with bare hands & heads (120 frames = 5 seconds)
    # Slow drift and subtle zoom into the workbench assembly area
    all_frames.extend(
        render_surveillance_pan(
            img2,
            num_frames=120,
            start_crop=(0.50, 0.45, 0.90),
            end_crop=(0.52, 0.55, 0.82)
        )
    )

    for frame in all_frames:
        writer.write(frame)
    writer.release()
    print(f"Generated overhead surveillance video: {output_path} ({len(all_frames)} frames, {width}x{height} @ {fps}fps)")

if __name__ == "__main__":
    generate_overhead_video()
