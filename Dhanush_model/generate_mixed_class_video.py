import cv2
import numpy as np
from pathlib import Path

def generate_mixed_class_video(
    output_path: str = "samples/mixed_class_industrial_video.mp4",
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
    img1 = cv2.imread(str(img_dir / "factory_mixed_ppe_1795020802840.jpg"))
    img2 = cv2.imread(str(img_dir / "construction_mixed_ppe_1795020834456.jpg"))
    img3 = cv2.imread(str(img_dir / "industrial_cctv_no_ppe_1_1795020406490.jpg"))
    img4 = cv2.imread(str(img_dir / "worker_no_ppe_1795019307031.jpg"))

    def render_pan_zoom(img, num_frames, start_box, end_box):
        """
        start_box / end_box: (cx, cy, zoom) in normalized [0, 1] coords
        """
        h, w, _ = img.shape
        frames = []
        for i in range(num_frames):
            alpha = i / max(1, num_frames - 1)
            # smooth sinusoidal easing
            s = 0.5 * (1 - np.cos(alpha * np.pi))

            cx = start_box[0] + s * (end_box[0] - start_box[0])
            cy = start_box[1] + s * (end_box[1] - start_box[1])
            zoom = start_box[2] + s * (end_box[2] - start_box[2])

            crop_h = int(h * zoom)
            crop_w = int(w * zoom)

            x1 = max(0, min(w - crop_w, int(cx * w - crop_w // 2)))
            y1 = max(0, min(h - crop_h, int(cy * h - crop_h // 2)))

            crop = img[y1:y1 + crop_h, x1:x1 + crop_w]
            frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)
            frames.append(frame)
        return frames

    all_frames = []

    # Scene 1: Factory floor mixed PPE - 60 frames (helmet, vest, gloves, boots, person)
    all_frames.extend(render_pan_zoom(img1, 60, (0.45, 0.50, 0.88), (0.55, 0.52, 0.80)))

    # Scene 2: Construction job site mixed PPE - 60 frames (white helmet vs backwards cap)
    all_frames.extend(render_pan_zoom(img2, 60, (0.48, 0.48, 0.90), (0.52, 0.52, 0.82)))

    # Scene 3: Overhead CCTV view - 60 frames (triggers no_helmet, no_gloves, person)
    all_frames.extend(render_pan_zoom(img3, 60, (0.42, 0.50, 0.85), (0.58, 0.50, 0.80)))

    # Scene 4: Worker without PPE pan - 60 frames (triggers no_helmet, no_goggle, no_gloves)
    all_frames.extend(render_pan_zoom(img4, 60, (0.50, 0.25, 0.75), (0.50, 0.65, 0.85)))

    for f in all_frames:
        writer.write(f)
    writer.release()
    print(f"Generated mixed-class video: {output_path} ({len(all_frames)} frames, {width}x{height} @ {fps}fps)")

if __name__ == "__main__":
    generate_mixed_class_video()
