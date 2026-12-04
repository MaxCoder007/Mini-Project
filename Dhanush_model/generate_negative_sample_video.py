import cv2
import numpy as np
from pathlib import Path

def create_negative_sample_video(output_path: str = "samples/ppe_negative_classes_sample.mp4", width: int = 1280, height: int = 720, fps: float = 24.0):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))
    
    # Image sources
    img_dir = Path(r"C:\Users\heman\.gemini\antigravity\brain\70024c22-1485-4efc-a780-389a85e7e67f")
    img1 = cv2.imread(str(img_dir / "worker_no_ppe_1795019307031.jpg"))
    img2 = cv2.imread(str(img_dir / "ppe_violation_bare_head_worker_1795019380600.jpg"))
    img3 = cv2.imread(str(img_dir / "ppe_violation_bare_hands_wrench_1795019403280.jpg"))
    img4 = cv2.imread(str(img_dir / "ppe_violation_scaffold_workers_1795019440584.jpg"))

    def render_pan(img, num_frames, start_scale, end_scale, start_y_ratio, end_y_ratio, start_x_ratio=0.5, end_x_ratio=0.5):
        h, w, _ = img.shape
        frames = []
        for i in range(num_frames):
            alpha = i / max(1, num_frames - 1)
            # smooth cosine interpolation
            s_alpha = 0.5 * (1 - np.cos(alpha * np.pi))
            
            scale = start_scale + s_alpha * (end_scale - start_scale)
            crop_h = int(h * scale)
            crop_w = int(w * scale)
            
            y_r = start_y_ratio + s_alpha * (end_y_ratio - start_y_ratio)
            x_r = start_x_ratio + s_alpha * (end_x_ratio - start_x_ratio)
            
            y1 = max(0, min(h - crop_h, int(y_r * (h - crop_h))))
            x1 = max(0, min(w - crop_w, int(x_r * w - crop_w * 0.5)))
            
            crop = img[y1:y1+crop_h, x1:x1+crop_w]
            resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LANCZOS4)
            frames.append(resized)
        return frames

    all_frames = []

    # Scene 1: Full-body unequipped worker pan from head down (80 frames)
    # High frequency of no_helmet, no_gloves, no_goggle
    all_frames.extend(render_pan(img1, 80, start_scale=0.75, end_scale=0.85, start_y_ratio=0.0, end_y_ratio=0.8))

    # Scene 2: Bare head and face zoom/pan (80 frames)
    # Strong focus on no_helmet and no_goggle
    all_frames.extend(render_pan(img2, 80, start_scale=0.95, end_scale=0.75, start_y_ratio=0.0, end_y_ratio=0.25, start_x_ratio=0.5, end_x_ratio=0.52))

    # Scene 3: Bare hands wrench operation (40 frames)
    all_frames.extend(render_pan(img3, 40, start_scale=0.9, end_scale=0.8, start_y_ratio=0.1, end_y_ratio=0.3))

    # Scene 4: Scaffold workers with violation (baseball cap, no vest) (40 frames)
    all_frames.extend(render_pan(img4, 40, start_scale=0.85, end_scale=0.75, start_y_ratio=0.05, end_y_ratio=0.2, start_x_ratio=0.45, end_x_ratio=0.55))

    total = len(all_frames)
    for frame in all_frames:
        writer.write(frame)
    writer.release()
    print(f"Successfully generated {total}-frame video: {output_path} ({width}x{height} @ {fps}fps)")

if __name__ == "__main__":
    create_negative_sample_video()
