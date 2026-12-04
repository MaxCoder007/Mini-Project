# Video Datasets & Inference Output Inventory

This directory contains all the input sample videos and the corresponding YOLO11n annotated detection videos generated during testing on CPU.

---

## 1. Input Sample Videos (`sample/` directory)

| File Name | Resolution | Frames | Description |
| :--- | :---: | :---: | :--- |
| `gemini.mp4` | 1280×720 | 240 | Factory workers baseline test video |
| `real_industrial_ppe1.mp4` | 1280×720 | 343 | Authentic factory surveillance footage |
| `sample_youtube.mp4` | 360×640 | 5,285 | Real construction site video (~2.9 minutes) |
| `ppe_negative_classes_sample.mp4` | 1280×720 | 240 | Violations targeting `no_helmet`, `no_gloves`, `no_goggle` |
| `overhead_industrial_violations.mp4` | 1280×720 | 240 | Overhead CCTV looking down at workers without PPE |
| `mixed_class_industrial_video.mp4` | 1280×720 | 240 | Side-by-side compliant vs non-compliant workers |
| `ppe_video2.mp4` | 1280×720 | 343 | CCTV worker surveillance footage |
| `ppe_video3.mp4` | 1280×720 | 343 | Construction site worker interaction footage |

---

## 2. Model Detection Output Videos (`output/` directory)

| Output File Name | Input Source | Inference Config | Key Detection Highlights |
| :--- | :--- | :---: | :--- |
| `gemini_annotated.mp4` | `gemini.mp4` | conf=0.25, imgsz=1280 | Baseline: 8,616 detections (helmets, vests, boots, workers) |
| `gemini_conf55_annotated.mp4` | `gemini.mp4` | conf=0.55, imgsz=1280 | High confidence: 7,024 detections (97%+ person/vest/helmet retention) |
| `real_industrial_ppe1_annotated.mp4` | `real_industrial_ppe1.mp4` | conf=0.25, imgsz=1280 | 100% temporal tracking stability for person, vest, and helmet |
| `sample_youtube_annotated.mp4` | `sample_youtube.mp4` | conf=0.25, imgsz=640 | 21,607 detections across 5,285 frames |
| `ppe_negative_classes_sample_annotated.mp4` | `ppe_negative_classes_sample.mp4` | conf=0.10, imgsz=1280 | 143 negative class detections (129 `no_helmet`, 14 `no_gloves`) |
| `overhead_industrial_violations_annotated.mp4` | `overhead_industrial_violations.mp4` | conf=0.15, imgsz=1280 | 1,216 safety violations (727 `no_gloves`, 489 `no_helmet`) |
| `mixed_class_industrial_video_annotated.mp4` | `mixed_class_industrial_video.mp4` | conf=0.15, imgsz=1280 | Comprehensive mix: 234 helmets vs 208 no_helmets, 462 gloves vs 171 no_gloves |
