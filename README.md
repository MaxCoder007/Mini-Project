# Multi-Role Computer Vision AI Platform — Smart Factory Monitoring

A modular multi-role computer vision repository integrating four specialist perception modules aligned with the **Smart Factory Monitoring & Intelligent Industrial Inspection** architecture:

| Module Folder | Platform Role | Specialist Task & Model | Key Entrypoint |
|---|---|---|---|
| [`Dhanush_model/`](Dhanush_model/) | **Safety Officer** (PPE) | 11-class PPE & worker compliance detection (`YOLOv11n` — `Dhanush_model/model/best.pt`) | `python Dhanush_model/inference.py` |
| [`factory-fire-smoke-detection/`](factory-fire-smoke-detection/) | **Safety Officer** (Hazard) | Fire & smoke hazard detection + `3/5` temporal confirmation + unified event adapter (`YOLOv8n` — `factory-fire-smoke-detection/models/best.pt`) | `python factory-fire-smoke-detection/run_performance_benchmark.py` |
| [`niteesh_model/`](niteesh_model/) | **Quality Inspector** | Automotive component visual anomaly detection, localization, and `PASS`/`REVIEW`/`FAIL` scoring (`PatchCore`, `PaDiM`, `EfficientAD`) | `python niteesh_model/run_inspection.py` |
| [`satish_model/`](satish_model/) | **Production Manager** | 7-class automotive component detection, IoU tracking, line-crossing counting, and throughput (`YOLO` — `satish_model/runs/detect/models/production_7class_car_v1-2/weights/best.pt`) | `python satish_model/app.py` / `streamlit run satish_model/streamlit_app.py` |

---

## Quick Start

### 1. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install ultralytics opencv-python numpy pandas matplotlib psutil torch torchvision streamlit pytest
```

### 2. Run Each Specialist Module

- **Safety — PPE Detection (`Dhanush_model`):**
  ```powershell
  cd Dhanush_model
  python generate_mixed_class_video.py
  python inference.py -i samples/mixed_class_industrial_video.mp4
  ```
- **Safety — Fire & Smoke Detection & Benchmark (`factory-fire-smoke-detection`):**
  ```powershell
  cd factory-fire-smoke-detection
  python -m pytest -v
  python run_video_test.py
  python run_performance_benchmark.py
  ```
- **Quality Inspection (`niteesh_model`):**
  ```powershell
  cd niteesh_model
  python run_inspection.py
  ```
- **Production Counting & Monitoring (`satish_model`):**
  ```powershell
  cd satish_model
  python app.py
  # Or launch interactive dashboard:
  python -m streamlit run streamlit_app.py
  ```

---

## Notes on Large Video Files

All trained `.pt` model checkpoints (`<= 40 MB` each), source scene keyframes, evaluation charts, and Markdown/JSON/CSV reports are tracked in Git. Large `.mp4` sample and annotated output videos are excluded via `.gitignore` to keep the repository lightweight and GitHub-friendly; every runner script regenerates them deterministically on demand.
