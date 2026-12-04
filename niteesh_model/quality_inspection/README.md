# Quality Inspector Module

Industrial-grade visual quality inspection for automotive components in the Smart Factory Monitoring system.

## Overview

The Quality Inspector module provides automated optical inspection (AOI) for automotive manufacturing lines. It detects visual anomalies in components using state-of-the-art anomaly detection models and generates standardized quality events compatible with the multi-role Smart Factory system.

## Architecture

```
Camera / Frame / Image
    ↓
Stage 1: Car-Part ROI Detection (YOLO Car-Parts: 21 component classes)
    ↓
Stage 2: Damage Defect Detection (YOLO Car-Damages: 22 defect classes)
    ↓
Stage 3: High-Resolution Anomaly Detection (PatchCore / EfficientAD / PaDiM)
    ↓
Quality Decision Engine (PASS / REVIEW / FAIL — Fused Anomaly & Defect Severity)
    ↓
Temporal Validation (for video streams)
    ↓
Event Generation (Standardized CVEvent Schema compatible with Member 3)
    ↓
Evidence Generation (Multi-layer Bounding Boxes, Heatmaps, JSONL Audit)
```

## Features

- **Cascaded Two-Stage Detection**: Component ROI localization (21 car parts) + Supervised defect detection (22 damage classes) using YOLOv8
- **Multi-Model Anomaly Detection**: PatchCore, EfficientAD, PaDiM for micro-surface nominal component verification
- **Damage-Aware Decision Fusion**: Three-tier PASS/REVIEW/FAIL decisions combining calibrated anomaly thresholds with damage severity rules
- **Temporal Validation**: Frame-level persistence and duplicate-event suppression for video streams
- **Standardized Events**: CVEvent schema fully compatible with Safety Officer and Production Manager (Member 3)
- **REST API**: FastAPI endpoint for real-time single-image and video-frame inspection with dynamic configuration
- **Evidence Generation**: Color-coded part/damage bounding box overlays and anomaly heatmap saving
- **Comprehensive Unit Testing**: 53 automated unit tests covering conversion, detection, decision fusion, and event logging

## Project Structure

```
quality_inspection/
├── api/                    # FastAPI inference endpoint
│   ├── __init__.py
│   └── main.py
├── configs/                # Model and pipeline configurations
│   ├── patchcore.yaml
│   ├── efficientad.yaml
│   ├── padim.yaml
│   ├── roi.yaml            # Integrated YOLO Parts & Damage config
│   ├── yolo_car_parts.yaml # 21 car-part classes dataset config
│   └── yolo_cardd_damages.yaml # CardDD six-class damage dataset config
├── data/                   # Dataset storage
│   ├── downloads/          # Raw Car parts and damages dataset (Humans in the Loop)
│   ├── raw/                # AutoVI benchmark datasets
│   ├── processed/          # Processed YOLO datasets (car_parts_yolo, car_damages_yolo)
│   └── README.md
├── models/                 # Trained model checkpoints
│   ├── yolo/               # Fine-tuned YOLO detectors (including yolo_cardd_damage.pt)
│   ├── patchcore/
│   ├── efficientad/
│   └── padim/
├── results/                # Evaluation results and artifacts
│   ├── metrics/            # Evaluation JSONs (yolo_test_evaluation.json, experiment_log.jsonl)
│   ├── visualizations/     # Evidence overlays and verification plots
│   ├── heatmaps/           # Inspection heatmaps
│   ├── reports/            # Audits and calibration reports
│   └── inspections/        # Output evidence images and JSONL events
├── scripts/                # Execution scripts
│   ├── prepare_data.py
│   ├── prepare_car_dataset.py       # Supervisely → YOLO converter
│   ├── train_patchcore.py
│   ├── train_efficientad.py
│   ├── train_padim.py
│   ├── train_yolo_parts.py          # Fine-tune YOLO parts detector
│   ├── train_yolo_damages.py        # Fine-tune YOLO damages detector
│   ├── evaluate.py
│   ├── evaluate_yolo.py             # Independent test evaluation for YOLO models
│   ├── test_pipeline_integration.py # Full cascaded pipeline verification
│   ├── benchmark.py
│   ├── compare_models.py
│   ├── calibrate_thresholds.py
│   └── test_api.py
├── src/                    # Source code
│   ├── data/               # Dataset loaders and SuperviselyToYOLOConverter
│   ├── models/             # Anomaly detection models
│   ├── preprocessing/      # Image preprocessing
│   ├── roi/                # ROI extraction, YOLOROIDetector, YOLODamageDetector, pipeline
│   ├── inference/          # Inference engine
│   ├── postprocessing/     # Decision engine, temporal filter, localization
│   ├── evaluation/         # Metrics and comparison
│   ├── visualization/      # Plotting and visualization
│   └── events/             # CVEvent schema and QualityEventLogger
├── tests/                  # Automated pytest suite (53 unit tests)
│   ├── conftest.py
│   ├── test_roi_config.py
│   ├── test_yolo_detectors.py
│   ├── test_dataset_converter.py
│   ├── test_quality_event.py
│   ├── test_manual_roi.py
│   └── test_decision_fusion.py
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Installation

### Prerequisites

- Python 3.10+
- Consumer GPU with CUDA (e.g. RTX 3050 Laptop 4GB VRAM) or CPU fallback
- 8GB+ RAM recommended

### Setup

```bash
cd quality_inspection
pip install -r requirements.txt
pip install ultralytics pytest
```

## Datasets

### 1. Downloaded Car Damage Detection Dataset (YOLOv8)
The downloaded Roboflow dataset in `new dataset/Car Damage Detection.v2i.yolov8` contains 22 exterior-damage classes, with 5,596 training, 766 validation, and 381 test images. The YOLO damage detector trains on this dataset.

### 2. Car Parts and Car Damages Dataset (Humans in the Loop)
Automotive exterior dataset containing 1,371 unique annotated images used for supervised component localization and defect detection:
* **Car Parts**: 21 exterior automotive components (Hood, Bumper, Door, Fender, Windshield, Wheel, Grille, Rocker-panel, etc.) with 15,767 annotations.
* **Car Damages**: 8 damage defect types (Dent, Scratch, Broken part, Missing part, Cracked, Paint chip, Flaking, Corrosion) with 9,084 annotations.
* **Deterministic Split**: 70% Train, 15% Validation, 15% Independent Test with 0% train-to-test leakage verified via MD5 checksums.

### 3. AutoVI (Automotive Visual Inspection Dataset)
Benchmark dataset for one-class unsupervised anomaly detection (PatchCore, EfficientAD, PaDiM). Nominal-only training with defective evaluation samples for micro-surface defects.
* **Source**: https://autovi.utc.fr/
* **Dataset**: https://zenodo.org/records/10459003

### Dataset Structure

```
data/raw/autovi/bracket_assembly/
├── train/
│   └── good/              # Nominal training images
├── test/
│   ├── good/              # Nominal test images
│   ├── bent_edge/         # Defect type 1
│   ├── missing_clip/      # Defect type 2
│   ├── surface_scratch/   # Defect type 3
│   └── weld_spatter/      # Defect type 4
└── ground_truth/
    ├── bent_edge/         # Ground truth masks
    ├── missing_clip/
    ├── surface_scratch/
    └── weld_spatter/
```

## Quick Start

### 1. Train Models

```bash
# Train PatchCore (baseline)
python3 scripts/train_patchcore.py

# Train EfficientAD (fast inference)
python3 scripts/train_efficientad.py

# Train PaDiM (classical baseline)
python3 scripts/train_padim.py
```

### 2. Evaluate Models

```bash
# Evaluate PatchCore
python3 scripts/evaluate.py --model patchcore

# Evaluate EfficientAD
python3 scripts/evaluate.py --model efficientad

# Evaluate PaDiM
python3 scripts/evaluate.py --model padim
```

### 3. YOLO Car-Parts & Car-Damages Pipeline

```bash
# 1. Preprocess & convert Supervisely annotations to YOLO format
python scripts/prepare_car_dataset.py

# 2. Fine-tune YOLO Car-Parts detector (Stage 1 ROI)
python scripts/train_yolo_parts.py --epochs 30 --batch 8 --imgsz 320

# 3. Convert CardDD COCO annotations (dent, scratch, crack, glass shatter, broken lamp, flat tire)
python scripts/prepare_cardd_yolo.py

# 4. Fine-tune the six-class damage detector
python scripts/train_yolo_damages.py --epochs 5 --batch 32 --imgsz 416

# 5. Calibrate confidence on validation data
python scripts/calibrate_yolo_confidence.py --imgsz 640

# 6. Evaluate the damage detector on the independent test split
python scripts/evaluate_yolo.py --target damages --imgsz 640 --conf 0.40

# Inspect an image; the CLI saves an annotated JPG and a JSON sidecar report
python scripts/run_quality_inspection.py --image path/to/car.jpg --conf 0.40

# Inspect every frame in a video; writes an annotated MP4 and JSON frame report
python scripts/infer_video.py --video path/to/conveyor.mp4 --conf 0.40

# 6. Run full cascaded pipeline integration test
python scripts/test_pipeline_integration.py

# 7. Run automated unit test suite (53 tests)
python -m pytest tests/ -v
```

### 4. Compare Models

```bash
python scripts/compare_models.py
```

This generates comparison reports in `results/reports/`:
- `model_comparison.md` - Markdown table
- `model_comparison.csv` - CSV for analysis
- `model_comparison.json` - Structured JSON

### 5. Calibrate Decision Thresholds

```bash
python scripts/calibrate_thresholds.py --model patchcore
```

This generates `results/reports/decision_calibration.json` with calibrated PASS/REVIEW/FAIL thresholds.

### 6. Start API Server

```bash
cd quality_inspection
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 7. Test API

```bash
python scripts/test_api.py
```

## Model Performance

### 1. YOLO Detection Models (Independent Test Split Evaluation)

Evaluated on strictly isolated 15% unseen holdout splits:

| Model | Target Task | Test Split Size | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Latency (ms) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO Car-Parts** (`yolo_car_parts.pt`) | Component Localization (21 classes) | 149 images | **48.57%** | **49.66%** | **49.11%** | **42.27%** | **24.19%** | 38.1 | 26.2 |
| **YOLO Car-Damages** (`yolo_cardd_damage.pt`) | CardDD defects (6 classes; confidence 0.40) | 374 images | **64.87%** | **48.47%** | **55.48%** | **43.62%** | **27.93%** | 41.2 | 24.2 |

The CardDD classes are `dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, and `tire_flat`. On the held-out test split, glass-shatter and tire-flat detection are strongest (mAP@50 85.52% and 81.57%). General crack detection remains weak (recall 5.71%, mAP@50 3.67%), so cracks outside the glass-shatter appearance should be treated as a manual-review item.

For large images, inference also runs overlapping 480 px crops for `scratch` and strong `dent` candidates. This preserves thin scratches and panel damage that can disappear when a full-car image is resized to 640 px. The crop pass uses a 0.15 confidence floor for scratches and 0.50 for dents, and merges duplicate overlapping boxes; paint or corrosion-like marks still require human review. This increases CPU inference time on large images.

**Key Class Highlights**:
* **Windshield**: Precision = 49.9%, Recall = 85.7%, mAP@50 = **81.5%**
* **Hood**: Precision = 73.3%, Recall = 75.2%, mAP@50 = **76.7%**
* **Front-bumper**: Precision = 70.8%, Recall = 75.5%, mAP@50 = **73.3%**
* **Front-door**: Precision = 31.3%, Recall = 85.0%, mAP@50 = **69.9%**
* **Missing part**: Precision = 38.4%, Recall = 26.6%, mAP@50 = **17.8%**
* **Broken part**: Precision = 24.1%, Recall = 30.3%, mAP@50 = **17.4%**

### 2. Unsupervised Anomaly Detection Models

Based on AutoVI bracket_assembly category evaluation:

| Model     | AUROC  | F1     | Pixel AUROC | Latency (ms) | FPS  | VRAM (MB) |
|-----------|--------|--------|-------------|--------------|------|-----------|
| PatchCore | 1.0000 | 1.0000 | 0.9974      | 143.4        | 7.0  | 0.0       |
| PaDiM     | 1.0000 | 1.0000 | 0.9957      | 80.5         | 12.4 | 0.0       |
| EfficientAD| 0.7900 | 0.8333 | 0.9787      | 53.4         | 18.7 | 0.0       |

**Note**: Benchmarks reflect controlled AutoVI test-split experiments on development hardware (CPU). Not real production-line validation.

## API Usage

### Inspect Single Image

```bash
curl -X POST "http://localhost:8000/inspect/image" \
  -F "file=@test_image.png" \
  -F "camera_id=camera_1" \
  -F "product_id=bracket_123" \
  -F "save_evidence=true"
```

### Inspect Video Frame

```bash
curl -X POST "http://localhost:8000/inspect/frame" \
  -F "file=@frame_001.png" \
  -F "frame_idx=1" \
  -F "timestamp=0.033" \
  -F "camera_id=camera_1" \
  -F "product_id=bracket_123"
```

### Configure Pipeline

```bash
curl -X POST "http://localhost:8000/configure" \
  -H "Content-Type: application/json" \
  -d '{
    "model_checkpoint": "models/patchcore/patchcore_checkpoint.pt",
    "decision_calibration_path": "results/reports/decision_calibration.json",
    "enable_temporal": false,
    "output_dir": "results/inspections"
  }'
```

## Decision Engine

The decision engine converts anomaly scores into three-tier quality decisions:

- **PASS**: `score < pass_threshold` - Component approved
- **REVIEW**: `pass_threshold <= score < fail_threshold` - Manual inspection required
- **FAIL**: `score >= fail_threshold` - Component rejected

Thresholds are calibrated using validation data to avoid arbitrary selection:

```python
from src.postprocessing.decision_engine import DecisionEngine

# Load calibrated thresholds
engine = DecisionEngine.load_calibration("results/reports/decision_calibration.json")

# Make decision
decision = engine.decide(anomaly_score=1.5)
# Returns: QualityDecision.REVIEW
```

## Temporal Validation

For video streams, temporal validation avoids generating alerts on every frame:

- **Minimum Persistence**: Requires N consecutive frames with anomalies
- **Duplicate Suppression**: Prevents re-triggering events in same location
- **Spatial Matching**: Uses IoU to match events across frames

```python
from src.postprocessing.temporal_filter import TemporalFilter, TemporalFilterConfig

config = TemporalFilterConfig(
    minimum_persistence_frames=3,
    max_cooldown_frames=30,
    spatial_similarity_threshold=0.5,
)

temporal_filter = TemporalFilter(config)
```

## CVEvent Schema

Quality events follow the standardized CVEvent schema for multi-role compatibility:

```json
{
  "event_id": "uuid",
  "camera_id": "camera_1",
  "role": "quality",
  "task": "anomaly_inspection",
  "timestamp": "2026-10-01T10:00:00Z",
  "product_id": "bracket_123",
  "anomaly_score": 1.5,
  "decision": "REVIEW",
  "severity": "medium",
  "bbox": [x, y, w, h],
  "track_id": null,
  "evidence_path": "/path/to/evidence.png",
  "heatmap_path": "/path/to/heatmap.png",
  "metadata": {}
}
```

## Configuration

### Model Configuration

Edit YAML files in `configs/`:

```yaml
# configs/patchcore.yaml
model:
  backbone: "resnet18"
  layers: ["layer2", "layer3"]
  coreset_sampling_ratio: 0.10

dataset:
  category: "bracket_assembly"
  image_size: [256, 256]
  train_batch_size: 8
```

### ROI Configuration

Configure manual ROI in `configs/roi.yaml`:

```yaml
roi:
  type: "manual"
  x: 100
  y: 100
  width: 400
  height: 400
```

## Hardware Constraints

The system is designed for consumer laptop GPUs:

- **Memory**: Configurable batch sizes (default: 8)
- **Compute**: CPU fallback when GPU unavailable
- **Precision**: FP32 by default, mixed precision optional
- **VRAM**: Efficient models (ResNet18 backbone)

## Experiment Tracking

All experiments are logged to `results/metrics/experiment_log.jsonl`:

```json
{
  "timestamp": "2026-10-01T10:00:00Z",
  "dataset_version": "autovi",
  "category": "bracket_assembly",
  "model": "patchcore",
  "backbone": "resnet18",
  "image_auroc": 1.0,
  "pixel_auroc": 0.9974,
  "mean_latency_ms": 143.4,
  "fps": 7.0
}
```

## Development Status

### Completed (Steps 1-13 + Car Parts & Damages Integration)

- ✅ Dataset analysis and visualization
- ✅ Data pipeline with AutoVI integration
- ✅ PatchCore baseline implementation
- ✅ EfficientAD implementation
- ✅ PaDiM implementation
- ✅ ROI pipeline (manual + YOLO-based component localization)
- ✅ Car Parts and Car Damages Dataset integration (Supervisely polygon → YOLO conversion)
- ✅ YOLOv8 Car-Parts detection fine-tuning (21 classes, mAP@50: 42.27%)
- ✅ YOLOv8 Car-Damages detector fine-tuned on CardDD (six damage classes; confidence threshold 0.40)
- ✅ Independent test-set evaluation with non-fabricated empirical metrics
- ✅ Cascaded two-stage detection pipeline integration (Part ROI → Damage Defect → Anomaly Fusion)
- ✅ Decision engine with calibrated thresholds and damage-severity upgrade rules
- ✅ Anomaly localization and multi-layer evidence overlay generation
- ✅ Temporal validation for video streams
- ✅ Standardized CVEvent schema integration (100% backward-compatible with Member 3)
- ✅ FastAPI inference endpoint with dynamic model configuration
- ✅ Automated test suite (53 pytest unit tests covering converter, models, fusion, and schema)

### Future Enhancements

- [ ] Dashboard integration with project orchestrator
- [ ] Real-time video stream processing
- [ ] Multi-camera support
- [ ] Additional AutoVI categories
- [ ] Production deployment validation

## Important Notes

**This is a research/academic prototype.**

Distinguish between:
- Benchmark performance (controlled test set)
- Experimental performance (development environment)
- Simulated factory-video performance
- Real production deployment

Do not claim suitability for real automotive production without proper industrial validation.

## Troubleshooting

### CUDA Out of Memory

Reduce batch size in config:
```yaml
dataset:
  train_batch_size: 4
  eval_batch_size: 4
```

### Slow Inference

- Use EfficientAD for fastest inference (18.7 FPS on CPU)
- Reduce image size: `image_size: [224, 224]`
- Enable GPU if available

### Path Issues

Ensure paths in configs are relative to `quality_inspection/` directory:
```yaml
dataset:
  root_dir: "data/raw/autovi/bracket_assembly"
```

## References

- **PatchCore**: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022
- **EfficientAD**: Schlegl et al., "EfficientAD: Efficient Texture Anomaly Detection for Industrial Quality Control", WACV 2024
- **PaDiM**: Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization", ICPR 2021
- **AutoVI**: Automotive Visual Inspection Dataset, https://autovi.utc.fr/

## License

This is a college mini-project for educational purposes.
