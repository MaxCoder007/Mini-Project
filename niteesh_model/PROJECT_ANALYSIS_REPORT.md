# Quality Inspector Module - Complete Project Analysis Report

## Project Overview

**Project Name**: Quality Inspector Module (MiniProject)  
**Domain**: Industrial Automotive Visual Quality Inspection (AOI - Automated Optical Inspection)  
**Purpose**: Detect visual anomalies in automotive components using state-of-the-art anomaly detection models  
**Integration**: Part of Smart Factory Monitoring system with multi-role compatibility (Safety Officer, Production Manager)  
**Status**: Core Implementation Complete (Steps 1-13), Ready for Dashboard Integration (Phase 14)

---

## 1. High-Level Architecture

### 1.1 System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        QUALITY INSPECTOR MODULE                              │
│                    (Smart Factory Monitoring System)                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          INPUT SOURCES                                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  Camera Feed │    │  Image File  │    │  Video File  │                  │
│  │  (Real-time) │    │  (Batch)     │    │  (Stream)    │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE STAGES                                       │
│                                                                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │  STAGE 1    │──│  STAGE 2    │──│  STAGE 3    │──│  STAGE 4    │        │
│  │  ROI        │  │  ANOMALY    │  │  DECISION   │  │  TEMPORAL   │        │
│  │  EXTRACTION │  │  DETECTION  │  │  ENGINE     │  │  VALIDATION │        │
│  │  (Manual/   │  │  (PatchCore/│  │  (PASS/     │  │  (Video     │        │
│  │   YOLO)     │  │  EfficientAD│  │   REVIEW/   │  │   Streams)  │        │
│  └─────────────┘  │  /PaDiM)    │  │   FAIL)     │  └─────────────┘        │
│                   └─────────────┘  └─────────────┘        │                │
│                          │                   │             ▼                │
│                          │                   │  ┌─────────────────────┐     │
│                          │                   └──│   STAGE 5           │     │
│                          │                      │   EVENT GENERATION  │     │
│                          │                      │   (CVEvent Schema)  │     │
│                          │                      └─────────────────────┘     │
│                          │                                 │                │
│                          │                                 ▼                │
│                          │                      ┌─────────────────────┐     │
│                          └─────────────────────│   STAGE 6           │     │
│                                                 │   EVIDENCE SAVING   │     │
│                                                 │   (Images/Heatmaps) │     │
│                                                 └─────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          OUTPUTS                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  Quality     │    │  Anomaly     │    │  Bounding    │                  │
│  │  Decision    │    │  Heatmaps    │    │  Boxes       │                  │
│  │  (PASS/      │    │  (Visual)    │    │  (Location)  │                  │
│  │  REVIEW/FAIL)│    └──────────────┘    └──────────────┘                  │
│  └──────────────┘                                    │                      │
│         │                                             │                      │
│         ▼                                             ▼                      │
│  ┌──────────────────────────────────────────────────────────────┐            │
│  │              REST API (FastAPI) / Event Bus                   │            │
│  └──────────────────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Data Flow Description

1. **Input**: Camera frames, image files, or video streams enter the system
2. **ROI Extraction**: Region of Interest is isolated (manual coordinates or YOLO detection)
3. **Anomaly Detection**: Three model options process the ROI:
   - **PatchCore**: Memory-bank nearest-neighbor (high accuracy, slower)
   - **EfficientAD**: Student-teacher distillation (fast inference)
   - **PaDiM**: Gaussian patch distribution modeling (balanced)
4. **Decision Engine**: Converts anomaly scores to PASS/REVIEW/FAIL using calibrated thresholds
5. **Temporal Validation**: For video - requires persistence across frames, suppresses duplicates
6. **Event Generation**: Creates standardized CVEvent for multi-role system compatibility
7. **Evidence Saving**: Stores inspection images with overlays and anomaly heatmaps

---

## 2. Exact Workflow - Step by Step Execution Flow

This section describes the **exact code-level workflow** for both single-image and video-frame inspection, tracing through every function call and data transformation.

### 2.1 Single Image Inspection Workflow

#### Entry Point: `QualityInspectionPipeline.inspect_image()` (`src/roi/pipeline.py:96`)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INSPECT_IMAGE WORKFLOW                                    │
└─────────────────────────────────────────────────────────────────────────────┘

INPUT: image (path/array), camera_id, product_id, save_evidence=True

STEP 1: LOAD IMAGE
├── If string/Path → cv2.imread() → numpy array (BGR)
├── If numpy array → use directly
└── Result: image_array (H, W, 3) BGR format

STEP 2: ROI EXTRACTION (Stage 1)
├── roi_selector.extract_roi(image_array)  [src/roi/manual_roi.py]
│   ├── ManualROISelector: crop using config x,y,width,height
│   └── YOLOROISelector: (ready) detect component, crop bbox
├── Returns: roi_crop (numpy array), roi_metadata (dict with coords, scale)
└── Purpose: Focus on component, remove background

STEP 3: ANOMALY DETECTION (Stage 2)
├── inferencer.predict(roi_crop)  [src/inference/inferencer.py:161]
│   ├── _preprocess_input():
│   │   ├── Convert BGR→RGB (cv2.cvtColor)
│   │   ├── PIL.Image.fromarray()
│   │   ├── Resize to 256×256 (bilinear)
│   │   ├── ToTensor() → (3, 256, 256)
│   │   ├── Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
│   │   └── unsqueeze(0) → (1, 3, 256, 256)
│   │
│   ├── model.predict_step(tensor, blur_sigma=4.0)  [model-specific]
│   │   ├── PatchCore: extract_patch_embeddings → NN distance → max(min_dist)
│   │   ├── EfficientAD: teacher+student forward → squared diff → max
│   │   └── PaDiM: extract_embedding_map → Mahalanobis → max
│   │
│   ├── Returns: {"anomaly_score": float, "anomaly_map": (H,W) np.array,
│   │             "latency_ms": float, "fps": float, "original_shape": (H,W),
│   │             "device": "cpu/cuda"}
│   │
│   └── Post-process: cv2.resize heatmap to original_shape if needed

STEP 4: DECISION ENGINE (Stage 3)
├── decision_engine.decide(anomaly_score)  [src/postprocessing/decision_engine.py:91]
│   ├── Load thresholds from calibration JSON (pass_threshold, fail_threshold)
│   ├── PASS:    score < pass_threshold
│   ├── REVIEW:  pass_threshold ≤ score < fail_threshold
│   └── FAIL:    score ≥ fail_threshold
└── Returns: QualityDecision enum (PASS/REVIEW/FAIL)

STEP 5: DEFECT LOCALIZATION (Part of Stage 5)
├── localizer.extract_bbox(anomaly_map, threshold=pass_threshold)
│   [src/postprocessing/localizer.py:80]
│   ├── Binarize: anomaly_map >= threshold → binary mask
│   ├── Morphology: OPEN (3×3 ellipse) → CLOSE (3×3 ellipse)
│   ├── Contours: cv2.findContours(RETR_EXTERNAL)
│   ├── Filter: contour_area >= 15 pixels
│   ├── For each contour: boundingRect, centroid, peak_score in ROI
│   └── Returns: bbox [x, y, w, h] of largest defect (or [])

STEP 6: EVENT GENERATION (Stage 5)
├── QualityCVEvent.from_inference()  [src/events/quality_event.py:120]
│   ├── event_id: uuid4()
│   ├── timestamp: datetime.utcnow().isoformat() + "Z"
│   ├── role: "quality", task: "anomaly_inspection"
│   ├── decision: QualityDecision.value ("PASS"/"REVIEW"/"FAIL")
│   ├── severity: PASS→"low", REVIEW→"medium", FAIL→"high"
│   ├── bbox: from localizer
│   ├── anomaly_score: float
│   ├── metadata: roi_metadata + inference_latency_ms + device + original_shape
│   └── Returns: QualityCVEvent dataclass

STEP 7: EVIDENCE SAVING (Stage 6) - if save_evidence=True
├── _save_evidence_image(roi_crop, bbox, evidence_path)
│   ├── Draw red rectangle on roi_crop at bbox
│   └── cv2.imwrite(evidence_path)
│
├── _save_heatmap(anomaly_map, heatmap_path)
│   ├── Normalize to 0-255, apply COLORMAP_JET
│   └── cv2.imwrite(heatmap_path)
│
└── Update event.evidence_path, event.heatmap_path

STEP 8: EVENT LOGGING
├── event_logger.log_event(event)  [src/events/quality_event.py:261]
│   ├── Validate event schema
│   └── Append JSON line to quality_events.jsonl

OUTPUT: QualityCVEvent with all fields populated
```

---

### 2.2 Video Frame Inspection Workflow (with Temporal Validation)

#### Entry Point: `QualityInspectionPipeline.inspect_video_frame()` (`src/roi/pipeline.py:184`)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  INSPECT_VIDEO_FRAME WORKFLOW                                │
└─────────────────────────────────────────────────────────────────────────────┘

INPUT: frame (numpy), frame_idx, timestamp, camera_id, product_id, save_evidence

STEPS 1-5: SAME AS SINGLE IMAGE (ROI → Anomaly → Decision → Localize)
├── roi_crop, roi_metadata = roi_selector.extract_roi(frame)
├── inference_result = inferencer.predict(roi_crop)
├── anomaly_score = inference_result["anomaly_score"]
├── anomaly_map = inference_result["anomaly_map"]
├── decision = decision_engine.decide(anomaly_score)
├── bbox = localizer.extract_bbox(anomaly_map, threshold=pass_threshold)

STEP 6: TEMPORAL FILTERING (Stage 4) - THE KEY DIFFERENCE
├── temporal_filter.process_frame()  [src/postprocessing/temporal_filter.py:90]
│   │
│   ├── self._update_cooldowns()  # Decrement all cooldown counters
│   │
│   ├── if decision == "PASS": return None, []  # No event for PASS
│   │
│   ├── matched_event = self._find_matching_event(bbox, camera_id)
│   │   ├── If bbox provided: IoU matching against active events
│   │   │   └── IoU >= 0.5 → same event
│   │   └── If no bbox: match any active event for this camera
│   │
│   ├── IF matched_event EXISTS:
│   │   ├── _update_event(): append score, update decision, bbox, timestamp
│   │   ├── Check max_duration (300 frames) → force close if exceeded
│   │   └── return None, []  # No NEW event, just continuation
│   │
│   ├── ELSE (no match):
│   │   ├── Check cooldown: _is_in_cooldown(camera_id, bbox)
│   │   │   ├── If in cooldown → suppress, return None, []
│   │   │   └── Cooldown tracks by event_id + spatial IoU
│   │   │
│   │   ├── _start_event(): Create new TemporalEvent
│   │   │   ├── event_id = uuid4()
│   │   │   ├── start_frame = frame_idx
│   │   │   ├── anomaly_scores = [current_score]
│   │   │   ├── bboxes = [current_bbox]
│   │   │   ├── decision = current_decision
│   │   │   ├── severity: FAIL→high, REVIEW→medium, else→low
│   │   │   └── Add to self.active_events
│   │   │
│   │   ├── CHECK PERSISTENCE:
│   │   │   ├── if len(anomaly_scores) >= minimum_persistence_frames (3):
│   │   │   │   ├── _start_cooldown(camera_id, bbox, event_id)  # 30 frames
│   │   │   │   ├── return new_event, []  # TRIGGERED!
│   │   │   │   └── Log: "Event X triggered (persistence: N frames)"
│   │   │   └── else: return None, []  # Still pending
│   │
│   └── Returns: (new_temporal_event_or_None, events_to_emit_list)

STEP 7: EVENT CONVERSION & EMISSION (if temporal_event triggered)
├── IF temporal_event is not None:
│   ├── Save evidence (same as single image)
│   ├── QualityCVEvent.from_temporal_event()  [src/events/quality_event.py:74]
│   │   ├── avg_score = mean(temporal_event.anomaly_scores)
│   │   ├── bbox = temporal_event.bboxes[-1] (latest)
│   │   ├── metadata adds: start_frame, end_frame, persistence_frames, event_type
│   │   └── Returns QualityCVEvent
│   │
│   ├── event_logger.log_event(cv_event)
│   ├── events_to_emit.append(cv_event)
│   └── Log: "Temporal event triggered: DECISION (persistence: N frames)"

STEP 8: CLEANUP (Background)
├── Periodically call: temporal_filter.force_close_inactive_events()
│   └── Closes events not updated for > max_cooldown_frames

OUTPUT: (new_event_or_None, list_of_events_to_emit)
```

---

### 2.3 Training Workflow (Per Model)

#### PatchCore Training (`scripts/train_patchcore.py`)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PATCHCORE TRAINING WORKFLOW                               │
└─────────────────────────────────────────────────────────────────────────────┘

1. LOAD CONFIG
   ├── Read configs/patchcore.yaml
   └── Parse: backbone, layers, coreset_ratio, dataset params

2. BUILD DATALOADERS  [src/data/dataset.py:151]
   ├── AutomotiveAnomalyDataset(split="train") → only "good" images
   ├── AutomotiveAnomalyDataset(split="test")  → good + defects + masks
   ├── DataLoader(train, batch_size=8, shuffle=True, seed=42)
   └── DataLoader(test, batch_size=8, shuffle=False)

3. INITIALIZE MODEL  [src/models/patchcore.py:25]
   ├── PatchCoreModel(backbone="resnet18", layers=["layer2","layer3"], ...)
   ├── Load pretrained ResNet18 (ImageNet weights)
   ├── Register forward hooks on layer2, layer3
   └── Freeze all backbone parameters

4. TRAIN (fit())  [src/models/patchcore.py:201]
   ├── For each train batch:
   │   ├── backbone(images) → hooks capture layer2, layer3 features
   │   ├── extract_patch_embeddings():
   │   │   ├── AvgPool2d(3, stride=1) on each feature map
   │   │   ├── Resize layer3 to layer2 spatial size (bilinear)
   │   │   ├── Concat channels → (B, H*W, C_total)
   │   │   └── Returns embeddings + spatial_shape
   │   └── Accumulate all embeddings
   │
   ├── Full memory bank: (N_patches, C_total)
   ├── CORESET SUBSAMPLING (_minimax_coreset_sampling):
   │   ├── Random projection to 128-D for speed
   │   ├── Greedy K-Center Minimax:
   │   │   ├── Start: point furthest from centroid
   │   │   ├── Iterate: pick point maximizing min distance to selected
   │   │   └── Until target_size = N * coreset_ratio (10%)
   │   └── Selected coreset patches = memory_bank
   │
   └── Save: memory_bank, embedding_dimension, spatial_shape, config

5. SAVE CHECKPOINT  [src/models/patchcore.py:285]
   └── torch.save({"model_name": "patchcore", "memory_bank": ..., ...}, path)
```

#### EfficientAD Training (`scripts/train_efficientad.py`)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EFFICIENTAD TRAINING WORKFLOW                             │
└─────────────────────────────────────────────────────────────────────────────┘

1. INITIALIZE MODEL  [src/models/efficientad.py:49]
   ├── Teacher: ResNet18 (frozen), hook on layer2
   ├── Student: 4-layer CNN (3→32→64→128→128 channels, stride 2,2,2,1)
   ├── Buffers: teacher_mean, teacher_std (for normalization)

2. CALIBRATE TEACHER STATS (compute_normalization_stats)
   ├── For each train batch:
   │   ├── teacher(images) → hook captures layer2 features
   │   └── Accumulate features
   ├── mean = features.mean(dim=(0,2,3), keepdim=True)
   ├── std = features.std(dim=(0,2,3), keepdim=True) + 1e-4
   └── Store in teacher_mean, teacher_std buffers

3. TRAIN STUDENT
   ├── For epochs:
   │   ├── For each train batch:
   │   │   ├── t_feat = teacher(images)  [no grad]
   │   │   ├── t_norm = (t_feat - teacher_mean) / teacher_std
   │   │   ├── s_feat = student(images)
   │   │   ├── loss = MSE(s_feat, t_norm)
   │   │   ├── Backprop + optimizer step (student only)
   │   │   └── (Optional) validation monitoring
   │   └── LR scheduling, early stopping

4. SAVE CHECKPOINT  [src/models/efficientad.py:192]
   └── torch.save({"model_name": "efficientad", "student_state_dict": ...,
                   "teacher_mean": ..., "teacher_std": ...}, path)
```

#### PaDiM Training (`scripts/train_padim.py`)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      PADIM TRAINING WORKFLOW                                 │
└─────────────────────────────────────────────────────────────────────────────┘

1. INITIALIZE MODEL  [src/models/padim.py:28]
   ├── ResNet18 backbone, hooks on layer2, layer3
   ├── n_features=100 (random subsampling), cov_regularizer=1e-3

2. FIT (Estimate Gaussian Parameters)  [src/models/padim.py:149]
   ├── For each train batch:
   │   ├── extract_embedding_map() → concat layer2+layer3, align spatial
   │   ├── Select feature indices (fixed seed 42, random perm)
   │   └── Accumulate selected features: (N, D, H, W)
   │
   ├── Permute to (H, W, N, D) - per-location samples
   ├── For each spatial location (h, w):
   │   ├── samples = (N, D)
   │   ├── mu = mean(samples, dim=0)
   │   ├── centered = samples - mu
   │   ├── cov = (centered.T @ centered) / (N-1) + reg * I
   │   ├── inv_cov = inverse(cov) or pseudo-inverse
   │   └── Store mean[h,w] = mu, inv_cov[h,w] = inv_cov
   │
   └── Progress logging every H/4 rows

3. SAVE CHECKPOINT  [src/models/padim.py:255]
   └── torch.save({"model_name": "padim", "mean": ..., "inv_covariance": ...,
                   "feature_indices": ..., "spatial_shape": ...}, path)
```

---

### 2.4 API Request Workflow

#### POST /inspect/image

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    API: /inspect/image WORKFLOW                              │
└─────────────────────────────────────────────────────────────────────────────┘

REQUEST:
  POST /inspect/image
  Form-Data: file (image), camera_id, product_id, save_evidence

SERVER (api/main.py:132):
├── 1. Read file → bytes → numpy array (cv2.imdecode)
├── 2. Validate image not None
├── 3. pipeline.inspect_image(image, camera_id, product_id, save_evidence)
│   └── [Runs full single-image workflow from Section 2.1]
├── 4. event.to_dict() → InspectionResponse Pydantic model
└── 5. Return JSON response

RESPONSE:
{
  "event_id": "uuid",
  "camera_id": "cam1",
  "role": "quality",
  "task": "anomaly_inspection",
  "timestamp": "2026-10-01T10:00:00Z",
  "product_id": "bracket_001",
  "anomaly_score": 1.5,
  "decision": "REVIEW",
  "severity": "medium",
  "bbox": [100, 120, 50, 40],
  "track_id": null,
  "evidence_path": "results/inspections/evidence/uuid_evidence.png",
  "heatmap_path": "results/inspections/heatmaps/uuid_heatmap.png",
  "metadata": {...}
}
```

#### POST /inspect/frame (Video)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    API: /inspect/frame WORKFLOW                              │
└─────────────────────────────────────────────────────────────────────────────┘

REQUEST:
  POST /inspect/frame
  Form-Data: file (frame), frame_idx, timestamp, camera_id, product_id

SERVER (api/main.py:182):
├── 1. Read file → decode frame
├── 2. pipeline.inspect_video_frame(frame, frame_idx, timestamp, camera_id, product_id)
│   └── [Runs full video workflow from Section 2.2]
├── 3. IF events list not empty:
│   ├── Return first event as InspectionResponse
│   └── (Only returns when temporal persistence MET)
├── 4. ELSE (no event triggered):
│   ├── Return "empty" response: decision="PASS", score=0, empty bbox
│   └── metadata: "No event triggered (temporal persistence not met)"
└── 5. Return JSON
```

---

### 2.5 Decision Calibration Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  DECISION THRESHOLD CALIBRATION                              │
└─────────────────────────────────────────────────────────────────────────────┘

SCRIPT: scripts/calibrate_thresholds.py

1. LOAD MODEL & VALIDATION DATA
   ├── Load trained model checkpoint
   ├── Build test DataLoader (good + defects)
   └── Run inference on ALL validation samples

2. COLLECT SCORES & LABELS
   ├── For each sample: anomaly_score = model.predict_step(image)
   ├── labels: 0 for "good", 1 for any defect
   └── Result: scores=[...], labels=[...]

3. CALIBRATE (DecisionEngine.calibrate_from_validation)
   [src/postprocessing/decision_engine.py:117]
   │
   ├── method="adaptive" (default):
   │   ├── FAIL threshold: F1-optimal on precision-recall curve
   │   │   ├── precision, recall, thresholds = precision_recall_curve(labels, scores)
   │   │   ├── f1 = 2*P*R/(P+R)
   │   │   └── fail_threshold = thresholds[argmax(f1)]
   │   │
   │   ├── PASS threshold: 99th percentile of nominal (good) scores
   │   │   ├── nominal_scores = scores[labels==0]
   │   │   └── pass_threshold = percentile(nominal_scores, 99)
   │   │
   │   └── Ensure pass < fail (adjust if needed)
   │
   ├── Compute metrics:
   │   ├── AUROC = trapz(TPR, FPR)
   │   ├── PASS precision/recall at pass_threshold
   │   └── FAIL precision/recall at fail_threshold
   │
   └── Save CalibrationReport + DecisionThresholds to JSON

OUTPUT: results/reports/decision_calibration.json
{
  "thresholds": {"pass_threshold": 1.0129, "fail_threshold": 2.0871},
  "calibration_report": {
    "method": "adaptive",
    "pass_threshold": 1.0129,
    "fail_threshold": 2.0871,
    "validation_auc": 1.0,
    "pass_precision": 0.99, "pass_recall": 0.90,
    "fail_precision": 1.0, "fail_recall": 1.0
  }
}
```

---

### 2.6 Model Comparison Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MODEL COMPARISON WORKFLOW                                 │
└─────────────────────────────────────────────────────────────────────────────┘

SCRIPT: scripts/compare_models.py

1. FOR EACH MODEL (patchcore, efficientad, padim):
   ├── Load checkpoint
   ├── Run evaluate.py → metrics.json (AUROC, F1, pixel_AUROC, latency, FPS)
   └── Collect all metrics

2. GENERATE REPORTS  [src/evaluation/comparison.py]
   ├── model_comparison.md  - Markdown table for README
   ├── model_comparison.csv - For spreadsheet analysis
   └── model_comparison.json - Structured data

3. VISUALIZATIONS (optional)
   ├── ROC curves per model
   └── Score distributions
```

---

## 3. Detailed Component Design

### 2.1 Anomaly Detection Models

#### 2.1.1 PatchCore (Primary - Highest Accuracy)

**File**: `src/models/patchcore.py`  
**Reference**: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022

**Architecture**:
- **Backbone**: Pre-trained ResNet18/ResNet50 (frozen)
- **Feature Extraction**: Multi-scale patches from intermediate layers (layer2, layer3)
- **Memory Bank**: Coreset subsampling using Greedy K-Center Minimax algorithm
- **Scoring**: Nearest-neighbor Euclidean distance to memory bank
- **Localization**: 2D anomaly heatmaps via bilinear upsampling + Gaussian smoothing

**Key Parameters**:
```python
backbone_name: "resnet18"          # Feature extractor
layers: ("layer2", "layer3")       # Multi-scale features
patch_size: 3                      # Local neighborhood aggregation
coreset_sampling_ratio: 0.10       # 10% of patches retained
num_neighbors: 9                   # K-NN for scoring
dimension_reduction: 128           # Random projection for efficiency
```

**Training Process** (`fit()` method):
1. Extract patch embeddings from all nominal training images
2. Concatenate multi-scale features (aligned spatially)
3. Apply coreset subsampling to build compact memory bank
4. Save checkpoint with memory bank + configuration

**Inference** (`predict_step()`):
1. Extract test patch embeddings
2. Compute distances to memory bank patches
3. Max of minimum distances = image-level anomaly score
4. Upsample + smooth for pixel-level heatmap

**Performance**: AUROC 1.0000, F1 1.0000, Latency 143ms (CPU)

---

#### 2.1.2 EfficientAD (Fastest Inference)

**File**: `src/models/efficientad.py`  
**Reference**: Batzner et al., "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024

**Architecture**:
- **Teacher**: Pre-trained ResNet18 (frozen) → extracts features from layer2
- **Student**: Lightweight CNN (4 conv layers, stride 2×2×2×1) → predicts teacher features
- **Training**: Student learns to match normalized teacher features on nominal data only
- **Scoring**: Squared feature discrepancy (student vs teacher) → anomaly map

**Key Parameters**:
```python
teacher_backbone: "resnet18"       # Frozen teacher
feature_layer: "layer2"            # Teacher feature source
feature_dim: 128                   # Student output channels
```

**Training Process**:
1. Calibrate teacher feature statistics (mean/std) on nominal data
2. Train student to predict normalized teacher features (MSE loss)
3. Save student weights + teacher normalization stats

**Inference** (Single forward pass):
1. Teacher extracts features (frozen)
2. Student predicts features
3. Squared difference → upsample → anomaly map
4. **Zero nearest-neighbor search** = ultra-low latency

**Performance**: AUROC 0.7900, F1 0.8333, Latency 53ms (CPU), 18.7 FPS

---

#### 2.1.3 PaDiM (Classical Baseline)

**File**: `src/models/padim.py`  
**Reference**: Defard et al., "PaDiM: a Patch Distribution Modeling Framework", ICPR 2021

**Architecture**:
- **Backbone**: Pre-trained ResNet18/ResNet50 (frozen)
- **Feature Extraction**: Multi-scale concatenation (layer2 + layer3)
- **Modeling**: Multivariate Gaussian per spatial location (random feature subsampling)
- **Scoring**: Mahalanobis distance at each patch location

**Key Parameters**:
```python
backbone_name: "resnet18"
layers: ("layer2", "layer3")
n_features: 100                    # Random feature subsampling
cov_regularizer: 1e-3              # Covariance regularization
feature_selection_seed: 42         # Reproducible random selection
```

**Training Process** (`fit()`):
1. Extract feature maps from all nominal training images
2. Randomly select feature dimensions (fixed seed)
3. Compute per-patch mean and inverse covariance matrix
4. Store Gaussian parameters for each spatial location

**Inference** (`predict_step()`):
1. Extract test feature map, select same dimensions
2. Compute Mahalanobis distance per patch: (x-μ)ᵀΣ⁻¹(x-μ)
3. Max distance = image score, upsample = localization

**Performance**: AUROC 1.0000, F1 1.0000, Latency 80ms (CPU), 12.4 FPS

---

### 2.2 Unified Inference Engine

**File**: `src/inference/inferencer.py`

**Design**: Single interface for all three models via checkpoint auto-detection

```python
# Auto-detects model type from checkpoint
ckpt = torch.load(checkpoint_path)
model_type = ckpt.get("model_name", "patchcore").lower()
# → Instantiates PatchCoreModel / EfficientADModel / PaDiMModel
```

**Features**:
- Multi-format input: file path, PIL Image, numpy array (OpenCV)
- Standard ImageNet preprocessing (resize, normalize)
- Latency measurement + FPS calculation
- Automatic heatmap resize to original image dimensions
- Batch processing support

---

### 2.3 ROI Extraction Pipeline

**File**: `src/roi/pipeline.py`, `src/roi/manual_roi.py`, `src/roi/yolo_roi.py`

**Architecture**:
```python
class QualityInspectionPipeline:
    def __init__(self, roi_config=None):
        self.roi_selector = ManualROISelector(config=roi_config)
        # YOLO-based: self.roi_selector = YOLOROISelector(...)
```

**Manual ROI** (`ManualROISelector`):
- Configurable via `configs/roi.yaml`
- Fixed rectangle: x, y, width, height
- Returns cropped ROI + metadata (coordinates, scale)

**YOLO ROI** (Infrastructure Ready):
- `YOLOv8`-based automatic component detection
- Returns bounding box of detected component
- Configurable confidence threshold

**Pipeline Integration**: ROI extraction is Stage 1, feeds cropped region to anomaly detector

---

### 2.4 Decision Engine

**File**: `src/postprocessing/decision_engine.py`

**Three-Tier Classification**:
```
PASS    : anomaly_score < pass_threshold      → Component approved
REVIEW  : pass_threshold ≤ score < fail_threshold → Manual inspection required
FAIL    : anomaly_score ≥ fail_threshold      → Component rejected
```

**Data-Driven Calibration** (Key Innovation):
- **NO arbitrary thresholds** - calibrated from validation data
- Methods:
  - `f1_optimal`: Maximize F1 for FAIL threshold
  - `precision_target`: Target precision (e.g., 99%) for PASS threshold
  - `adaptive`: Combine both approaches
- Produces `CalibrationReport` with validation metrics

**Calibration Results** (PatchCore on AutoVI):
```
PASS threshold:     < 1.0129  (99% precision target)
REVIEW range:       [1.0129, 2.0871)
FAIL threshold:     ≥ 2.0871  (F1-optimal)

Validation AUROC:   1.0000
PASS precision:     0.9900
PASS recall:        0.9000
FAIL precision:     1.0000
FAIL recall:        1.0000
```

**Persistence**: Save/load calibration to JSON for reproducibility

---

### 2.5 Temporal Validation (Video Streams)

**File**: `src/postprocessing/temporal_filter.py`

**Problem**: Video inspection generates event on EVERY anomalous frame → alert spam

**Solution**: Temporal persistence + duplicate suppression

**Configuration**:
```python
TemporalFilterConfig(
    minimum_persistence_frames=3,    # Require 3+ consecutive anomaly frames
    max_cooldown_frames=30,          # Suppress duplicates for 30 frames
    spatial_similarity_threshold=0.5, # IoU threshold for spatial matching
    temporal_window_seconds=2.0,     # Time window for consolidation
    max_event_duration_frames=300,   # Auto-close long events
)
```

**Event Lifecycle**:
```
Frame 1: Anomaly detected → START potential event (pending)
Frame 2: Anomaly persists → UPDATE event
Frame 3: Anomaly persists → PERSISTENCE MET → TRIGGER event + START cooldown
Frame 4-30: Anomaly continues → UPDATE existing event (no new trigger)
Frame 31+: Cooldown expires → New event possible at same location
```

**Output**: `TemporalEvent` with persistence metadata → converted to `QualityCVEvent`

---

### 2.6 Defect Localization

**File**: `src/postprocessing/localizer.py`

**Process**:
1. **Threshold**: Binarize anomaly map at decision threshold
2. **Morphology**: Opening (remove speckle) → Closing (bridge gaps)
3. **Contours**: Find connected components (external contours only)
4. **Filter**: Minimum contour area (default 15 pixels)
5. **Extract**: Bounding box, centroid, area, peak score per defect

**Output**: `LocalizationResult` with:
- Binary defect mask
- List of `DefectBoundingBox` (x1, y1, x2, y2, width, height, area, peak_score, centroid)
- Anomalous flag + count

---

### 2.7 Standardized Event Schema (CVEvent)

**File**: `src/events/quality_event.py`

**Schema** (JSON):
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
  "metadata": {
    "roi_metadata": {...},
    "inference_latency_ms": 143.4,
    "device": "cpu",
    "persistence_frames": 3
  }
}
```

**Multi-Role Compatibility**:
- `role: "quality"` - identifies Quality Inspector role
- Compatible with Safety Officer (role: "safety") and Production Manager (role: "production")
- Standardized timestamp, camera_id, product_id for correlation

**Validation**: Built-in schema validation (`validate()` method)

---

### 2.8 REST API (FastAPI)

**File**: `api/main.py`

**Endpoints**:
| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/configure` | POST | Configure pipeline (model, calibration, ROI, temporal) |
| `/inspect/image` | POST | Single image inspection |
| `/inspect/frame` | POST | Video frame with temporal validation |
| `/health` | GET | Health check |
| `/stats` | GET | Inspection statistics |
| `/docs` | GET | Auto-generated Swagger UI |

**Example Usage**:
```bash
# Single image
curl -X POST "http://localhost:8000/inspect/image" \
  -F "file=@test.png" -F "camera_id=cam1" -F "product_id=bracket_001"

# Video frame (temporal)
curl -X POST "http://localhost:8000/inspect/frame" \
  -F "file=@frame.jpg" -F "frame_idx=10" -F "timestamp=0.33" \
  -F "camera_id=cam1" -F "product_id=bracket_001"

# Configure
curl -X POST "http://localhost:8000/configure" -H "Content-Type: application/json" \
  -d '{"model_checkpoint": "models/efficientad/efficientad_checkpoint.pt", "enable_temporal": true}'
```

---

### 2.9 Dataset & Data Pipeline

**File**: `src/data/dataset.py`

**Dataset**: AutoVI (Automotive Visual Inspection) - bracket_assembly category
- **Source**: https://autovi.utc.fr/ | Zenodo: 10459003
- **Structure**:
  ```
  data/raw/autovi/bracket_assembly/
  ├── train/good/           # Nominal training (one-class)
  ├── test/good/            # Nominal test
  ├── test/bent_edge/       # Defect type 1
  ├── test/missing_clip/    # Defect type 2
  ├── test/surface_scratch/ # Defect type 3
  ├── test/weld_spatter/    # Defect type 4
  └── ground_truth/         # Pixel-level masks for defects
  ```

**Features**:
- Deterministic loading (fixed seed = 42)
- Train: Strictly nominal (one-class learning)
- Test: Mixed nominal + 4 defect types with ground truth masks
- Configurable image size, batch size, workers
- Standard ImageNet normalization

---

### 2.10 Experiment Tracking

**File**: `results/metrics/experiment_log.jsonl`

**Structured Logging** (JSONL - one line per experiment):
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

**Artifacts Generated**:
- `results/metrics/*.json` - Per-model metrics
- `results/visualizations/*.png` - ROC curves, dataset samples, defect distribution
- `results/reports/` - Comparison tables (MD/CSV/JSON), decision calibration
- `results/visualizations/evidence/` - Per-sample evidence images

---

## 3. Configuration Management

### 3.1 Model Configurations (`configs/`)

| File | Purpose |
|------|---------|
| `patchcore.yaml` | PatchCore backbone, layers, coreset ratio, dataset params |
| `efficientad.yaml` | Teacher backbone, feature layer, student dim |
| `padim.yaml` | Backbone, layers, n_features, covariance regularizer |
| `roi.yaml` | Manual ROI coordinates (x, y, width, height) |

**Example** (`patchcore.yaml`):
```yaml
model:
  backbone: "resnet18"
  layers: ["layer2", "layer3"]
  coreset_sampling_ratio: 0.10

dataset:
  category: "bracket_assembly"
  image_size: [256, 256]
  train_batch_size: 8
  eval_batch_size: 8
```

### 3.2 Pipeline Configuration (Runtime)

Via `/configure` endpoint or `QualityInspectionPipeline` constructor:
```python
pipeline = QualityInspectionPipeline(
    model_checkpoint="models/patchcore/patchcore_checkpoint.pt",
    decision_calibration_path="results/reports/decision_calibration.json",
    roi_config={"type": "manual", "x": 100, "y": 100, "width": 400, "height": 400},
    temporal_config=TemporalFilterConfig(minimum_persistence_frames=3),
    enable_temporal=True,
    output_dir="results/inspections"
)
```

---

## 4. Key Features Summary

### 4.1 Multi-Model Support
- **3 State-of-the-art models** with unified interface
- **Hot-swappable** at runtime via API
- **Benchmark comparison** built-in (`compare_models.py`)

### 4.2 Data-Driven Decision Thresholds
- **Eliminates arbitrary threshold selection**
- **Calibration from validation data** with multiple strategies
- **Documented calibration reports** for auditability

### 4.3 Temporal Validation for Video
- **Frame persistence** (configurable minimum frames)
- **Spatial duplicate suppression** (IoU-based)
- **Cooldown periods** prevent alert spam
- **Event lifecycle management** (start, update, close)

### 4.4 Standardized Events (CVEvent)
- **Multi-role compatible** schema
- **JSON serialization** with validation
- **Event logging** (JSONL for streaming)

### 4.5 Production-Ready API
- **FastAPI** with async support
- **CORS enabled** for dashboard integration
- **Health checks** and statistics endpoints
- **Evidence saving** (images + heatmaps)

### 4.6 Evidence Generation
- **Automatic** for every inspection
- **Bounding box overlays** on evidence images
- **Color heatmaps** (JET colormap) for anomaly visualization
- **Organized storage** by inspection session

### 4.7 Hardware Awareness
- **CPU fallback** when GPU unavailable
- **Configurable batch sizes** for memory constraints
- **FP32 default**, mixed precision optional
- **Consumer GPU friendly** (tested on RTX 3050 Laptop)

---

## 5. Working Guide - Step by Step

### 5.1 Installation & Setup

```bash
cd quality_inspection
pip install -r requirements.txt

# For GPU (CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 5.2 Data Preparation

```bash
# Download AutoVI dataset to data/raw/autovi/bracket_assembly/
# Structure must match dataset.py expectations

# Visualize dataset
python scripts/visualize_dataset.py
# → results/visualizations/dataset_samples.png
# → results/visualizations/defect_distribution.png
```

### 5.3 Train Models

```bash
# Train PatchCore (baseline, highest accuracy)
python scripts/train_patchcore.py

# Train EfficientAD (fastest inference)
python scripts/train_efficientad.py

# Train PaDiM (classical baseline)
python scripts/train_padim.py

# Checkpoints saved to models/<model>/<model>_checkpoint.pt
```

### 5.4 Evaluate Models

```bash
# Evaluate individual models
python scripts/evaluate.py --model patchcore
python scripts/evaluate.py --model efficientad
python scripts/evaluate.py --model padim

# Metrics saved to results/metrics/<model>_metrics.json
```

### 5.5 Compare Models

```bash
python scripts/compare_models.py
# → results/reports/model_comparison.md (Markdown table)
# → results/reports/model_comparison.csv (for analysis)
# → results/reports/model_comparison.json (structured)
```

### 5.6 Calibrate Decision Thresholds

```bash
python scripts/calibrate_thresholds.py --model patchcore
# → results/reports/decision_calibration.json
```

### 5.7 Run Inference

**Single Image**:
```bash
python scripts/infer.py --image test_image.png --model patchcore
```

**API Server**:
```bash
cd quality_inspection
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Test API
python scripts/test_api.py
```

### 5.8 Video Stream Processing

```python
from src.roi.pipeline import QualityInspectionPipeline
from src.postprocessing.temporal_filter import TemporalFilterConfig

pipeline = QualityInspectionPipeline(
    model_checkpoint="models/patchcore/patchcore_checkpoint.pt",
    decision_calibration_path="results/reports/decision_calibration.json",
    enable_temporal=True,
    temporal_config=TemporalFilterConfig(minimum_persistence_frames=3)
)

# Process video frames
import cv2
cap = cv2.VideoCapture("factory_video.mp4")
frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    timestamp = frame_idx / 30.0  # 30 FPS
    _, events = pipeline.inspect_video_frame(
        frame=frame,
        frame_idx=frame_idx,
        timestamp=timestamp,
        camera_id="line1_cam1",
        product_id="bracket_001"
    )
    
    for event in events:
        print(f"EVENT: {event.decision} - {event.severity} - {event.event_id}")
    
    frame_idx += 1
```

---

## 6. Project Structure

```
quality_inspection/
├── api/                      # FastAPI REST endpoint
│   ├── __init__.py
│   └── main.py               # API routes, pipeline integration
├── configs/                  # YAML configurations
│   ├── patchcore.yaml
│   ├── efficientad.yaml
│   ├── padim.yaml
│   └── roi.yaml
├── data/                     # Dataset storage
│   └── raw/autovi/bracket_assembly/
├── models/                   # Trained checkpoints
│   ├── patchcore/patchcore_checkpoint.pt
│   ├── efficientad/efficientad_checkpoint.pt
│   └── padim/padim_checkpoint.pt
├── results/                  # All artifacts
│   ├── metrics/              # JSON metrics per model
│   ├── visualizations/       # PNG plots (ROC, samples, evidence)
│   ├── heatmaps/             # Anomaly heatmaps
│   ├── reports/              # Comparison, calibration
│   └── inspections/          # Runtime evidence
├── scripts/                  # Execution scripts
│   ├── prepare_data.py
│   ├── train_patchcore.py
│   ├── train_efficientad.py
│   ├── train_padim.py
│   ├── evaluate.py
│   ├── compare_models.py
│   ├── calibrate_thresholds.py
│   ├── benchmark.py
│   ├── infer.py
│   ├── inspect_dataset.py
│   ├── visualize_dataset.py
│   ├── visualize_anomalies.py
│   ├── run_roi_inspection.py
│   └── test_api.py
└── src/                      # Source code
    ├── data/
    │   ├── dataset.py        # PyTorch Dataset/DataLoader
    │   └── inspector.py
    ├── models/
    │   ├── patchcore.py      # PatchCore implementation
    │   ├── efficientad.py    # EfficientAD implementation
    │   ├── padim.py          # PaDiM implementation
    │   └── __init__.py
    ├── roi/
    │   ├── pipeline.py       # End-to-end pipeline
    │   ├── manual_roi.py     # Manual ROI selector
    │   ├── yolo_roi.py       # YOLO ROI (ready)
    │   └── config.py
    ├── inference/
    │   └── inferencer.py     # Unified inference engine
    ├── postprocessing/
    │   ├── decision_engine.py    # PASS/REVIEW/FAIL logic
    │   ├── temporal_filter.py    # Video temporal validation
    │   ├── localizer.py          # Defect bounding boxes
    │   └── __init__.py
    ├── evaluation/
    │   ├── evaluator.py      # Model evaluation
    │   ├── metrics.py        # AUROC, F1, pixel metrics
    │   ├── comparison.py     # Model comparison
    │   └── experiment_log.py # Experiment tracking
    ├── visualization/
    │   ├── dataset_visualizer.py
    │   ├── anomaly_visualizer.py
    │   └── __init__.py
    └── events/
        └── quality_event.py  # CVEvent schema + logger
```

---

## 7. Performance Benchmarks

### 7.1 Model Comparison (AutoVI bracket_assembly, CPU)

| Model | Image AUROC | Pixel AUROC | F1 Score | Latency (ms) | FPS | VRAM |
|-------|-------------|-------------|----------|--------------|-----|------|
| **PatchCore** | **1.0000** | **0.9974** | **1.0000** | 143.4 | 7.0 | Low |
| **PaDiM** | **1.0000** | 0.9957 | **1.0000** | 80.5 | 12.4 | Low |
| **EfficientAD** | 0.7900 | 0.9787 | 0.8333 | **53.4** | **18.7** | Low |

### 7.2 Model Selection Guide

| Requirement | Recommended Model |
|-------------|-------------------|
| Maximum accuracy | PatchCore |
| Real-time / high throughput | EfficientAD |
| Balanced accuracy/speed | PaDiM |
| No GPU available | All work on CPU |
| Memory constrained | EfficientAD (smallest) |

---

## 8. Design Principles & Best Practices

### 8.1 Modularity
- Each component is a standalone class with clear interface
- Pipeline orchestrates components without tight coupling
- Easy to swap/replace individual stages

### 8.2 Reproducibility
- Fixed random seeds (42) throughout
- Deterministic data loading
- Checkpoint versioning with metadata
- Calibration reports document threshold derivation

### 8.3 Configuration-Driven
- YAML configs for model hyperparameters
- Runtime configuration via API
- No hardcoded paths in source code

### 8.4 Industrial Standards
- One-class learning paradigm (train on good only)
- Three-tier decision (PASS/REVIEW/FAIL) per ISO quality standards
- Evidence preservation for traceability
- Standardized event schema for system integration

### 8.5 Hardware Adaptability
- Automatic CUDA/CPU detection
- Configurable batch sizes
- Mixed precision support ready
- Consumer GPU tested

---

## 9. Limitations & Future Work

### 9.1 Current Limitations
1. **Prototype Status**: Academic/research project, not production-validated
2. **Single Category**: Only AutoVI bracket_assembly tested
3. **YOLO ROI**: Infrastructure ready but not fully integrated
4. **Single Camera**: No multi-camera synchronization
5. **No Dashboard**: Requires Phase 14 integration

### 9.2 Planned Enhancements (Phase 14+)
- [ ] YOLO-based automatic ROI detection
- [ ] Dashboard integration with project orchestrator
- [ ] Real-time video stream processing (WebSocket/RTSP)
- [ ] Multi-camera support with synchronized events
- [ ] Additional AutoVI categories
- [ ] Production deployment validation
- [ ] Multi-GPU / distributed inference
- [ ] Active learning for continuous improvement

---

## 10. Quick Reference - Key Classes & Methods

### Core Pipeline
```python
from src.roi.pipeline import QualityInspectionPipeline

pipeline = QualityInspectionPipeline(
    model_checkpoint="models/patchcore/patchcore_checkpoint.pt",
    decision_calibration_path="results/reports/decision_calibration.json",
    enable_temporal=True
)

# Single image
event = pipeline.inspect_image(image, camera_id="cam1", product_id="bracket_001")

# Video frame
_, events = pipeline.inspect_video_frame(frame, frame_idx, timestamp, camera_id, product_id)
```

### Anomaly Models
```python
from src.models.patchcore import PatchCoreModel
from src.models.efficientad import EfficientADModel
from src.models.padim import PaDiMModel

# All share: .fit(train_loader), .predict_step(tensor), .save_checkpoint(), .load_checkpoint()
```

### Decision Engine
```python
from src.postprocessing.decision_engine import DecisionEngine, QualityDecision

engine = DecisionEngine.load_calibration("calibration.json")
decision = engine.decide(anomaly_score)  # Returns QualityDecision.PASS/REVIEW/FAIL
```

### Temporal Filter
```python
from src.postprocessing.temporal_filter import TemporalFilter, TemporalFilterConfig

config = TemporalFilterConfig(minimum_persistence_frames=3)
tf = TemporalFilter(config)
event, _ = tf.process_frame(frame_idx, timestamp, score, decision.value, bbox, camera_id)
```

### Events
```python
from src.events.quality_event import QualityCVEvent

event = QualityCVEvent.from_inference(camera_id, product_id, score, decision, bbox)
event.save("event.json")
# or via logger
logger.log_event(event)
```

---

## 14. Car Parts & Car Damages Dataset Integration (Phase 1-8 Complete)

### 14.1 Overview & Objective
Integrated the **Car Parts and Car Damages Dataset from Humans in the Loop** into the existing Quality Inspection module, enhancing the system with:
1. **Stage 1 — Automated Car-Part ROI Localization**: 21 exterior automotive component classes detected via fine-tuned YOLOv8 (`models/yolo/yolo_car_parts.pt`).
2. **Stage 2 — Supervised Damage Defect Detection**: 8 damage defect classes detected via fine-tuned YOLOv8 (`models/yolo/yolo_car_damages.pt`).
3. **Stage 3 — Micro-Surface Anomaly Detection**: Preserved PatchCore/EfficientAD models for nominal component texture verification.
4. **Fused Decision Engine**: Synthesizes anomaly heatmap scores with detected damage severity to produce industrial PASS / REVIEW / FAIL decisions.

### 14.2 Dataset Architecture & Processing
* **Source Dataset**: Humans in the Loop automotive dataset in Supervisely polygon format.
  - Folder 1 (`Car damages dataset/File1/ann`): Contains **21 Part classes** (15,767 polygon instances across 998 images).
  - Folder 2 (`Car parts dataset/File1/ann`): Contains **8 Damage classes** (9,084 polygon instances across 814 images).
  - Total unique images: 1,371.
* **Conversion Tool**: Developed `SuperviselyToYOLOConverter` (`src/data/dataset_converter.py`) converting arbitrary polygonal segmentations into normalized YOLO bounding box coordinates (`x_center, y_center, width, height`).
* **Deterministic Partitioning**: Strict 70% Train / 15% Val / 15% Test splitting:
  - `car_parts_yolo`: 699 Train / 150 Val / 149 Test.
  - `car_damages_yolo`: 570 Train / 122 Val / 122 Test.
  - **Zero Data Leakage**: Verified with 0 overlapping MD5 image hashes between train and test splits.

### 14.3 Model Training & Hardware Optimization
* **Architecture**: Ultralytics YOLOv8 nano (`yolov8n.pt` pretrained initialization).
* **Target Hardware**: Configured for consumer laptop GPUs (NVIDIA RTX 3050 Laptop 4GB VRAM) and CPU fallback:
  - Batch size: 8
  - Resolution: 320x320
  - Mixed precision (AMP) enabled on CUDA
  - Optimizer: AdamW with automatic checkpointing and early stopping

### 14.4 Independent Test Set Evaluation (Empirical Results)
Evaluated strictly on unseen holdout test splits (`quality_inspection/results/metrics/yolo_test_evaluation.json`):

| Metric | Car Parts Model (`yolo_car_parts.pt`) | Car Damages Model (`yolo_car_damages.pt`) |
| :--- | :---: | :---: |
| **Precision** | **48.57%** | **36.99%** |
| **Recall** | **49.66%** | **7.96%** |
| **F1-Score** | **49.11%** | **13.10%** |
| **mAP@50** | **42.27%** | **5.15%** |
| **mAP@50-95** | **24.19%** | **2.24%** |
| **Inference Latency** | **20.5 ms** | **30.3 ms** |
| **Total Frame Latency** | **38.1 ms** | **37.2 ms** |
| **Throughput (FPS)** | **26.2 FPS** (Real-time CPU) | **26.9 FPS** (Real-time CPU) |

**Key Class Highlights**:
- Windshield: mAP@50 = **81.5%**, Recall = 85.7%
- Hood: mAP@50 = **76.7%**, Precision = 73.3%, Recall = 75.2%
- Front-bumper: mAP@50 = **73.3%**, Precision = 70.8%, Recall = 75.5%
- Front-door: mAP@50 = **69.9%**, Recall = 85.0%
- Missing part: mAP@50 = **17.8%**, Precision = 38.4%, Recall = 26.6%
- Broken part: mAP@50 = **17.4%**, Precision = 24.1%, Recall = 30.3%

### 14.5 Cascaded Pipeline Integration & Schema Compatibility
* **Integration**: `QualityInspectionPipeline` runs:
  `Input Frame -> Stage 1: Part Detection -> Crop Primary ROI -> Stage 2: Damage Detection -> Stage 3: PatchCore Anomaly Detection -> Decision Fusion -> QualityCVEvent -> Evidence Overlay`.
* **Zero Schema Breaking Changes**: The `QualityCVEvent` dataclass is preserved identically. All newly extracted metadata (`detected_parts`, `detected_damages`, `damage_count`, `damage_severity`, `primary_part`) is cleanly encapsulated in the `metadata` dictionary.
* **Production Compatibility**: Guaranteed 100% interoperability with Safety Officer and Production Manager (Member 3) APIs and event queues.

### 14.6 Test Verification Suite
Created automated test suite in `quality_inspection/tests/`:
* `test_dataset_converter.py`: Tests polygon conversion, coordinate normalization, and 0-leakage split isolation.
* `test_roi_config.py`: Tests `ROIConfig` and `DamageConfig` YAML serialization and parsing.
* `test_yolo_detectors.py`: Tests `YOLOROIDetector` and `YOLODamageDetector` standalone and adapter methods.
* `test_quality_event.py`: Tests schema compliance, JSON round-trips, and JSONL event logging.
* `test_manual_roi.py`: Tests manual fallback croppers.
* `test_decision_fusion.py`: Tests fused multi-criteria PASS/REVIEW/FAIL decision logic.
* **Test Outcome**: **53 passed, 0 failed** in 12.06 seconds.

---

## 15. Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| CUDA OOM | Reduce batch_size in config YAML (e.g., 8→4) |
| Slow inference | Use EfficientAD; reduce image_size to [224,224] |
| Path errors | Ensure paths relative to `quality_inspection/` root |
| Model not found | Run training scripts first to generate checkpoints |
| Calibration missing | Run `calibrate_thresholds.py` before pipeline |

### Performance Tuning
- **Speed**: EfficientAD > PaDiM > PatchCore
- **Accuracy**: PatchCore ≈ PaDiM > EfficientAD
- **Memory**: All similar (ResNet18 backbone)
- **GPU**: Enable with `device="cuda"` in model/inferencer

---

## 12. References

1. **PatchCore**: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022
2. **EfficientAD**: Batzner et al., "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024
3. **PaDiM**: Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization", ICPR 2021
4. **AutoVI Dataset**: Automotive Visual Inspection Dataset, https://autovi.utc.fr/
5. **Anomalib Library**: Open-source anomaly detection library (used as reference)

---

## 13. License & Disclaimer

**License**: Educational/College Mini-Project  
**Disclaimer**: 
> This is a research/academic prototype. Distinguish between:
> - Benchmark performance (controlled test set)
> - Experimental performance (development environment)
> - Simulated factory-video performance
> - Real production deployment
>
> Do not claim suitability for real automotive production without proper industrial validation.

---

*Report Generated: 2026-10-18*  
*Project: MiniProject Quality Inspection Module*  
*Analysis based on codebase as of commit: [current state]*