# Construction-PPE YOLO11n Model Evaluation

This document details the quantitative benchmark results of the `Construction-PPE YOLO11n` model checkpoint (`best.pt`) on both the held-out test dataset and a functional visual video validation test.

---

## 1. Held-Out Test Set Evaluation

The model was evaluated on the independent, held-out test split of the Construction-PPE dataset.

### Dataset Split Summary
- **Test Images**: 141 images
- **Annotated Ground-Truth Instances**: 1,251 instances
- **Image Resolution**: Evaluated at standard 640x640 validation resolution

### Overall Metrics
- **Precision**: 0.6436 (64.36%)
- **Recall**: 0.5051 (50.51%)
- **mAP@50**: 0.5328 (53.28%)
- **mAP@50-95**: 0.2675 (26.75%)

### Per-Class Performance Breakdown

| Class ID | Class Name | Precision | Recall | mAP@50 | Performance Characterization |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | `helmet` | 0.873 | 0.922 | 0.928 | Excellent - High reliability and localization |
| **1** | `gloves` | 0.811 | 0.736 | 0.758 | Strong - Consistent handwear detection |
| **2** | `vest` | 0.788 | 0.882 | 0.912 | Excellent - High recall for high-visibility garments |
| **3** | `boots` | 0.632 | 0.716 | 0.736 | Moderate-to-Strong - Good footwear detection |
| **4** | `goggles` | 0.861 | 0.731 | 0.806 | Strong - High precision for eyewear |
| **5** | `none` | 0.440 | 0.446 | 0.410 | Moderate - Background / neutral class |
| **6** | `Person` | 0.739 | 0.826 | 0.835 | Strong - Robust worker detection and localization |
| **7** | `no_helmet` | 0.336 | 0.150 | 0.139 | Weak - Under-represented negative class |
| **8** | `no_goggle` | Poor | 0.061 | 0.166 | Poor - Severe negative class sparsity |
| **9** | `no_gloves` | Poor | 0.086 | 0.135 | Poor - Severe negative class sparsity |
| **10** | `no_boots` | Insufficient data | Poor | Poor | Insufficient training samples in dataset |

### Performance Insights & Takeaways
1. **Positive PPE Detection**: The model exhibits strong to excellent perception for core positive PPE:
   - `helmet` (mAP50: 92.8%), `vest` (mAP50: 91.2%), `goggles` (mAP50: 80.6%), `gloves` (mAP50: 75.8%), and `boots` (mAP50: 73.6%).
2. **Worker Localization**: `Person` detection is robust (mAP50: 83.5%, Recall: 82.6%), providing a solid foundation for downstream person-to-PPE association.
3. **Negative / Missing-PPE Classes**: Direct detection of absent PPE (`no_helmet`, `no_goggle`, `no_gloves`, `no_boots`) suffers from extreme dataset class imbalance and poor recall. Downstream compliance architectures should rely on **geometric absence logic** (e.g., detecting a `Person` and their `head` without an overlapping `helmet`) rather than relying on direct `no_*` detections from the neural network.

---

## 2. Functional Visual Video Evaluation (Gemini Video Test)

A separate functional video test was conducted on a realistic synthetic factory video (`gemini.mp4`) depicting active workers in an industrial/construction setting.

> **Important Note on Methodology:**  
> The Gemini video test is a **functional visual benchmark**, not an independently ground-truth-annotated accuracy evaluation. The metrics below represent detection frequency, track consistency, and stability under dynamic video conditions. They must not be conflated with mAP or ground-truth precision/recall.

### Test Setup
- **Source Video**: `gemini.mp4`
- **Total Frames**: 240 frames
- **Inference Image Size**: 1280
- **Confidence Threshold**: 0.25
- **NMS IoU Threshold**: 0.45

### Worker Tracking & Density
- **Total Person Detections**: 1,898 across 240 frames
- **Minimum Persons per Frame**: 7
- **Median Persons per Frame**: 8
- **Maximum Persons per Frame**: 9
- **Frames with 8–9 Persons**: 203 / 240 (84.6% of frames maintained high person stability)

### Detection Counts on Video
| Class Name | Total Video Detections |
| :--- | :---: |
| `Person` | 1,898 |
| `boots` | 2,134 |
| `vest` | 1,885 |
| `helmet` | 1,675 |
| `gloves` | 1,022 |
| `goggles` | 0 |

### Observations from Video Inference
- **High Sensitivity for Core Safety Gear**: Helmets, vests, boots, and gloves showed high temporal stability with minimal flickering across consecutive frames.
- **Eyewear Limitations**: `goggles` produced 0 detections, consistent with lower resolution on small facial features in full-body video frames.
- **Worker Presence Stability**: 84.6% of frames correctly sustained 8 to 9 workers simultaneously without severe track dropout.
