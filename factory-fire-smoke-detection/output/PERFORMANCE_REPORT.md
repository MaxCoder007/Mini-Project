# 📈 Fire & Smoke Model Performance Benchmark Report

**Execution Timestamp:** 2026-12-04 22:29:11  
**Model:** `models/best.pt` (`YOLOv8n`, classes `smoke`, `fire`)  
**Test Video:** `warehouse_stress_scenario.mp4` (`1280x720` @ `24 FPS`, `360` frames / `15.0s`)  
**Stress Factors:** Pulsing amber bollard beacon (hard negative), 1-frame arc-flash glitch (`f84`), switchgear smoke leak, active electrical fire, and suppression recovery.  

## 1. Baseline Accuracy & System Performance (`conf=0.25`, `3/5` window, `stride=1`)

- **Overall Hazard Detection:** Precision = **1.0000**, Recall = **0.9348**, F1 = **0.9663**, Accuracy = **0.9667**, FPR = **0.0000**
- **Class-wise Confirmed F1:** Smoke F1 = **0.9395** (Prec 1.0000 / Rec 0.8859) | Fire F1 = **0.9694** (Prec 0.9794 / Rec 0.9596)
- **Onset Confirmation Delay:** Smoke = `7 frames` (`0.292s`) | Fire = `4 frames` (`0.167s`)
- **CPU Latency:** Mean = **81.1 ms**, Median = **78.3 ms**, P95 = **103.8 ms**, P99 = **165.7 ms**
- **Throughput & Resources:** **10.8 FPS**, Mean CPU = **44.5%**, Peak RSS RAM = **714.1 MB**

## 2. Temporal Confirmation Ablation (`conf=0.25`)

| Mode | Precision | Recall | F1 | FPR | Glitch @ f84 Raw | Phase-2 False Alarm |
|---|---:|---:|---:|---:|---|---|
| Raw Single-Frame (`1/1`) | 0.9942 | 0.9348 | 0.9636 | 0.0057 | True | **True** |
| Sliding Window (`3/5`) | 1.0000 | 0.9348 | 0.9663 | 0.0000 | True | **False** |

## 3. Confidence Threshold Sensitivity (`3/5` window, `stride=1`)

| Confidence | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 176 | 120 | 8 | 56 | 0.5946 | 0.9565 | **0.7333** | 0.6818 |
| 0.20 | 172 | 3 | 12 | 173 | 0.9829 | 0.9348 | **0.9582** | 0.0170 |
| 0.25 | 172 | 0 | 12 | 176 | 1.0000 | 0.9348 | **0.9663** | 0.0000 |
| 0.40 | 170 | 0 | 14 | 176 | 1.0000 | 0.9239 | **0.9605** | 0.0000 |
| 0.50 | 169 | 0 | 15 | 176 | 1.0000 | 0.9185 | **0.9575** | 0.0000 |

## 4. Frame-Sampling Benchmark (`conf=0.25`, `3/5` window)

| Sampling | Frames Inferred | Wall Time (s) | Effective Stream FPS | Hazard F1 | Hazard Recall | Smoke Delay (s) | Fire Delay (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Every 1 frame(s) | 360 | 33.35 | **10.8** | 0.9663 | 0.9348 | 0.292 | 0.167 |
| Every 2 frame(s) | 180 | 14.28 | **25.2** | 0.9551 | 0.9239 | 0.417 | 0.25 |
| Every 3 frame(s) | 120 | 7.26 | **49.6** | 0.9408 | 0.9076 | 0.458 | 0.417 |

## 🎬 Generated Artifacts

- **Performance Charts:** [`warehouse_performance_charts.png`](media/warehouse_performance_charts.png)
- **Keyframe Visual Strip:** [`warehouse_keyframes_strip.png`](media/warehouse_keyframes_strip.png)
- **Annotated Stress-Test Video:** [`warehouse_stress_annotated.mp4`](media/warehouse_stress_annotated.mp4)
- **Raw Stress-Test Video:** [`warehouse_stress_scenario.mp4`](media/warehouse_stress_scenario.mp4)
- **Full JSON Benchmark:** [`performance_benchmark.json`](performance_benchmark.json)
