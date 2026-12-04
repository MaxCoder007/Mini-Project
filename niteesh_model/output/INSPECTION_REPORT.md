# 🔍 Automotive Quality Inspection Report

**Execution Timestamp:** 2026-12-04 21:44:50  
**Primary Model:** `PatchCore (ResNet18)` (`patchcore_checkpoint.pt`)  
**Calibrated Thresholds:** `PASS < 1.0129` | `REVIEW [1.0129, 2.0871)` | `FAIL >= 2.0871`  
**Sample Video:** `bracket_assembly_conveyor.mp4` (640x360 @ 24 FPS, 288 frames / 12.0s)  
**Total Wall Time:** 35.53s (Mean PatchCore inference latency: 51.3 ms/frame)  
**Temporal Quality Events Emitted:** 3  

## 📦 Unit-by-Unit Inspection Summary

| Unit ID | Archetype | Description | Frames | Mean Score | Min / Max | Verdict |
|---|---|---|---:|---:|---:|---|
| BRK-001 | `good` | Nominal Bracket | 48 | 0.8436 | 0.791 / 0.955 | **PASS** |
| BRK-002 | `missing_clip` | Missing Retention Clip | 48 | 1.9439 | 1.914 / 1.973 | **REVIEW** |
| BRK-003 | `surface_scratch` | Surface Scratch | 48 | 3.5208 | 3.488 / 3.571 | **FAIL** |
| BRK-004 | `bent_edge` | Bent Perimeter Edge | 48 | 2.7983 | 2.750 / 2.848 | **FAIL** |
| BRK-005 | `weld_spatter` | Weld Spatter | 48 | 3.9881 | 3.922 / 4.067 | **FAIL** |
| BRK-006 | `good` | Nominal Bracket | 48 | 0.8441 | 0.809 / 0.937 | **PASS** |

## 🧠 Multi-Model Keyframe Comparison (PatchCore vs PaDiM vs EfficientAD)

| Unit ID | Archetype | PatchCore Score (ms) | PaDiM Score (ms) | EfficientAD Score (ms) | PatchCore Verdict |
|---|---|---:|---:|---:|---|
| BRK-001 | `good` | 0.8312 (42.2) | 239.9634 (46.9) | 3.5023 (41.7) | **PASS** |
| BRK-002 | `missing_clip` | 1.9626 (73.9) | 9916.5859 (70.7) | 4.5763 (46.4) | **REVIEW** |
| BRK-003 | `surface_scratch` | 3.4881 (50.4) | 9036.9727 (53.0) | 6.3898 (41.2) | **FAIL** |
| BRK-004 | `bent_edge` | 2.8012 (45.7) | 17758.9863 (49.0) | 4.4037 (43.0) | **FAIL** |
| BRK-005 | `weld_spatter` | 4.0528 (46.7) | 7857.2065 (47.3) | 33.5023 (40.6) | **FAIL** |
| BRK-006 | `good` | 0.8631 (44.4) | 304.0318 (58.9) | 6.4646 (50.5) | **PASS** |

## 🎬 Generated Output Artifacts

- **Sample Conveyor Video:** [`bracket_assembly_conveyor.mp4`](media/bracket_assembly_conveyor.mp4)
- **Annotated Inspection Dashboard Video:** [`bracket_inspection_annotated.mp4`](media/bracket_inspection_annotated.mp4)
- **Keyframe Visual Strip:** [`unit_keyframes_strip.png`](media/unit_keyframes_strip.png)
- **JSON Summary & Events:** [`inspection_summary.json`](inspection_summary.json)
- **CSV Summary:** [`inspection_summary.csv`](inspection_summary.csv)
