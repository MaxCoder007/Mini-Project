# 🔥 Safety Fire & Smoke Factory Scenario Test Report

**Execution Timestamp:** 2026-12-04 22:16:36  
**Model:** `models/best.pt` (`{0: 'smoke', 1: 'fire'}`)  
**Temporal Confirmation:** `3/5` sliding window  
**Scenario Video:** `factory_fire_smoke_scenario.mp4` (1280x720 @ 24 FPS, 288 frames / 12.0s)  
**Wall Time:** 21.61s (13.3 FPS, mean model inference 66.6 ms/frame)  

## 📊 Phase-by-Phase Confirmed State Breakdown

| Scenario Phase | Time Window | Confirmed Status Counts |
|---|---|---|
| `normal` | 0.0s – 3.0s (frames 0–71) | NORMAL: 72 |
| `smoke_hazard` | 3.0s – 6.0s (frames 72–143) | NORMAL: 18, SMOKE DETECTED: 54 |
| `fire_and_smoke` | 6.0s – 9.5s (frames 144–227) | SMOKE DETECTED: 8, NORMAL: 1, FIRE DETECTED: 2, FIRE + SMOKE DETECTED: 73 |
| `suppressed_normal` | 9.5s – 12.0s (frames 228–287) | FIRE + SMOKE DETECTED: 13, SMOKE DETECTED: 1, NORMAL: 46 |

## 🚨 Unified Platform Safety Events Emitted

| # | Event Type | Severity | Confidence | Timestamp | Evidence |
|---:|---|---|---:|---|---|
| 1 | `SMOKE_DETECTED` | **MEDIUM** | 0.60 | 2026-12-04 22:16:21 | [event_01_smoke_detected_f090.jpg](evidence/event_01_smoke_detected_f090.jpg) |
| 2 | `FIRE_DETECTED` | **HIGH** | 0.55 | 2026-12-04 22:16:26 | [event_02_fire_detected_f153.jpg](evidence/event_02_fire_detected_f153.jpg) |
| 3 | `FIRE_SMOKE_DETECTED` | **HIGH** | 0.57 | 2026-12-04 22:16:26 | [event_03_fire_smoke_detected_f155.jpg](evidence/event_03_fire_smoke_detected_f155.jpg) |
| 4 | `SMOKE_DETECTED` | **MEDIUM** | 0.00 | 2026-12-04 22:16:32 | [event_04_smoke_detected_f241.jpg](evidence/event_04_smoke_detected_f241.jpg) |

## 🎬 Generated Artifacts

- **Input Factory Scenario Video:** [`factory_fire_smoke_scenario.mp4`](media/factory_fire_smoke_scenario.mp4)
- **Annotated Detection Video:** [`factory_fire_smoke_annotated.mp4`](media/factory_fire_smoke_annotated.mp4)
- **4-Phase Visual Keyframe Grid:** [`scenario_keyframes_strip.png`](media/scenario_keyframes_strip.png)
- **Platform Events JSONL:** [`safety_platform_events.jsonl`](events/safety_platform_events.jsonl)
- **Full JSON Summary:** [`video_test_summary.json`](video_test_summary.json)
