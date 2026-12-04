#!/usr/bin/env python3
"""
Warehouse & Electrical Switchgear Stress-Test Video Generator + Comprehensive
Model Performance Benchmark for Safety Fire & Smoke Detector (`models/best.pt`).

Generates a 15-second (360 frames @ 24 FPS, 1280x720) video featuring:
  - Phase 1 (0.0s - 3.0s): Normal warehouse corridor with pulsing amber beacon (hard negative)
  - Phase 2 (3.0s - 4.5s): Normal operation with 1-frame transient arc-flash glitch at frame 84
  - Phase 3 (4.5s - 8.0s): Electrical switchgear smoke venting
  - Phase 4 (8.0s - 12.0s): Active switchgear fire + heavy smoke
  - Phase 5 (12.0s - 15.0s): Suppression & clearance back to normal

Evaluates:
  1. Confidence threshold sensitivity (0.15, 0.20, 0.25, 0.40, 0.50)
  2. Temporal confirmation ablation (raw 1/1 vs sliding window 3/5)
  3. Frame-sampling trade-offs (stride 1, 2, 3)
  4. Latency percentiles (mean, median, P95, P99), FPS, CPU, RAM
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import psutil

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from detection.fire_smoke_detector import FireSmokeDetector

WIDTH, HEIGHT = 1280, 720
FPS = 24.0
TOTAL_FRAMES = 360  # 15.0 seconds


def _open_writer(path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Failed to open VideoWriter for {path}")


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def build_warehouse_stress_video(scenes_dir: Path, out_video_path: Path) -> List[Dict[str, Any]]:
    """Build 360-frame warehouse & switchgear stress-test video with ground-truth labels."""
    normal = cv2.resize(cv2.imread(str(scenes_dir / "warehouse_normal.jpg")), (WIDTH, HEIGHT)).astype(np.float32)
    smoke = cv2.resize(cv2.imread(str(scenes_dir / "warehouse_smoke.jpg")), (WIDTH, HEIGHT)).astype(np.float32)
    fire_smoke = cv2.resize(cv2.imread(str(scenes_dir / "warehouse_fire_smoke.jpg")), (WIDTH, HEIGHT)).astype(np.float32)

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_writer(out_video_path, FPS, (WIDTH, HEIGHT))
    rng = np.random.RandomState(2026)

    # Beacon mask around yellow bollard amber light [x: 410..470, y: 300..375]
    beacon_mask = np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)
    beacon_mask[300:375, 410:470, 0] = 1.0

    # Fire cell mask around switchgear fire [x: 720..900, y: 140..470]
    fire_mask = np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)
    fire_mask[140:470, 720:900, 0] = 1.0

    manifest: List[Dict[str, Any]] = []

    for idx in range(TOTAL_FRAMES):
        t_sec = idx / FPS

        if idx < 72:
            # Phase 1: Normal operation with pulsing amber safety beacon
            frame = normal.copy()
            gt_fire, gt_smoke, phase = False, False, "normal_beacon"
        elif idx < 108:
            # Phase 2: Normal + 1-frame transient arc-flash glitch at frame 84
            if idx == 84:
                frame = fire_smoke.copy()
                # Ground-truth sustained state is normal (transient 1-frame glitch)
                gt_fire, gt_smoke, phase = False, False, "transient_glitch"
            else:
                frame = normal.copy()
                gt_fire, gt_smoke, phase = False, False, "transient_glitch"
        elif idx < 192:
            # Phase 3: Switchgear smoke leak (frames 108..191)
            alpha = _smoothstep((idx - 108) / 20.0)
            frame = (1.0 - alpha) * normal + alpha * smoke
            gt_fire = False
            gt_smoke = alpha >= 0.45
            phase = "smoke_leak"
        elif idx < 288:
            # Phase 4: Active electrical panel fire + smoke (frames 192..287)
            alpha = _smoothstep((idx - 192) / 16.0)
            frame = (1.0 - alpha) * smoke + alpha * fire_smoke
            flicker = 1.0 + 0.05 * np.sin(idx * 0.95) + 0.03 * np.cos(idx * 1.8)
            frame = np.clip(frame * (1.0 - fire_mask) + (frame * flicker) * fire_mask, 0, 255)
            gt_fire = alpha >= 0.45
            gt_smoke = True
            phase = "fire_and_smoke"
        else:
            # Phase 5: Suppression & recovery back to normal (frames 288..359)
            alpha = _smoothstep((idx - 288) / 24.0)
            frame = (1.0 - alpha) * fire_smoke + alpha * normal
            gt_fire = alpha < 0.40
            gt_smoke = alpha < 0.60
            phase = "recovery_normal"

        # Realistic rotating amber beacon pulse on every frame
        beacon_pulse = 1.0 + 0.08 * np.sin(idx * 0.4)
        frame = np.clip(frame * (1.0 - beacon_mask) + (frame * beacon_pulse) * beacon_mask, 0, 255)

        # Subtle camera noise
        noise = rng.normal(0.0, 1.3, (HEIGHT, WIDTH, 3)).astype(np.float32)
        frame_u8 = np.clip(frame + noise, 0, 255).astype(np.uint8)

        # Non-intrusive camera ID strip
        cv2.rectangle(frame_u8, (14, HEIGHT - 34), (350, HEIGHT - 10), (15, 18, 24), -1)
        cv2.putText(
            frame_u8,
            f"CAM-07 | SWITCHGEAR AISLE | {t_sec:05.2f}s",
            (22, HEIGHT - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (205, 215, 225),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame_u8)
        manifest.append(
            {
                "frame": idx,
                "timestamp_s": round(t_sec, 3),
                "phase": phase,
                "gt_fire": gt_fire,
                "gt_smoke": gt_smoke,
                "gt_hazard": bool(gt_fire or gt_smoke),
            }
        )

    writer.release()
    return manifest


def compute_binary_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
    }


def evaluate_video_run(
    video_path: Path,
    manifest: List[Dict[str, Any]],
    conf: float,
    frame_window: int,
    required_detections: int,
    stride: int = 1,
    save_annotated_path: Path | None = None,
    keyframe_indices: Dict[int, str] | None = None,
) -> Dict[str, Any]:
    """Run FireSmokeDetector over the video with given hyperparameters and compute full metrics."""
    detector = FireSmokeDetector(
        model_path=str(BASE_DIR / "models" / "best.pt"),
        confidence_threshold=conf,
        frame_window=frame_window,
        required_detections=required_detections,
        image_size=640,
    )
    if not detector.load_model():
        raise RuntimeError(f"Model load failed: {detector.last_error}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    writer = _open_writer(save_annotated_path, FPS, (WIDTH, HEIGHT)) if save_annotated_path else None
    keyframes: Dict[str, np.ndarray] = {}

    y_true_hazard: List[bool] = []
    y_pred_raw_hazard: List[bool] = []
    y_pred_conf_hazard: List[bool] = []

    y_true_fire: List[bool] = []
    y_pred_fire: List[bool] = []
    y_true_smoke: List[bool] = []
    y_pred_smoke: List[bool] = []

    latencies: List[float] = []
    timeline: List[Dict[str, Any]] = []
    last_res: Dict[str, Any] | None = None

    proc = psutil.Process()
    cpu_samples: List[float] = []
    ram_samples: List[float] = []
    psutil.cpu_percent(interval=None)

    t_wall_start = time.perf_counter()

    for idx in range(len(manifest)):
        ok, frame = cap.read()
        if not ok:
            break

        if idx % stride == 0 or last_res is None:
            res = detector.detect(frame)
            latencies.append(res["inference_time_ms"])
            last_res = res
        else:
            # Sample-and-hold previous decision when skipping frames (stride > 1)
            res = dict(last_res)
            if writer is not None:
                res["annotated_frame"] = detector._draw_annotations(
                    frame=frame,
                    detections=last_res["detections"],
                    status=last_res["status"],
                    inference_ms=0.0,
                )

        if idx % 24 == 0:
            cpu_samples.append(psutil.cpu_percent(interval=None))
            ram_samples.append(proc.memory_info().rss / (1024 * 1024))

        if writer is not None:
            writer.write(res["annotated_frame"])
        if keyframe_indices and idx in keyframe_indices:
            keyframes[keyframe_indices[idx]] = res["annotated_frame"].copy()

        m = manifest[idx]
        y_true_hazard.append(m["gt_hazard"])
        y_pred_raw_hazard.append(bool(res["fire_detected"] or res["smoke_detected"]))
        y_pred_conf_hazard.append(bool(res["fire_confirmed"] or res["smoke_confirmed"]))

        y_true_fire.append(m["gt_fire"])
        y_pred_fire.append(bool(res["fire_confirmed"]))
        y_true_smoke.append(m["gt_smoke"])
        y_pred_smoke.append(bool(res["smoke_confirmed"]))

        timeline.append(
            {
                "frame": idx,
                "timestamp_s": m["timestamp_s"],
                "phase": m["phase"],
                "fire_conf": res["fire_confidence"],
                "smoke_conf": res["smoke_confidence"],
                "raw_hazard": bool(res["fire_detected"] or res["smoke_detected"]),
                "confirmed_status": res["status"],
            }
        )

    cap.release()
    if writer is not None:
        writer.release()

    wall_s = time.perf_counter() - t_wall_start

    # Detection latency from hazard onset (smoke onset=frame 117 when alpha>=0.45, fire onset=frame 199)
    smoke_onset_frame = next((m["frame"] for m in manifest if m["gt_smoke"]), None)
    fire_onset_frame = next((m["frame"] for m in manifest if m["gt_fire"]), None)
    first_smoke_conf = next((t["frame"] for t in timeline if "SMOKE" in t["confirmed_status"] and t["frame"] >= 108), None)
    first_fire_conf = next((t["frame"] for t in timeline if "FIRE" in t["confirmed_status"] and t["frame"] >= 192), None)

    glitch_raw = timeline[84]["raw_hazard"] if len(timeline) > 84 else False
    glitch_confirmed = any(timeline[f]["confirmed_status"] != "NORMAL" for f in range(72, 108) if f < len(timeline))

    lat_arr = np.array(latencies, dtype=np.float64)
    return {
        "config": {
            "conf": conf,
            "frame_window": frame_window,
            "required_detections": required_detections,
            "stride": stride,
        },
        "hazard_metrics_confirmed": compute_binary_metrics(y_true_hazard, y_pred_conf_hazard),
        "hazard_metrics_raw": compute_binary_metrics(y_true_hazard, y_pred_raw_hazard),
        "fire_metrics_confirmed": compute_binary_metrics(y_true_fire, y_pred_fire),
        "smoke_metrics_confirmed": compute_binary_metrics(y_true_smoke, y_pred_smoke),
        "glitch_test": {
            "raw_triggered_on_glitch_frame_84": glitch_raw,
            "confirmed_false_alarm_in_phase2": glitch_confirmed,
        },
        "onset_delays": {
            "smoke_delay_frames": (first_smoke_conf - smoke_onset_frame) if (first_smoke_conf and smoke_onset_frame) else None,
            "smoke_delay_seconds": round((first_smoke_conf - smoke_onset_frame) / FPS, 3) if (first_smoke_conf and smoke_onset_frame) else None,
            "fire_delay_frames": (first_fire_conf - fire_onset_frame) if (first_fire_conf and fire_onset_frame) else None,
            "fire_delay_seconds": round((first_fire_conf - fire_onset_frame) / FPS, 3) if (first_fire_conf and fire_onset_frame) else None,
        },
        "performance": {
            "frames_in_video": len(manifest),
            "frames_inferred": len(latencies),
            "wall_time_seconds": round(wall_s, 2),
            "effective_stream_fps": round(len(manifest) / max(wall_s, 1e-6), 2),
            "mean_inference_ms": round(float(np.mean(lat_arr)), 2),
            "median_inference_ms": round(float(np.median(lat_arr)), 2),
            "p95_inference_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_inference_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "mean_cpu_percent": round(float(np.mean(cpu_samples)) if cpu_samples else 0.0, 1),
            "peak_ram_mb": round(float(np.max(ram_samples)) if ram_samples else 0.0, 1),
        },
        "latencies": latencies,
        "timeline": timeline,
        "keyframes": keyframes,
    }


def save_performance_charts(
    baseline_res: Dict[str, Any],
    thresh_results: List[Dict[str, Any]],
    stride_results: List[Dict[str, Any]],
    out_chart_path: Path,
) -> None:
    """Create a 2x2 performance & ablation visualization figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=130)
    fig.suptitle("Fire & Smoke Specialist Model — Warehouse Stress-Test Performance", fontsize=14, fontweight="bold")

    # 1. Confidence Threshold Sensitivity
    ax = axes[0, 0]
    confs = [r["config"]["conf"] for r in thresh_results]
    precs = [r["hazard_metrics_confirmed"]["precision"] for r in thresh_results]
    recs = [r["hazard_metrics_confirmed"]["recall"] for r in thresh_results]
    f1s = [r["hazard_metrics_confirmed"]["f1"] for r in thresh_results]
    fprs = [r["hazard_metrics_confirmed"]["fpr"] for r in thresh_results]

    ax.plot(confs, precs, marker="o", label="Precision", linewidth=2)
    ax.plot(confs, recs, marker="s", label="Recall", linewidth=2)
    ax.plot(confs, f1s, marker="^", label="F1 Score", linewidth=2)
    ax.plot(confs, fprs, marker="x", linestyle="--", color="red", label="False Positive Rate", linewidth=1.8)
    ax.axvline(0.25, color="gray", linestyle=":", label="Default conf=0.25")
    ax.set_title("1. Confidence Threshold Sensitivity (3/5 Window)")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Timeline of Predicted Confidence Across Video (conf=0.25)
    ax = axes[0, 1]
    tl = baseline_res["timeline"]
    ts = [t["timestamp_s"] for t in tl]
    f_confs = [t["fire_conf"] for t in tl]
    s_confs = [t["smoke_conf"] for t in tl]

    ax.plot(ts, s_confs, color="darkorange", label="Smoke Confidence", linewidth=1.5)
    ax.plot(ts, f_confs, color="crimson", label="Fire Confidence", linewidth=1.5)
    ax.axhline(0.25, color="gray", linestyle="--", linewidth=1, label="Threshold (0.25)")
    ax.axvspan(3.0, 4.5, color="gold", alpha=0.12, label="Glitch Zone (f84)")
    ax.axvspan(4.5, 8.0, color="orange", alpha=0.10, label="Smoke Phase")
    ax.axvspan(8.0, 12.0, color="red", alpha=0.10, label="Fire+Smoke Phase")
    ax.set_title("2. Frame-by-Frame Detection Confidence (conf=0.25)")
    ax.set_xlabel("Video Time (s)")
    ax.set_ylabel("Peak Confidence")
    ax.set_ylim(-0.03, 0.95)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    # 3. Inference Latency Distribution (conf=0.25, stride=1)
    ax = axes[1, 0]
    lats = baseline_res["latencies"]
    p_stats = baseline_res["performance"]
    ax.hist(lats, bins=25, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(p_stats["mean_inference_ms"], color="navy", linestyle="-", linewidth=2, label=f"Mean: {p_stats['mean_inference_ms']:.1f}ms")
    ax.axvline(p_stats["p95_inference_ms"], color="darkorange", linestyle="--", linewidth=2, label=f"P95: {p_stats['p95_inference_ms']:.1f}ms")
    ax.axvline(p_stats["p99_inference_ms"], color="red", linestyle=":", linewidth=2, label=f"P99: {p_stats['p99_inference_ms']:.1f}ms")
    ax.set_title("3. CPU Inference Latency Distribution (1280x720 -> imgsz=640)")
    ax.set_xlabel("Latency (ms/frame)")
    ax.set_ylabel("Frame Count")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 4. Frame Sampling Trade-Off (Stride 1 vs 2 vs 3)
    ax = axes[1, 1]
    strides = [f"Every {r['config']['stride']}f" for r in stride_results]
    fps_vals = [r["performance"]["effective_stream_fps"] for r in stride_results]
    f1_vals = [r["hazard_metrics_confirmed"]["f1"] for r in stride_results]

    x = np.arange(len(strides))
    width = 0.35
    ax_twin = ax.twinx()
    b1 = ax.bar(x - width / 2, fps_vals, width, color="teal", label="Effective Stream FPS")
    b2 = ax_twin.bar(x + width / 2, f1_vals, width, color="slateblue", label="Confirmed Hazard F1")
    ax.set_xticks(x)
    ax.set_xticklabels(strides)
    ax.set_ylabel("Stream Throughput (FPS)", color="teal")
    ax_twin.set_ylabel("Hazard F1 Score", color="slateblue")
    ax_twin.set_ylim(0, 1.1)
    ax.set_title("4. Frame-Sampling Efficiency vs. Accuracy")
    ax.grid(True, alpha=0.3, axis="y")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{bar.get_height():.1f}", ha="center", fontsize=8.5)
    for bar in b2:
        ax_twin.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}", ha="center", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_chart_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print(" WAREHOUSE STRESS-TEST VIDEO & MODEL PERFORMANCE BENCHMARK")
    print("=" * 72)

    scenes_dir = BASE_DIR / "samples" / "scenes_warehouse"
    video_path = BASE_DIR / "samples" / "warehouse_stress_scenario.mp4"
    output_dir = BASE_DIR / "output"
    media_dir = output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 360-frame stress-test video
    print(f"\n[1/4] Generating 360-frame warehouse stress video: {video_path}")
    manifest = build_warehouse_stress_video(scenes_dir, video_path)
    shutil.copy2(video_path, media_dir / video_path.name)
    print(f"      Generated {len(manifest)} frames ({WIDTH}x{HEIGHT} @ {FPS:.0f} FPS, {len(manifest)/FPS:.1f}s)")

    # 2. Baseline run (conf=0.25, 3/5 temporal confirmation, stride=1) + save annotated video
    print("\n[2/4] Running baseline evaluation (conf=0.25, 3/5 window, stride=1)...")
    annotated_path = media_dir / "warehouse_stress_annotated.mp4"
    keyframe_targets = {
        36: "phase1_beacon_normal",
        84: "phase2_glitch_rejected",
        150: "phase3_switchgear_smoke",
        240: "phase4_switchgear_fire_smoke",
    }
    baseline = evaluate_video_run(
        video_path=video_path,
        manifest=manifest,
        conf=0.25,
        frame_window=5,
        required_detections=3,
        stride=1,
        save_annotated_path=annotated_path,
        keyframe_indices=keyframe_targets,
    )
    print(
        f"      Confirmed Hazard F1={baseline['hazard_metrics_confirmed']['f1']:.4f}, "
        f"Precision={baseline['hazard_metrics_confirmed']['precision']:.4f}, "
        f"Recall={baseline['hazard_metrics_confirmed']['recall']:.4f}, "
        f"FPR={baseline['hazard_metrics_confirmed']['fpr']:.4f}"
    )
    print(
        f"      Glitch @ f84: raw_triggered={baseline['glitch_test']['raw_triggered_on_glitch_frame_84']}, "
        f"confirmed_false_alarm={baseline['glitch_test']['confirmed_false_alarm_in_phase2']}"
    )

    # Save 2x2 keyframe strip
    strip_path = media_dir / "warehouse_keyframes_strip.png"
    ordered = ["phase1_beacon_normal", "phase2_glitch_rejected", "phase3_switchgear_smoke", "phase4_switchgear_fire_smoke"]
    tiles = [cv2.resize(baseline["keyframes"][k], (640, 360)) for k in ordered if k in baseline["keyframes"]]
    if len(tiles) == 4:
        cv2.imwrite(str(strip_path), np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])]))

    # 3. Confidence Threshold Sensitivity Sweep
    print("\n[3/4] Running confidence threshold sweep (0.15, 0.20, 0.25, 0.40, 0.50)...")
    thresh_results: List[Dict[str, Any]] = []
    for c in (0.15, 0.20, 0.25, 0.40, 0.50):
        if c == 0.25:
            r = baseline
        else:
            r = evaluate_video_run(video_path, manifest, conf=c, frame_window=5, required_detections=3, stride=1)
        thresh_results.append(r)
        m = r["hazard_metrics_confirmed"]
        print(f"      conf={c:.2f} -> Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, F1={m['f1']:.4f}, FPR={m['fpr']:.4f}")

    # 4. Frame Sampling Stride Sweep (1, 2, 3) + Temporal Ablation (1/1 vs 3/5)
    print("\n[4/4] Running frame-sampling sweep (stride 1, 2, 3) & temporal ablation...")
    raw_only = evaluate_video_run(video_path, manifest, conf=0.25, frame_window=1, required_detections=1, stride=1)
    stride2 = evaluate_video_run(video_path, manifest, conf=0.25, frame_window=5, required_detections=3, stride=2)
    stride3 = evaluate_video_run(video_path, manifest, conf=0.25, frame_window=5, required_detections=3, stride=3)
    stride_results = [baseline, stride2, stride3]

    for r in stride_results:
        print(
            f"      stride={r['config']['stride']} -> StreamFPS={r['performance']['effective_stream_fps']:.1f}, "
            f"F1={r['hazard_metrics_confirmed']['f1']:.4f}, Rec={r['hazard_metrics_confirmed']['recall']:.4f}"
        )

    # Save charts
    charts_path = media_dir / "warehouse_performance_charts.png"
    save_performance_charts(baseline, thresh_results, stride_results, charts_path)

    # Save full JSON benchmark (strip heavy per-frame arrays from threshold/stride runs)
    def _compact(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in r.items() if k not in ("latencies", "timeline", "keyframes")}

    benchmark_payload = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": str(BASE_DIR / "models" / "best.pt"),
        "video": {
            "path": str(video_path),
            "annotated_path": str(annotated_path),
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "total_frames": TOTAL_FRAMES,
            "duration_seconds": round(TOTAL_FRAMES / FPS, 2),
        },
        "baseline_conf_0_25": _compact(baseline),
        "temporal_ablation_raw_1_of_1": _compact(raw_only),
        "threshold_sensitivity": [_compact(r) for r in thresh_results],
        "frame_sampling_benchmark": [_compact(r) for r in stride_results],
    }

    json_path = output_dir / "performance_benchmark.json"
    json_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")

    # Write Markdown Performance Report
    report_path = output_dir / "PERFORMANCE_REPORT.md"
    bp = baseline["performance"]
    bm = baseline["hazard_metrics_confirmed"]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 📈 Fire & Smoke Model Performance Benchmark Report\n\n")
        f.write(f"**Execution Timestamp:** {benchmark_payload['execution_timestamp']}  \n")
        f.write(f"**Model:** `models/best.pt` (`YOLOv8n`, classes `smoke`, `fire`)  \n")
        f.write(f"**Test Video:** `warehouse_stress_scenario.mp4` (`1280x720` @ `24 FPS`, `360` frames / `15.0s`)  \n")
        f.write("**Stress Factors:** Pulsing amber bollard beacon (hard negative), 1-frame arc-flash glitch (`f84`), switchgear smoke leak, active electrical fire, and suppression recovery.  \n\n")

        f.write("## 1. Baseline Accuracy & System Performance (`conf=0.25`, `3/5` window, `stride=1`)\n\n")
        f.write(f"- **Overall Hazard Detection:** Precision = **{bm['precision']:.4f}**, Recall = **{bm['recall']:.4f}**, F1 = **{bm['f1']:.4f}**, Accuracy = **{bm['accuracy']:.4f}**, FPR = **{bm['fpr']:.4f}**\n")
        f.write(f"- **Class-wise Confirmed F1:** Smoke F1 = **{baseline['smoke_metrics_confirmed']['f1']:.4f}** (Prec {baseline['smoke_metrics_confirmed']['precision']:.4f} / Rec {baseline['smoke_metrics_confirmed']['recall']:.4f}) | Fire F1 = **{baseline['fire_metrics_confirmed']['f1']:.4f}** (Prec {baseline['fire_metrics_confirmed']['precision']:.4f} / Rec {baseline['fire_metrics_confirmed']['recall']:.4f})\n")
        f.write(f"- **Onset Confirmation Delay:** Smoke = `{baseline['onset_delays']['smoke_delay_frames']} frames` (`{baseline['onset_delays']['smoke_delay_seconds']}s`) | Fire = `{baseline['onset_delays']['fire_delay_frames']} frames` (`{baseline['onset_delays']['fire_delay_seconds']}s`)\n")
        f.write(f"- **CPU Latency:** Mean = **{bp['mean_inference_ms']:.1f} ms**, Median = **{bp['median_inference_ms']:.1f} ms**, P95 = **{bp['p95_inference_ms']:.1f} ms**, P99 = **{bp['p99_inference_ms']:.1f} ms**\n")
        f.write(f"- **Throughput & Resources:** **{bp['effective_stream_fps']:.1f} FPS**, Mean CPU = **{bp['mean_cpu_percent']:.1f}%**, Peak RSS RAM = **{bp['peak_ram_mb']:.1f} MB**\n\n")

        f.write("## 2. Temporal Confirmation Ablation (`conf=0.25`)\n\n")
        f.write("| Mode | Precision | Recall | F1 | FPR | Glitch @ f84 Raw | Phase-2 False Alarm |\n")
        f.write("|---|---:|---:|---:|---:|---|---|\n")
        rm = raw_only["hazard_metrics_confirmed"]
        f.write(
            f"| Raw Single-Frame (`1/1`) | {rm['precision']:.4f} | {rm['recall']:.4f} | {rm['f1']:.4f} | {rm['fpr']:.4f} | "
            f"{raw_only['glitch_test']['raw_triggered_on_glitch_frame_84']} | **{raw_only['glitch_test']['confirmed_false_alarm_in_phase2']}** |\n"
        )
        f.write(
            f"| Sliding Window (`3/5`) | {bm['precision']:.4f} | {bm['recall']:.4f} | {bm['f1']:.4f} | {bm['fpr']:.4f} | "
            f"{baseline['glitch_test']['raw_triggered_on_glitch_frame_84']} | **{baseline['glitch_test']['confirmed_false_alarm_in_phase2']}** |\n"
        )

        f.write("\n## 3. Confidence Threshold Sensitivity (`3/5` window, `stride=1`)\n\n")
        f.write("| Confidence | TP | FP | FN | TN | Precision | Recall | F1 | FPR |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in thresh_results:
            m = r["hazard_metrics_confirmed"]
            f.write(
                f"| {r['config']['conf']:.2f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
                f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | {m['fpr']:.4f} |\n"
            )

        f.write("\n## 4. Frame-Sampling Benchmark (`conf=0.25`, `3/5` window)\n\n")
        f.write("| Sampling | Frames Inferred | Wall Time (s) | Effective Stream FPS | Hazard F1 | Hazard Recall | Smoke Delay (s) | Fire Delay (s) |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in stride_results:
            p = r["performance"]
            m = r["hazard_metrics_confirmed"]
            od = r["onset_delays"]
            f.write(
                f"| Every {r['config']['stride']} frame(s) | {p['frames_inferred']} | {p['wall_time_seconds']:.2f} | "
                f"**{p['effective_stream_fps']:.1f}** | {m['f1']:.4f} | {m['recall']:.4f} | {od['smoke_delay_seconds']} | {od['fire_delay_seconds']} |\n"
            )

        f.write("\n## 🎬 Generated Artifacts\n\n")
        f.write("- **Performance Charts:** [`warehouse_performance_charts.png`](media/warehouse_performance_charts.png)\n")
        f.write("- **Keyframe Visual Strip:** [`warehouse_keyframes_strip.png`](media/warehouse_keyframes_strip.png)\n")
        f.write("- **Annotated Stress-Test Video:** [`warehouse_stress_annotated.mp4`](media/warehouse_stress_annotated.mp4)\n")
        f.write("- **Raw Stress-Test Video:** [`warehouse_stress_scenario.mp4`](media/warehouse_stress_scenario.mp4)\n")
        f.write("- **Full JSON Benchmark:** [`performance_benchmark.json`](performance_benchmark.json)\n")

    print("\n" + "=" * 72)
    print(f" PERFORMANCE BENCHMARK COMPLETE! Report saved to: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
