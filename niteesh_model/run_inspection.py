#!/usr/bin/env python3
"""
End-to-End Sample Video Generator & Quality Inspection Runner
for the Automotive Quality Inspector Module (niteesh_model).

1. Generates a synthetic AOI conveyor inspection video (`bracket_assembly_conveyor.mp4`)
   tailored to the trained `bracket_assembly` anomaly detection checkpoints
   (PatchCore, PaDiM, EfficientAD).
2. Runs the full `QualityInspectionPipeline` (ROI extraction, PatchCore inference,
   calibrated 3-tier decision engine, defect localization, temporal filtering,
   and QualityCVEvent logging) across every frame.
3. Evaluates all 3 checkpoints (PatchCore, PaDiM, EfficientAD) on per-unit keyframes.
4. Saves the annotated video, keyframe strip, JSON/CSV metrics, native pipeline
   evidence/events, and Markdown report inside `niteesh_model/output/` and
   `quality_inspection/results/inspections/`.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Paths
BASE_DIR = Path(__file__).resolve().parent
QI_DIR = BASE_DIR / "quality_inspection"
if str(QI_DIR) not in sys.path:
    sys.path.insert(0, str(QI_DIR))

from scripts.prepare_data import AutoVIDataPreparer
from src.inference.inferencer import PatchCoreInferencer
from src.postprocessing.decision_engine import DecisionEngine
from src.postprocessing.temporal_filter import TemporalFilterConfig
from src.roi.pipeline import QualityInspectionPipeline

# Video & ROI constants
FRAME_W, FRAME_H = 640, 360
FPS = 24.0
FRAMES_PER_UNIT = 48  # 2.0 seconds per part
ROI_X, ROI_Y, ROI_W, ROI_H = 192, 52, 256, 256  # Centered 256x256 inspection zone

UNITS = [
    {"unit_id": "BRK-001", "archetype": "good", "label": "Nominal Bracket"},
    {"unit_id": "BRK-002", "archetype": "missing_clip", "label": "Missing Retention Clip"},
    {"unit_id": "BRK-003", "archetype": "surface_scratch", "label": "Surface Scratch"},
    {"unit_id": "BRK-004", "archetype": "bent_edge", "label": "Bent Perimeter Edge"},
    {"unit_id": "BRK-005", "archetype": "weld_spatter", "label": "Weld Spatter"},
    {"unit_id": "BRK-006", "archetype": "good", "label": "Nominal Bracket"},
]


def render_bracket_patch(archetype: str, frame_rng: np.random.RandomState, seed_base: int) -> np.ndarray:
    """Create a 256x256 BGR image matching the AutoVI bracket_assembly training distribution."""
    # Keep structural geometry deterministic per unit while varying sensor noise per frame
    struct_rng = np.random.RandomState(seed_base)
    w, h = 256, 256
    img, draw = AutoVIDataPreparer._create_automotive_bracket_canvas(w, h, struct_rng)

    if archetype == "missing_clip":
        cx, cy = int(w * 0.50), int(h * 0.62)
        r = int(w * 0.05 * 0.7)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(38, 38, 40))
    elif archetype == "surface_scratch":
        draw.line([(90, 90), (140, 130)], fill=(245, 245, 255), width=4)
    elif archetype == "bent_edge":
        bx, by, br = int(w * 0.84), int(h * 0.55), 14
        draw.ellipse([bx - br, by - br, bx + br, by + br], fill=(30, 30, 32))
    elif archetype == "weld_spatter":
        for ox, oy in [(125, 125), (132, 120), (118, 130), (136, 128), (129, 136)]:
            draw.ellipse([ox - 3, oy - 3, ox + 3, oy + 3], fill=(220, 110, 40))

    arr = np.array(img).astype(np.float32)
    arr += frame_rng.normal(0.0, 2.0, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _open_video_writer(path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    """Open an H.264 (avc1) VideoWriter to preserve fine surface details, falling back to mp4v."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Failed to open VideoWriter for {path}")


def generate_sample_video(output_video_path: Path) -> List[Dict[str, Any]]:
    """Generate a 640x360 24 FPS AOI conveyor sample video containing 6 bracket units."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_video_writer(output_video_path, FPS, (FRAME_W, FRAME_H))

    frame_manifest: List[Dict[str, Any]] = []
    frame_idx = 0

    for u_idx, unit in enumerate(UNITS):
        seed_base = 42 + u_idx * 10
        for local_idx in range(FRAMES_PER_UNIT):
            frame_rng = np.random.RandomState(1000 + frame_idx * 7)
            canvas = np.full((FRAME_H, FRAME_W, 3), (32, 32, 34), dtype=np.uint8)

            # Conveyor guide rails & belt markings outside the 256x256 ROI
            cv2.rectangle(canvas, (0, 0), (FRAME_W, 40), (24, 24, 26), -1)
            cv2.rectangle(canvas, (0, FRAME_H - 40), (FRAME_W, FRAME_H), (24, 24, 26), -1)
            cv2.line(canvas, (0, 40), (FRAME_W, 40), (75, 75, 80), 2)
            cv2.line(canvas, (0, FRAME_H - 40), (FRAME_W, FRAME_H - 40), (75, 75, 80), 2)

            # Subtle conveyor ticks advancing on outer rails
            tick_offset = (frame_idx * 4) % 40
            for tx in range(-40 + tick_offset, FRAME_W, 40):
                cv2.line(canvas, (tx, 18), (tx + 16, 18), (60, 62, 68), 2)
                cv2.line(canvas, (tx, FRAME_H - 18), (tx + 16, FRAME_H - 18), (60, 62, 68), 2)

            # Fixture alignment brackets on left/right of ROI
            cv2.rectangle(canvas, (ROI_X - 18, ROI_Y), (ROI_X - 4, ROI_Y + ROI_H), (48, 50, 55), -1)
            cv2.rectangle(canvas, (ROI_X + ROI_W + 4, ROI_Y), (ROI_X + ROI_W + 18, ROI_Y + ROI_H), (48, 50, 55), -1)

            # Place 256x256 bracket inspection patch inside ROI
            patch_bgr = render_bracket_patch(unit["archetype"], frame_rng, seed_base)
            canvas[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W] = patch_bgr

            # Station label on top left rail
            cv2.putText(
                canvas,
                f"AOI STATION-01 | {unit['unit_id']}",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (190, 195, 205),
                1,
                cv2.LINE_AA,
            )

            writer.write(canvas)
            frame_manifest.append(
                {
                    "frame": frame_idx,
                    "unit_id": unit["unit_id"],
                    "archetype": unit["archetype"],
                    "label": unit["label"],
                }
            )
            frame_idx += 1

    writer.release()
    return frame_manifest


def render_annotated_composite(
    frame_bgr: np.ndarray,
    unit_info: Dict[str, Any],
    frame_idx: int,
    total_frames: int,
    anomaly_score: float,
    decision: str,
    anomaly_map: np.ndarray,
    defect_bbox: List[int],
    pass_thresh: float,
    fail_thresh: float,
    latency_ms: float,
    unit_decisions: Dict[str, str],
) -> np.ndarray:
    """Render a 1280x440 side-by-side AOI monitor composite frame."""
    comp_w, comp_h = 1280, 440
    canvas = np.full((comp_h, comp_w, 3), (20, 20, 22), dtype=np.uint8)

    # Color scheme for decision
    dec_colors = {
        "PASS": (50, 205, 80),
        "REVIEW": (0, 185, 255),
        "FAIL": (45, 55, 235),
    }
    dec_color = dec_colors.get(decision, (180, 180, 180))

    # Left Panel: Camera Feed + ROI + Localized Defect Box
    left_view = frame_bgr.copy()
    cv2.rectangle(left_view, (ROI_X, ROI_Y), (ROI_X + ROI_W, ROI_Y + ROI_H), dec_color, 2)
    cv2.putText(
        left_view,
        "ROI [256x256]",
        (ROI_X, ROI_Y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        dec_color,
        1,
        cv2.LINE_AA,
    )

    if defect_bbox and len(defect_bbox) == 4 and decision != "PASS":
        bx, by, bw, bh = defect_bbox
        fx1, fy1 = ROI_X + bx, ROI_Y + by
        fx2, fy2 = fx1 + bw, fy1 + bh
        cv2.rectangle(left_view, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
        cv2.putText(
            left_view,
            f"DEFECT",
            (fx1, max(ROI_Y + 14, fy1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )

    canvas[0:FRAME_H, 0:FRAME_W] = left_view

    # Right Panel: Anomaly Heatmap + Overlay + Telemetry
    right_panel = np.full((FRAME_H, FRAME_W, 3), (26, 26, 30), dtype=np.uint8)

    # Normalize heatmap using fixed industrial range [0.3, 4.2] for visual consistency across frames
    norm_map = np.clip((anomaly_map - 0.3) / (4.2 - 0.3), 0.0, 1.0)
    heat_uint8 = (norm_map * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    roi_crop = frame_bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W]
    overlay = cv2.addWeighted(roi_crop, 0.55, heat_color, 0.45, 0)

    # Place heatmap and overlay side-by-side in right panel
    hm_resized = cv2.resize(heat_color, (210, 210), interpolation=cv2.INTER_AREA)
    ov_resized = cv2.resize(overlay, (210, 210), interpolation=cv2.INTER_AREA)

    right_panel[62:272, 24:234] = hm_resized
    right_panel[62:272, 254:464] = ov_resized
    cv2.rectangle(right_panel, (24, 62), (234, 272), (70, 70, 75), 1)
    cv2.rectangle(right_panel, (254, 62), (464, 272), dec_color, 2)

    cv2.putText(right_panel, "PATCHCORE HEATMAP", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 210), 1, cv2.LINE_AA)
    cv2.putText(right_panel, "DEFECT OVERLAY", (254, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 210), 1, cv2.LINE_AA)

    # Verdict Box on far right
    cv2.rectangle(right_panel, (480, 62), (622, 130), dec_color, -1)
    cv2.putText(right_panel, "VERDICT", (492, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(right_panel, decision, (492, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (255, 255, 255), 2, cv2.LINE_AA)

    # Score & Thresholds readout
    cv2.putText(right_panel, f"Score: {anomaly_score:.3f}", (480, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(right_panel, f"PASS < {pass_thresh:.2f}", (480, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 140), 1, cv2.LINE_AA)
    cv2.putText(right_panel, f"FAIL >= {fail_thresh:.2f}", (480, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 130, 240), 1, cv2.LINE_AA)
    cv2.putText(right_panel, f"Latency: {latency_ms:.1f}ms", (480, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 185, 195), 1, cv2.LINE_AA)

    # Score bar across bottom of right panel
    bar_x1, bar_y1, bar_x2, bar_y2 = 24, 305, 616, 326
    cv2.rectangle(right_panel, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 45, 50), -1)
    fill_ratio = min(max(anomaly_score / 4.5, 0.0), 1.0)
    fill_x = int(bar_x1 + fill_ratio * (bar_x2 - bar_x1))
    cv2.rectangle(right_panel, (bar_x1, bar_y1), (fill_x, bar_y2), dec_color, -1)

    pass_x = int(bar_x1 + min(pass_thresh / 4.5, 1.0) * (bar_x2 - bar_x1))
    fail_x = int(bar_x1 + min(fail_thresh / 4.5, 1.0) * (bar_x2 - bar_x1))
    cv2.line(right_panel, (pass_x, bar_y1 - 5), (pass_x, bar_y2 + 5), (80, 230, 100), 2)
    cv2.line(right_panel, (fail_x, bar_y1 - 5), (fail_x, bar_y2 + 5), (60, 70, 240), 2)
    cv2.putText(right_panel, f"ANOMALY SCORE METER | Unit: {unit_info['unit_id']} ({unit_info['archetype']})", (24, 294), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 210), 1, cv2.LINE_AA)

    # Top title in right panel
    cv2.putText(
        right_panel,
        f"QUALITY INSPECTOR | Frame {frame_idx + 1}/{total_frames}",
        (24, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 250),
        1,
        cv2.LINE_AA,
    )

    canvas[0:FRAME_H, FRAME_W:comp_w] = right_panel

    # Bottom Telemetry Bar (80px)
    cv2.line(canvas, (0, FRAME_H), (comp_w, FRAME_H), (70, 70, 78), 2)
    cv2.putText(canvas, "CONVEYOR UNIT INSPECTION TIMELINE:", (18, FRAME_H + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 185, 195), 1, cv2.LINE_AA)

    chip_w = 196
    for idx, u in enumerate(UNITS):
        uid = u["unit_id"]
        cx1 = 18 + idx * (chip_w + 10)
        cy1 = FRAME_H + 36
        cx2 = cx1 + chip_w
        cy2 = comp_h - 10

        u_dec = unit_decisions.get(uid)
        if u_dec is None:
            bg = (38, 38, 42)
            txt_col = (140, 140, 150)
            status_txt = "PENDING"
        else:
            bg = dec_colors.get(u_dec, (60, 60, 65))
            txt_col = (255, 255, 255)
            status_txt = u_dec

        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), bg, -1)
        if uid == unit_info["unit_id"]:
            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (255, 255, 255), 2)
        cv2.putText(canvas, f"{uid}: {status_txt}", (cx1 + 10, cy1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, txt_col, 1, cv2.LINE_AA)

    return canvas


def main() -> None:
    print("=" * 72)
    print(" AUTOMOTIVE QUALITY INSPECTOR - SAMPLE VIDEO & PIPELINE RUNNER")
    print("=" * 72)

    sample_video_path = QI_DIR / "data" / "sample_videos" / "bracket_assembly_conveyor.mp4"
    inspections_dir = QI_DIR / "results" / "inspections"
    output_dir = BASE_DIR / "output"
    media_dir = output_dir / "media"
    output_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    # Clear old events in inspections_dir for a clean run log
    if inspections_dir.exists():
        shutil.rmtree(inspections_dir)
    inspections_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate sample video
    print(f"\n[1/4] Generating calibrated sample video: {sample_video_path}")
    manifest = generate_sample_video(sample_video_path)
    shutil.copy2(sample_video_path, media_dir / sample_video_path.name)
    print(f"      Generated {len(manifest)} frames ({len(UNITS)} units x {FRAMES_PER_UNIT} frames @ {FPS:.0f} FPS)")

    # 2. Initialize QualityInspectionPipeline (PatchCore + calibrated thresholds + TemporalFilter)
    print("\n[2/4] Initializing QualityInspectionPipeline (PatchCore + Calibration + TemporalFilter)...")
    patchcore_ckpt = QI_DIR / "models" / "patchcore" / "patchcore_checkpoint.pt"
    calibration_path = QI_DIR / "results" / "reports" / "decision_calibration.json"
    roi_cfg = {
        "manual": {
            "coord_mode": "absolute",
            "x": ROI_X,
            "y": ROI_Y,
            "width": ROI_W,
            "height": ROI_H,
        }
    }
    temporal_cfg = TemporalFilterConfig(
        minimum_persistence_frames=1,
        max_cooldown_frames=18,
        spatial_similarity_threshold=0.3,
    )

    pipeline = QualityInspectionPipeline(
        model_checkpoint=patchcore_ckpt,
        decision_calibration_path=calibration_path,
        roi_config=roi_cfg,
        temporal_config=temporal_cfg,
        output_dir=inspections_dir,
        enable_temporal=True,
        device="cpu",
    )

    pass_thresh = pipeline.decision_engine.thresholds.pass_threshold
    fail_thresh = pipeline.decision_engine.thresholds.fail_threshold

    # Also load PaDiM & EfficientAD for keyframe multi-model comparison
    padim_inf = PatchCoreInferencer(QI_DIR / "models" / "padim" / "padim_checkpoint.pt", device="cpu")
    eff_inf = PatchCoreInferencer(QI_DIR / "models" / "efficientad" / "efficientad_checkpoint.pt", device="cpu")

    # 3. Process video frame-by-frame
    print("\n[3/4] Running frame-by-frame quality inspection on generated video...")
    cap = cv2.VideoCapture(str(sample_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open generated video: {sample_video_path}")

    annotated_video_path = media_dir / "bracket_inspection_annotated.mp4"
    writer = _open_video_writer(annotated_video_path, FPS, (1280, 440))

    frame_records: List[Dict[str, Any]] = []
    decision_counts: Counter[str] = Counter()
    unit_scores: Dict[str, List[float]] = {u["unit_id"]: [] for u in UNITS}
    unit_decisions: Dict[str, str] = {}
    unit_keyframes: Dict[str, np.ndarray] = {}
    multi_model_keyframes: List[Dict[str, Any]] = []
    emitted_events: List[Dict[str, Any]] = []

    t_start_all = time.perf_counter()

    for frame_idx in range(len(manifest)):
        ok, frame = cap.read()
        if not ok:
            break

        u_info = manifest[frame_idx]
        uid = u_info["unit_id"]
        timestamp = frame_idx / FPS

        # Run full pipeline temporal frame inspection (logs events & evidence)
        _, events = pipeline.inspect_video_frame(
            frame=frame,
            frame_idx=frame_idx,
            timestamp=timestamp,
            camera_id="AOI_CAM_01",
            product_id=uid,
            save_evidence=True,
        )
        for ev in events:
            emitted_events.append(ev.to_dict())

        # Also extract per-frame anomaly map & score for live annotated video rendering
        roi_crop, _ = pipeline._extract_roi(frame)
        inf_res = pipeline.inferencer.predict(roi_crop)
        score = float(inf_res["anomaly_score"])
        amap = inf_res["anomaly_map"]
        latency_ms = float(inf_res["latency_ms"])
        decision = pipeline.decision_engine.decide(score).value
        loc_thresh = max(pass_thresh * 1.45, float(amap.max()) * 0.62)
        bbox = pipeline.localizer.extract_bbox(amap, threshold=loc_thresh)

        decision_counts[decision] += 1
        unit_scores[uid].append(score)
        unit_decisions[uid] = decision

        # Mid-unit keyframe: benchmark PaDiM & EfficientAD as well
        if frame_idx % FRAMES_PER_UNIT == FRAMES_PER_UNIT // 2:
            padim_res = padim_inf.predict(roi_crop)
            eff_res = eff_inf.predict(roi_crop)
            multi_model_keyframes.append(
                {
                    "unit_id": uid,
                    "archetype": u_info["archetype"],
                    "label": u_info["label"],
                    "frame_idx": frame_idx,
                    "patchcore_score": round(score, 4),
                    "patchcore_decision": decision,
                    "patchcore_latency_ms": round(latency_ms, 2),
                    "padim_score": round(float(padim_res["anomaly_score"]), 4),
                    "padim_latency_ms": round(float(padim_res["latency_ms"]), 2),
                    "efficientad_score": round(float(eff_res["anomaly_score"]), 4),
                    "efficientad_latency_ms": round(float(eff_res["latency_ms"]), 2),
                }
            )

        composite = render_annotated_composite(
            frame_bgr=frame,
            unit_info=u_info,
            frame_idx=frame_idx,
            total_frames=len(manifest),
            anomaly_score=score,
            decision=decision,
            anomaly_map=amap,
            defect_bbox=bbox,
            pass_thresh=pass_thresh,
            fail_thresh=fail_thresh,
            latency_ms=latency_ms,
            unit_decisions=unit_decisions,
        )
        writer.write(composite)

        if frame_idx % FRAMES_PER_UNIT == FRAMES_PER_UNIT // 2:
            unit_keyframes[uid] = composite

        frame_records.append(
            {
                "frame": frame_idx,
                "timestamp_s": round(timestamp, 3),
                "unit_id": uid,
                "archetype": u_info["archetype"],
                "anomaly_score": round(score, 4),
                "decision": decision,
                "bbox_xywh": bbox,
                "latency_ms": round(latency_ms, 2),
            }
        )

        if (frame_idx + 1) % 48 == 0:
            print(
                f"      Processed {frame_idx + 1}/{len(manifest)} frames | "
                f"Unit {uid} ({u_info['archetype']}): {decision} (score={score:.3f})"
            )

    cap.release()
    writer.release()
    total_wall_s = time.perf_counter() - t_start_all

    # 4. Save visual strip of all 6 units
    strip_path = media_dir / "unit_keyframes_strip.png"
    if unit_keyframes:
        rows = [cv2.resize(unit_keyframes[u["unit_id"]], (960, 330)) for u in UNITS if u["unit_id"] in unit_keyframes]
        strip_img = np.vstack(rows)
        cv2.imwrite(str(strip_path), strip_img)

    # Aggregate unit summaries
    unit_summaries = []
    for u in UNITS:
        uid = u["unit_id"]
        scores = unit_scores[uid]
        mean_s = float(np.mean(scores))
        max_s = float(np.max(scores))
        min_s = float(np.min(scores))
        verdict = pipeline.decision_engine.decide(mean_s).value
        unit_summaries.append(
            {
                "unit_id": uid,
                "archetype": u["archetype"],
                "description": u["label"],
                "frames": len(scores),
                "mean_anomaly_score": round(mean_s, 4),
                "min_anomaly_score": round(min_s, 4),
                "max_anomaly_score": round(max_s, 4),
                "verdict": verdict,
            }
        )

    # Save JSON summary
    summary_payload = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample_video": str(sample_video_path),
        "annotated_video": str(annotated_video_path),
        "keyframe_strip": str(strip_path),
        "model_checkpoint": str(patchcore_ckpt),
        "calibration_file": str(calibration_path),
        "thresholds": {
            "pass_threshold": round(pass_thresh, 4),
            "fail_threshold": round(fail_thresh, 4),
        },
        "video_metadata": {
            "width": FRAME_W,
            "height": FRAME_H,
            "fps": FPS,
            "total_frames": len(frame_records),
            "duration_seconds": round(len(frame_records) / FPS, 2),
        },
        "processing_wall_time_seconds": round(total_wall_s, 2),
        "mean_frame_latency_ms": round(float(np.mean([r["latency_ms"] for r in frame_records])), 2),
        "frame_decision_distribution": dict(decision_counts),
        "temporal_events_emitted": len(emitted_events),
        "events": emitted_events,
        "unit_summaries": unit_summaries,
        "multi_model_keyframe_comparison": multi_model_keyframes,
    }

    summary_json_path = output_dir / "inspection_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Save CSV summary
    summary_csv_path = output_dir / "inspection_summary.csv"
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["Unit ID", "Archetype", "Description", "Frames", "Mean Score", "Min Score", "Max Score", "Verdict"])
        for u in unit_summaries:
            w_csv.writerow([
                u["unit_id"],
                u["archetype"],
                u["description"],
                u["frames"],
                u["mean_anomaly_score"],
                u["min_anomaly_score"],
                u["max_anomaly_score"],
                u["verdict"],
            ])

    # Save Markdown Report
    report_md_path = output_dir / "INSPECTION_REPORT.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# 🔍 Automotive Quality Inspection Report\n\n")
        f.write(f"**Execution Timestamp:** {summary_payload['execution_timestamp']}  \n")
        f.write(f"**Primary Model:** `PatchCore (ResNet18)` (`patchcore_checkpoint.pt`)  \n")
        f.write(f"**Calibrated Thresholds:** `PASS < {pass_thresh:.4f}` | `REVIEW [{pass_thresh:.4f}, {fail_thresh:.4f})` | `FAIL >= {fail_thresh:.4f}`  \n")
        f.write(f"**Sample Video:** `{sample_video_path.name}` ({FRAME_W}x{FRAME_H} @ {FPS:.0f} FPS, {len(frame_records)} frames / {len(frame_records)/FPS:.1f}s)  \n")
        f.write(f"**Total Wall Time:** {total_wall_s:.2f}s (Mean PatchCore inference latency: {summary_payload['mean_frame_latency_ms']:.1f} ms/frame)  \n")
        f.write(f"**Temporal Quality Events Emitted:** {len(emitted_events)}  \n\n")

        f.write("## 📦 Unit-by-Unit Inspection Summary\n\n")
        f.write("| Unit ID | Archetype | Description | Frames | Mean Score | Min / Max | Verdict |\n")
        f.write("|---|---|---|---:|---:|---:|---|\n")
        for u in unit_summaries:
            f.write(
                f"| {u['unit_id']} | `{u['archetype']}` | {u['description']} | {u['frames']} | "
                f"{u['mean_anomaly_score']:.4f} | {u['min_anomaly_score']:.3f} / {u['max_anomaly_score']:.3f} | **{u['verdict']}** |\n"
            )

        f.write("\n## 🧠 Multi-Model Keyframe Comparison (PatchCore vs PaDiM vs EfficientAD)\n\n")
        f.write("| Unit ID | Archetype | PatchCore Score (ms) | PaDiM Score (ms) | EfficientAD Score (ms) | PatchCore Verdict |\n")
        f.write("|---|---|---:|---:|---:|---|\n")
        for m in multi_model_keyframes:
            f.write(
                f"| {m['unit_id']} | `{m['archetype']}` | {m['patchcore_score']:.4f} ({m['patchcore_latency_ms']:.1f}) | "
                f"{m['padim_score']:.4f} ({m['padim_latency_ms']:.1f}) | {m['efficientad_score']:.4f} ({m['efficientad_latency_ms']:.1f}) | **{m['patchcore_decision']}** |\n"
            )

        f.write("\n## 🎬 Generated Output Artifacts\n\n")
        f.write("- **Sample Conveyor Video:** [`bracket_assembly_conveyor.mp4`](media/bracket_assembly_conveyor.mp4)\n")
        f.write("- **Annotated Inspection Dashboard Video:** [`bracket_inspection_annotated.mp4`](media/bracket_inspection_annotated.mp4)\n")
        f.write("- **Keyframe Visual Strip:** [`unit_keyframes_strip.png`](media/unit_keyframes_strip.png)\n")
        f.write("- **JSON Summary & Events:** [`inspection_summary.json`](inspection_summary.json)\n")
        f.write("- **CSV Summary:** [`inspection_summary.csv`](inspection_summary.csv)\n")

    print("\n" + "=" * 72)
    print(f" COMPLETE! Results saved in: {output_dir}")
    print(f" Annotated Video: {annotated_video_path}")
    print(f" Report: {report_md_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
