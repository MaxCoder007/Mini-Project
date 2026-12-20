"""
Vision Agent Orchestrator for Multi-Role Smart Factory Monitoring.
Executes selected models on direct image/video/webcam input, evaluates negative
class rules, emits pop-up alert payloads, and generates a structured agent
reasoning message sequence.
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import cv2
import numpy as np

from platform_ui.registry import ModelRegistry, ModelSpec, WORKSPACE_ROOT

SATISH_DIR = str(WORKSPACE_ROOT / "satish_model")
if SATISH_DIR not in sys.path:
    sys.path.insert(0, SATISH_DIR)

from cv.production.counter import LineCounter
from cv.production.tracker import TrackProcessor

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from Dhanush_model.ppe_temporal import PPETemporalManager

UI_ROOT = Path(__file__).resolve().parent
EVIDENCE_DIR = UI_ROOT / "evidence"
EVENTS_LOG = UI_ROOT / "events" / "agent_events.jsonl"

RECOMMENDATION_HINTS = {
    "no_helmet": "Enforce hard-hat PPE compliance before allowing entry to active machinery zone.",
    "no_goggle": "Require protective safety eyewear at assembly/machining stations.",
    "no_gloves": "Verify cut/heat-resistant gloves are worn before handling components.",
    "no_boots": "Require steel-toe safety footwear inside marked aisle boundaries.",
    "fire": "URGENT: Trigger localized fire suppression, cut cell power, and alert floor safety team.",
    "smoke": "WARNING: Inspect equipment for overheating or electrical smoldering immediately.",
    "uncapped bottle": "Divert uncapped bottle to reject lane and inspect capping head torque.",
    "fail": "Quarantine part for manual QA review and inspect upstream tooling.",
    "review": "Hold component at QA buffer for secondary visual verification.",
    "bottle": "Prohibited beverage container detected in cleanroom/workstation zone.",
    "cell phone": "Mobile device distraction detected inside active industrial zone.",
}


def _recommendation_for(neg_class: str, role: str) -> str:
    key = neg_class.lower().strip()
    for k, msg in RECOMMENDATION_HINTS.items():
        if k in key:
            return msg
    return f"Investigate '{neg_class}' alert raised under {role} pipeline and verify station state."


def _severity_for(neg_class: str, conf: float) -> str:
    low = neg_class.lower()
    if any(w in low for w in ("fire", "fail", "no_helmet", "uncap")):
        return "HIGH"
    if conf >= 0.70:
        return "HIGH"
    return "MEDIUM"


class ProductionLineCounterSession:
    """
    Stateful per-stream IoU tracker + virtual line-crossing counter.
    Supports explicit ('horizontal' / 'vertical') or 'auto' dominant-axis orientation.
    """

    def __init__(self, orientation: str = "auto", source_name: str = ""):
        self.requested_orientation = orientation
        self.source_name = source_name.lower()
        self.tracker = TrackProcessor(iou_threshold=0.20, max_lost=20)
        self.h_counter: Optional[LineCounter] = None
        self.v_counter: Optional[LineCounter] = None
        self.active_orientation: Optional[str] = None
        self.prev_centers: Dict[int, tuple[float, float]] = {}
        self.total_dx = 0.0
        self.total_dy = 0.0
        self.seen_tracks: Dict[int, str] = {}
        self.line_coords: Optional[tuple[tuple[int, int], tuple[int, int]]] = None

    def _init_if_needed(self, frame_shape: tuple[int, ...]) -> None:
        if self.h_counter is not None:
            return
        h, w = frame_shape[:2]
        self.h_counter = LineCounter(line_start=(0, h // 2), line_end=(w - 1, h // 2), direction="any")
        self.v_counter = LineCounter(line_start=(w // 2, 0), line_end=(w // 2, h - 1), direction="any")

        if self.requested_orientation in ("horizontal", "vertical"):
            self.active_orientation = self.requested_orientation
        elif any(k in self.source_name for k in ("door", "car", "bottl", "conveyor")):
            self.active_orientation = "vertical"
        else:
            self.active_orientation = "horizontal"

        self.line_coords = (
            ((0, h // 2), (w - 1, h // 2))
            if self.active_orientation == "horizontal"
            else ((w // 2, 0), (w // 2, h - 1))
        )

    def update(self, yolo_results: Any, class_names: Any, frame_shape: tuple[int, ...]) -> Dict[str, Any]:
        self._init_if_needed(frame_shape)
        h, w = frame_shape[:2]
        tracks = self.tracker.process(yolo_results, class_names)

        # Accumulate motion along X and Y axes to refine 'auto' orientation
        for tr in tracks:
            tid = tr["track_id"]
            self.seen_tracks[tid] = str(tr.get("class_name", "item"))
            x1, y1, x2, y2 = tr["bbox"]
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            if tid in self.prev_centers:
                px, py = self.prev_centers[tid]
                self.total_dx += abs(cx - px)
                self.total_dy += abs(cy - py)
            self.prev_centers[tid] = (cx, cy)

        # Update both counters so switching orientation mid-stream preserves early crossings
        self.h_counter.update(tracks)
        self.v_counter.update(tracks)

        if self.requested_orientation == "auto" and (self.total_dx + self.total_dy) > 40.0:
            self.active_orientation = "vertical" if self.total_dx > self.total_dy * 1.1 else "horizontal"

        if self.active_orientation == "vertical":
            active_counter = self.v_counter
            self.line_coords = ((w // 2, 0), (w // 2, h - 1))
        else:
            active_counter = self.h_counter
            self.line_coords = ((0, h // 2), (w - 1, h // 2))

        counts = active_counter.get_counts()
        newly_counted = active_counter.get_newly_counted()
        tracked_counts: Dict[str, int] = {}
        for cls_lbl in self.seen_tracks.values():
            tracked_counts[cls_lbl] = tracked_counts.get(cls_lbl, 0) + 1
        return {
            "tracks": tracks,
            "counts": counts,
            "total_passed": sum(counts.values()),
            "tracked_counts": tracked_counts,
            "tracked_total": len(self.seen_tracks),
            "newly_counted": newly_counted,
            "orientation": self.active_orientation,
            "line_coords": self.line_coords,
        }

    def summary(self) -> Dict[str, Any]:
        tracked_counts: Dict[str, int] = {}
        for cls_lbl in self.seen_tracks.values():
            tracked_counts[cls_lbl] = tracked_counts.get(cls_lbl, 0) + 1
        if self.h_counter is None:
            return {
                "counts": {},
                "total_passed": 0,
                "tracked_counts": tracked_counts,
                "tracked_total": len(self.seen_tracks),
                "orientation": self.requested_orientation,
            }
        active_counter = self.v_counter if self.active_orientation == "vertical" else self.h_counter
        counts = active_counter.get_counts()
        return {
            "counts": counts,
            "total_passed": sum(counts.values()),
            "tracked_counts": tracked_counts,
            "tracked_total": len(self.seen_tracks),
            "orientation": self.active_orientation,
        }


class VisionAgentOrchestrator:
    """Agent-style coordinator over dynamically selected computer vision models."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._log_lock = threading.Lock()
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        EVENTS_LOG.parent.mkdir(parents=True, exist_ok=True)

    def _append_event(self, event: Dict[str, Any]) -> None:
        with self._log_lock:
            with open(EVENTS_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    def get_recent_events(self, limit: int = 40) -> List[Dict[str, Any]]:
        if not EVENTS_LOG.exists():
            return []
        with self._log_lock:
            lines = EVENTS_LOG.read_text(encoding="utf-8").splitlines()
        out: List[Dict[str, Any]] = []
        for line in reversed(lines[-limit:]):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    def clear_events(self) -> None:
        with self._log_lock:
            if EVENTS_LOG.exists():
                EVENTS_LOG.unlink()

    @staticmethod
    def encode_jpeg_b64(bgr: np.ndarray, quality: int = 85) -> str:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def _run_single_model(
        self,
        spec: ModelSpec,
        frame_bgr: np.ndarray,
        counter_session: Optional[ProductionLineCounterSession] = None,
        ppe_stabilizer: Optional[PPETemporalManager] = None,
        frame_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        bundle = self.registry.get_loaded_model(spec)
        model_lock = self.registry.get_model_lock(spec.model_id)
        neg_set = {c.lower().strip() for c in spec.negative_classes}
        filter_set = {c.lower().strip() for c in spec.class_filter} if spec.class_filter else None

        detections: List[Dict[str, Any]] = []
        negative_hits: List[Dict[str, Any]] = []
        alert_hits: List[Dict[str, Any]] = []
        extra_info: Dict[str, Any] = {}

        if spec.kind == "patchcore":
            inf = bundle["inferencer"]
            de = bundle["decision_engine"]
            loc = bundle["localizer"]

            with model_lock:
                res = inf.predict(frame_bgr)
            score = float(res["anomaly_score"])
            amap = res["anomaly_map"]
            verdict = de.decide(score).value
            pass_t = de.thresholds.pass_threshold if de.thresholds else 1.0
            loc_thresh = max(pass_t * 1.45, float(amap.max()) * 0.62)
            bbox_xywh = loc.extract_bbox(amap, threshold=loc_thresh)

            h, w = frame_bgr.shape[:2]
            if bbox_xywh and len(bbox_xywh) == 4:
                bx, by, bw, bh = bbox_xywh
                sx, sy = w / amap.shape[1], h / amap.shape[0]
                xyxy = [int(bx * sx), int(by * sy), int((bx + bw) * sx), int((by + bh) * sy)]
            else:
                xyxy = [0, 0, w, h]

            is_neg = verdict.lower() in neg_set
            item = {
                "model_id": spec.model_id,
                "model_name": spec.name,
                "role": spec.role,
                "class_name": verdict,
                "confidence": round(min(1.0, score / 4.0), 4),
                "anomaly_score": round(score, 4),
                "bbox": xyxy,
                "is_negative": is_neg,
            }
            detections.append(item)
            if is_neg:
                negative_hits.append(item)
                alert_hits.append(item)
            extra_info["anomaly_score"] = round(score, 4)
            extra_info["verdict"] = verdict
        else:
            with model_lock:
                results = bundle.predict(
                    source=frame_bgr,
                    conf=spec.conf_threshold,
                    imgsz=spec.imgsz,
                    verbose=False,
                )
            track_id_by_bbox: Dict[tuple, int] = {}
            if counter_session is not None and spec.counting_enabled:
                count_res = counter_session.update(results, bundle.names, frame_bgr.shape)
                for tr in count_res["tracks"]:
                    bx = tuple(int(round(v)) for v in tr["bbox"])
                    track_id_by_bbox[bx] = tr["track_id"]
                extra_info["production_count"] = {
                    "total_passed": count_res["total_passed"],
                    "counts": count_res["counts"],
                    "tracked_total": count_res["tracked_total"],
                    "tracked_counts": count_res["tracked_counts"],
                    "newly_counted": count_res["newly_counted"],
                    "orientation": count_res["orientation"],
                    "line_coords": count_res["line_coords"],
                }

            if results:
                r = results[0]
                names = r.names
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls.item())
                        cls_name = (
                            names.get(cls_id, str(cls_id))
                            if isinstance(names, dict)
                            else names[cls_id]
                        )
                        if filter_set is not None and cls_name.lower().strip() not in filter_set:
                            continue
                        conf = float(box.conf.item())
                        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                        tid = track_id_by_bbox.get((x1, y1, x2, y2))
                        is_neg = cls_name.lower().strip() in neg_set
                        item = {
                            "model_id": spec.model_id,
                            "model_name": spec.name,
                            "role": spec.role,
                            "class_name": cls_name,
                            "confidence": round(conf, 4),
                            "bbox": [x1, y1, x2, y2],
                            "track_id": tid,
                            "is_negative": is_neg,
                        }
                        detections.append(item)
                        if is_neg:
                            negative_hits.append(item)
                            alert_hits.append(item)

            if spec.model_id == "ppe_safety" and ppe_stabilizer is not None:
                ppe_res = ppe_stabilizer.update(detections, spec.negative_classes, frame_index=frame_index)
                detections = ppe_res["detections"]
                negative_hits = ppe_res["confirmed_hits"]
                alert_hits = ppe_res["alert_hits"]
                extra_info["ppe_temporal"] = ppe_res["stats"]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model_id": spec.model_id,
            "model_name": spec.name,
            "role": spec.role,
            "latency_ms": latency_ms,
            "detections": detections,
            "negative_hits": negative_hits,
            "alert_hits": alert_hits,
            "extra": extra_info,
        }

    @staticmethod
    def _annotate_frame(
        frame_bgr: np.ndarray,
        all_detections: List[Dict[str, Any]],
        counting_overlays: Optional[List[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Draw counting lines first so boxes sit cleanly over them
        total_passed = 0
        if counting_overlays:
            for ov in counting_overlays:
                total_passed += int(ov.get("total_passed", 0))
                coords = ov.get("line_coords")
                if coords:
                    p1, p2 = coords
                    cv2.line(canvas, p1, p2, (0, 215, 255), 3)
                    lbl = f"COUNT LINE ({ov.get('orientation', '').upper()})"
                    cv2.putText(
                        canvas,
                        lbl,
                        (max(12, p1[0] + 10), max(28, p1[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 215, 255),
                        2,
                        cv2.LINE_AA,
                    )

        # Draw positive detections first, negative detections on top so alerts stand out
        ordered = sorted(all_detections, key=lambda d: bool(d.get("is_negative", False)))
        for det in ordered:
            is_neg = bool(det.get("is_negative", False))
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            tid_str = f"#{det['track_id']} " if det.get("track_id") is not None else ""

            if is_neg:
                color = (35, 45, 245)  # Crimson Red
                if det.get("in_cooldown"):
                    tag = f"[COOLDOWN] {tid_str}{det['class_name']} {det['confidence']*100:.0f}%"
                elif det.get("confirm_count") is not None:
                    tag = f"[CONFIRMED {det['confirm_count']}/{det['confirm_window']}] {tid_str}{det['class_name']} {det['confidence']*100:.0f}%"
                else:
                    tag = f"[ALERT] {tid_str}{det['class_name']} {det['confidence']*100:.0f}%"
                thickness = 3
            elif det.get("confirm_count") is not None and not det.get("confirmed", False):
                color = (0, 165, 255)  # Amber for unconfirmed transient detection
                tag = f"[VERIFY {det['confirm_count']}/{det['confirm_window']}] {tid_str}{det['class_name']} {det['confidence']*100:.0f}%"
                thickness = 2
            else:
                color = (60, 210, 110)  # Emerald Green
                tag = f"{tid_str}{det['class_name']} {det['confidence']*100:.0f}%"
                thickness = 2

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            by1 = max(0, y1 - th - 8)
            bx2 = min(w - 1, x1 + tw + 10)
            cv2.rectangle(canvas, (x1, by1), (bx2, y1), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 5, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2 if is_neg else 1,
                cv2.LINE_AA,
            )

        if counting_overlays:
            total_tracked = sum(int(ov.get("tracked_total", 0)) for ov in counting_overlays)
            hud = f"PRODUCTION COUNT: {total_passed}"
            if total_tracked > 0 and total_tracked != total_passed:
                hud += f" (Tracked: {total_tracked})"
            (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            cv2.rectangle(canvas, (12, 12), (28 + hw, 24 + hh + 6), (20, 30, 45), -1)
            cv2.rectangle(canvas, (12, 12), (28 + hw, 24 + hh + 6), (0, 215, 255), 2)
            cv2.putText(canvas, hud, (20, 20 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 235, 255), 2, cv2.LINE_AA)

        return canvas

    def resolve_auto_model_ids(
        self,
        source_path: str,
        kind: str = "video",
        source_name: str = "",
    ) -> List[str]:
        """Probe representative frames to pick the best domain model(s) automatically."""
        low_name = (source_name or Path(source_path).name).lower()
        if "bracket" in low_name or "patchcore" in low_name:
            if self.registry.get_spec("quality_bracket"):
                return ["quality_bracket"]

        probe_frames: List[np.ndarray] = []
        if kind == "image":
            bgr = cv2.imread(source_path)
            if bgr is not None:
                probe_frames.append(bgr)
        else:
            cap = cv2.VideoCapture(source_path)
            if cap.isOpened():
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                indices = sorted({max(0, min(total - 1, int(total * p))) for p in (0.25, 0.55, 0.80)})
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        probe_frames.append(frm)
                cap.release()

        if not probe_frames:
            return [s.model_id for s in self.registry.get_active_specs()]

        catalog_dicts = self.registry.list_catalog()
        specialist_ids = ["production_parts", "water_bottle", "ppe_safety", "fire_smoke"]
        for d in catalog_dicts:
            mid = d["model_id"]
            if d.get("is_custom") and d.get("kind") == "yolo" and mid not in specialist_ids:
                specialist_ids.append(mid)

        scores: Dict[str, float] = {}
        hit_counts: Dict[str, int] = {}

        for mid in specialist_ids:
            spec = self.registry.get_spec(mid)
            if not spec or not Path(spec.model_path).exists():
                continue
            bundle = self.registry.get_loaded_model(spec)
            model_lock = self.registry.get_model_lock(spec.model_id)
            confs: List[float] = []
            for frm in probe_frames:
                with model_lock:
                    res = bundle.predict(
                        source=frm,
                        conf=spec.conf_threshold,
                        imgsz=spec.imgsz,
                        verbose=False,
                    )
                if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                    confs.extend(float(b.conf.item()) for b in res[0].boxes)
            if confs:
                top_confs = sorted(confs, reverse=True)[:5]
                scores[mid] = max(confs) * 0.75 + (sum(top_confs) / len(top_confs)) * 0.25 + min(0.12, len(confs) * 0.015)
                hit_counts[mid] = len(confs)

        chosen: List[str] = []
        primary_candidates = {k: v for k, v in scores.items() if k != "fire_smoke"}
        if primary_candidates:
            best_primary = max(primary_candidates, key=primary_candidates.get)
            chosen.append(best_primary)
        if "fire_smoke" in scores and hit_counts.get("fire_smoke", 0) > 0:
            if "fire_smoke" not in chosen:
                chosen.append("fire_smoke")

        if not chosen:
            coco_spec = self.registry.get_spec("coco_objects")
            if coco_spec and Path(coco_spec.model_path).exists():
                bundle = self.registry.get_loaded_model(coco_spec)
                model_lock = self.registry.get_model_lock("coco_objects")
                with model_lock:
                    res = bundle.predict(source=probe_frames[0], conf=coco_spec.conf_threshold, imgsz=coco_spec.imgsz, verbose=False)
                if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                    chosen.append("coco_objects")

        if not chosen:
            chosen = [s.model_id for s in self.registry.get_active_specs()]
        return chosen

    def step_counters_only(
        self,
        frame_bgr: np.ndarray,
        session_counters: Dict[str, ProductionLineCounterSession],
        source_name: str = "Direct Input",
        allowed_model_ids: Optional[List[str]] = None,
    ) -> None:
        """Advance line-crossing trackers on skipped video frames so no items are missed."""
        allowed_set = set(allowed_model_ids) if allowed_model_ids else None
        specs = (
            [self.registry.get_spec(mid) for mid in allowed_set if self.registry.get_spec(mid) is not None]
            if allowed_set is not None
            else self.registry.get_active_specs()
        )
        for spec in specs:
            if not spec.counting_enabled or spec.kind != "yolo":
                continue
            cs = session_counters.get(spec.model_id)
            if cs is None:
                cs = ProductionLineCounterSession(orientation=spec.line_orientation, source_name=source_name)
                session_counters[spec.model_id] = cs
            self._run_single_model(spec, frame_bgr, counter_session=cs)

    def inspect_frame(
        self,
        frame_bgr: np.ndarray,
        source_name: str = "Direct Input",
        camera_id: str = "UI-INPUT-01",
        save_evidence: bool = True,
        frame_index: Optional[int] = None,
        session_counters: Optional[Dict[str, ProductionLineCounterSession]] = None,
        allowed_model_ids: Optional[List[str]] = None,
        session_ppe: Optional[Dict[str, PPETemporalManager]] = None,
        session_cooldowns: Optional[Dict[tuple, int]] = None,
        cooldown_frames: int = 90,
    ) -> Dict[str, Any]:
        """Run full Agentic inspection pipeline on a single BGR frame."""
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        if allowed_model_ids:
            active_specs = [
                s for s in (self.registry.get_spec(mid) for mid in allowed_model_ids)
                if s is not None
            ]
        else:
            active_specs = self.registry.get_active_specs()
        agent_messages: List[Dict[str, Any]] = []

        if not active_specs:
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "PLANNER",
                    "level": "warn",
                    "title": "No Active Models Selected",
                    "text": "Select or add at least one model in the left workspace before running inspection.",
                    "timestamp": ts_str,
                }
            )
            return {
                "status": "NO_MODELS",
                "annotated_b64": self.encode_jpeg_b64(frame_bgr),
                "detections": [],
                "negative_hits": [],
                "popup_alerts": [],
                "agent_messages": agent_messages,
                "model_summaries": [],
                "production_counts": {"total_passed": 0, "by_class": {}, "by_model": []},
                "total_latency_ms": 0.0,
            }

        frame_tag = f" (frame #{frame_index})" if frame_index is not None else ""
        model_list_str = ", ".join(f"{s.name}" for s in active_specs)
        agent_messages.append(
            {
                "id": uuid4().hex[:8],
                "step": "PLANNER",
                "step_label": "Getting Ready",
                "level": "info",
                "title": f"Looking at '{source_name}'{frame_tag}",
                "text": f"I'm checking this with {len(active_specs)} active watcher(s): {model_list_str}.",
                "timestamp": ts_str,
            }
        )

        all_detections: List[Dict[str, Any]] = []
        all_negatives: List[Dict[str, Any]] = []
        all_alertable_negatives: List[Dict[str, Any]] = []
        model_summaries: List[Dict[str, Any]] = []
        counting_overlays: List[Dict[str, Any]] = []
        combined_by_class: Dict[str, int] = {}
        tracked_by_class_all: Dict[str, int] = {}
        detected_by_class_all: Dict[str, int] = {}
        total_passed_all = 0
        tracked_total_all = 0
        total_latency = 0.0

        for spec in active_specs:
            try:
                cs = None
                if spec.counting_enabled and session_counters is not None:
                    cs = session_counters.get(spec.model_id)
                    if cs is None:
                        cs = ProductionLineCounterSession(orientation=spec.line_orientation, source_name=source_name)
                        session_counters[spec.model_id] = cs

                ppe_stab = None
                if spec.model_id == "ppe_safety" and session_ppe is not None:
                    ppe_stab = session_ppe.get(spec.model_id)
                    if ppe_stab is None:
                        ppe_stab = PPETemporalManager()
                        session_ppe[spec.model_id] = ppe_stab

                res = self._run_single_model(
                    spec,
                    frame_bgr,
                    counter_session=cs,
                    ppe_stabilizer=ppe_stab,
                    frame_index=frame_index,
                )
                total_latency += res["latency_ms"]
                raw_alert_hits = res.get("alert_hits", res["negative_hits"])

                # Apply stream cooldown inside engine for non-PPE models so evidence/events.jsonl/popups don't spam
                if spec.model_id != "ppe_safety" and session_cooldowns is not None and frame_index is not None:
                    filtered_non_ppe_alerts = []
                    newly_alerted_keys = set()
                    for hit in raw_alert_hits:
                        cd_key = (spec.model_id, str(hit["class_name"]).lower().strip())
                        last_f = session_cooldowns.get(cd_key)
                        if last_f is not None and (frame_index - last_f) < cooldown_frames and cd_key not in newly_alerted_keys:
                            hit["in_cooldown"] = True
                            hit["should_alert"] = False
                        else:
                            hit["in_cooldown"] = False
                            hit["should_alert"] = True
                            filtered_non_ppe_alerts.append(hit)
                            newly_alerted_keys.add(cd_key)
                    for k in newly_alerted_keys:
                        session_cooldowns[k] = frame_index
                    raw_alert_hits = filtered_non_ppe_alerts

                all_detections.extend(res["detections"])
                all_negatives.extend(res["negative_hits"])
                all_alertable_negatives.extend(raw_alert_hits)

                neg_count = len(res["negative_hits"])
                alert_count = len(raw_alert_hits)
                cls_counts: Dict[str, int] = {}
                for d in res["detections"]:
                    cls_counts[d["class_name"]] = cls_counts.get(d["class_name"], 0) + 1
                    detected_by_class_all[d["class_name"]] = detected_by_class_all.get(d["class_name"], 0) + 1
                summary_str = ", ".join(f"{v}× {k}" for k, v in cls_counts.items()) or "nothing matching the watchlist"

                pc_info = res["extra"].get("production_count")
                if pc_info:
                    total_passed_all += pc_info["total_passed"]
                    tracked_total_all += pc_info.get("tracked_total", 0)
                    for k, v in pc_info["counts"].items():
                        combined_by_class[k] = combined_by_class.get(k, 0) + v
                    for k, v in pc_info.get("tracked_counts", {}).items():
                        tracked_by_class_all[k] = tracked_by_class_all.get(k, 0) + v
                    counting_overlays.append(
                        {
                            "model_id": spec.model_id,
                            "model_name": spec.name,
                            **pc_info,
                        }
                    )
                    count_note = f" Production Count: {pc_info['total_passed']} passed (Tracked: {pc_info.get('tracked_total', 0)})."
                else:
                    count_note = ""

                agent_messages.append(
                    {
                        "id": uuid4().hex[:8],
                        "step": "PERCEPTION",
                        "step_label": "What I Saw",
                        "level": "alert" if neg_count > 0 else "ok",
                        "title": f"{spec.name} finished in {res['latency_ms']:.0f} ms",
                        "text": (
                            f"I spotted {summary_str} — and {neg_count} of those need your attention.{count_note}"
                            if neg_count > 0
                            else f"I spotted {summary_str}.{count_note or ' Everything from this check looks fine.'}"
                        ),
                        "timestamp": ts_str,
                    }
                )
                model_summaries.append(
                    {
                        "model_id": spec.model_id,
                        "model_name": spec.name,
                        "role": spec.role,
                        "latency_ms": res["latency_ms"],
                        "total_detections": len(res["detections"]),
                        "negative_count": neg_count,
                        "class_counts": cls_counts,
                        "extra": res["extra"],
                    }
                )
            except Exception as exc:
                agent_messages.append(
                    {
                        "id": uuid4().hex[:8],
                        "step": "ERROR",
                        "level": "warn",
                        "title": f"{spec.name} Error",
                        "text": str(exc),
                        "timestamp": ts_str,
                    }
                )

        annotated = self._annotate_frame(frame_bgr, all_detections, counting_overlays=counting_overlays)
        annotated_b64 = self.encode_jpeg_b64(annotated)
        popup_alerts: List[Dict[str, Any]] = []

        if all_alertable_negatives:
            evidence_url = ""
            if save_evidence:
                ev_name = f"alert_{int(time.time() * 1000)}_{uuid4().hex[:6]}.jpg"
                ev_path = EVIDENCE_DIR / ev_name
                cv2.imwrite(str(ev_path), annotated)
                evidence_url = f"/evidence/{ev_name}"

            # Group negative hits by (model_id, class_name, track_id) so distinct worker tracks keep separate identities
            grouped: Dict[tuple, Dict[str, Any]] = {}
            for hit in all_alertable_negatives:
                key = (hit["model_id"], hit["class_name"], hit.get("track_id"))
                if key not in grouped or hit["confidence"] > grouped[key]["confidence"]:
                    grouped[key] = dict(hit)
                grouped[key]["count"] = grouped.get(key, {}).get("count", 0) + 1

            neg_labels = ", ".join(
                f"{v['count']}× {v['class_name']}" + (f" (Track #{v['track_id']})" if v.get("track_id") is not None else "")
                for v in grouped.values()
            )
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "EVALUATOR",
                    "step_label": "Confirmed Issue",
                    "level": "alert",
                    "title": f"Hold on — I confirmed {len(all_alertable_negatives)} concern(s)",
                    "text": f"I verified {neg_labels} on your alert list. Preparing a heads-up for your team.",
                    "timestamp": ts_str,
                }
            )

            recommendations: List[str] = []
            for key, hit in grouped.items():
                sev = _severity_for(hit["class_name"], hit["confidence"])
                rec = _recommendation_for(hit["class_name"], hit["role"])
                recommendations.append(f"[{hit['class_name']}] {rec}")
                alert_obj = {
                    "event_id": uuid4().hex[:10],
                    "timestamp": ts_str,
                    "camera_id": camera_id,
                    "source": source_name,
                    "frame_index": frame_index,
                    "track_id": hit.get("track_id"),
                    "role": hit["role"],
                    "model_id": hit["model_id"],
                    "model_name": hit["model_name"],
                    "negative_class": hit["class_name"],
                    "count": hit["count"],
                    "confidence": hit["confidence"],
                    "severity": sev,
                    "bbox": hit["bbox"],
                    "evidence_url": evidence_url,
                    "recommendation": rec,
                }
                popup_alerts.append(alert_obj)
                self._append_event(alert_obj)

            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "ALERT_DISPATCH",
                    "step_label": "Heads Up Sent",
                    "level": "alert",
                    "title": f"Sent {len(popup_alerts)} alert notification(s)",
                    "text": "I popped up an alert on your screen and saved a snapshot so you can review it anytime.",
                    "evidence_url": evidence_url,
                    "timestamp": ts_str,
                }
            )
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "RECOMMENDATION",
                    "step_label": "Suggested Next Step",
                    "level": "warn",
                    "title": "Here's what I recommend",
                    "text": " • ".join(recommendations),
                    "timestamp": ts_str,
                }
            )
            status = "NEGATIVE_DETECTED"
        elif all_negatives:
            # Violation remains confirmed on screen, but per-track cooldown is suppressing repeat popups
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "EVALUATOR",
                    "step_label": "Cooldown Active",
                    "level": "warn",
                    "title": "Ongoing violation tracked (cooldown active)",
                    "text": f"Tracking {len(all_negatives)} confirmed violation(s); repeat alert suppressed during track cooldown.",
                    "timestamp": ts_str,
                }
            )
            status = "NEGATIVE_DETECTED"
        else:
            pending_cnt = sum(1 for d in all_detections if d.get("confirm_count") is not None and not d.get("confirmed"))
            if pending_cnt:
                agent_messages.append(
                    {
                        "id": uuid4().hex[:8],
                        "step": "EVALUATOR",
                        "step_label": "Verifying",
                        "level": "info",
                        "title": "Monitoring transient PPE detection",
                        "text": f"Held {pending_cnt} transient detection(s) for temporal confirmation before alerting.",
                        "timestamp": ts_str,
                    }
                )
            else:
                agent_messages.append(
                    {
                        "id": uuid4().hex[:8],
                        "step": "EVALUATOR",
                        "step_label": "All Clear",
                        "level": "ok",
                        "title": "Everything looks good!",
                        "text": f"I checked across {len(active_specs)} active watcher(s) and didn't spot any confirmed issues.",
                        "timestamp": ts_str,
                    }
                )
            status = "CLEAN"

        return {
            "status": status,
            "annotated_b64": annotated_b64,
            "detections": all_detections,
            "negative_hits": all_negatives,
            "popup_alerts": popup_alerts,
            "agent_messages": agent_messages,
            "model_summaries": model_summaries,
            "production_counts": {
                "total_passed": total_passed_all,
                "by_class": combined_by_class,
                "tracked_total": tracked_total_all,
                "tracked_by_class": tracked_by_class_all,
                "detected_counts": detected_by_class_all,
                "models_used": [s.name for s in active_specs],
                "by_model": [
                    {
                        "model_id": ov["model_id"],
                        "model_name": ov["model_name"],
                        "total_passed": ov["total_passed"],
                        "counts": ov["counts"],
                        "tracked_total": ov.get("tracked_total", 0),
                        "tracked_counts": ov.get("tracked_counts", {}),
                        "orientation": ov["orientation"],
                    }
                    for ov in counting_overlays
                ],
            },
            "total_latency_ms": round(total_latency, 1),
        }
