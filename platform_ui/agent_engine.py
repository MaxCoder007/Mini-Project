"""
Vision Agent Orchestrator for Multi-Role Smart Factory Monitoring.
Executes selected models on direct image/video/webcam input, evaluates negative
class rules, emits pop-up alert payloads, and generates a structured agent
reasoning message sequence.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import cv2
import numpy as np

from platform_ui.registry import ModelRegistry, ModelSpec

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

    def _run_single_model(self, spec: ModelSpec, frame_bgr: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        bundle = self.registry.get_loaded_model(spec)
        neg_set = {c.lower().strip() for c in spec.negative_classes}
        filter_set = {c.lower().strip() for c in spec.class_filter} if spec.class_filter else None

        detections: List[Dict[str, Any]] = []
        negative_hits: List[Dict[str, Any]] = []
        extra_info: Dict[str, Any] = {}

        if spec.kind == "patchcore":
            inf = bundle["inferencer"]
            de = bundle["decision_engine"]
            loc = bundle["localizer"]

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
            extra_info["anomaly_score"] = round(score, 4)
            extra_info["verdict"] = verdict
        else:
            results = bundle.predict(
                source=frame_bgr,
                conf=spec.conf_threshold,
                imgsz=spec.imgsz,
                verbose=False,
            )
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
                        is_neg = cls_name.lower().strip() in neg_set
                        item = {
                            "model_id": spec.model_id,
                            "model_name": spec.name,
                            "role": spec.role,
                            "class_name": cls_name,
                            "confidence": round(conf, 4),
                            "bbox": [x1, y1, x2, y2],
                            "is_negative": is_neg,
                        }
                        detections.append(item)
                        if is_neg:
                            negative_hits.append(item)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model_id": spec.model_id,
            "model_name": spec.name,
            "role": spec.role,
            "latency_ms": latency_ms,
            "detections": detections,
            "negative_hits": negative_hits,
            "extra": extra_info,
        }

    @staticmethod
    def _annotate_frame(frame_bgr: np.ndarray, all_detections: List[Dict[str, Any]]) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Draw positive detections first, negative detections on top so alerts stand out
        ordered = sorted(all_detections, key=lambda d: bool(d.get("is_negative", False)))
        for det in ordered:
            is_neg = bool(det.get("is_negative", False))
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if is_neg:
                color = (35, 45, 245)  # Crimson Red
                tag = f"[ALERT] {det['class_name']} {det['confidence']*100:.0f}%"
                thickness = 3
            else:
                color = (60, 210, 110)  # Emerald Green
                tag = f"{det['class_name']} {det['confidence']*100:.0f}%"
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

        return canvas

    def inspect_frame(
        self,
        frame_bgr: np.ndarray,
        source_name: str = "Direct Input",
        camera_id: str = "UI-INPUT-01",
        save_evidence: bool = True,
        frame_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run full Agentic inspection pipeline on a single BGR frame."""
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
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
        model_summaries: List[Dict[str, Any]] = []
        total_latency = 0.0

        for spec in active_specs:
            try:
                res = self._run_single_model(spec, frame_bgr)
                total_latency += res["latency_ms"]
                all_detections.extend(res["detections"])
                all_negatives.extend(res["negative_hits"])

                neg_count = len(res["negative_hits"])
                cls_counts: Dict[str, int] = {}
                for d in res["detections"]:
                    cls_counts[d["class_name"]] = cls_counts.get(d["class_name"], 0) + 1
                summary_str = ", ".join(f"{v}× {k}" for k, v in cls_counts.items()) or "nothing matching the watchlist"

                agent_messages.append(
                    {
                        "id": uuid4().hex[:8],
                        "step": "PERCEPTION",
                        "step_label": "What I Saw",
                        "level": "alert" if neg_count > 0 else "ok",
                        "title": f"{spec.name} finished in {res['latency_ms']:.0f} ms",
                        "text": (
                            f"I spotted {summary_str} — and {neg_count} of those need your attention."
                            if neg_count > 0
                            else f"I spotted {summary_str}. Everything from this check looks fine."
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

        annotated = self._annotate_frame(frame_bgr, all_detections)
        annotated_b64 = self.encode_jpeg_b64(annotated)
        popup_alerts: List[Dict[str, Any]] = []

        if all_negatives:
            evidence_url = ""
            if save_evidence:
                ev_name = f"alert_{int(time.time() * 1000)}_{uuid4().hex[:6]}.jpg"
                ev_path = EVIDENCE_DIR / ev_name
                cv2.imwrite(str(ev_path), annotated)
                evidence_url = f"/evidence/{ev_name}"

            # Group negative hits by (model_id, class_name) to avoid noisy duplicate popups on the same frame
            grouped: Dict[tuple, Dict[str, Any]] = {}
            for hit in all_negatives:
                key = (hit["model_id"], hit["class_name"])
                if key not in grouped or hit["confidence"] > grouped[key]["confidence"]:
                    grouped[key] = dict(hit)
                grouped[key]["count"] = grouped.get(key, {}).get("count", 0) + 1

            neg_labels = ", ".join(f"{v['count']}× {v['class_name']}" for v in grouped.values())
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "EVALUATOR",
                    "step_label": "Issue Found",
                    "level": "alert",
                    "title": f"Hold on — I caught {len(all_negatives)} concern(s)",
                    "text": f"I found {neg_labels}, which is on your alert list. Preparing a heads-up for your team.",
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
        else:
            agent_messages.append(
                {
                    "id": uuid4().hex[:8],
                    "step": "EVALUATOR",
                    "step_label": "All Clear",
                    "level": "ok",
                    "title": "Everything looks good!",
                    "text": f"I checked across {len(active_specs)} active watcher(s) and didn't spot any issues.",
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
            "total_latency_ms": round(total_latency, 1),
        }
