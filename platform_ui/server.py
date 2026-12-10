"""
FastAPI Server for the Multi-Role Smart Factory Agentic Computer Vision UI.
Run with: python platform_ui/server.py
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from platform_ui.agent_engine import EVIDENCE_DIR, VisionAgentOrchestrator
from platform_ui.registry import ModelRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("platform_ui.server")

UI_ROOT = Path(__file__).resolve().parent
STATIC_DIR = UI_ROOT / "static"
UPLOAD_DIR = UI_ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

registry = ModelRegistry()
agent = VisionAgentOrchestrator(registry)

# Active video processing jobs
video_jobs: Dict[str, Dict[str, Any]] = {}

app = FastAPI(title="Smart Factory Agentic Vision Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/evidence", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")


class WorkspaceModelAction(BaseModel):
    model_id: str


class WorkspaceUpdatePayload(BaseModel):
    model_id: str
    enabled: Optional[bool] = None
    conf_threshold: Optional[float] = None
    negative_classes: Optional[List[str]] = None
    class_filter: Optional[List[str]] = None
    counting_enabled: Optional[bool] = None
    line_orientation: Optional[str] = None


class RegisterCustomPathPayload(BaseModel):
    name: str
    model_path: str
    role: str = "Custom Inspector"
    description: str = ""
    negative_classes: Optional[List[str]] = None
    class_filter: Optional[List[str]] = None
    conf_threshold: float = 0.25
    add_immediately: bool = True


class WebcamFramePayload(BaseModel):
    image_b64: str
    camera_id: str = "WEBCAM-01"


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "active_models": len(registry.get_active_specs())}


@app.get("/api/catalog")
def get_catalog():
    return {"catalog": registry.list_catalog(), "workspace": registry.list_workspace()}


@app.get("/api/workspace")
def get_workspace():
    return {"workspace": registry.list_workspace(), "events": agent.get_recent_events(limit=30)}


@app.post("/api/workspace/add")
def add_to_workspace(payload: WorkspaceModelAction):
    try:
        spec = registry.add_to_workspace(payload.model_id)
        return {"status": "added", "model": spec.to_dict(), "workspace": registry.list_workspace()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/workspace/remove")
def remove_from_workspace(payload: WorkspaceModelAction):
    try:
        spec = registry.remove_from_workspace(payload.model_id)
        return {"status": "removed", "model": spec.to_dict(), "workspace": registry.list_workspace()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/workspace/update")
def update_workspace_model(payload: WorkspaceUpdatePayload):
    try:
        spec = registry.update_model(
            model_id=payload.model_id,
            enabled=payload.enabled,
            conf_threshold=payload.conf_threshold,
            negative_classes=payload.negative_classes,
            class_filter=payload.class_filter,
            counting_enabled=payload.counting_enabled,
            line_orientation=payload.line_orientation,
        )
        return {"status": "updated", "model": spec.to_dict(), "workspace": registry.list_workspace()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/models/inspect_pt")
def inspect_pt(model_path: str):
    try:
        return registry.inspect_pt_file(model_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/models/register")
def register_custom_model(payload: RegisterCustomPathPayload):
    try:
        spec = registry.register_custom_model(
            name=payload.name,
            model_path=payload.model_path,
            role=payload.role,
            description=payload.description,
            negative_classes=payload.negative_classes,
            class_filter=payload.class_filter,
            conf_threshold=payload.conf_threshold,
            add_immediately=payload.add_immediately,
        )
        return {"status": "registered", "model": spec.to_dict(), "catalog": registry.list_catalog(), "workspace": registry.list_workspace()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/models/upload")
async def upload_custom_model(
    file: UploadFile = File(...),
    name: str = Form(...),
    role: str = Form("Custom Inspector"),
    negative_classes: str = Form(""),
    conf_threshold: float = Form(0.25),
):
    dest = UPLOAD_DIR / f"{uuid4().hex[:8]}_{Path(file.filename or 'model.pt').name}"
    contents = await file.read()
    dest.write_bytes(contents)
    neg_list = [x.strip() for x in negative_classes.split(",") if x.strip()] if negative_classes.strip() else None
    try:
        spec = registry.register_custom_model(
            name=name,
            model_path=str(dest),
            role=role,
            negative_classes=neg_list,
            conf_threshold=conf_threshold,
            add_immediately=True,
        )
        return {"status": "registered", "model": spec.to_dict(), "catalog": registry.list_catalog(), "workspace": registry.list_workspace()}
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/samples")
def list_samples():
    """Return quick-test sample images & videos available inside the workspace."""
    images: List[Dict[str, str]] = []
    videos: List[Dict[str, str]] = []

    candidates_img = [
        ("Water Bottle — UnCapped (Negative)", "water_bottle/bottle_cap_dataset/test/images/IMG_20240216_213008_jpg.rf.90c8bd6cbee2f2a7b0d0a6f3f0920b41.jpg"),
        ("Water Bottle — Capped (Nominal)", "water_bottle/bottle_cap_dataset/test/images/IMG_20240216_205441_jpg.rf.2226de4f7b7a4b41e895e5d69a5ac976.jpg"),
        ("Factory Fire + Smoke Scene", "factory-fire-smoke-detection/samples/scenes/factory_fire_smoke.jpg"),
        ("Factory Smoke Plume Scene", "factory-fire-smoke-detection/samples/scenes/factory_smoke.jpg"),
        ("Warehouse Switchgear Fire", "factory-fire-smoke-detection/samples/scenes_warehouse/warehouse_fire_smoke.jpg"),
        ("PPE Construction Workers", "Dhanush_model/samples/two-young-construction-workers-wearing-555864.jpg"),
    ]
    for label, rel in candidates_img:
        p = WORKSPACE_ROOT / rel
        if p.exists():
            images.append({"label": label, "path": rel})

    candidates_vid = [
        ("Production Line — Gears (satish_model)", "satish_model/data/videos/test/Gears.mp4"),
        ("Production Line — Car Doors (satish_model)", "satish_model/data/videos/test/door.mp4"),
        ("Production Line — Cars (satish_model)", "satish_model/data/videos/test/car.mp4"),
        ("Production Line — Spark Plugs (satish_model)", "satish_model/data/videos/test/Spark_plugs.mp4"),
        ("Production Line — Brake Pads (satish_model)", "satish_model/data/videos/test/Brake_pads.mp4"),
        ("Production Line — Bearings (satish_model)", "satish_model/data/videos/test/bearing.mp4"),
        ("Production Line — Car Hoods (satish_model)", "satish_model/data/videos/test/hood.mp4"),
        ("Water Bottle Conveyor Sample (12s)", "water_bottle/samples/bottling_conveyor_sample.mp4"),
        ("Factory Fire & Smoke Scenario (12s)", "factory-fire-smoke-detection/samples/factory_fire_smoke_scenario.mp4"),
        ("Warehouse Switchgear Stress (15s)", "factory-fire-smoke-detection/samples/warehouse_stress_scenario.mp4"),
        ("PPE Mixed-Class Industrial Video", "Dhanush_model/samples/mixed_class_industrial_video.mp4"),
        ("Bracket Quality Inspection Conveyor", "niteesh_model/quality_inspection/data/sample_videos/bracket_assembly_conveyor.mp4"),
    ]
    for label, rel in candidates_vid:
        p = WORKSPACE_ROOT / rel
        if p.exists():
            videos.append({"label": label, "path": rel})

    return {"images": images, "videos": videos}


@app.post("/api/infer/image")
async def infer_image(
    file: Optional[UploadFile] = File(None),
    sample_path: Optional[str] = Form(None),
    camera_id: str = Form("DIRECT-IMG-01"),
):
    if file is not None:
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        source_name = file.filename or "uploaded_image.jpg"
    elif sample_path:
        p = (WORKSPACE_ROOT / sample_path).resolve()
        if not str(p).startswith(str(WORKSPACE_ROOT.resolve())) or not p.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found")
        bgr = cv2.imread(str(p))
        source_name = p.name
    else:
        raise HTTPException(status_code=400, detail="Provide an image file or sample_path")

    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    result = agent.inspect_frame(bgr, source_name=source_name, camera_id=camera_id, save_evidence=True)
    return result


@app.post("/api/infer/webcam")
def infer_webcam(payload: WebcamFramePayload):
    raw_b64 = payload.image_b64.split(",")[-1]
    img_bytes = base64.b64decode(raw_b64)
    arr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid webcam image frame")
    return agent.inspect_frame(bgr, source_name="Live Webcam", camera_id=payload.camera_id, save_evidence=True)


@app.post("/api/infer/video")
async def start_video_job(
    file: Optional[UploadFile] = File(None),
    sample_path: Optional[str] = Form(None),
    stride: int = Form(4),
    camera_id: str = Form("DIRECT-VID-01"),
):
    if file is not None:
        vid_path = UPLOAD_DIR / f"{uuid4().hex[:8]}_{Path(file.filename or 'video.mp4').name}"
        vid_path.write_bytes(await file.read())
        source_name = file.filename or vid_path.name
    elif sample_path:
        p = (WORKSPACE_ROOT / sample_path).resolve()
        if not str(p).startswith(str(WORKSPACE_ROOT.resolve())) or not p.is_file():
            raise HTTPException(status_code=404, detail="Sample video not found")
        vid_path = p
        source_name = p.name
    else:
        raise HTTPException(status_code=400, detail="Provide a video file or sample_path")

    job_id = uuid4().hex[:10]
    video_jobs[job_id] = {
        "job_id": job_id,
        "video_path": str(vid_path),
        "source_name": source_name,
        "stride": max(1, min(30, int(stride))),
        "camera_id": camera_id,
        "stop_flag": threading.Event(),
        "status": "queued",
    }
    return {"job_id": job_id, "source_name": source_name}


@app.post("/api/video/stop/{job_id}")
def stop_video_job(job_id: str):
    job = video_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job["stop_flag"].set()
    return {"status": "stopping", "job_id": job_id}


@app.websocket("/ws/video/{job_id}")
async def video_stream_ws(websocket: WebSocket, job_id: str):
    await websocket.accept()
    job = video_jobs.get(job_id)
    if not job:
        await websocket.send_json({"type": "error", "detail": "Unknown job_id"})
        await websocket.close()
        return

    cap = cv2.VideoCapture(job["video_path"])
    if not cap.isOpened():
        await websocket.send_json({"type": "error", "detail": "Failed to open video"})
        await websocket.close()
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    stride = job["stride"]
    stop_flag: threading.Event = job["stop_flag"]
    last_alert_keys: Dict[tuple, int] = {}  # cooldown in frames per (model_id, neg_class)
    session_counters: Dict[str, Any] = {}

    try:
        frame_idx = 0
        while not stop_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % stride == 0:
                res = await asyncio.to_thread(
                    agent.inspect_frame,
                    frame,
                    job["source_name"],
                    job["camera_id"],
                    True,
                    frame_idx,
                    session_counters,
                )

                # Cooldown popup alerts in video stream (avoid popping every single sampled frame for the same ongoing hazard)
                filtered_popups = []
                for al in res["popup_alerts"]:
                    key = (al["model_id"], al["negative_class"])
                    last_f = last_alert_keys.get(key, -9999)
                    if frame_idx - last_f >= 24:
                        filtered_popups.append(al)
                        last_alert_keys[key] = frame_idx

                await websocket.send_json(
                    {
                        "type": "frame",
                        "frame_index": frame_idx,
                        "total_frames": total_frames,
                        "progress": round(min(100.0, (frame_idx + 1) / total_frames * 100.0), 1),
                        "status": res["status"],
                        "annotated_b64": res["annotated_b64"],
                        "detections": res["detections"],
                        "popup_alerts": filtered_popups,
                        "agent_messages": res["agent_messages"],
                        "model_summaries": res["model_summaries"],
                        "production_counts": res.get("production_counts", {"total_passed": 0, "by_class": {}, "by_model": []}),
                        "total_latency_ms": res["total_latency_ms"],
                    }
                )
                await asyncio.sleep(0.01)
            else:
                await asyncio.to_thread(agent.step_counters_only, frame, session_counters, job["source_name"])

            frame_idx += 1

        # Build final production count summary
        final_by_class: Dict[str, int] = {}
        final_by_model: List[Dict[str, Any]] = []
        final_total = 0
        for mid, cs in session_counters.items():
            s = cs.summary()
            spec = registry.get_spec(mid)
            final_total += s["total_passed"]
            for k, v in s["counts"].items():
                final_by_class[k] = final_by_class.get(k, 0) + v
            final_by_model.append(
                {
                    "model_id": mid,
                    "model_name": spec.name if spec else mid,
                    "total_passed": s["total_passed"],
                    "counts": s["counts"],
                    "orientation": s["orientation"],
                }
            )

        summary_msg = None
        if final_by_model:
            breakdown = ", ".join(f"{v}× {k}" for k, v in final_by_class.items()) or "0 items"
            summary_msg = {
                "id": uuid4().hex[:8],
                "step": "EVALUATOR",
                "step_label": "Final Production Count",
                "level": "ok",
                "title": f"Final Production Count: {final_total} item(s) passed",
                "text": f"Video completed for '{job['source_name']}'. Total items counted across the line: {final_total} ({breakdown}).",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

        await websocket.send_json(
            {
                "type": "completed",
                "stopped": stop_flag.is_set(),
                "final_production_counts": {
                    "total_passed": final_total,
                    "by_class": final_by_class,
                    "by_model": final_by_model,
                },
                "summary_message": summary_msg,
            }
        )
    except WebSocketDisconnect:
        stop_flag.set()
    finally:
        cap.release()


@app.get("/api/events")
def get_events(limit: int = 40):
    return {"events": agent.get_recent_events(limit=limit)}


@app.post("/api/events/clear")
def clear_events():
    agent.clear_events()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
