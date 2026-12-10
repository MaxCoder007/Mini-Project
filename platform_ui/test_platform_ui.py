"""Integration tests for Smart Factory Agentic Vision UI backend."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from platform_ui.server import app

client = TestClient(app)


def test_catalog_and_add_water_bottle():
    r = client.get("/api/catalog")
    assert r.status_code == 200
    ids = {m["model_id"] for m in r.json()["catalog"]}
    assert "water_bottle" in ids
    assert "ppe_safety" in ids
    assert "fire_smoke" in ids

    # Add water_bottle to main interface
    add_res = client.post("/api/workspace/add", json={"model_id": "water_bottle"})
    assert add_res.status_code == 200
    ws_ids = {m["model_id"] for m in add_res.json()["workspace"]}
    assert "water_bottle" in ws_ids


def test_agent_negative_class_popup_and_sequence_on_uncapped_bottle():
    client.post("/api/workspace/add", json={"model_id": "water_bottle"})
    uncapped_rel = "water_bottle/bottle_cap_dataset/test/images/IMG_20240216_213008_jpg.rf.90c8bd6cbee2f2a7b0d0a6f3f0920b41.jpg"
    r = client.post("/api/infer/image", data={"sample_path": uncapped_rel})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "NEGATIVE_DETECTED"
    assert any(a["negative_class"] == "UnCapped bottle" for a in data["popup_alerts"])
    steps = [m["step"] for m in data["agent_messages"]]
    assert "PLANNER" in steps
    assert "PERCEPTION" in steps
    assert "EVALUATOR" in steps
    assert "ALERT_DISPATCH" in steps
    assert "RECOMMENDATION" in steps


def test_agent_clean_on_capped_bottle():
    client.post("/api/workspace/add", json={"model_id": "water_bottle"})
    capped_rel = "water_bottle/bottle_cap_dataset/test/images/IMG_20240216_205441_jpg.rf.2226de4f7b7a4b41e895e5d69a5ac976.jpg"
    r = client.post("/api/infer/image", data={"sample_path": capped_rel})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "CLEAN"
    assert data["popup_alerts"] == []


def test_agent_fire_and_smoke_detection():
    r = client.post(
        "/api/infer/image",
        data={"sample_path": "factory-fire-smoke-detection/samples/scenes/factory_fire_smoke.jpg"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "NEGATIVE_DETECTED"
    neg_classes = {a["negative_class"] for a in data["popup_alerts"]}
    assert "fire" in neg_classes or "smoke" in neg_classes


def test_production_line_counting_video_and_final_count():
    # Isolate production_parts (satish_model) to test video line-crossing counting
    client.post("/api/workspace/add", json={"model_id": "production_parts"})
    for mid in ("ppe_safety", "fire_smoke", "water_bottle"):
        client.post("/api/workspace/update", json={"model_id": mid, "enabled": False})

    job_res = client.post(
        "/api/infer/video",
        data={"sample_path": "satish_model/data/videos/test/door.mp4", "stride": 5},
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["job_id"]

    completed_msg = None
    with client.websocket_connect(f"/ws/video/{job_id}") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "completed":
                completed_msg = msg
                break

    assert completed_msg is not None
    final_pc = completed_msg["final_production_counts"]
    assert final_pc["total_passed"] == 6
    assert final_pc["by_class"].get("car_door") == 6
    assert "Final Production Count: 6" in completed_msg["summary_message"]["title"]


def test_satish_counter_on_exact_line_crossing():
    import sys as _sys
    _satish = str(ROOT / "satish_model")
    if _satish not in _sys.path:
        _sys.path.insert(0, _satish)
    from cv.production.counter import LineCounter

    c = LineCounter(line_start=(100, 0), line_end=(100, 200))
    c.update([{"track_id": 1, "class_name": "gear", "bbox": (70, 50, 110, 90)}])   # center x=90 (<100)
    c.update([{"track_id": 1, "class_name": "gear", "bbox": (80, 50, 120, 90)}])   # center x=100 (exact line!)
    c.update([{"track_id": 1, "class_name": "gear", "bbox": (90, 50, 130, 90)}])   # center x=110 (>100)
    assert c.get_count("gear") == 1
