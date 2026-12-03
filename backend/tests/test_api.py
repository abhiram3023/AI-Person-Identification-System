import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import FakeEngine


def _jpeg(identity: int, variant: int) -> bytes:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[0:4, 0:4] = (identity, variant, 255)  # JPEG is lossy: paint a block, PNG avoids it entirely
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def client():
    from app.main import create_app

    app = create_app(load_engine=False, start_workers=False)
    with TestClient(app) as c:
        app.state.ctx.engine = FakeEngine()
        app.state.ctx.settings.min_blur_score = 0
        yield c


def test_health(client):
    h = client.get("/api/health").json()
    assert h["face_engine"] is True and h["claude"] is False


def test_person_lifecycle(client):
    assert client.post("/api/people", json={"name": "Alice", "consent": False}).status_code == 400
    assert client.post("/api/people", json={"name": "<script>", "consent": True}).status_code == 400
    p = client.post("/api/people", json={"name": "Alice", "notes": "Engineering", "consent": True}).json()
    r = client.post(f"/api/people/{p['id']}/samples", files={"image": ("a.png", _jpeg(10, 1), "image/png")}).json()
    assert r["accepted"], r
    detail = client.get(f"/api/people/{p['id']}").json()
    assert detail["sample_count"] == 1 and detail["targets"]["frontal"] == 3
    assert client.get("/api/health").json()["people"] == 1
    assert client.delete(f"/api/people/{p['id']}").json()["deleted"]
    assert client.get(f"/api/people/{p['id']}").status_code == 404
    assert client.get("/api/health").json()["people"] == 0


def test_visit_decision_and_exports(client):
    ctx = client.app.state.ctx
    host = ctx.db.create_person("Bob")
    vid = ctx.db.create_visit("John", host, "interview", None)
    r = client.post(f"/api/visits/{vid}/decision", json={"approve": True})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert client.post(f"/api/visits/{vid}/decision", json={"approve": False}).status_code == 409
    ctx.db.add_sighting(host, "kiosk", 0.7, "passed", None)
    csv_text = client.get("/api/sightings/export.csv").text
    assert "Bob" in csv_text.splitlines()[1]
    a = client.get("/api/analytics").json()
    assert a["sightings"] == 1 and a["known"] == 1 and sum(a["by_hour"]) == 1
    actions = [e["action"] for e in client.get("/api/audit").json()]
    assert "visit.approved" in actions


def test_video_upload_rejects_bad_type(client):
    r = client.post("/api/videos", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_ask_endpoint_without_claude(client):
    r = client.post("/api/search/ask", json={"question": "When did Alice appear?"}).json()
    assert r["planner"] == "keywords" and r["results"] == []
