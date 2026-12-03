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


def _request_visit(ctx, host_id, face_seed=42):
    """Simulate the kiosk: an unknown visitor passes liveness and asks to see a host."""
    import json as _json
    from app.services.agent import FrontDeskTools, VisitorContext
    from conftest import near, unit

    v = VisitorContext(person=None, similarity=None, liveness="passed", snapshot_path=None,
                       face_samples=[(near(unit(face_seed), i), np.zeros((112, 112, 3), np.uint8)) for i in range(4)])
    out = _json.loads(FrontDeskTools(ctx, v).request_host_approval("Abhiram", host_id, "general visit"))
    return out["visit_id"]


def test_approval_issues_guest_pass_after_visitor_left(client):
    """Regression: the host approves from the dashboard after the kiosk conversation ended.
    The visitor must still get a guest identity and be recognised next time."""
    from conftest import near, unit

    ctx = client.app.state.ctx
    host = ctx.db.create_person("Atal")
    vid = _request_visit(ctx, host)
    assert len(ctx.db.visit_samples(vid)) == 4  # faces stored with the request, not just in the session
    # no kiosk session exists any more; approve from the dashboard
    r = client.post(f"/api/visits/{vid}/decision", json={"approve": True}).json()
    assert r["guest_pass"] and r["guest_pass"]["name"] == "Abhiram" and r["guest_pass_error"] is None
    guest = ctx.db.get_person(r["guest_pass"]["guest_person_id"])
    assert guest["role"] == "guest" and guest["sample_count"] == 4 and guest["host_id"] == host
    assert ctx.gallery.identify(near(unit(42), 77), ctx.settings.match_threshold).person_id == guest["id"]
    assert ctx.db.visit_samples(vid) == []  # moved into the guest identity
    # issuing again is a no-op
    again = client.post(f"/api/visits/{vid}/issue-pass").json()
    assert again["already_issued"] and again["guest_person_id"] == guest["id"]


def test_denied_visit_deletes_captured_faces(client):
    ctx = client.app.state.ctx
    host = ctx.db.create_person("Atal")
    guests_before = ctx.db.one("SELECT COUNT(*) n FROM people WHERE role='guest'")["n"]
    vid = _request_visit(ctx, host, face_seed=43)
    r = client.post(f"/api/visits/{vid}/decision", json={"approve": False}).json()
    assert r["status"] == "denied" and r["guest_pass"] is None
    assert ctx.db.visit_samples(vid) == []
    assert ctx.db.one("SELECT COUNT(*) n FROM people WHERE role='guest'")["n"] == guests_before
