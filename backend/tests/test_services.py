import json
from types import SimpleNamespace

import numpy as np

from app.db import to_blob
from app.services import agent as agent_mod
from app.services import search
from app.services.agent import ClaudeReceptionist, FrontDeskTools, ScriptedReceptionist, VisitorContext
from app.services.clustering import ClusterStore, backfill_person
from app.services.people import delete_person, enroll_image, promote_cluster

from conftest import near, unit


def _img(identity: int, variant: int = 1) -> np.ndarray:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[0, 0] = (identity, variant, 255)
    return img


def _video(ctx, name="cam.mp4"):
    return ctx.db.insert("INSERT INTO videos(filename, path, status, created_at) VALUES (?,?,?,?)", (name, "/x", "done", "2026-01-01"))


def _appearance(ctx, vid, start, end, emb, person_id=None, cluster_id=None, desc=""):
    return ctx.db.insert(
        "INSERT INTO appearances(video_id, person_id, cluster_id, start_s, end_s, similarity, embedding, description) VALUES (?,?,?,?,?,?,?,?)",
        (vid, person_id, cluster_id, start, end, 0.6, to_blob(emb), desc),
    )


def test_enrollment_rejects_duplicates_and_tracks_poses(ctx):
    ctx.settings.min_blur_score = 0  # fake images are noise, blur is meaningless here
    pid = ctx.db.create_person("Alice")
    r1 = enroll_image(ctx, pid, _img(10, 1))
    assert r1.accepted, r1.message
    r2 = enroll_image(ctx, pid, _img(10, 1))  # exact same photo again
    assert not r2.accepted and "identical" in r2.message
    r3 = enroll_image(ctx, pid, _img(10, 2))
    assert r3.accepted and r3.poses["frontal"] == 2 and r3.next_pose == "frontal"
    r4 = enroll_image(ctx, pid, _img(200, 1))  # somebody else
    assert not r4.accepted and "different person" in r4.message


def test_no_face_rejected(ctx):
    pid = ctx.db.create_person("Bob")
    img = _img(10)
    img[0, 0, 2] = 0  # FakeEngine: no face
    assert not enroll_image(ctx, pid, img).accepted


def test_delete_person_removes_everything(ctx):
    ctx.settings.min_blur_score = 0
    pid = ctx.db.create_person("Carol")
    enroll_image(ctx, pid, _img(30, 1))
    ctx.db.add_sighting(pid, "kiosk", 0.7, "passed", None)
    ctx.db.add_memory(pid, "likes room 4")
    vid = _video(ctx)
    _appearance(ctx, vid, 0, 3, unit(30), person_id=pid)
    assert delete_person(ctx, pid)
    for table in ("face_samples", "sightings", "memories", "appearances"):
        assert ctx.db.one(f"SELECT COUNT(*) n FROM {table}")["n"] == 0, table
    assert len(ctx.gallery) == 0
    assert ctx.db.one("SELECT COUNT(*) n FROM audit_log WHERE action='person.deleted'")["n"] == 1


def test_clusters_merge_and_promote_backfills(ctx):
    store = ClusterStore(ctx)
    stranger = unit(77)
    c1 = store.assign(near(stranger, 1), None)
    c2 = store.assign(near(stranger, 2), None)
    assert c1 == c2  # same unknown person joins the same cluster
    c3 = store.assign(unit(88), None)
    assert c3 != c1
    # force a fragmented cluster, then let the merge pass fix it
    frag = ctx.db.insert("INSERT INTO unknown_clusters(centroid, count, first_seen, last_seen) VALUES (?,?,?,?)", (to_blob(near(stranger, 3)), 1, "t", "t"))
    vid = _video(ctx)
    _appearance(ctx, vid, 0, 2, near(stranger, 4), cluster_id=c1)
    _appearance(ctx, vid, 5, 7, near(stranger, 5), cluster_id=frag)
    assert store.merge_similar() == 1
    assert ctx.db.one("SELECT COUNT(DISTINCT cluster_id) n FROM appearances")["n"] == 1

    keep = ctx.db.one("SELECT cluster_id FROM appearances LIMIT 1")["cluster_id"]
    pid = promote_cluster(ctx, keep, "Dave")
    rows = ctx.db.query("SELECT person_id FROM appearances")
    assert all(r["person_id"] == pid for r in rows)
    assert ctx.gallery.identify(near(stranger, 9), 0.4).person_id == pid


def test_backfill_labels_old_footage(ctx):
    erin = unit(55)
    vid = _video(ctx)
    _appearance(ctx, vid, 1, 4, near(erin, 1))
    _appearance(ctx, vid, 9, 12, unit(56))
    pid = ctx.db.create_person("Erin")
    ctx.db.add_sample(pid, near(erin, 2), "frontal", 1.0, None)
    assert backfill_person(ctx, pid) == 1


def test_search_together_and_text(ctx):
    a, b = ctx.db.create_person("Alice Smith"), ctx.db.create_person("Bob Jones")
    vid = _video(ctx, "lobby.mp4")
    _appearance(ctx, vid, 0, 10, unit(1), person_id=a, desc="red hoodie; backpack; walking to the door; lobby")
    _appearance(ctx, vid, 8, 15, unit(2), person_id=b, desc="grey suit; laptop; talking; lobby")
    _appearance(ctx, vid, 40, 50, unit(1), person_id=a, desc="red hoodie; coffee cup; sitting; cafe")
    together = search.search_appearances(ctx, person_ids=[a, b], together=True)
    assert {r["start_s"] for r in together} == {0, 8}
    assert len(search.search_appearances(ctx, text="laptop")) == 1
    assert len(search.search_appearances(ctx, text="red hoodie")) == 2

    res = search.ask(ctx, "When were Alice and Bob together?")
    assert res["planner"] == "keywords" and res["plan"]["together"]
    assert len(res["results"]) == 2 and "together" in res["answer"]
    res2 = search.ask(ctx, "Who was carrying a laptop?")
    assert [r["person_name"] for r in res2["results"]] == ["Bob Jones"]


def test_scripted_receptionist_unknown_visitor_flow(ctx):
    host = ctx.db.create_person("Alice Smith", notes="Engineering")
    v = VisitorContext(person=None, similarity=None, liveness="passed", snapshot_path=None, face_samples=[(near(unit(42), i), np.zeros((112, 112, 3), np.uint8)) for i in range(3)])
    tools = FrontDeskTools(ctx, v)
    bot = ScriptedReceptionist(tools)
    assert "name" in bot.start().lower()
    assert "John" in bot.respond("Hi, my name is john")
    assert "Alice Smith" in bot.respond("I'm here to see Alice")
    assert "asked" in bot.respond("Interview at 3pm")
    visit = ctx.db.list_visits("pending")[0]
    assert visit["host_id"] == host and visit["visitor_name"] == "John"
    # guest pass is refused until the host approves
    assert "error" in json.loads(tools.issue_guest_pass(8))
    ctx.db.set_visit_status(visit["id"], "approved")
    reply = bot.on_event(f"The host Alice Smith has approved visit #{visit['id']}.")
    assert "8 hours" in reply
    guest = ctx.db.query("SELECT * FROM people WHERE role='guest'")[0]
    assert guest["host_id"] == host and guest["expires_at"]
    assert ctx.gallery.identify(near(unit(42), 99), 0.4).person_id == guest["id"]


def test_tools_refuse_without_liveness(ctx):
    host = ctx.db.create_person("Alice")
    v = VisitorContext(person=None, similarity=None, liveness="failed", snapshot_path=None)
    out = json.loads(FrontDeskTools(ctx, v).request_host_approval("Mallory", host, "x"))
    assert "error" in out


def test_claude_receptionist_runs_tool_loop(ctx, monkeypatch):
    """The manual tool loop with a fake Claude client: tool call -> result -> final text."""
    ctx.db.create_person("Alice Smith")
    calls = []

    def block(**kw):
        return SimpleNamespace(**kw)

    responses = [
        SimpleNamespace(stop_reason="tool_use", content=[block(type="tool_use", id="t1", name="find_host", input={"name": "Alice"})]),
        SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="Alice Smith will be notified. What's your name?")]),
    ]

    class FakeMessages:
        def create(self, **kw):
            calls.append(kw)
            return responses[len(calls) - 1]

    fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setattr(agent_mod.llm, "client", lambda: fake)
    bot = ClaudeReceptionist(FrontDeskTools(ctx, VisitorContext(None, None, "passed", None)))
    reply = bot.start()
    assert reply.startswith("Alice Smith will be notified")
    assert calls[0]["fallbacks"] == "default" and calls[0]["model"]
    # history: kiosk event, assistant tool_use, user tool_result, assistant final text
    assert [m["role"] for m in bot.messages] == ["user", "assistant", "user", "assistant"]
    tool_result = bot.messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "Alice Smith" in tool_result["content"]
    assert bot.messages[0]["content"].startswith("<kiosk_event>")
