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


def test_scripted_followups_after_check_in(ctx):
    """Regression for the 'You're all set' loop: a checked-in guest asks about their host."""
    host = ctx.db.create_person("Atal Bihari Vajpayee", notes="Room 4B, 2nd floor")
    guest = ctx.db.create_person("Abhiram", role="guest", host_id=host, expires_at="2999-01-01T00:00:00+00:00")
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.83, liveness="passed", snapshot_path=None)
    bot = ScriptedReceptionist(FrontDeskTools(ctx, v))
    greeting = bot.start()
    assert "Welcome back, Abhiram" in greeting and "Atal Bihari Vajpayee know you're here" in greeting
    assert bot.expects_reply

    meet = bot.respond("when can i meet Atal Bihari Vajpayee")
    assert "let Atal Bihari Vajpayee know" in meet and not bot.expects_reply
    room = bot.respond("room number?")
    assert "Room 4B, 2nd floor" in room
    # the same host is paged only once per conversation
    paged = ctx.db.query("SELECT * FROM audit_log WHERE action='host.notified'")
    assert len(paged) == 1
    assert "You're welcome" in bot.respond("thanks") and not bot.expects_reply
    assert "offline mode" in bot.respond("what's the wifi password?")


def test_ask_includes_front_desk_visits(ctx):
    """'When did Abhiram visit?' must find kiosk visits, not only video appearances."""
    pid = ctx.db.create_person("Abhiram", role="guest")
    ctx.db.add_sighting(pid, "kiosk", 0.83, "passed", None)
    ctx.db.add_sighting(pid, "kiosk", 0.86, "passed", None)
    res = search.ask(ctx, "when did abhiram visit")
    assert len(res["desk_visits"]) == 2 and res["results"] == []
    assert "at the front desk 2 time(s): today" in res["answer"]
    assert "Not seen in any indexed video" in res["answer"]


def test_ask_unknown_name_does_not_return_everyone(ctx):
    a = ctx.db.create_person("Alice Smith")
    vid = _video(ctx)
    _appearance(ctx, vid, 0, 5, unit(1), person_id=a)
    res = search.ask(ctx, "when did Zorro appear")
    # keyword planner finds no registered name -> treated as text; must not list Alice
    assert all(r["person_name"] != "Alice Smith" for r in res["results"])


def test_registering_someone_relabels_their_unknown_desk_visits(ctx):
    """Visits made before someone had a pass/registration become theirs once they're enrolled."""
    from app.services.clustering import backfill_person

    me, other = unit(60), unit(61)
    early = [ctx.db.add_sighting(None, "kiosk", None, "passed", None, near(me, i)) for i in range(3)]
    stranger = ctx.db.add_sighting(None, "kiosk", None, "passed", None, near(other, 9))
    spoof = ctx.db.add_sighting(None, "kiosk", None, "failed", None, near(me, 8))  # failed liveness
    pid = ctx.db.create_person("Abhiram", role="guest")
    ctx.db.add_sample(pid, near(me, 20), "frontal", 1.0, None)
    backfill_person(ctx, pid)
    owner = {r["id"]: r["person_id"] for r in ctx.db.query("SELECT id, person_id FROM sightings")}
    assert all(owner[s] == pid for s in early)
    assert owner[stranger] is None  # someone else stays unknown
    assert owner[spoof] is None  # never attribute a failed liveness check
    assert len(ctx.db.list_sightings(10, pid)) == 3
    assert "embedding" not in ctx.db.list_sightings(1)[0]  # BLOB never leaks into API rows
    assert search.ask(ctx, "when did abhiram visit")["answer"].startswith("Abhiram was at the front desk 3 time(s)")


def test_forgetting_a_guest_clears_shared_snapshot_references(ctx):
    """The visit snapshot is also the snapshot of the unknown sighting that started the visit."""
    shared = "snapshots/shared.jpg"
    sighting = ctx.db.add_sighting(None, "kiosk", None, "passed", shared, unit(70))
    pid = ctx.db.create_person("Guest", role="guest")
    ctx.db.create_visit("Guest", None, "x", shared, person_id=pid, status="approved")
    assert delete_person(ctx, pid)
    row = ctx.db.one("SELECT snapshot_path, embedding FROM sightings WHERE id=?", (sighting,))
    assert row["snapshot_path"] is None and row["embedding"] is None  # no dangling photo, no face data left


def _guest_with_approval(ctx):
    host = ctx.db.create_person("matthew perry")
    guest = ctx.db.create_person("Abhiram", role="guest", host_id=host, expires_at="2999-01-01T15:00:00+00:00")
    vid = ctx.db.create_visit("Abhiram", host, "general visit", None, person_id=guest, status="pending")
    ctx.db.set_visit_status(vid, "approved")
    return host, guest


def test_scripted_answers_approval_can_i_go_and_checks_out(ctx):
    """Regression for the screenshot: 'can i go' / 'did matthew perry approve' / leaving."""
    _, guest = _guest_with_approval(ctx)
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.87, liveness="passed", snapshot_path=None)
    bot = ScriptedReceptionist(FrontDeskTools(ctx, v))
    bot.start()
    assert "matthew perry approved your visit at" in bot.respond("did matthew perry approve")
    assert "You can go in" in bot.respond("can i go")
    bye = bot.respond("ok bye, I'm leaving")
    assert "checked out at" in bye and not bot.expects_reply
    visit = ctx.db.query("SELECT * FROM visits WHERE person_id=? AND status='checked_in'", (guest,))[0]
    assert visit["checked_out_at"]
    # the same check-in is not duplicated when the guest is recognised again within the day
    v2 = VisitorContext(person=ctx.db.get_person(guest), similarity=0.9, liveness="passed", snapshot_path=None)
    FrontDeskTools(ctx, v2).check_in("again")
    assert ctx.db.one("SELECT COUNT(*) n FROM visits WHERE person_id=? AND status='checked_in'", (guest,))["n"] == 2  # previous one was closed


def test_search_answers_check_out_questions(ctx):
    _, guest = _guest_with_approval(ctx)
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.87, liveness="passed", snapshot_path=None)
    tools = FrontDeskTools(ctx, v)
    tools.check_in("meeting")
    ctx.db.add_sighting(guest, "kiosk", 0.87, "passed", None)
    still = search.ask(ctx, "when did abhiram checked out")
    assert still["plan"]["event"] == "check_out" and "has not checked out yet" in still["answer"]
    tools.check_out()
    done = search.ask(ctx, "when did abhiram checked out")
    assert "checked out 1 time(s): today" in done["answer"] and done["desk_events"][0]["checked_out_at"]
    assert search.ask(ctx, "when did abhiram check in")["answer"].startswith("Abhiram checked in 1 time(s): today")


class _FakeOpenAI:
    """Minimal stand-in for openai.OpenAI(...).chat.completions.create."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        msg = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _tool_call(cid, name, args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def test_groq_receptionist_runs_tool_loop(ctx, monkeypatch):
    from app.services.agent import CompatReceptionist

    _, guest = _guest_with_approval(ctx)
    fake = _FakeOpenAI([
        SimpleNamespace(content=None, tool_calls=[_tool_call("c1", "get_visitor_profile", {})]),
        SimpleNamespace(content="Yes, matthew perry approved your visit. You can go in!", tool_calls=None),
    ])
    monkeypatch.setattr(agent_mod.llm, "compat_client", lambda: fake)
    monkeypatch.setattr(agent_mod.llm, "model_name", lambda: "openai/gpt-oss-120b")
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.87, liveness="passed", snapshot_path=None)
    bot = CompatReceptionist(FrontDeskTools(ctx, v))
    reply = bot.respond("did matthew perry approve?")
    assert reply.startswith("Yes, matthew perry approved")
    first = fake.calls[0]
    assert first["model"] == "openai/gpt-oss-120b" and first["messages"][0]["role"] == "system"
    assert {t["function"]["name"] for t in first["tools"]} >= {"check_out", "notify_host", "issue_guest_pass"}
    tool_msg = bot.messages[2]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1" and '"host_approval"' in tool_msg["content"]


def test_groq_search_planner_and_provider_selection(ctx, monkeypatch):
    from app.services import llm

    monkeypatch.setattr(llm.settings, "agent_mode", "auto")
    monkeypatch.setattr(llm.settings, "llm_provider", "auto")
    monkeypatch.setattr(llm, "_claude_available", lambda: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert llm.provider() is None  # no keys -> offline
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert llm.provider() == "groq" and llm.model_name() == "openai/gpt-oss-120b"
    assert llm.describe()["label"] == "Groq"

    ctx.db.create_person("Alice Smith")
    plan = {"people": ["Alice Smith"], "unknown_only": False, "together": False, "text": "", "start_s": None,
            "end_s": None, "event": "check_out", "explanation": "Asks when Alice left."}
    fake = _FakeOpenAI([SimpleNamespace(content=json.dumps(plan), tool_calls=None)])
    monkeypatch.setattr(llm, "compat_client", lambda: fake)
    res = search.ask(ctx, "when did alice leave the office?")
    assert res["planner"] == "groq" and res["plan"]["event"] == "check_out"
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


def test_clean_reply_strips_leaked_reasoning():
    from app.services.agent import clean_reply

    leaked = ("Goodbye, Abhir...\n\nWe need to respond. The visitor is recognized, we have checked out. "
              "Should greet and say goodbye. Should be short warm.Goodbye, Abhiram. Take care and have a safe day.")
    assert clean_reply(leaked) == "Goodbye, Abhiram. Take care and have a safe day."
    assert clean_reply("We should check the profile first.\n\nWelcome back, Abhiram!") == "Welcome back, Abhiram!"
    assert clean_reply("Welcome back, Abhiram! You're checked in.") == "Welcome back, Abhiram! You're checked in."


def test_clean_reply_collapses_repetition():
    from app.services.agent import clean_reply

    assert clean_reply("Goodbye, Abhiram. Have a safe safe safe safe    ...") == "Goodbye, Abhiram. Have a safe."


def test_clean_reply_keeps_the_final_answer_after_false_starts():
    from app.services.agent import clean_reply

    assert clean_reply("Goodbye, Abhirir? Actually … you ... ... ...\n\nGoodbye, Abhiram. Take care!") == "Goodbye, Abhiram. Take care!"


def test_llm_receptionists_check_in_in_code_before_the_model_speaks(ctx, monkeypatch):
    """The model can't 'forget' check-in or falsely claim the host was told: the server does it first."""
    from app.services.agent import CompatReceptionist

    host, guest = _guest_with_approval(ctx)
    fake = _FakeOpenAI([SimpleNamespace(content="Welcome back, Abhiram!", tool_calls=None)])
    monkeypatch.setattr(agent_mod.llm, "compat_client", lambda: fake)
    monkeypatch.setattr(agent_mod.llm, "model_name", lambda: "openai/gpt-oss-120b")
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.87, liveness="passed", snapshot_path=None)
    CompatReceptionist(FrontDeskTools(ctx, v)).start()
    assert ctx.db.open_visit(guest) is not None  # checked in without any tool call from the model
    opening = fake.calls[0]["messages"][1]["content"]
    assert "checked them in and their host matthew perry has been notified" in opening


def test_why_did_someone_visit(ctx):
    """Regression for 'why did abhiram visit': answer with the recorded reason, host and approval."""
    host, guest = _guest_with_approval(ctx)  # approved visit with purpose "general visit"
    ctx.db.execute("UPDATE visits SET purpose='medical emergency' WHERE person_id=?", (guest,))
    ctx.db.add_sighting(guest, "kiosk", 0.87, "passed", None)
    res = search.ask(ctx, "why did abhiram visit")
    assert res["plan"]["event"] == "purpose"
    assert res["answer"].startswith('Abhiram\'s recorded reason for visiting: "medical emergency" (to see matthew perry; approved today')
    assert "at the front desk 1 time(s)" in res["answer"]
    # plain "when" answers mention the reason too
    assert 'Reason given: "medical emergency"' in search.ask(ctx, "when did abhiram visit")["answer"]
    # and a returning guest's check-in carries the approved reason
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.9, liveness="passed", snapshot_path=None)
    FrontDeskTools(ctx, v).check_in("front desk check-in")
    assert ctx.db.open_visit(guest)["purpose"] == "medical emergency"


def test_why_with_no_reason_recorded(ctx):
    pid = ctx.db.create_person("Alice Smith")
    ctx.db.add_sighting(pid, "kiosk", 0.8, "passed", None)
    assert search.ask(ctx, "why did alice come")["answer"].startswith("No reason was recorded for Alice Smith's visits.")


def test_check_in_answers_mention_the_reason(ctx):
    host, guest = _guest_with_approval(ctx)
    ctx.db.execute("UPDATE visits SET purpose='medical emergency' WHERE person_id=?", (guest,))
    v = VisitorContext(person=ctx.db.get_person(guest), similarity=0.9, liveness="passed", snapshot_path=None)
    FrontDeskTools(ctx, v).check_in("front desk check-in")
    ans = search.ask(ctx, "when did abhiram check in")["answer"]
    assert ans.startswith("Abhiram checked in 1 time(s): today") and 'Reason given: "medical emergency"' in ans
