"""REST endpoints for the dashboard."""

from __future__ import annotations

import csv
import io
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..core import AppContext, decode_image
from ..services import llm
from ..services import people as people_svc
from ..services import search as search_svc
from ..services import visits as visits_svc
from ..services.clustering import backfill_person
from ..services.notifier import notify
from ..services.video_index import register_video

router = APIRouter()

ALLOWED_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def C(request: Request) -> AppContext:
    return request.app.state.ctx


# ---------------------------------------------------------------------------------------- health
@router.get("/health")
def health(request: Request):
    ctx = C(request)
    return {
        "face_engine": ctx.engine is not None,
        "claude": llm.claude_configured(),
        "claude_model": ctx.settings.claude_model if llm.claude_configured() else None,
        "llm": llm.describe(),  # {"provider": "groq", "label": "Groq", "model": "..."} or provider None = offline
        "people": ctx.gallery.people_count(),
        "face_samples": len(ctx.gallery),
        "match_threshold": ctx.settings.match_threshold,
        "retention_days": ctx.settings.retention_days,
    }


# ---------------------------------------------------------------------------------------- people
class PersonIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    notes: str = Field(default="", max_length=300)
    consent: bool = Field(description="The person agreed to have their face stored")


@router.get("/people")
def list_people(request: Request):
    return C(request).db.list_people()


@router.post("/people", status_code=201)
def create_person(request: Request, body: PersonIn):
    if not body.consent:
        raise HTTPException(400, "Consent is required before storing someone's face data")
    if not re.fullmatch(r"[\w .'-]+", body.name.strip()):
        raise HTTPException(400, "Name may contain letters, spaces, dots, apostrophes and hyphens only")
    ctx = C(request)
    pid = ctx.db.create_person(body.name, "member", body.notes)
    ctx.db.audit("admin", "person.created", {"person_id": pid, "name": body.name})
    ctx.hub.publish("people.changed")
    return ctx.db.get_person(pid)


@router.get("/people/{person_id}")
def get_person(request: Request, person_id: int):
    ctx = C(request)
    p = ctx.db.get_person(person_id)
    if not p:
        raise HTTPException(404, "Person not found")
    p["poses"] = ctx.db.sample_poses(person_id)
    p["targets"] = people_svc.POSE_TARGETS
    p["samples"] = ctx.db.query("SELECT id, pose, quality, thumb_path, created_at FROM face_samples WHERE person_id=? ORDER BY id", (person_id,))
    p["memories"] = ctx.db.memories(person_id, 20)
    p["visits"] = ctx.db.visit_history(person_id, 20)
    p["sightings"] = ctx.db.list_sightings(50, person_id)
    p["appearances"] = search_svc.search_appearances(ctx, person_ids=[person_id], limit=100)
    return p


@router.post("/people/{person_id}/samples")
async def add_sample(request: Request, person_id: int, image: UploadFile = File(...)):
    ctx = C(request)
    if not ctx.db.get_person(person_id):
        raise HTTPException(404, "Person not found")
    data = await image.read()
    try:
        img = decode_image(data)
    except ValueError:
        raise HTTPException(400, "Not an image")
    result = people_svc.enroll_image(ctx, person_id, img)
    if result.accepted and result.complete:
        result_dict = result.to_dict()
        result_dict["backfilled_appearances"] = backfill_person(ctx, person_id)
        ctx.hub.publish("people.changed")
        return result_dict
    return result.to_dict()


@router.delete("/people/{person_id}")
def delete_person(request: Request, person_id: int):
    if not people_svc.delete_person(C(request), person_id):
        raise HTTPException(404, "Person not found")
    return {"deleted": True}


@router.delete("/people/{person_id}/memories")
def clear_memories(request: Request, person_id: int):
    ctx = C(request)
    ctx.db.execute("DELETE FROM memories WHERE person_id=?", (person_id,))
    ctx.db.audit("admin", "memories.cleared", {"person_id": person_id})
    return {"cleared": True}


# ---------------------------------------------------------------------------------------- activity
@router.get("/sightings")
def sightings(request: Request, limit: int = Query(200, le=2000)):
    return C(request).db.list_sightings(limit)


@router.get("/sightings/export.csv")
def export_sightings(request: Request):
    rows = C(request).db.list_sightings(100000)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "timestamp_utc", "person_id", "name", "role", "source", "similarity", "liveness"])
    for r in rows:
        w.writerow([r["id"], r["ts"], r["person_id"] or "", r["person_name"] or "Unknown", r["person_role"] or "", r["source"], r["similarity"] or "", r["liveness"]])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=sightings.csv"})


@router.get("/audit")
def audit(request: Request, limit: int = Query(200, le=2000)):
    return C(request).db.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))


@router.get("/analytics")
def analytics(request: Request, days: int = Query(7, ge=1, le=90)):
    ctx = C(request)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = ctx.db.query("SELECT ts, person_id FROM sightings WHERE ts >= ?", (since,))
    by_hour = [0] * 24
    by_day: dict[str, int] = {}
    for r in rows:
        t = datetime.fromisoformat(r["ts"]).astimezone()  # local time for the chart
        by_hour[t.hour] += 1
        d = t.date().isoformat()
        by_day[d] = by_day.get(d, 0) + 1
    top = ctx.db.query(
        """SELECT p.id, p.name, COUNT(*) AS visits FROM sightings g JOIN people p ON p.id = g.person_id
           WHERE g.ts >= ? GROUP BY p.id ORDER BY visits DESC LIMIT 5""",
        (since,),
    )
    counts = ctx.db.one(
        """SELECT (SELECT COUNT(*) FROM people WHERE role='member') AS members,
                  (SELECT COUNT(*) FROM people WHERE role='guest') AS guests,
                  (SELECT COUNT(*) FROM videos) AS videos,
                  (SELECT COUNT(*) FROM appearances) AS appearances,
                  (SELECT COUNT(*) FROM unknown_clusters) AS unknown_clusters,
                  (SELECT COUNT(*) FROM visits WHERE status='pending') AS pending_visits"""
    )
    return {
        "days": days,
        "sightings": len(rows),
        "known": sum(1 for r in rows if r["person_id"]),
        "unknown": sum(1 for r in rows if not r["person_id"]),
        "by_hour": by_hour,
        "by_day": [{"date": k, "count": v} for k, v in sorted(by_day.items())],
        "top_visitors": top,
        **(counts or {}),
    }


# ---------------------------------------------------------------------------------------- visits
@router.get("/visits")
def visits(request: Request, status: str | None = None):
    return C(request).db.list_visits(status)


class Decision(BaseModel):
    approve: bool


@router.post("/visits/{visit_id}/decision")
async def decide(request: Request, visit_id: int, body: Decision):
    ctx = C(request)
    visit = ctx.db.get_visit(visit_id)
    if not visit:
        raise HTTPException(404, "Visit not found")
    if visit["status"] != "pending":
        raise HTTPException(409, f"Visit already {visit['status']}")
    status = "approved" if body.approve else "denied"
    ctx.db.set_visit_status(visit_id, status)
    ctx.db.audit("host", f"visit.{status}", {"visit_id": visit_id, "host": visit["host_name"]})
    guest_pass, pass_error = None, None
    if body.approve:
        # Issue the pass right here, so it never depends on the visitor still being at the kiosk.
        try:
            guest_pass = visits_svc.issue_guest_pass(ctx, visit_id, actor="host")
        except ValueError as e:
            pass_error = str(e)
    else:
        visits_svc.discard_visit_samples(ctx, visit_id)
    notify(ctx, "visit.decided", f"{visit['host_name']} {status} {visit['visitor_name']}", {"visit_id": visit_id, "status": status})
    await request.app.state.kiosks.visit_decided(visit_id, status)
    return ctx.db.get_visit(visit_id) | {"guest_pass": guest_pass, "guest_pass_error": pass_error}


@router.post("/visits/{visit_id}/issue-pass")
def issue_pass(request: Request, visit_id: int):
    """Re-try issuing the guest pass for an approved visit (e.g. one approved before this fix)."""
    try:
        return visits_svc.issue_guest_pass(C(request), visit_id, actor="host")
    except KeyError:
        raise HTTPException(404, "Visit not found")
    except ValueError as e:
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------------------------------- videos
@router.get("/videos")
def list_videos(request: Request):
    return C(request).db.query(
        """SELECT v.*, (SELECT COUNT(*) FROM appearances a WHERE a.video_id = v.id) AS appearance_count,
                  (SELECT COUNT(DISTINCT a.person_id) FROM appearances a WHERE a.video_id = v.id) AS known_people
           FROM videos v ORDER BY v.id DESC"""
    )


@router.post("/videos", status_code=201)
async def upload_video(request: Request, file: UploadFile = File(...), describe_scenes: bool = Form(False)):
    ctx = C(request)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO:
        raise HTTPException(400, f"Unsupported video type {ext or '(none)'}; use one of {sorted(ALLOWED_VIDEO)}")
    dest = ctx.settings.videos_dir / f"{uuid.uuid4().hex}{ext}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    vid = register_video(ctx, Path(file.filename).name, str(dest), describe_scenes and llm.claude_configured())
    request.app.state.indexer.submit(vid)
    return ctx.db.one("SELECT * FROM videos WHERE id=?", (vid,))


@router.get("/videos/{video_id}")
def get_video(request: Request, video_id: int):
    ctx = C(request)
    v = ctx.db.one("SELECT * FROM videos WHERE id=?", (video_id,))
    if not v:
        raise HTTPException(404, "Video not found")
    v["appearances"] = search_svc.search_appearances(ctx, video_id=video_id, limit=5000)
    return v


@router.get("/videos/{video_id}/file")
def video_file(request: Request, video_id: int):
    v = C(request).db.one("SELECT path, filename FROM videos WHERE id=?", (video_id,))
    if not v or not Path(v["path"]).is_file():
        raise HTTPException(404, "Video not found")
    return FileResponse(v["path"], filename=v["filename"])


@router.post("/videos/{video_id}/reindex")
def reindex(request: Request, video_id: int):
    ctx = C(request)
    if not ctx.db.one("SELECT id FROM videos WHERE id=?", (video_id,)):
        raise HTTPException(404, "Video not found")
    ctx.db.execute("UPDATE videos SET status='queued', progress=0 WHERE id=?", (video_id,))
    request.app.state.indexer.submit(video_id)
    return {"queued": True}


@router.delete("/videos/{video_id}")
def delete_video(request: Request, video_id: int):
    ctx = C(request)
    v = ctx.db.one("SELECT * FROM videos WHERE id=?", (video_id,))
    if not v:
        raise HTTPException(404, "Video not found")
    media = [p for r in ctx.db.query("SELECT thumb_path, frame_path FROM appearances WHERE video_id=?", (video_id,)) for p in (r["thumb_path"], r["frame_path"]) if p]
    ctx.db.execute("DELETE FROM videos WHERE id=?", (video_id,))
    ctx.db.execute("DELETE FROM unknown_clusters WHERE id NOT IN (SELECT cluster_id FROM appearances WHERE cluster_id IS NOT NULL)")
    ctx.media.delete(media)
    Path(v["path"]).unlink(missing_ok=True)
    ctx.db.audit("admin", "video.deleted", {"video_id": video_id, "filename": v["filename"]})
    return {"deleted": True}


# ---------------------------------------------------------------------------------------- unknowns
@router.get("/clusters")
def clusters(request: Request):
    return C(request).db.query(
        """SELECT c.id, c.count, c.thumb_path, c.first_seen, c.last_seen,
                  (SELECT COUNT(DISTINCT video_id) FROM appearances a WHERE a.cluster_id = c.id) AS videos
           FROM unknown_clusters c ORDER BY c.count DESC"""
    )


class PromoteIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    notes: str = ""
    consent: bool


@router.post("/clusters/{cluster_id}/promote")
def promote(request: Request, cluster_id: int, body: PromoteIn):
    if not body.consent:
        raise HTTPException(400, "Consent is required before registering someone")
    ctx = C(request)
    try:
        pid = people_svc.promote_cluster(ctx, cluster_id, body.name, body.notes)
    except KeyError:
        raise HTTPException(404, "Cluster not found")
    backfill_person(ctx, pid)
    return ctx.db.get_person(pid)


# ---------------------------------------------------------------------------------------- search
@router.get("/search")
def search(
    request: Request,
    person_id: list[int] = Query(default=[]),
    cluster_id: list[int] = Query(default=[]),
    video_id: int | None = None,
    text: str | None = None,
    unknown_only: bool = False,
    together: bool = False,
):
    return search_svc.search_appearances(C(request), person_id or None, cluster_id or None, video_id, text, None, None, unknown_only, together)


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=300)


@router.post("/search/ask")
def ask(request: Request, body: AskIn):
    return search_svc.ask(C(request), body.question)


# ---------------------------------------------------------------------------------------- privacy
@router.post("/privacy/retention/run")
def retention_now(request: Request):
    ctx = C(request)
    result = people_svc.run_retention(ctx)
    ctx.reload_gallery()
    return result
