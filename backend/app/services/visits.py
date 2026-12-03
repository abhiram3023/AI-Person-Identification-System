"""Visit approvals and guest passes.

A guest pass is issued by the server the moment a host approves - it does not depend on the
visitor still standing at the kiosk, or on the receptionist agent. The face samples captured
while the visitor talked to the kiosk are stored with the visit request, so they survive the
kiosk conversation ending.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import cv2

from ..core import AppContext
from .clustering import backfill_person
from .notifier import notify

MAX_GUEST_HOURS = 24


def save_visit_samples(ctx: AppContext, visit_id: int, samples) -> int:
    """Persist (embedding, face crop) pairs captured at the kiosk for a pending visit."""
    n = 0
    for emb, crop in samples[:5]:
        thumb = ctx.media.save_jpeg(crop, "faces", max_side=240) if crop is not None else None
        ctx.db.add_visit_sample(visit_id, emb, thumb)
        n += 1
    return n


def _samples_from_snapshot(ctx: AppContext, snapshot_path: str | None):
    """Fallback for visits recorded before samples were stored: use the kiosk snapshot."""
    if not snapshot_path or ctx.engine is None:
        return []
    img = cv2.imread(str(ctx.media.path(snapshot_path)))
    if img is None:
        return []
    obs = ctx.engine.analyze(img)
    return [(obs[0].embedding, snapshot_path)] if obs else []


def guest_pass_info(ctx: AppContext, person_id: int) -> dict:
    p = ctx.db.get_person(person_id)
    if not p:
        return {}
    hours = None
    if p["expires_at"]:
        left = datetime.fromisoformat(p["expires_at"]) - datetime.now(timezone.utc)
        hours = max(0, round(left.total_seconds() / 3600, 1))
    return {"guest_person_id": p["id"], "name": p["name"], "valid_until": p["expires_at"], "hours": hours}


def issue_guest_pass(ctx: AppContext, visit_id: int, hours: int | None = None, actor: str = "system") -> dict:
    """Create the temporary guest identity for an approved visit. Safe to call twice."""
    visit = ctx.db.get_visit(visit_id)
    if not visit:
        raise KeyError("visit not found")
    if visit["person_id"]:
        return guest_pass_info(ctx, visit["person_id"]) | {"already_issued": True}
    if visit["status"] != "approved":
        raise ValueError(f"The host has not approved this visit (status: {visit['status']}).")

    samples = ctx.db.visit_samples(visit_id) or _samples_from_snapshot(ctx, visit["snapshot_path"])
    if not samples:
        raise ValueError("No face samples were captured for this visitor - register them on the People page instead.")

    hours = max(1, min(int(hours or ctx.settings.guest_default_hours), MAX_GUEST_HOURS))
    expires = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat(timespec="seconds")
    pid = ctx.db.create_person(
        visit["visitor_name"], role="guest", notes=f"Guest of {visit['host_name']}: {visit['purpose']}",
        host_id=visit["host_id"], expires_at=expires,
    )
    for emb, thumb in samples:
        ctx.db.add_sample(pid, emb, "frontal", 0.5, thumb)
    ctx.gallery.add(pid, [e for e, _ in samples])
    ctx.db.execute("UPDATE visits SET person_id=? WHERE id=?", (pid, visit_id))
    ctx.db.delete_visit_samples(visit_id, keep_files=True)  # thumbnails now belong to the guest's samples
    backfill_person(ctx, pid)
    ctx.db.audit(actor, "guest.issued", {"person_id": pid, "visit_id": visit_id, "hours": hours, "samples": len(samples)})
    notify(ctx, "guest.issued", f"{visit['visitor_name']} received a {hours}h guest pass (host: {visit['host_name']})", {"visit_id": visit_id, "person_id": pid})
    ctx.hub.publish("people.changed")
    return guest_pass_info(ctx, pid) | {"already_issued": False}


def discard_visit_samples(ctx: AppContext, visit_id: int) -> None:
    """Denied or abandoned requests keep no biometric data."""
    ctx.media.delete(ctx.db.delete_visit_samples(visit_id))


def purge_stale_visit_samples(ctx: AppContext, hours: int = 24) -> int:
    ids = ctx.db.stale_visit_sample_visits(hours)
    for vid in ids:
        discard_visit_samples(ctx, vid)
    return len(ids)
