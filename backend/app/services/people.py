"""Enrollment, identity management and the right to be forgotten."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import AppContext, face_crop
from ..db import from_blob
from ..vision import quality as q
from ..vision.engine import cosine, l2_normalize

# A good gallery covers several angles. These targets drive the guided enrollment UI.
POSE_TARGETS = {"frontal": 3, "left": 2, "right": 2}
DUPLICATE_SIMILARITY = 0.97  # nearly identical to an existing sample -> adds nothing
SAME_PERSON_MIN = 0.30  # a new sample must still look like the person being enrolled


@dataclass
class EnrollResult:
    accepted: bool
    message: str
    quality: dict | None = None
    poses: dict[str, int] = field(default_factory=dict)
    complete: bool = False
    next_pose: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["hint"] = POSE_HINTS.get(self.next_pose, "All angles captured - you're done!") if self.next_pose else "All angles captured - you're done!"
        return d


# Pose buckets are named from the camera's point of view; hints speak to the person, who sees
# the mirror image. "right" (nose towards image-right) means the person turned to THEIR left.
POSE_HINTS = {
    "frontal": "Look straight at the camera",
    "right": "Turn your head slightly to your left",
    "left": "Turn your head slightly to your right",
}


def _progress(ctx: AppContext, person_id: int) -> tuple[dict[str, int], bool, str | None]:
    poses = ctx.db.sample_poses(person_id)
    missing = [p for p, n in POSE_TARGETS.items() if poses.get(p, 0) < n]
    return poses, not missing, (missing[0] if missing else None)


def enroll_image(ctx: AppContext, person_id: int, image: np.ndarray) -> EnrollResult:
    s = ctx.settings
    engine = ctx.require_engine()
    faces = engine.detect(image)
    poses, complete, next_pose = _progress(ctx, person_id)
    if not faces:
        return EnrollResult(False, "No face found", poses=poses, complete=complete, next_pose=next_pose)
    if len(faces) > 1 and faces[1].size > 0.5 * faces[0].size:
        return EnrollResult(False, "Only one person should be in the frame", poses=poses, complete=complete, next_pose=next_pose)

    face = faces[0]
    aligned = engine.align(image, face)
    emb = engine.embed_aligned(aligned)
    report = q.assess(
        aligned, face, min_face_px=s.min_face_px, min_blur=s.min_blur_score,
        min_brightness=s.min_brightness, max_brightness=s.max_brightness,
    )
    if not report.ok:
        return EnrollResult(False, report.reasons[0], report.to_dict(), poses, complete, next_pose)

    existing = ctx.db.person_embeddings(person_id)
    if existing:
        sims = [cosine(emb, e) for e in existing]
        if max(sims) > DUPLICATE_SIMILARITY:
            return EnrollResult(False, "Almost identical to a previous sample - change your angle slightly", report.to_dict(), poses, complete, next_pose)
        if float(np.mean(sims)) < SAME_PERSON_MIN:
            return EnrollResult(False, "This looks like a different person than the earlier samples", report.to_dict(), poses, complete, next_pose)

    warnings = []
    other = ctx.gallery.identify(emb, s.match_threshold + 0.1)
    if other is not None and other.person_id != person_id:
        warnings.append(f"This face is very similar to '{ctx.person_name(other.person_id)}' - possible duplicate registration")

    thumb = ctx.media.save_jpeg(face_crop(image, face.bbox), "faces", max_side=240)
    ctx.db.add_sample(person_id, emb, report.pose, report.score, thumb)
    ctx.gallery.add(person_id, [emb])
    poses, complete, next_pose = _progress(ctx, person_id)
    return EnrollResult(True, "Sample saved", report.to_dict(), poses, complete, next_pose, warnings)


def enroll_embeddings(ctx: AppContext, person_id: int, samples: list[tuple[np.ndarray, np.ndarray | None]]) -> int:
    """Enroll pre-computed embeddings (from a kiosk session or an unknown cluster)."""
    added = []
    for emb, crop in samples:
        thumb = ctx.media.save_jpeg(crop, "faces", max_side=240) if crop is not None else None
        ctx.db.add_sample(person_id, emb, "frontal", 0.5, thumb)
        added.append(emb)
    ctx.gallery.add(person_id, added)
    return len(added)


def delete_person(ctx: AppContext, person_id: int, actor: str = "admin") -> bool:
    person = ctx.db.get_person(person_id)
    if not person:
        return False
    paths = ctx.db.delete_person(person_id)
    ctx.media.delete(paths)
    ctx.gallery.remove(person_id)
    ctx.db.audit(actor, "person.deleted", {"person_id": person_id, "name": person["name"], "files_removed": len(paths)})
    ctx.hub.publish("people.changed")
    return True


def promote_cluster(ctx: AppContext, cluster_id: int, name: str, notes: str = "") -> int:
    """Turn an unknown cluster into a named person.

    Every past video appearance of that cluster becomes an appearance of the new person, so
    naming someone once labels them retroactively across all indexed footage.
    """
    cluster = ctx.db.one("SELECT * FROM unknown_clusters WHERE id=?", (cluster_id,))
    if not cluster:
        raise KeyError("cluster not found")
    person_id = ctx.db.create_person(name, "member", notes)
    rows = ctx.db.query(
        "SELECT embedding, thumb_path, similarity FROM appearances WHERE cluster_id=? ORDER BY id LIMIT 8", (cluster_id,)
    )
    embs = [from_blob(r["embedding"]) for r in rows] or [from_blob(cluster["centroid"])]
    for i, e in enumerate(embs):
        ctx.db.add_sample(person_id, l2_normalize(e), "frontal", 0.5, rows[i]["thumb_path"] if i < len(rows) else cluster["thumb_path"])
    ctx.gallery.add(person_id, [l2_normalize(e) for e in embs])
    ctx.db.execute("UPDATE appearances SET person_id=?, cluster_id=NULL WHERE cluster_id=?", (person_id, cluster_id))
    ctx.db.execute("DELETE FROM unknown_clusters WHERE id=?", (cluster_id,))
    ctx.db.audit("admin", "cluster.promoted", {"cluster_id": cluster_id, "person_id": person_id, "name": name})
    ctx.hub.publish("people.changed")
    return person_id


def expire_guests(ctx: AppContext) -> int:
    """Delete guest identities whose access window has ended (privacy by default)."""
    ids = ctx.db.expired_guests()
    for pid in ids:
        delete_person(ctx, pid, actor="retention")
    return len(ids)


def run_retention(ctx: AppContext) -> dict:
    from .visits import purge_stale_visit_samples

    paths = ctx.db.purge_older_than(ctx.settings.retention_days)
    ctx.media.delete(paths)
    guests = expire_guests(ctx)
    stale = purge_stale_visit_samples(ctx)  # faces of visitors whose request was never answered
    if paths or guests or stale:
        ctx.db.audit("retention", "purge", {"sightings_snapshots": len(paths), "guests_expired": guests, "unanswered_visit_faces": stale})
    return {"snapshots_removed": len(paths), "guests_expired": guests}
