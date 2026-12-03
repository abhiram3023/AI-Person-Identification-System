"""Offline video indexing: turn footage into a searchable timeline of who appeared when.

Pipeline per video (runs in a background worker thread):
    decode -> sample N frames/sec -> detect + embed faces -> track faces across frames
    -> when a track ends: build a template embedding from its best frames
       -> known person? (gallery search)    -> appearance linked to the person
       -> unknown?      (cluster assignment) -> appearance linked to "unknown #N"
       -> optional: Claude describes the scene (clothing, objects, action) for text search
    -> after the video: merge fragmented unknown clusters
"""

from __future__ import annotations

import base64
import logging
import queue
import threading
import time

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..core import AppContext, face_crop
from ..db import now_iso, to_blob
from ..vision import quality as q
from ..vision.tracker import FaceTracker, Track
from . import llm
from .clustering import ClusterStore

log = logging.getLogger("app.video")


class SceneDescription(BaseModel):
    clothing: str = Field(description="Visible clothing and colours of the highlighted person, e.g. 'red hoodie, blue jeans'")
    accessories_and_objects: list[str] = Field(description="Things the person wears or carries: bag, glasses, phone, laptop...")
    action: str = Field(description="What the person is doing, e.g. 'walking towards the door'")
    setting: str = Field(description="Short description of the place, e.g. 'office corridor'")


DESCRIBE_PROMPT = (
    "You are indexing security/meeting footage for search. Describe ONLY the person inside the green box. "
    "Report visible, objective details: clothing and colours, accessories or objects they carry, what they are "
    "doing, and the setting. Do not guess identity, name, age, ethnicity, gender, health or any other sensitive "
    "attribute. Keep every field short."
)


class SceneDescriber:
    """Uses Claude's vision to caption a person in a frame (opt-in per video, costs API tokens)."""

    def describe(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
        import anthropic

        img = frame.copy()
        x, y, w, h = bbox
        # Box the whole upper body, not just the face, so clothing is visible.
        H, W = img.shape[:2]
        bx1, by1 = max(0, x - w), max(0, y - h // 2)
        bx2, by2 = min(W - 1, x + 2 * w), min(H - 1, y + 4 * h)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 255, 0), 3)
        if max(H, W) > 1024:
            s = 1024 / max(H, W)
            img = cv2.resize(img, (int(W * s), int(H * s)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return ""
        try:
            resp = llm.client().beta.messages.parse(
                max_tokens=2048,
                output_format=SceneDescription,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(buf.tobytes()).decode()}},
                            {"type": "text", "text": DESCRIBE_PROMPT},
                        ],
                    }
                ],
                **llm.request_kwargs(effort="low"),
            )
        except anthropic.APIError as e:
            log.warning("scene description failed: %s", e)
            return ""
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return ""
        d = resp.parsed_output
        return "; ".join(
            part for part in [d.clothing, ", ".join(d.accessories_and_objects), d.action, d.setting] if part
        )


class VideoIndexer:
    def __init__(self, ctx: AppContext, describer: SceneDescriber | None = None):
        self.ctx = ctx
        self.clusters = ClusterStore(ctx)
        self.describer = describer
        self._queue: queue.Queue[int] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------ worker
    def start(self) -> None:
        for row in self.ctx.db.query("SELECT id FROM videos WHERE status IN ('queued','processing') ORDER BY id"):
            self._queue.put(row["id"])
        self._thread = threading.Thread(target=self._run, name="video-indexer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(-1)

    def submit(self, video_id: int) -> None:
        self._queue.put(video_id)

    def _run(self) -> None:
        while not self._stop.is_set():
            vid = self._queue.get()
            if vid < 0:
                return
            try:
                self.process(vid)
            except Exception as e:  # keep the worker alive whatever one video does
                log.exception("indexing video %s failed", vid)
                self.ctx.db.execute("UPDATE videos SET status='failed', error=? WHERE id=?", (str(e)[:500], vid))
                self.ctx.hub.publish("video.progress", {"video_id": vid, "status": "failed", "error": str(e)[:200]})

    # ------------------------------------------------------------------ pipeline
    def process(self, video_id: int) -> dict:
        ctx, s = self.ctx, self.ctx.settings
        engine = ctx.require_engine()
        video = ctx.db.one("SELECT * FROM videos WHERE id=?", (video_id,))
        if not video:
            raise KeyError(f"video {video_id} not found")
        ctx.db.execute("DELETE FROM appearances WHERE video_id=?", (video_id,))  # re-index is idempotent

        cap = cv2.VideoCapture(video["path"])
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not open this video file")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ctx.db.execute(
            "UPDATE videos SET status='processing', progress=0, fps=?, width=?, height=?, duration_s=?, error=NULL WHERE id=?",
            (fps, width, height, (total / fps) if total else None, video_id),
        )
        step = max(1, int(round(fps / max(s.video_sample_fps, 0.1))))
        # A face missing for ~1.5 s ends its track.
        tracker = FaceTracker(max_missed=max(2, int(s.video_sample_fps * 1.5)))
        min_face = max(24, s.min_face_px // 2)  # footage faces are usually smaller than kiosk faces
        describe = bool(video["describe_scenes"]) and self.describer is not None

        stats = {"appearances": 0, "known": 0, "unknown": 0, "frames_analyzed": 0}
        frame_idx = 0
        last_report = time.monotonic()
        t = 0.0
        while True:
            if not cap.grab():
                break
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = frame_idx / fps
                obs = engine.analyze(frame, min_face_px=min_face)
                quals, yaws = [], []
                for o in obs:
                    rep = q.assess(o.aligned, o.face, min_face_px=0, min_blur=0, min_brightness=0, max_brightness=255)
                    quals.append(rep.score)
                    yaws.append(rep.yaw)
                matched, ended = tracker.update(obs, t, quals, yaws, frame)
                for tr, o in matched:
                    m = ctx.gallery.identify(o.embedding, s.match_threshold)
                    tr.vote(m.person_id if m else None, m.similarity if m else 0.0)
                for tr in ended:
                    self._finalize(video_id, tr, describe, stats)
                stats["frames_analyzed"] += 1
                if time.monotonic() - last_report > 1.0 and total:
                    last_report = time.monotonic()
                    progress = min(frame_idx / total, 0.99)
                    ctx.db.execute("UPDATE videos SET progress=? WHERE id=?", (progress, video_id))
                    ctx.hub.publish("video.progress", {"video_id": video_id, "status": "processing", "progress": progress})
            frame_idx += 1
        cap.release()
        for tr in tracker.flush():
            self._finalize(video_id, tr, describe, stats)

        merges = self.clusters.merge_similar()
        duration = frame_idx / fps if fps else t
        ctx.db.execute(
            "UPDATE videos SET status='done', progress=1, duration_s=?, finished_at=? WHERE id=?",
            (duration, now_iso(), video_id),
        )
        stats["cluster_merges"] = merges
        ctx.db.audit("system", "video.indexed", {"video_id": video_id, **stats})
        ctx.hub.publish("video.progress", {"video_id": video_id, "status": "done", "progress": 1.0, **stats})
        return stats

    def _finalize(self, video_id: int, tr: Track, describe: bool, stats: dict) -> None:
        if tr.hits < 2 or tr.best_frame is None or tr.best_bbox is None:
            return  # single-frame blips are usually false detections
        ctx, s = self.ctx, self.ctx.settings
        template = tr.template()
        match = ctx.gallery.identify(template, s.match_threshold)
        thumb = ctx.media.save_jpeg(face_crop(tr.best_frame, tr.best_bbox), "appearances", max_side=200)
        frame_path = ctx.media.save_jpeg(tr.best_frame, "frames", max_side=640, quality=75)
        person_id, cluster_id, sim = None, None, None
        if match:
            person_id, sim = match.person_id, match.similarity
            stats["known"] += 1
        else:
            cluster_id = self.clusters.assign(template, thumb)
            stats["unknown"] += 1
        description = self.describer.describe(tr.best_frame, tr.best_bbox) if describe and self.describer else ""
        ctx.db.insert(
            """INSERT INTO appearances(video_id, person_id, cluster_id, start_s, end_s, similarity, embedding, thumb_path, frame_path, description)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (video_id, person_id, cluster_id, round(tr.first_t, 2), round(tr.last_t, 2), sim, to_blob(template), thumb, frame_path, description),
        )
        stats["appearances"] += 1


def register_video(ctx: AppContext, filename: str, path: str, describe_scenes: bool) -> int:
    vid = ctx.db.insert(
        "INSERT INTO videos(filename, path, status, describe_scenes, created_at) VALUES (?,?,?,?,?)",
        (filename, path, "queued", int(describe_scenes), now_iso()),
    )
    ctx.db.audit("admin", "video.uploaded", {"video_id": vid, "filename": filename, "describe_scenes": describe_scenes})
    return vid
