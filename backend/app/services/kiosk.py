"""Real-time kiosk session: webcam frames in, overlays + receptionist dialogue out.

State machine per connected kiosk:

    idle ──(stable face for 3 frames)──▶ liveness ──(challenge passed)──▶ conversation
      ▲                                     │ failed                          │
      └──────────(visitor walks away / reset / cooldown)◀───────────────────┘

The browser sends one JPEG at a time and waits for the "faces" reply before sending the next,
so a slow laptop simply processes fewer frames instead of building up lag.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

from ..core import AppContext, decode_image, face_crop
from ..vision import quality as q
from ..vision.liveness import LivenessChallenge
from ..vision.tracker import FaceTracker, Track
from . import llm
from .agent import VisitorContext, make_receptionist

log = logging.getLogger("app.kiosk")

STABLE_FRAMES = 3
FAIL_COOLDOWN_S = 3.0

Send = Callable[[dict[str, Any]], Awaitable[None]]


class KioskSession:
    def __init__(self, ctx: AppContext, send: Send, liveness_required: bool = True):
        self.ctx = ctx
        self.send = send
        self.liveness_required = liveness_required
        self.tracker = FaceTracker(iou_threshold=0.2, max_missed=10)
        self.frame_no = 0
        self.state = "idle"
        self.focus: Track | None = None
        self.challenge: LivenessChallenge | None = None
        self.visitor: VisitorContext | None = None
        self.agent = None
        self.agent_lock = asyncio.Lock()
        self.cooldown_until = 0.0

    # ------------------------------------------------------------------ helpers
    async def _state(self, instruction: str = "", **extra: Any) -> None:
        await self.send({"type": "state", "state": self.state, "instruction": instruction, **extra})

    async def _agent_say(self, coro_fn: Callable[[], str]) -> None:
        async with self.agent_lock:
            await self.send({"type": "agent_thinking"})
            try:
                text = await asyncio.to_thread(coro_fn)
            except Exception:
                log.exception("receptionist error")
                text = "Sorry, something went wrong. Please contact reception staff."
            if text:
                # expects_reply tells hands-free mode whether to reopen the microphone.
                await self.send({"type": "agent", "text": text, "expects_reply": bool(getattr(self.agent, "expects_reply", True))})

    async def reset(self, reason: str = "") -> None:
        self.state = "idle"
        self.focus = None
        self.challenge = None
        self.visitor = None
        self.agent = None
        await self._state(reason or "Please look at the camera")

    # ------------------------------------------------------------------ frames
    async def on_frame(self, jpeg: bytes) -> None:
        s = self.ctx.settings
        engine = self.ctx.require_engine()
        img = await asyncio.to_thread(decode_image, jpeg)
        obs = await asyncio.to_thread(engine.analyze, img, s.min_face_px // 2)
        self.frame_no += 1
        reports = [q.assess(o.aligned, o.face, min_face_px=s.min_face_px, min_blur=0, min_brightness=0, max_brightness=255) for o in obs]
        matched, ended = self.tracker.update(obs, float(self.frame_no), [r.score for r in reports], [r.yaw for r in reports], img)

        faces = []
        for tr, o in matched:
            m = self.ctx.gallery.identify(o.embedding, s.match_threshold)
            tr.vote(m.person_id if m else None, m.similarity if m else 0.0)
            pid, sim, confident = tr.decision()
            label = (self.ctx.person_name(pid) if pid else "Unknown") if confident else "..."
            faces.append({"track_id": tr.id, "bbox": list(o.face.bbox), "label": label, "similarity": round(sim, 3), "focus": self.focus is not None and tr.id == self.focus.id})
        await self.send({"type": "faces", "faces": faces, "width": img.shape[1], "height": img.shape[0]})

        if self.focus is not None and any(t.id == self.focus.id for t in ended):
            await self.reset("Goodbye! Next visitor, please look at the camera")
            return

        if self.state == "idle" and time.monotonic() >= self.cooldown_until:
            candidates = [tr for tr, o in matched if tr.hits >= STABLE_FRAMES and o.face.size >= s.min_face_px]
            if candidates:
                self.focus = max(candidates, key=lambda t: t.bbox[2] * t.bbox[3])
                if self.liveness_required:
                    self.state = "liveness"
                    self.challenge = LivenessChallenge()
                    await self._state(self.challenge.instruction, progress=0.0)
                else:
                    await self._begin_conversation("not_checked")
            return

        if self.state == "liveness" and self.focus is not None:
            focus_obs = next((o for tr, o in matched if tr.id == self.focus.id), None)
            if focus_obs is None:
                return
            yaw = q.estimate_yaw(focus_obs.face.landmarks)
            status = self.challenge.update(yaw, focus_obs.embedding)
            if status == "pending":
                await self._state(self.challenge.instruction, progress=self.challenge.progress)
            elif status == "passed":
                await self._begin_conversation("passed")
            else:
                self.ctx.db.add_sighting(None, "kiosk", None, "failed", None)
                self.ctx.db.audit("kiosk", "liveness.failed", self.challenge.failure_reason)
                self.ctx.hub.publish("liveness.failed", {"reason": self.challenge.failure_reason})
                self.cooldown_until = time.monotonic() + FAIL_COOLDOWN_S
                await self.reset(self.challenge.failure_reason)

    async def _begin_conversation(self, liveness: str) -> None:
        tr = self.focus
        s = self.ctx.settings
        pid, sim, confident = tr.decision(min_votes=2)
        if not (confident and pid):
            m = self.ctx.gallery.identify(tr.template(), s.match_threshold)
            pid, sim = (m.person_id, m.similarity) if m else (None, sim)
        person = self.ctx.db.get_person(pid) if pid else None
        snapshot = None
        if tr.best_frame is not None and tr.best_bbox is not None:
            snapshot = self.ctx.media.save_jpeg(face_crop(tr.best_frame, tr.best_bbox), "snapshots", max_side=240)
        samples = []
        for _, emb, aligned in tr.samples[:5]:
            samples.append((emb, aligned))
        self.visitor = VisitorContext(person=person, similarity=sim if person else None, liveness=liveness, snapshot_path=snapshot, face_samples=samples)
        self.ctx.db.add_sighting(person["id"] if person else None, "kiosk", sim if person else None, liveness, snapshot, tr.template())
        self.ctx.hub.publish(
            "sighting",
            {"person_id": person["id"] if person else None, "name": person["name"] if person else "Unknown visitor", "similarity": round(sim, 3) if person else None, "liveness": liveness, "snapshot": snapshot},
        )
        self.state = "conversation"
        await self.send({"type": "identified", "person": {"id": person["id"], "name": person["name"], "role": person["role"]} if person else None, "similarity": round(sim, 3) if person else None})
        await self._state("")
        self.agent = make_receptionist(self.ctx, self.visitor)
        info = llm.describe()
        label = f"{info['label']} ({info['model']})" if info["provider"] else "Offline script"
        await self.send({"type": "agent_mode", "mode": type(self.agent).__name__, "label": label})
        await self._agent_say(self.agent.start)

    # ------------------------------------------------------------------ dialogue
    async def on_text(self, text: str) -> None:
        if self.agent is None or not text.strip():
            return
        await self._agent_say(lambda: self.agent.respond(text))

    async def on_visit_decided(self, visit_id: int, status: str) -> None:
        if self.agent is None or self.visitor is None or self.visitor.pending_visit_id != visit_id:
            return
        visit = self.ctx.db.get_visit(visit_id)
        await self._agent_say(lambda: self.agent.on_event(f"The host {visit['host_name']} has {status} visit #{visit_id}."))


class KioskRegistry:
    """Tracks open kiosk sessions so host decisions reach the right conversation."""

    def __init__(self) -> None:
        self.sessions: set[KioskSession] = set()

    def add(self, s: KioskSession) -> None:
        self.sessions.add(s)

    def remove(self, s: KioskSession) -> None:
        self.sessions.discard(s)

    async def visit_decided(self, visit_id: int, status: str) -> None:
        for s in list(self.sessions):
            await s.on_visit_decided(visit_id, status)
