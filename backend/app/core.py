"""Shared application context: settings, database, face engine, gallery, media store and the
event hub that pushes live updates to the dashboard."""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Settings
from .db import Database
from .vision.engine import FaceEngine
from .vision.gallery import Gallery

log = logging.getLogger("app")


class EventHub:
    """Fan-out of JSON events to every connected dashboard WebSocket.

    Producers may be worker threads (video indexing), so publishing hops onto the event loop
    with call_soon_threadsafe.
    """

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        event = {"type": kind, **(payload or {})}
        if self._loop is None:
            return
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            self._loop.call_soon_threadsafe(self._offer, q, event)

    @staticmethod
    def _offer(q: asyncio.Queue, event: dict) -> None:
        if q.full():
            try:
                q.get_nowait()  # drop the oldest event rather than block producers
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(event)


class MediaStore:
    """Stores thumbnails/snapshots under data/media and returns paths relative to it
    (served by the API at /media/<path>)."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save_jpeg(self, image: np.ndarray, folder: str, max_side: int | None = None, quality: int = 85) -> str:
        if max_side and max(image.shape[:2]) > max_side:
            s = max_side / max(image.shape[:2])
            image = cv2.resize(image, (int(image.shape[1] * s), int(image.shape[0] * s)))
        (self.root / folder).mkdir(parents=True, exist_ok=True)
        rel = f"{folder}/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(str(self.root / rel), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return rel

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError("path escapes media root")
        return p

    def delete(self, rels: list[str]) -> None:
        for rel in rels:
            try:
                self.path(rel).unlink(missing_ok=True)
            except (OSError, ValueError):
                log.warning("could not delete media %s", rel)


def face_crop(frame: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.35) -> np.ndarray:
    """A padded crop around the face for human-friendly thumbnails."""
    x, y, w, h = bbox
    px, py = int(w * pad), int(h * pad)
    H, W = frame.shape[:2]
    x1, y1 = max(0, x - px), max(0, y - py)
    x2, y2 = min(W, x + w + px), min(H, y + h + py)
    return frame[y1:y2, x1:x2].copy()


@dataclass
class AppContext:
    settings: Settings
    db: Database
    engine: FaceEngine | None
    gallery: Gallery
    media: MediaStore
    hub: EventHub = field(default_factory=EventHub)

    def require_engine(self) -> FaceEngine:
        if self.engine is None:
            raise RuntimeError("Face models are not loaded. Run backend/scripts/download_models.py")
        return self.engine

    def reload_gallery(self) -> None:
        self.gallery.load(self.db.all_embeddings())

    def person_name(self, person_id: int | None) -> str | None:
        if person_id is None:
            return None
        p = self.db.one("SELECT name FROM people WHERE id=?", (person_id,))
        return p["name"] if p else None


def build_context(settings: Settings, load_engine: bool = True) -> AppContext:
    settings.ensure_dirs()
    db = Database(settings.db_path)
    engine = None
    if load_engine:
        try:
            engine = FaceEngine(settings.detector_path, settings.recognizer_path, settings.detection_score)
        except FileNotFoundError as e:
            log.error("%s", e)
    ctx = AppContext(settings=settings, db=db, engine=engine, gallery=Gallery(), media=MediaStore(settings.media_dir))
    ctx.reload_gallery()
    return ctx


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img
