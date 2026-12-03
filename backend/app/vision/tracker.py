"""Multi-face tracker with identity voting.

Recognising every frame independently makes labels flicker ("Alice", "Unknown", "Alice")
and logs the same person many times. Instead we:
  1. link detections across frames into tracks (IoU + embedding similarity),
  2. let every frame of a track cast a vote for the best gallery match,
  3. only commit to an identity once enough consistent votes have arrived.

The same tracker powers the live kiosk (frame index = live frames) and offline video indexing
(timestamps = video seconds).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .engine import FaceObservation, l2_normalize


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    bbox: tuple[int, int, int, int]
    first_t: float
    last_t: float
    hits: int = 1
    missed: int = 0
    # Best observations, kept sorted by quality so we can build a clean template later.
    samples: list[tuple[float, np.ndarray, np.ndarray]] = field(default_factory=list)  # (quality, emb, aligned)
    votes: dict[int | None, list[float]] = field(default_factory=lambda: defaultdict(list))
    yaws: list[tuple[float, float]] = field(default_factory=list)  # (t, yaw)
    last_embedding: np.ndarray | None = None
    best_frame: np.ndarray | None = None  # full frame at best-quality moment (for snapshots)
    best_bbox: tuple[int, int, int, int] | None = None
    best_t: float = 0.0
    best_quality: float = -1.0

    MAX_SAMPLES = 8

    def add(self, obs: FaceObservation, t: float, quality: float, yaw: float, frame: np.ndarray | None) -> None:
        self.bbox = obs.face.bbox
        self.last_t = t
        self.last_embedding = obs.embedding
        self.yaws.append((t, yaw))
        self.samples.append((quality, obs.embedding, obs.aligned))
        self.samples.sort(key=lambda s: s[0], reverse=True)
        del self.samples[self.MAX_SAMPLES :]
        if quality > self.best_quality and frame is not None:
            self.best_quality = quality
            self.best_frame = frame
            self.best_bbox = obs.face.bbox
            self.best_t = t

    def template(self) -> np.ndarray:
        """Mean of the best embeddings: a more stable identity vector than any single frame."""
        return l2_normalize(np.mean([s[1] for s in self.samples], axis=0))

    def best_aligned(self) -> np.ndarray:
        return self.samples[0][2]

    def vote(self, person_id: int | None, similarity: float) -> None:
        self.votes[person_id].append(similarity)

    def decision(self, min_votes: int = 3, min_share: float = 0.6) -> tuple[int | None, float, bool]:
        """Return (person_id, mean_similarity, confident).

        person_id None means "unknown". confident is False until enough votes agree.
        """
        total = sum(len(v) for v in self.votes.values())
        if total == 0:
            return None, 0.0, False
        pid, sims = max(self.votes.items(), key=lambda kv: (len(kv[1]), np.mean(kv[1]) if kv[1] else 0))
        share = len(sims) / total
        confident = total >= min_votes and share >= min_share
        return pid, float(np.mean(sims)), confident

    @property
    def duration(self) -> float:
        return self.last_t - self.first_t


class FaceTracker:
    def __init__(
        self,
        iou_threshold: float = 0.25,
        emb_threshold: float = 0.35,
        max_missed: int = 8,
        min_same_face: float = 0.2,
        reacquire_similarity: float = 0.45,
    ):
        self.iou_threshold = iou_threshold
        self.emb_threshold = emb_threshold
        # Consecutive frames of one person score ~0.6-0.9. Different people are usually below
        # 0.2, but on LFW a few percent of different-person pairs reach 0.3+, so re-acquiring a
        # track after a gap uses a stricter bar.
        self.min_same_face = min_same_face
        self.reacquire_similarity = reacquire_similarity
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._ids = itertools.count(1)

    def update(
        self,
        observations: list[FaceObservation],
        t: float,
        qualities: list[float] | None = None,
        yaws: list[float] | None = None,
        frame: np.ndarray | None = None,
    ) -> tuple[list[tuple[Track, FaceObservation]], list[Track]]:
        """Associate observations with tracks.

        Returns (matched pairs for this frame, tracks that just ended).
        """
        qualities = qualities or [1.0] * len(observations)
        yaws = yaws or [0.0] * len(observations)

        # Score every (track, observation) pair; greedy assignment is plenty for a handful of faces.
        candidates: list[tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            for oi, obs in enumerate(observations):
                overlap = iou(tr.bbox, obs.face.bbox)
                sim = float(np.dot(tr.last_embedding, obs.embedding)) if tr.last_embedding is not None else 0.0
                if overlap >= self.iou_threshold or sim >= self.emb_threshold + 0.15:
                    if sim < self.emb_threshold and overlap < 0.5:
                        continue  # boxes touch but faces look different: don't merge people
                    # A track seen in the previous frame continues on weak evidence (motion blur,
                    # head turns). A track whose face disappeared must show strong evidence to be
                    # picked up again, otherwise a new person in the same spot (scene cut, someone
                    # stepping in) would inherit the old identity.
                    needed = self.min_same_face if tr.missed == 0 else self.reacquire_similarity
                    if tr.last_embedding is not None and sim < needed:
                        continue
                    candidates.append((overlap + sim, tid, oi))
        candidates.sort(reverse=True)

        used_tracks: set[int] = set()
        used_obs: set[int] = set()
        matched: list[tuple[Track, FaceObservation]] = []
        for _, tid, oi in candidates:
            if tid in used_tracks or oi in used_obs:
                continue
            tr = self.tracks[tid]
            tr.add(observations[oi], t, qualities[oi], yaws[oi], frame)
            tr.hits += 1
            tr.missed = 0
            used_tracks.add(tid)
            used_obs.add(oi)
            matched.append((tr, observations[oi]))

        for oi, obs in enumerate(observations):
            if oi in used_obs:
                continue
            tr = Track(id=next(self._ids), bbox=obs.face.bbox, first_t=t, last_t=t)
            tr.add(obs, t, qualities[oi], yaws[oi], frame)
            self.tracks[tr.id] = tr
            matched.append((tr, obs))

        ended: list[Track] = []
        for tid in list(self.tracks):
            if tid not in used_tracks and not any(m[0].id == tid for m in matched):
                tr = self.tracks[tid]
                tr.missed += 1
                if tr.missed > self.max_missed:
                    ended.append(self.tracks.pop(tid))
        return matched, ended

    def flush(self) -> list[Track]:
        ended = list(self.tracks.values())
        self.tracks.clear()
        return ended
