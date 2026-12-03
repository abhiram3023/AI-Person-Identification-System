"""In-memory face index (the "vector database").

Holds every enrolled embedding as one matrix so a lookup is a single matrix-vector product.
For a few thousand people this is sub-millisecond; past ~100k vectors you would swap this
class for FAISS / sqlite-vec / pgvector without touching the callers.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class Match:
    person_id: int
    similarity: float


class Gallery:
    def __init__(self, dim: int = 128):
        self.dim = dim
        self._lock = threading.RLock()
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._owners = np.zeros((0,), dtype=np.int64)

    def load(self, rows: list[tuple[int, np.ndarray]]) -> None:
        with self._lock:
            if rows:
                self._owners = np.array([r[0] for r in rows], dtype=np.int64)
                self._matrix = np.stack([r[1] for r in rows]).astype(np.float32)
            else:
                self._owners = np.zeros((0,), dtype=np.int64)
                self._matrix = np.zeros((0, self.dim), dtype=np.float32)

    def add(self, person_id: int, embeddings: list[np.ndarray]) -> None:
        if not embeddings:
            return
        with self._lock:
            self._matrix = np.vstack([self._matrix, np.stack(embeddings).astype(np.float32)])
            self._owners = np.concatenate([self._owners, np.full(len(embeddings), person_id, dtype=np.int64)])

    def remove(self, person_id: int) -> None:
        with self._lock:
            keep = self._owners != person_id
            self._matrix = self._matrix[keep]
            self._owners = self._owners[keep]

    def __len__(self) -> int:
        return len(self._owners)

    def people_count(self) -> int:
        return len(set(self._owners.tolist()))

    def search(self, embedding: np.ndarray, k: int = 3, allowed: set[int] | None = None) -> list[Match]:
        """Best match per person, highest similarity first (max over that person's samples)."""
        with self._lock:
            if len(self._owners) == 0:
                return []
            sims = self._matrix @ embedding.astype(np.float32)
            owners = self._owners
        best: dict[int, float] = {}
        for pid, s in zip(owners.tolist(), sims.tolist()):
            if allowed is not None and pid not in allowed:
                continue
            if s > best.get(pid, -1.0):
                best[pid] = s
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Match(pid, float(s)) for pid, s in ranked]

    def identify(self, embedding: np.ndarray, threshold: float, allowed: set[int] | None = None) -> Match | None:
        top = self.search(embedding, k=2, allowed=allowed)
        if not top or top[0].similarity < threshold:
            return None
        return top[0]
