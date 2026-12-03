"""Grouping of unknown faces into "unknown person #N" clusters.

Online step (during indexing): each new unknown face template joins the closest cluster if its
cosine similarity to the centroid passes the threshold, otherwise it starts a new cluster.
That is fast but order-dependent and tends to split one person into several clusters, so an
offline merge pass (average-linkage on centroids) runs after every video.
"""

from __future__ import annotations

import threading

import numpy as np

from ..core import AppContext
from ..db import from_blob, now_iso, to_blob
from ..vision.engine import l2_normalize


class ClusterStore:
    def __init__(self, ctx: AppContext):
        self.ctx = ctx
        self._lock = threading.Lock()

    def _load(self) -> tuple[list[int], np.ndarray, list[int]]:
        rows = self.ctx.db.query("SELECT id, centroid, count FROM unknown_clusters")
        if not rows:
            return [], np.zeros((0, 128), np.float32), []
        return [r["id"] for r in rows], np.stack([from_blob(r["centroid"]) for r in rows]), [r["count"] for r in rows]

    def assign(self, embedding: np.ndarray, thumb_path: str | None) -> int:
        thr = self.ctx.settings.cluster_threshold
        with self._lock:
            ids, cents, counts = self._load()
            if ids:
                sims = cents @ embedding
                best = int(np.argmax(sims))
                if sims[best] >= thr:
                    n = counts[best]
                    new_c = l2_normalize(cents[best] * n + embedding)
                    self.ctx.db.execute(
                        "UPDATE unknown_clusters SET centroid=?, count=?, last_seen=? WHERE id=?",
                        (to_blob(new_c), n + 1, now_iso(), ids[best]),
                    )
                    return ids[best]
            ts = now_iso()
            return self.ctx.db.insert(
                "INSERT INTO unknown_clusters(centroid, count, thumb_path, first_seen, last_seen) VALUES (?,?,?,?,?)",
                (to_blob(embedding), 1, thumb_path, ts, ts),
            )

    def merge_similar(self) -> int:
        """Merge clusters whose centroids are closer than the threshold. Returns merges done."""
        thr = self.ctx.settings.cluster_threshold
        merges = 0
        with self._lock:
            while True:
                ids, cents, counts = self._load()
                if len(ids) < 2:
                    return merges
                sims = cents @ cents.T
                np.fill_diagonal(sims, -1)
                i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
                if sims[i, j] < thr:
                    return merges
                keep, drop = (ids[i], ids[j]) if counts[i] >= counts[j] else (ids[j], ids[i])
                ki, di = ids.index(keep), ids.index(drop)
                merged = l2_normalize(cents[ki] * counts[ki] + cents[di] * counts[di])
                self.ctx.db.execute(
                    "UPDATE unknown_clusters SET centroid=?, count=? WHERE id=?",
                    (to_blob(merged), counts[ki] + counts[di], keep),
                )
                self.ctx.db.execute("UPDATE appearances SET cluster_id=? WHERE cluster_id=?", (keep, drop))
                self.ctx.db.execute("DELETE FROM unknown_clusters WHERE id=?", (drop,))
                merges += 1


def backfill_person(ctx: AppContext, person_id: int) -> int:
    """After someone is enrolled, label their past unknown appearances in indexed videos."""
    embs = ctx.db.person_embeddings(person_id)
    if not embs:
        return 0
    gallery = np.stack(embs)
    rows = ctx.db.query("SELECT id, embedding, cluster_id FROM appearances WHERE person_id IS NULL")
    updated = 0
    touched_clusters: set[int] = set()
    for r in rows:
        sim = float(np.max(gallery @ from_blob(r["embedding"])))
        if sim >= ctx.settings.match_threshold:
            ctx.db.execute("UPDATE appearances SET person_id=?, cluster_id=NULL, similarity=? WHERE id=?", (person_id, sim, r["id"]))
            updated += 1
            if r["cluster_id"]:
                touched_clusters.add(r["cluster_id"])
    for cid in touched_clusters:
        left = ctx.db.one("SELECT COUNT(*) AS n FROM appearances WHERE cluster_id=?", (cid,))
        if left and left["n"] == 0:
            ctx.db.execute("DELETE FROM unknown_clusters WHERE id=?", (cid,))
    if updated:
        ctx.db.audit("system", "appearances.backfilled", {"person_id": person_id, "count": updated})
    return updated
