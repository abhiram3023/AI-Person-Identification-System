"""SQLite persistence (replaces the 2023 Excel files).

SQLite ships with Python on every OS, needs no server, supports concurrent readers (WAL) and
full-text search (FTS5) - enough for a single-site deployment. CSV export keeps the old
"open it in Excel" workflow.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    role        TEXT NOT NULL DEFAULT 'member',      -- member | guest
    notes       TEXT NOT NULL DEFAULT '',
    host_id     INTEGER REFERENCES people(id) ON DELETE SET NULL,
    expires_at  TEXT,                                 -- guests only
    consent_at  TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    embedding   BLOB NOT NULL,
    pose        TEXT NOT NULL DEFAULT 'frontal',
    quality     REAL NOT NULL DEFAULT 0,
    thumb_path  TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sightings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER REFERENCES people(id) ON DELETE CASCADE,
    source        TEXT NOT NULL,                      -- kiosk | video
    similarity    REAL,
    liveness      TEXT NOT NULL DEFAULT 'not_checked',
    snapshot_path TEXT,
    embedding     BLOB,                                -- face fingerprint, lets unknown visits be relabelled later
    ts            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sightings_ts ON sightings(ts);

CREATE TABLE IF NOT EXISTS visits (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER REFERENCES people(id) ON DELETE SET NULL,
    visitor_name  TEXT NOT NULL,
    host_id       INTEGER REFERENCES people(id) ON DELETE SET NULL,
    purpose       TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL,                      -- pending | approved | denied | checked_in
    snapshot_path TEXT,
    created_at    TEXT NOT NULL,
    decided_at    TEXT,
    checked_out_at TEXT
);

-- Face samples captured at the kiosk while a visit waits for host approval. They become the
-- guest identity when the host approves, and are deleted if the visit is denied or expires.
CREATE TABLE IF NOT EXISTS visit_samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    visit_id    INTEGER NOT NULL REFERENCES visits(id) ON DELETE CASCADE,
    embedding   BLOB NOT NULL,
    thumb_path  TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS videos (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    filename         TEXT NOT NULL,
    path             TEXT NOT NULL,
    status           TEXT NOT NULL,                   -- queued | processing | done | failed
    progress         REAL NOT NULL DEFAULT 0,
    duration_s       REAL,
    fps              REAL,
    width            INTEGER,
    height           INTEGER,
    describe_scenes  INTEGER NOT NULL DEFAULT 0,
    error            TEXT,
    created_at       TEXT NOT NULL,
    finished_at      TEXT
);

CREATE TABLE IF NOT EXISTS unknown_clusters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    centroid    BLOB NOT NULL,
    count       INTEGER NOT NULL DEFAULT 1,
    thumb_path  TEXT,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS appearances (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id     INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    person_id    INTEGER REFERENCES people(id) ON DELETE SET NULL,
    cluster_id   INTEGER REFERENCES unknown_clusters(id) ON DELETE SET NULL,
    start_s      REAL NOT NULL,
    end_s        REAL NOT NULL,
    similarity   REAL,
    embedding    BLOB NOT NULL,
    thumb_path   TEXT,
    frame_path   TEXT,
    description  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_app_video ON appearances(video_id, start_s);
CREATE INDEX IF NOT EXISTS ix_app_person ON appearances(person_id);

CREATE VIRTUAL TABLE IF NOT EXISTS appearance_fts USING fts5(description, content='appearances', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS appearances_ai AFTER INSERT ON appearances BEGIN
  INSERT INTO appearance_fts(rowid, description) VALUES (new.id, new.description);
END;
CREATE TRIGGER IF NOT EXISTS appearances_ad AFTER DELETE ON appearances BEGIN
  INSERT INTO appearance_fts(appearance_fts, rowid, description) VALUES('delete', old.id, old.description);
END;
CREATE TRIGGER IF NOT EXISTS appearances_au AFTER UPDATE OF description ON appearances BEGIN
  INSERT INTO appearance_fts(appearance_fts, rowid, description) VALUES('delete', old.id, old.description);
  INSERT INTO appearance_fts(rowid, description) VALUES (new.id, new.description);
END;

CREATE TABLE IF NOT EXISTS audit_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    detail  TEXT NOT NULL DEFAULT ''
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).copy()


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(sightings)")}
        if "embedding" not in cols:
            self._conn.execute("ALTER TABLE sightings ADD COLUMN embedding BLOB")
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(visits)")}
        if "checked_out_at" not in cols:
            self._conn.execute("ALTER TABLE visits ADD COLUMN checked_out_at TEXT")

    # ------------------------------------------------------------------ low level
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def insert(self, sql: str, params: Iterable[Any] = ()) -> int:
        with self._lock:
            return int(self._conn.execute(sql, tuple(params)).lastrowid)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ audit
    def audit(self, actor: str, action: str, detail: str | dict = "") -> None:
        if isinstance(detail, dict):
            detail = json.dumps(detail)
        self.insert("INSERT INTO audit_log(ts, actor, action, detail) VALUES (?,?,?,?)", (now_iso(), actor, action, detail))

    # ------------------------------------------------------------------ people
    def create_person(
        self,
        name: str,
        role: str = "member",
        notes: str = "",
        host_id: int | None = None,
        expires_at: str | None = None,
    ) -> int:
        ts = now_iso()
        return self.insert(
            "INSERT INTO people(name, role, notes, host_id, expires_at, consent_at, created_at) VALUES (?,?,?,?,?,?,?)",
            (name.strip(), role, notes, host_id, expires_at, ts, ts),
        )

    def get_person(self, person_id: int) -> dict | None:
        return self.one(
            """SELECT p.*, (SELECT COUNT(*) FROM face_samples s WHERE s.person_id = p.id) AS sample_count,
                      (SELECT thumb_path FROM face_samples s WHERE s.person_id = p.id ORDER BY quality DESC LIMIT 1) AS thumb_path,
                      (SELECT MAX(ts) FROM sightings g WHERE g.person_id = p.id) AS last_seen
               FROM people p WHERE p.id = ?""",
            (person_id,),
        )

    def list_people(self) -> list[dict]:
        return self.query(
            """SELECT p.*, (SELECT COUNT(*) FROM face_samples s WHERE s.person_id = p.id) AS sample_count,
                      (SELECT thumb_path FROM face_samples s WHERE s.person_id = p.id ORDER BY quality DESC LIMIT 1) AS thumb_path,
                      (SELECT MAX(ts) FROM sightings g WHERE g.person_id = p.id) AS last_seen
               FROM people p ORDER BY p.name COLLATE NOCASE"""
        )

    def find_people_by_name(self, name: str) -> list[dict]:
        like = f"%{name.strip()}%"
        return self.query("SELECT id, name, role, notes FROM people WHERE name LIKE ? COLLATE NOCASE ORDER BY name", (like,))

    def delete_person(self, person_id: int) -> list[str]:
        """Hard delete (right to be forgotten). Returns media paths the caller must remove."""
        paths = [r["thumb_path"] for r in self.query("SELECT thumb_path FROM face_samples WHERE person_id=?", (person_id,))]
        paths += [r["snapshot_path"] for r in self.query("SELECT snapshot_path FROM sightings WHERE person_id=?", (person_id,))]
        paths += [r["snapshot_path"] for r in self.query("SELECT snapshot_path FROM visits WHERE person_id=?", (person_id,))]
        paths += [
            p
            for r in self.query("SELECT thumb_path, frame_path FROM appearances WHERE person_id=?", (person_id,))
            for p in (r["thumb_path"], r["frame_path"])
        ]
        # Video appearances of this person are deleted, not just unlinked: their embeddings
        # would otherwise still identify the person.
        self.execute("DELETE FROM appearances WHERE person_id=?", (person_id,))
        self.execute("DELETE FROM visits WHERE person_id=?", (person_id,))
        self.execute("DELETE FROM people WHERE id=?", (person_id,))
        paths = [p for p in paths if p]
        # The same photo can be referenced elsewhere (a visit snapshot is also the snapshot of the
        # front-desk sighting that started it). Those rows must not keep pointing at a deleted file.
        if paths:
            marks = ",".join("?" * len(paths))
            self.execute(f"UPDATE sightings SET snapshot_path=NULL, embedding=NULL WHERE snapshot_path IN ({marks})", paths)
            self.execute(f"UPDATE visits SET snapshot_path=NULL WHERE snapshot_path IN ({marks})", paths)
            self.execute(f"UPDATE unknown_clusters SET thumb_path=NULL WHERE thumb_path IN ({marks})", paths)
        return paths

    # ------------------------------------------------------------------ samples
    def add_sample(self, person_id: int, embedding: np.ndarray, pose: str, quality: float, thumb_path: str | None) -> int:
        return self.insert(
            "INSERT INTO face_samples(person_id, embedding, pose, quality, thumb_path, created_at) VALUES (?,?,?,?,?,?)",
            (person_id, to_blob(embedding), pose, quality, thumb_path, now_iso()),
        )

    def all_embeddings(self, include_expired: bool = False) -> list[tuple[int, np.ndarray]]:
        sql = "SELECT s.person_id, s.embedding FROM face_samples s JOIN people p ON p.id = s.person_id"
        params: tuple = ()
        if not include_expired:
            sql += " WHERE p.expires_at IS NULL OR p.expires_at > ?"
            params = (now_iso(),)
        return [(r["person_id"], from_blob(r["embedding"])) for r in self.query(sql, params)]

    def person_embeddings(self, person_id: int) -> list[np.ndarray]:
        return [from_blob(r["embedding"]) for r in self.query("SELECT embedding FROM face_samples WHERE person_id=?", (person_id,))]

    def sample_poses(self, person_id: int) -> dict[str, int]:
        rows = self.query("SELECT pose, COUNT(*) AS n FROM face_samples WHERE person_id=? GROUP BY pose", (person_id,))
        return {r["pose"]: r["n"] for r in rows}

    # ------------------------------------------------------------------ sightings
    def add_sighting(
        self, person_id: int | None, source: str, similarity: float | None, liveness: str,
        snapshot_path: str | None, embedding: np.ndarray | None = None,
    ) -> int:
        return self.insert(
            "INSERT INTO sightings(person_id, source, similarity, liveness, snapshot_path, embedding, ts) VALUES (?,?,?,?,?,?,?)",
            (person_id, source, similarity, liveness, snapshot_path, to_blob(embedding) if embedding is not None else None, now_iso()),
        )

    def list_sightings(self, limit: int = 200, person_id: int | None = None) -> list[dict]:
        sql = """SELECT g.id, g.person_id, g.source, g.similarity, g.liveness, g.snapshot_path, g.ts,
                        p.name AS person_name, p.role AS person_role FROM sightings g
                 LEFT JOIN people p ON p.id = g.person_id"""
        params: list[Any] = []
        if person_id is not None:
            sql += " WHERE g.person_id = ?"
            params.append(person_id)
        sql += " ORDER BY g.ts DESC LIMIT ?"
        params.append(limit)
        return self.query(sql, params)

    # ------------------------------------------------------------------ visits
    def create_visit(self, visitor_name: str, host_id: int | None, purpose: str, snapshot_path: str | None, person_id: int | None = None, status: str = "pending") -> int:
        return self.insert(
            "INSERT INTO visits(person_id, visitor_name, host_id, purpose, status, snapshot_path, created_at) VALUES (?,?,?,?,?,?,?)",
            (person_id, visitor_name, host_id, purpose, status, snapshot_path, now_iso()),
        )

    def get_visit(self, visit_id: int) -> dict | None:
        return self.one(
            """SELECT v.*, h.name AS host_name FROM visits v LEFT JOIN people h ON h.id = v.host_id WHERE v.id = ?""",
            (visit_id,),
        )

    def list_visits(self, status: str | None = None, limit: int = 100) -> list[dict]:
        sql = "SELECT v.*, h.name AS host_name FROM visits v LEFT JOIN people h ON h.id = v.host_id"
        params: list[Any] = []
        if status:
            sql += " WHERE v.status = ?"
            params.append(status)
        sql += " ORDER BY v.created_at DESC LIMIT ?"
        params.append(limit)
        return self.query(sql, params)

    def set_visit_status(self, visit_id: int, status: str, person_id: int | None = None) -> None:
        if person_id is not None:
            self.execute("UPDATE visits SET status=?, decided_at=?, person_id=? WHERE id=?", (status, now_iso(), person_id, visit_id))
        else:
            self.execute("UPDATE visits SET status=?, decided_at=? WHERE id=?", (status, now_iso(), visit_id))

    def visit_history(self, person_id: int, limit: int = 5) -> list[dict]:
        return self.query(
            """SELECT v.created_at, v.purpose, v.status, v.decided_at, v.checked_out_at, h.name AS host_name FROM visits v
               LEFT JOIN people h ON h.id = v.host_id WHERE v.person_id = ? ORDER BY v.created_at DESC LIMIT ?""",
            (person_id, limit),
        )

    def add_visit_sample(self, visit_id: int, embedding: np.ndarray, thumb_path: str | None) -> int:
        return self.insert(
            "INSERT INTO visit_samples(visit_id, embedding, thumb_path, created_at) VALUES (?,?,?,?)",
            (visit_id, to_blob(embedding), thumb_path, now_iso()),
        )

    def visit_samples(self, visit_id: int) -> list[tuple[np.ndarray, str | None]]:
        rows = self.query("SELECT embedding, thumb_path FROM visit_samples WHERE visit_id=? ORDER BY id", (visit_id,))
        return [(from_blob(r["embedding"]), r["thumb_path"]) for r in rows]

    def delete_visit_samples(self, visit_id: int, keep_files: bool = False) -> list[str]:
        paths = [] if keep_files else [r["thumb_path"] for r in self.query("SELECT thumb_path FROM visit_samples WHERE visit_id=?", (visit_id,)) if r["thumb_path"]]
        self.execute("DELETE FROM visit_samples WHERE visit_id=?", (visit_id,))
        return paths

    def stale_visit_sample_visits(self, hours: int = 24) -> list[int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
        return [r["visit_id"] for r in self.query("SELECT DISTINCT visit_id FROM visit_samples WHERE created_at < ?", (cutoff,))]

    def open_visit(self, person_id: int) -> dict | None:
        """The person's current check-in that has not been checked out."""
        return self.one(
            """SELECT v.*, h.name AS host_name FROM visits v LEFT JOIN people h ON h.id = v.host_id
               WHERE v.person_id = ? AND v.status = 'checked_in' AND v.checked_out_at IS NULL
               ORDER BY v.created_at DESC LIMIT 1""",
            (person_id,),
        )

    def check_out(self, visit_id: int) -> str:
        ts = now_iso()
        self.execute("UPDATE visits SET checked_out_at=? WHERE id=?", (ts, visit_id))
        return ts

    def approval_for(self, person_id: int) -> dict | None:
        """The host approval that created a guest's pass."""
        return self.one(
            """SELECT v.*, h.name AS host_name FROM visits v LEFT JOIN people h ON h.id = v.host_id
               WHERE v.person_id = ? AND v.status = 'approved' ORDER BY v.created_at DESC LIMIT 1""",
            (person_id,),
        )

    # ------------------------------------------------------------------ memories
    def add_memory(self, person_id: int, text: str) -> int:
        return self.insert("INSERT INTO memories(person_id, text, created_at) VALUES (?,?,?)", (person_id, text.strip(), now_iso()))

    def memories(self, person_id: int, limit: int = 10) -> list[dict]:
        return self.query("SELECT text, created_at FROM memories WHERE person_id=? ORDER BY id DESC LIMIT ?", (person_id, limit))

    # ------------------------------------------------------------------ retention
    def purge_older_than(self, days: int) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        paths = [r["snapshot_path"] for r in self.query("SELECT snapshot_path FROM sightings WHERE ts < ?", (cutoff,))]
        self.execute("DELETE FROM sightings WHERE ts < ?", (cutoff,))
        return [p for p in paths if p]

    def expired_guests(self) -> list[int]:
        return [r["id"] for r in self.query("SELECT id FROM people WHERE role='guest' AND expires_at IS NOT NULL AND expires_at <= ?", (now_iso(),))]
