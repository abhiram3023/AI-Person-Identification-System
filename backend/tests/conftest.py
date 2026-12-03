import os
import sys
import tempfile
from pathlib import Path

# Isolated data folder + offline agent for every test run (set before the app is imported).
_TMP = tempfile.mkdtemp(prefix="faceapp-test-")
os.environ["APP_DATA_DIR"] = _TMP
os.environ["AGENT_MODE"] = "scripted"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.vision.engine import DetectedFace, FaceObservation, l2_normalize  # noqa: E402


def unit(seed: int, dim: int = 128) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).normal(size=dim))


def near(v: np.ndarray, seed: int, noise: float = 0.15) -> np.ndarray:
    """A vector close to v (same 'person', different photo)."""
    return l2_normalize(v + noise * np.random.default_rng(seed).normal(size=v.shape[0]) / np.sqrt(v.shape[0]) * 4)


def obs(emb: np.ndarray, bbox=(100, 100, 120, 120), yaw: float = 0.0) -> FaceObservation:
    x, y, w, h = bbox
    eye_y = y + h * 0.35
    re, le = (x + w * 0.3, eye_y), (x + w * 0.7, eye_y)
    nose = ((re[0] + le[0]) / 2 + yaw * (le[0] - re[0]), y + h * 0.55)
    lm = np.array([re, le, nose, (x + w * 0.35, y + h * 0.75), (x + w * 0.65, y + h * 0.75)], dtype=np.float32)
    raw = np.concatenate([np.array(bbox, dtype=np.float32), lm.reshape(-1), [0.95]]).astype(np.float32)
    aligned = np.random.default_rng(int(abs(emb[0]) * 1e6)).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    return FaceObservation(DetectedFace(bbox, 0.95, lm, raw), emb, aligned)


class FakeEngine:
    """Stands in for YuNet/SFace in API tests.

    The 'identity' of a test image is encoded in its top-left pixel value, so tests can create
    images of 'the same person' cheaply.
    """

    def __init__(self):
        self.yaw = 0.0

    def _emb(self, image):
        return near(unit(int(image[0, 0, 0])), int(image[0, 0, 1]), noise=0.1)

    def detect(self, image):
        if image[0, 0, 2] == 0:
            return []
        return [obs(self._emb(image), yaw=self.yaw).face]

    def align(self, image, face):
        rng = np.random.default_rng(int(image[0, 0, 1]))
        aligned = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
        aligned[0, 0] = image[0, 0]  # carry the identity marker through alignment
        return aligned

    def embed_aligned(self, aligned):
        return self._emb(aligned)

    def analyze(self, image, min_face_px=0, max_faces=20):
        faces = self.detect(image)
        return [FaceObservation(f, self._emb(image), self.align(image, f)) for f in faces]


@pytest.fixture
def db(tmp_path):
    from app.db import Database

    d = Database(tmp_path / "t.db")
    yield d
    d.close()


@pytest.fixture
def ctx(tmp_path):
    from app.config import Settings
    from app.core import AppContext, MediaStore
    from app.db import Database
    from app.vision.gallery import Gallery

    s = Settings()
    s.data_dir = tmp_path
    s.ensure_dirs()
    c = AppContext(settings=s, db=Database(tmp_path / "ctx.db"), engine=FakeEngine(), gallery=Gallery(), media=MediaStore(tmp_path / "media"))
    yield c
    c.db.close()
