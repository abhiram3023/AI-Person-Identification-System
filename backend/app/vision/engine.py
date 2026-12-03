"""Face engine: detection (YuNet) + alignment + embedding (SFace).

Both models ship with OpenCV's model zoo and run through cv2.dnn, so the same code works on
Windows, macOS (Intel and Apple Silicon) and Linux without opencv-contrib.

Compared with the 2023 LBPH version:
  * LBPH learned a closed set of people and had to be retrained whenever someone was added.
  * SFace maps every face to a 128-d vector. Faces of the same person land close together
    (cosine similarity), so adding a person is just storing their vectors: no retraining,
    and "unknown" is a natural outcome (open-set recognition).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# YuNet returns 15 numbers per face: x, y, w, h, then 5 landmarks (x, y) for
# right eye, left eye, nose tip, right mouth corner, left mouth corner, then the score.
_MAX_DETECT_SIDE = 1280


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]  # x, y, w, h in original image pixels
    score: float
    landmarks: np.ndarray  # (5, 2) float32
    raw: np.ndarray  # (15,) YuNet row in original image coordinates (needed by alignCrop)

    @property
    def size(self) -> int:
        return min(self.bbox[2], self.bbox[3])


@dataclass
class FaceObservation:
    face: DetectedFace
    embedding: np.ndarray  # (128,) float32, L2-normalised
    aligned: np.ndarray  # (112, 112, 3) BGR crop


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceEngine:
    def __init__(self, detector_path: Path, recognizer_path: Path, score_threshold: float = 0.8):
        if not Path(detector_path).is_file() or not Path(recognizer_path).is_file():
            raise FileNotFoundError(
                "Face models are missing. Run `python backend/scripts/download_models.py` first."
            )
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), score_threshold, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        # cv2.dnn networks are not thread-safe; the web server calls us from several threads.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ detection
    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        h, w = image.shape[:2]
        scale = 1.0
        work = image
        if max(h, w) > _MAX_DETECT_SIDE:
            scale = _MAX_DETECT_SIDE / max(h, w)
            work = cv2.resize(image, (int(w * scale), int(h * scale)))
        wh, ww = work.shape[:2]
        with self._lock:
            self._detector.setInputSize((ww, wh))
            _, faces = self._detector.detect(work)
        if faces is None:
            return []
        out: list[DetectedFace] = []
        for row in faces:
            row = row.astype(np.float32).copy()
            row[:14] /= scale
            x, y, fw, fh = (int(round(v)) for v in row[:4])
            x, y = max(0, x), max(0, y)
            fw, fh = min(fw, w - x), min(fh, h - y)
            if fw <= 0 or fh <= 0:
                continue
            out.append(
                DetectedFace(
                    bbox=(x, y, fw, fh),
                    score=float(row[14]),
                    landmarks=row[4:14].reshape(5, 2),
                    raw=row,
                )
            )
        out.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return out

    # ------------------------------------------------------------------ embedding
    def align(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        with self._lock:
            return self._recognizer.alignCrop(image, face.raw)

    def embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        with self._lock:
            feat = self._recognizer.feature(aligned)
        return l2_normalize(feat)

    def analyze(self, image: np.ndarray, min_face_px: int = 0, max_faces: int = 20) -> list[FaceObservation]:
        """Detect every face, then align and embed the ones large enough to recognise."""
        results: list[FaceObservation] = []
        for face in self.detect(image)[:max_faces]:
            if face.size < min_face_px:
                continue
            aligned = self.align(image, face)
            results.append(FaceObservation(face, self.embed_aligned(aligned), aligned))
        return results


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for L2-normalised vectors."""
    return float(np.dot(a, b))
