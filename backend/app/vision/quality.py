"""Face quality assessment and head-pose estimation from YuNet's 5 landmarks.

Used in two places:
  * enrollment: reject blurry / dark / tiny samples and ask for different head poses, so the
    gallery covers the person from several angles instead of 100 near-identical frames;
  * liveness: the head-turn challenge reads the yaw estimate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .engine import DetectedFace

# Landmark indices in YuNet output
R_EYE, L_EYE, NOSE, R_MOUTH, L_MOUTH = range(5)

YAW_TURN = 0.22  # |yaw ratio| above this counts as a deliberate head turn


def estimate_yaw(landmarks: np.ndarray) -> float:
    """Signed yaw proxy in roughly [-0.6, 0.6].

    0 = looking at the camera. The nose tip's horizontal offset from the eye midpoint,
    divided by the distance between the eyes, grows as the head rotates. Positive means
    the nose moved towards image-right.
    """
    eye_mid = (landmarks[R_EYE] + landmarks[L_EYE]) / 2.0
    eye_dist = float(np.linalg.norm(landmarks[L_EYE] - landmarks[R_EYE]))
    if eye_dist < 1e-3:
        return 0.0
    return float((landmarks[NOSE][0] - eye_mid[0]) / eye_dist)


def pose_bucket(yaw: float) -> str:
    """Pose label from the viewer's perspective (what the camera sees)."""
    if yaw > YAW_TURN:
        return "right"
    if yaw < -YAW_TURN:
        return "left"
    return "frontal"


@dataclass
class QualityReport:
    ok: bool
    blur: float
    brightness: float
    face_px: int
    yaw: float
    pose: str
    detection_score: float
    reasons: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Single 0..1 number used to rank samples (sharper, bigger, more frontal = better)."""
        sharp = min(self.blur / 200.0, 1.0)
        size = min(self.face_px / 200.0, 1.0)
        frontal = 1.0 - min(abs(self.yaw) / 0.6, 1.0)
        return round(0.4 * sharp + 0.3 * size + 0.2 * frontal + 0.1 * self.detection_score, 4)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = self.score
        return d


def assess(
    aligned: np.ndarray,
    face: DetectedFace,
    *,
    min_face_px: int,
    min_blur: float,
    min_brightness: float,
    max_brightness: float,
) -> QualityReport:
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    yaw = estimate_yaw(face.landmarks)
    reasons: list[str] = []
    if face.size < min_face_px:
        reasons.append("Move closer to the camera")
    if blur < min_blur:
        reasons.append("Image is blurry - hold still")
    if brightness < min_brightness:
        reasons.append("Too dark - add more light")
    if brightness > max_brightness:
        reasons.append("Too bright - avoid direct light")
    return QualityReport(
        ok=not reasons,
        blur=round(blur, 1),
        brightness=round(brightness, 1),
        face_px=face.size,
        yaw=round(yaw, 3),
        pose=pose_bucket(yaw),
        detection_score=round(face.score, 3),
        reasons=reasons,
    )
