"""Active liveness: a randomised head-turn challenge.

A printed photo or a phone screen cannot turn its head on request, and because the order of
the requested turns is random, a pre-recorded video is unlikely to match it. We also check that
the face stays the same person (embedding similarity) during the whole challenge, so someone
can't pass the challenge and then swap in a photo.

Direction convention: instructions are given from the *visitor's* point of view. When a person
turns to their own left, their nose moves towards the right of an un-mirrored camera image,
which is a positive yaw ratio (see quality.estimate_yaw).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np

from .quality import YAW_TURN

_INSTRUCTIONS = {
    "left": "Please turn your head slowly to your LEFT",
    "right": "Please turn your head slowly to your RIGHT",
    "center": "Now look straight at the camera",
}


def _satisfies(step: str, yaw: float) -> bool:
    if step == "left":
        return yaw > YAW_TURN
    if step == "right":
        return yaw < -YAW_TURN
    return abs(yaw) < YAW_TURN * 0.6


@dataclass
class LivenessChallenge:
    steps: list[str] = field(default_factory=lambda: random.sample(["left", "right"], 2) + ["center"])
    timeout_s: float = 15.0
    min_identity_similarity: float = 0.30
    started_at: float = field(default_factory=time.monotonic)
    index: int = 0
    anchor: np.ndarray | None = None
    status: str = "pending"  # pending | passed | failed
    failure_reason: str = ""

    @property
    def instruction(self) -> str:
        if self.status == "passed":
            return "Thank you!"
        if self.status == "failed":
            return self.failure_reason
        return _INSTRUCTIONS[self.steps[self.index]]

    @property
    def progress(self) -> float:
        return self.index / len(self.steps)

    def update(self, yaw: float, embedding: np.ndarray, now: float | None = None) -> str:
        if self.status != "pending":
            return self.status
        now = time.monotonic() if now is None else now
        if now - self.started_at > self.timeout_s:
            self.status, self.failure_reason = "failed", "Liveness check timed out. Please try again."
            return self.status
        if self.anchor is None:
            self.anchor = embedding
        elif float(np.dot(self.anchor, embedding)) < self.min_identity_similarity:
            self.status, self.failure_reason = "failed", "A different face appeared during the check."
            return self.status
        if _satisfies(self.steps[self.index], yaw):
            self.index += 1
            if self.index >= len(self.steps):
                self.status = "passed"
        return self.status
