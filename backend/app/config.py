"""Central configuration. Every value can be overridden with an environment variable
(or a `.env` file in the backend folder), so the same code runs unchanged on Windows,
macOS and Linux."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines) so we don't need an extra dependency."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BACKEND_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


DETECTOR_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
RECOGNIZER_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("APP_DATA_DIR", str(BACKEND_DIR / "data"))))
    models_dir: Path = field(default_factory=lambda: Path(_env("APP_MODELS_DIR", str(BACKEND_DIR / "models"))))

    # --- Face engine -----------------------------------------------------------------
    detector_file: str = "face_detection_yunet_2023mar.onnx"
    recognizer_file: str = "face_recognition_sface_2021dec.onnx"
    detection_score: float = field(default_factory=lambda: _env_float("DETECTION_SCORE", 0.80))
    # Cosine similarity above which two SFace embeddings are treated as the same person.
    # OpenCV publishes 0.363 for LFW; run `scripts/evaluate.py` on your own data to pick yours.
    match_threshold: float = field(default_factory=lambda: _env_float("MATCH_THRESHOLD", 0.40))
    # Unknown faces closer than this are grouped into the same "unknown person" cluster.
    cluster_threshold: float = field(default_factory=lambda: _env_float("CLUSTER_THRESHOLD", 0.45))
    min_face_px: int = field(default_factory=lambda: _env_int("MIN_FACE_PX", 60))

    # --- Enrollment quality gates ----------------------------------------------------------
    min_blur_score: float = field(default_factory=lambda: _env_float("MIN_BLUR_SCORE", 40.0))
    min_brightness: float = 50.0
    max_brightness: float = 210.0

    # --- Video indexing ---------------------------------------------------------------------
    video_sample_fps: float = field(default_factory=lambda: _env_float("VIDEO_SAMPLE_FPS", 5.0))

    # --- Privacy ----------------------------------------------------------------------------
    retention_days: int = field(default_factory=lambda: _env_int("RETENTION_DAYS", 30))
    guest_default_hours: int = field(default_factory=lambda: _env_int("GUEST_DEFAULT_HOURS", 8))

    # --- AI agent -----------------------------------------------------------------------------
    claude_model: str = field(default_factory=lambda: _env("CLAUDE_MODEL", "claude-opus-5-5"))
    claude_effort: str = field(default_factory=lambda: _env("CLAUDE_EFFORT", "low"))
    # Set AGENT_MODE=scripted to force the offline, rule-based receptionist.
    agent_mode: str = field(default_factory=lambda: _env("AGENT_MODE", "auto"))
    # Which LLM runs the receptionist and the search planner:
    #   auto (default): Claude if ANTHROPIC_API_KEY is set, else the first free provider with a key
    #   claude | groq | gemini | openrouter | ollama | none
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "auto").lower())
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))  # overrides the provider default
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", ""))  # any other OpenAI-compatible server

    # --- Notifications ------------------------------------------------------------------------
    # Any Slack/Discord-compatible incoming-webhook URL. Optional.
    notify_webhook_url: str = field(default_factory=lambda: _env("NOTIFY_WEBHOOK_URL", ""))
    public_base_url: str = field(default_factory=lambda: _env("PUBLIC_BASE_URL", "http://localhost:8000"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def detector_path(self) -> Path:
        return self.models_dir / self.detector_file

    @property
    def recognizer_path(self) -> Path:
        return self.models_dir / self.recognizer_file

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.media_dir, self.videos_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
