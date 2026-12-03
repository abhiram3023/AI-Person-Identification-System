"""Claude API access shared by the front-desk agent, scene descriptions and natural-language search.

Everything that uses Claude has an offline fallback, so the app still runs (with simpler
behaviour) on a laptop without an API key.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from ..config import settings

log = logging.getLogger("app.llm")

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def claude_configured() -> bool:
    if settings.agent_mode == "scripted":
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile the SDK picks up automatically.
    return (Path.home() / ".config" / "anthropic").is_dir()


@lru_cache(maxsize=1)
def client():
    import anthropic

    return anthropic.Anthropic(max_retries=2, timeout=60.0)


def request_kwargs(effort: str | None = None) -> dict:
    """Parameters shared by every Claude request in this app.

    * effort: "low" keeps the receptionist snappy; raise CLAUDE_EFFORT for harder reasoning.
    * fallbacks="default": if the model declines a request, the API retries it on a fallback
      model inside the same call instead of failing the visitor's conversation.
    """
    return {
        "model": settings.claude_model,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "output_config": {"effort": effort or settings.claude_effort},
    }
