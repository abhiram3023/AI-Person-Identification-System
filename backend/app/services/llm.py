"""LLM access shared by the front-desk agent, scene descriptions and natural-language search.

Providers:
  * claude      - Anthropic Claude (paid). Powers everything, including video scene descriptions.
  * groq        - free tier at console.groq.com (GROQ_API_KEY). Receptionist + search.
  * gemini      - free tier at aistudio.google.com (GEMINI_API_KEY). Receptionist + search.
  * openrouter  - free models at openrouter.ai (OPENROUTER_API_KEY). Receptionist + search.
  * ollama      - runs a model on this laptop, no key, no internet (ollama.com).
The free providers all speak the OpenAI-compatible chat API, so one client covers them.

With no provider configured everything falls back to offline mode (scripted receptionist,
keyword search), so the app always runs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..config import settings

log = logging.getLogger("app.llm")

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class CompatPreset:
    base_url: str
    key_env: str | None
    model: str
    label: str


COMPAT_PRESETS = {
    # Tool calling + JSON mode on Groq. Groq retires models (llama-3.3-70b-versatile went in 2026):
    # if replies fail with "model not found", list current ones with client.models.list().
    "groq": CompatPreset("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b", "Groq"),
    "gemini": CompatPreset("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash", "Gemini"),
    "openrouter": CompatPreset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free", "OpenRouter"),
    "ollama": CompatPreset("http://localhost:11434/v1", None, "llama3.1", "Ollama (local)"),
}


def _claude_available() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()  # `ant auth login` profile


def provider() -> str | None:
    """The active provider name, or None for offline mode."""
    if settings.agent_mode == "scripted" or settings.llm_provider == "none":
        return None
    choice = settings.llm_provider
    if choice == "claude":
        return "claude" if _claude_available() else None
    if choice in COMPAT_PRESETS:
        preset = COMPAT_PRESETS[choice]
        return choice if preset.key_env is None or os.environ.get(preset.key_env) else None
    # auto
    if _claude_available():
        return "claude"
    for name, preset in COMPAT_PRESETS.items():
        if preset.key_env and os.environ.get(preset.key_env):
            return name
    return None


def claude_configured() -> bool:
    return provider() == "claude"


def compat_configured() -> bool:
    return provider() in COMPAT_PRESETS


def model_name() -> str | None:
    p = provider()
    if p == "claude":
        return settings.claude_model
    if p in COMPAT_PRESETS:
        return settings.llm_model or COMPAT_PRESETS[p].model
    return None


def describe() -> dict:
    p = provider()
    label = "Claude" if p == "claude" else COMPAT_PRESETS[p].label if p in COMPAT_PRESETS else None
    return {"provider": p, "label": label, "model": model_name()}


# ------------------------------------------------------------------------------------- Claude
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


# ------------------------------------------------------------------------- OpenAI-compatible
@lru_cache(maxsize=4)
def _compat_client(name: str):
    from openai import OpenAI

    preset = COMPAT_PRESETS[name]
    key = os.environ.get(preset.key_env, "") if preset.key_env else "ollama"
    # Free tiers rate-limit per minute; the client waits out a 429 (retry-after) up to 3 times.
    return OpenAI(api_key=key, base_url=settings.llm_base_url or preset.base_url, max_retries=3, timeout=60.0)


def compat_extra_body() -> dict | None:
    """Provider-specific options for the chat call.

    Reasoning models on Groq can otherwise mix their private reasoning into the reply text,
    which the kiosk would read aloud. Hide it, and keep reasoning short for fast replies.
    """
    if provider() != "groq":
        return None
    model = (model_name() or "").lower()
    if model.startswith("openai/gpt-oss"):
        return {"include_reasoning": False, "reasoning_effort": "low"}
    if model.startswith("qwen/"):
        return {"reasoning_format": "hidden"}
    return None


def compat_client():
    p = provider()
    if p not in COMPAT_PRESETS:
        raise RuntimeError("No OpenAI-compatible provider is configured")
    return _compat_client(p)
