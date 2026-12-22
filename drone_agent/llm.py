"""Claude client settings and a daily call cap, shared by perception and the analyst."""

import os
import threading
from datetime import date

import anthropic

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
DAILY_CALL_LIMIT = int(os.getenv("DAILY_LLM_CALLS", "300"))

# If the model declines a request, the API retries it on a fallback model.
COMMON = {
    "model": MODEL,
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}

_lock = threading.Lock()
_day, _calls = date.today(), 0
_client: anthropic.Anthropic | None = None


class LLMUnavailable(Exception):
    """No key, cap reached, or the call produced nothing usable. Callers use the fallback."""


def enabled() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def client() -> anthropic.Anthropic:
    """Return the client, counting one use against today's cap."""
    global _client, _day, _calls
    if not enabled():
        raise LLMUnavailable("no API key configured")
    with _lock:
        if _day != date.today():
            _day, _calls = date.today(), 0
        if _calls >= DAILY_CALL_LIMIT:
            raise LLMUnavailable("daily model call limit reached")
        _calls += 1
        if _client is None:
            _client = anthropic.Anthropic(timeout=60.0)
        return _client
