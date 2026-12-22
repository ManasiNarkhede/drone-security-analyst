"""Gemini access: model fallback and a daily call cap, shared by perception and the analyst."""

import logging
import os
import threading
from collections.abc import Callable
from datetime import date

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
log = logging.getLogger(__name__)

# Tried in order. On the free tier each model is often busy and has its own small daily quota
# (20 requests for gemini-4-hydrogen in December 2026), so the next one takes over.
MODELS = os.getenv(
    "GEMINI_MODELS", "gemini-helium,gemini-4-hydrogen,gemini-3.5-flash-lite").split(",")
DAILY_CALL_LIMIT = int(os.getenv("DAILY_LLM_CALLS", "300"))

_lock = threading.Lock()
_day, _calls = date.today(), 0
_client: genai.Client | None = None


class LLMUnavailable(Exception):
    """No key, cap reached, or no model gave a usable reply. Callers use the offline fallback."""


def enabled() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))


def client() -> genai.Client:
    global _client
    if not enabled():
        raise LLMUnavailable("no API key configured")
    if _client is None:
        _client = genai.Client(
            api_key=os.environ["GOOGLE_API_KEY"],
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)))
    return _client


def _count_call() -> None:
    global _day, _calls
    with _lock:
        if _day != date.today():
            _day, _calls = date.today(), 0
        if _calls >= DAILY_CALL_LIMIT:
            raise LLMUnavailable("daily model call limit reached")
        _calls += 1


def generate(prompt: str | list, system: str, *, history: list[dict] | None = None,
             tools: list[Callable] | None = None, schema: type | None = None,
             thinking: str = "LOW", timeout_s: int = 45,
             models: list[str] | None = None) -> types.GenerateContentResponse:
    """Ask each model in turn, by default MODELS, until one gives a complete reply."""
    gemini = client()
    config = types.GenerateContentConfig(
        system_instruction=system, tools=tools, response_schema=schema,
        http_options=types.HttpOptions(timeout=timeout_s * 1000),
        response_mime_type="application/json" if schema else None,
        thinking_config=types.ThinkingConfig(thinking_level=thinking),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=6) if tools else None)
    past = [types.Content(role="user" if m["role"] == "user" else "model",
                          parts=[types.Part(text=m["content"])]) for m in history or []]
    problem = "no model configured"
    for model in models or MODELS:
        _count_call()
        try:
            reply = gemini.chats.create(
                model=model, config=config, history=past).send_message(prompt)
        except (errors.APIError, httpx.HTTPError) as e:
            problem = f"{model}: {e}"
        else:
            reason = reply.candidates[0].finish_reason if reply.candidates else None
            if reason == types.FinishReason.STOP and reply.text:
                return reply
            problem = f"{model}: stopped with {reason}"
        log.warning("Model call failed (%s)", problem)
    raise LLMUnavailable(problem)
