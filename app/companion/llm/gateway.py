"""Groq client (OpenAI-compatible): streaming chat with retries and model fallback, and speech-to-text.

Groq never answers as Fahdon. The app uses it for voice transcription and memory notes; the evals use it as a judge."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Iterator

import httpx

GROQ_URL = "https://api.groq.com/openai/v1"
# Free tier: ~8k tokens/minute *per model*, so fallbacks also add capacity, not just redundancy.
DEFAULT_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
TRANSCRIBE_MODEL = "whisper-large-v3-turbo"     # Groq speech-to-text, for voice mode
KEYRING_SERVICE = "LLMCompanion"
KEYRING_USER = "groq_api_key"

MAX_RETRIES = 2
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(Exception):
    def __init__(self, message: str, code: str = "ERROR"):
        super().__init__(message)
        self.code = code


@dataclass
class StreamStats:
    model: str = ""
    first_token_s: float | None = None
    total_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    attempts: list[str] = field(default_factory=list)


def get_api_key() -> str | None:
    try:
        import keyring
        return keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
    except Exception:          # keyring backend missing or locked
        return None


def _model_params(model: str) -> dict:
    """Turn off / minimise reasoning so answers start fast."""
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low"}
    if model.startswith("qwen/"):
        return {"reasoning_effort": "none"}
    return {}


class LLMGateway:
    def __init__(self, api_key: str | None = None, models: list[str] | None = None, base_url: str = GROQ_URL,
                 timeout: float = 60.0):
        self.api_key = api_key or get_api_key()
        if not self.api_key:
            raise LLMError("No Groq API key configured", "NO_KEY")
        self.models = models or list(DEFAULT_MODELS)
        self.base_url = base_url
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {self.api_key}"})

    def warm(self) -> None:
        """Open the TLS connection early so the first question doesn't pay for it."""
        try:
            self.client.get(f"{self.base_url}/models")
        except httpx.HTTPError:
            pass

    def transcribe(self, wav: bytes, hint: str = "", model: str = TRANSCRIBE_MODEL) -> str:
        """Speech to text (Groq Whisper). `hint` lists names likely to be spoken (Skyrim places, people) so they're
        spelled right; Whisper uses it as context, not as text to output."""
        files = {"file": ("question.wav", wav, "audio/wav")}
        data = {"model": model, "response_format": "json", "temperature": "0"}
        if hint:
            data["prompt"] = hint[:800]
        try:
            r = self.client.post(f"{self.base_url}/audio/transcriptions", files=files, data=data, timeout=30)
        except httpx.HTTPError as e:
            raise LLMError(f"transcription: {e.__class__.__name__}", "NETWORK") from e
        if r.status_code == 429:
            raise LLMError("Groq is busy (speech-to-text limit)", "RATE_LIMIT")
        if r.status_code == 401:
            raise LLMError("Groq rejected the API key", "BAD_KEY")
        if r.status_code != 200:
            raise LLMError(f"transcription: HTTP {r.status_code} {r.text[:200]}", "HTTP")
        return (r.json().get("text") or "").strip()

    def stream(self, messages: list[dict], temperature: float = 0.3, max_tokens: int = 700,
               stats: StreamStats | None = None) -> Iterator[str]:
        """Yield text deltas. Falls back through `self.models` on rate limits / server errors."""
        stats = stats or StreamStats()
        t0 = time.perf_counter()
        last_error: LLMError | None = None
        for model in self.models:
            for attempt in range(MAX_RETRIES + 1):
                stats.attempts.append(model)
                body = {"model": model, "messages": messages, "stream": True, "temperature": temperature,
                        "max_completion_tokens": max_tokens, **_model_params(model)}
                try:
                    produced = False
                    with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
                        if r.status_code in RETRY_STATUS:
                            wait = float(r.headers.get("retry-after", 0) or 0) or (1.5 ** attempt + random.random())
                            last_error = LLMError(f"{model}: HTTP {r.status_code}", "RATE_LIMIT"
                                                  if r.status_code == 429 else "SERVER")
                            if r.status_code == 429 and b"per day" in r.read():
                                # daily quota (free tier: tokens/requests per day): retrying soon can't help
                                last_error = LLMError(f"{model}: daily limit reached", "DAILY_LIMIT")
                                break                   # next model
                            if attempt < MAX_RETRIES and wait <= 8:
                                time.sleep(wait)
                                continue
                            break                       # next model
                        if r.status_code == 401:
                            raise LLMError("Groq rejected the API key", "BAD_KEY")
                        if r.status_code != 200:
                            last_error = LLMError(f"{model}: HTTP {r.status_code} {r.read()[:200]!r}", "HTTP")
                            break
                        for line in r.iter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            chunk = json.loads(line[6:])
                            usage = chunk.get("x_groq", {}).get("usage") or chunk.get("usage")
                            if usage:
                                stats.prompt_tokens = usage.get("prompt_tokens")
                                stats.completion_tokens = usage.get("completion_tokens")
                            for c in chunk.get("choices", []):
                                d = c.get("delta", {}).get("content")
                                if d:
                                    if stats.first_token_s is None:
                                        stats.first_token_s = time.perf_counter() - t0
                                    produced = True
                                    yield d
                    stats.model = model
                    stats.total_s = time.perf_counter() - t0
                    if produced:
                        return
                    last_error = LLMError(f"{model}: empty response", "EMPTY")
                    break
                except httpx.HTTPError as e:
                    last_error = LLMError(f"{model}: {e.__class__.__name__}", "NETWORK")
                    if attempt < MAX_RETRIES:
                        time.sleep(1.0 + random.random())
                        continue
                    break
        raise last_error or LLMError("all models failed")
