"""Local engine: Fahdon's fine-tuned model served by llama-server (app/tools/start_local_model.ps1).

This is the only model that answers as Fahdon; when the server is down, he can't (Session says so).
Same streaming interface as LLMGateway.stream, plus `lora_scale` (0 = plain Qwen3-4B, e.g. for summaries).
"""
from __future__ import annotations

import json
import re
import time
from typing import Iterator

import httpx

from .gateway import LLMError, StreamStats

LOCAL_URL = "http://127.0.0.1:8080"
LOCAL_MODEL_NAME = "local:fahdon"
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LocalEngine:
    def __init__(self, base_url: str = LOCAL_URL, check_every_s: float = 15.0, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.check_every_s = check_every_s
        self.client = httpx.Client(timeout=timeout)
        self._up: bool | None = None
        self._checked = 0.0

    def available(self, force: bool = False) -> bool:
        """llama-server answers /health with 200 once the model is loaded. Cached for a few seconds so every
        question doesn't pay for a check; a failed request also marks it down (see stream)."""
        now = time.monotonic()
        if force or self._up is None or now - self._checked > self.check_every_s:
            try:
                self._up = self.client.get(f"{self.base_url}/health", timeout=0.5).status_code == 200
            except httpx.HTTPError:
                self._up = False
            self._checked = now
        return bool(self._up)

    def stream(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 350,
               stats: StreamStats | None = None, lora_scale: float | None = None,
               extra: dict | None = None) -> Iterator[str]:
        """Yield text deltas. Raises LLMError("...", "LOCAL_DOWN") if the server can't be reached before any text
        was produced."""
        stats = stats or StreamStats()
        stats.attempts.append(LOCAL_MODEL_NAME)
        t0 = time.perf_counter()
        body = {"model": "local", "messages": messages, "stream": True, "temperature": temperature,
                "top_p": 0.9, "max_tokens": max_tokens, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}, **(extra or {})}
        if lora_scale is not None:
            body["lora"] = [{"id": 0, "scale": lora_scale}]
        produced = False
        buf = ""
        try:
            with self.client.stream("POST", f"{self.base_url}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise LLMError(f"local model: HTTP {r.status_code} {r.read()[:200]!r}", "LOCAL_HTTP")
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    usage = chunk.get("usage")
                    if usage:
                        stats.prompt_tokens = usage.get("prompt_tokens")
                        stats.completion_tokens = usage.get("completion_tokens")
                    for c in chunk.get("choices", []):
                        d = c.get("delta", {}).get("content")
                        if not d:
                            continue
                        # thinking is switched off, but never show a <think> block if one slips through
                        buf += d
                        if "<think>" in buf and "</think>" not in buf:
                            continue
                        out = _THINK.sub("", buf)
                        buf = ""
                        if out:
                            if stats.first_token_s is None:
                                stats.first_token_s = time.perf_counter() - t0
                            produced = True
                            yield out
        except httpx.HTTPError as e:
            self._up = False
            if not produced:
                raise LLMError(f"local model unreachable: {e.__class__.__name__}", "LOCAL_DOWN") from e
            raise LLMError(f"local model stopped mid-answer: {e.__class__.__name__}", "LOCAL_HTTP") from e
        stats.model = LOCAL_MODEL_NAME
        stats.total_s = time.perf_counter() - t0

    def choose(self, messages: list[dict], options: list[str], timeout: float = 3.0) -> str | None:
        """One of `options`, picked by plain Qwen (fine-tune off); None if it can't answer in time."""
        body = {"messages": messages, "temperature": 0, "max_tokens": 12, "cache_prompt": True,
                "grammar": "root ::= " + " | ".join(f'"{o}"' for o in options),
                "chat_template_kwargs": {"enable_thinking": False}, "lora": [{"id": 0, "scale": 0.0}]}
        try:
            r = self.client.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=timeout)
            answer = r.json()["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return None
        return answer if answer in options else None

    def complete(self, messages: list[dict], **kw) -> str:
        return "".join(self.stream(messages, **kw)).strip()
