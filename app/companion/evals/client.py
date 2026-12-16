"""Minimal streaming chat client for OpenAI-compatible servers (llama-server, Groq), used by the evals."""
from __future__ import annotations

import json
import re
import time

import httpx

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class Client:
    def __init__(self, base_url: str, model: str, api_key: str = "local", extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.extra = extra or {}
        self.http = httpx.Client(timeout=180, headers={"Authorization": f"Bearer {api_key}"})

    @classmethod
    def local(cls, base_url: str = "http://127.0.0.1:8080/v1", model: str = "local") -> "Client":
        """llama-server with --jinja: turn Qwen3's thinking off, as the app does."""
        return cls(base_url, model, extra={"chat_template_kwargs": {"enable_thinking": False}})

    @classmethod
    def groq(cls, model: str) -> "Client":
        from ..llm.gateway import GROQ_URL, get_api_key
        params = {"reasoning_effort": "none"} if model.startswith("qwen/") else \
            {"reasoning_effort": "low"} if model.startswith("openai/") else {}
        return cls(GROQ_URL, model, get_api_key() or "", params)

    def chat(self, messages: list[dict], max_tokens: int = 450, temperature: float = 0.3,
             sampling: dict | None = None) -> tuple[str, float | None, float]:
        """Returns (answer without any <think> block, seconds to first token, total seconds).
        sampling: extra sampler settings for this call (top_p, seed, dry_multiplier...)."""
        body = {"model": self.model, "messages": messages, "stream": True, "temperature": temperature,
                "max_tokens": max_tokens, **self.extra, **(sampling or {})}
        t0 = time.perf_counter()
        first, parts = None, []
        for attempt in range(5):
            with self.http.stream("POST", self.url, json=body) as r:
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("retry-after", 0) or 0) or 10 * (attempt + 1))
                    continue
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    for c in json.loads(line[6:]).get("choices", []):
                        d = c.get("delta", {}).get("content")
                        if d:
                            first = first if first is not None else time.perf_counter() - t0
                            parts.append(d)
            break
        return _THINK.sub("", "".join(parts)).strip(), first, time.perf_counter() - t0
