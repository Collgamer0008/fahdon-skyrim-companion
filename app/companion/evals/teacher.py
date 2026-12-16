"""Parallel teacher calls on the Groq free tier, returning parsed JSON.

Free-tier limits are per model (about 8k tokens/minute and 1k requests/day each), so running one worker per model
multiplies throughput. Each worker paces itself to stay under its model's tokens/minute; on a rate limit the gateway
falls back to the other models.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

from ..llm.gateway import LLMError, LLMGateway, StreamStats

TPM_BUDGET = 7000           # stay a little under the 8k tokens/minute limit
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str):
    """The first JSON object/array in a model reply (tolerates think blocks, code fences and chatter)."""
    text = _THINK.sub("", text)
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return None
    start = min(starts)
    closer = "}" if text[start] == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


class TeacherPool:
    def __init__(self, models: list[str], temperature: float = 0.4, max_tokens: int = 900):
        self.models = models
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.failures: Counter = Counter()      # why attempts failed, e.g. RATE_LIMIT, HTTP, empty, bad_json
        self._flock = threading.Lock()

    def _fail(self, reason: str) -> None:
        with self._flock:
            self.failures[reason] += 1

    def ask(self, gw: LLMGateway, prompt: str) -> tuple[object | None, str | None]:
        for attempt in range(3):
            st = StreamStats()
            t0 = time.time()
            try:
                out = "".join(gw.stream([{"role": "user", "content": prompt}], temperature=self.temperature,
                                        max_tokens=self.max_tokens, stats=st))
            except LLMError as e:
                if e.code in ("NO_KEY", "BAD_KEY"):
                    raise
                self._fail(f"{e.code}: {str(e)[:80]}")
                if e.code == "DAILY_LIMIT":         # every model in this worker's list is out for the day
                    return None, None
                time.sleep(20 * (attempt + 1))
                continue
            used = (st.prompt_tokens or len(prompt) // 4) + (st.completion_tokens or len(out) // 4)
            wait = used / TPM_BUDGET * 60 - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            data = parse_json(out)
            if data is not None:
                return data, st.model
            self._fail("empty reply" if not out.strip() else "bad_json")
        return None, None

    def map(self, items: Iterable[tuple[str, str]], on_result: Callable[[str, object | None, str | None], None],
            workers: int | None = None) -> None:
        """items: (key, prompt). on_result(key, parsed_json_or_None, model) is called under a lock."""
        q: queue.Queue = queue.Queue()
        for it in items:
            q.put(it)
        lock = threading.Lock()
        n = workers or len(self.models)

        def worker(i: int) -> None:
            k = i % len(self.models)
            gw = LLMGateway(models=self.models[k:] + self.models[:k])
            while True:
                try:
                    key, prompt = q.get_nowait()
                except queue.Empty:
                    return
                data, model = self.ask(gw, prompt)
                with lock:
                    on_result(key, data, model)

        with ThreadPoolExecutor(n) as ex:
            list(ex.map(worker, range(n)))
