"""Claude as the dataset teacher (official `anthropic` SDK), with a hard spending cap.

Features, and why:
  - structured outputs (output_config.format = JSON schema): the reply is guaranteed to parse, so nothing is
    wasted on broken JSON
  - prompt caching on the system prompt: the long, identical instructions are billed at ~0.1x after the first call
  - a disk cache keyed by the full request: re-running the builder never pays twice for the same request
  - a cost meter that refuses a call if it could push spending past the cap (BudgetExceeded)
  - two modes: "direct" (immediate, full price; for pilots) and "batch" (Message Batches API, 50% off, results
    within 24 h; for the full run)

The API key comes from ANTHROPIC_API_KEY or LLM-Companion/.env and is never printed or written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "claude-haiku-5-5"
# $ per million tokens: (input, output) for prompts up to 100K tokens. Cache writes cost 1.25x input,
# cache reads 0.1x input; the Batch API halves everything.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}


class BudgetExceeded(RuntimeError):
    pass


def _api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("no ANTHROPIC_API_KEY in the environment or LLM-Companion/.env")


class ClaudeTeacher:
    def __init__(self, cache_path: Path, budget_usd: float, model: str = DEFAULT_MODEL, workers: int = 8,
                 spent_path: Path | None = None):
        self.model = model
        self.price_in, self.price_out = PRICES[model]
        self.client = anthropic.Anthropic(api_key=_api_key(), max_retries=4)
        self.budget = budget_usd
        self.workers = workers
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        # spending is remembered across runs, so the cap covers the whole dataset, not just one run
        self.spent_path = spent_path or cache_path.with_name("spent.json")
        self.spent = json.loads(self.spent_path.read_text())["usd"] if self.spent_path.exists() else 0.0
        self.calls = self.cached_hits = self.failures = 0
        self.tokens = {"in": 0, "cache_write": 0, "cache_read": 0, "out": 0}
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row

    # ------------------------------------------------------------------ helpers
    def _params(self, system: str, prompt: str, schema: dict, effort: str, max_tokens: int) -> dict:
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            # the instructions are identical across many requests: cache them
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        }

    @staticmethod
    def key(params: dict) -> str:
        return hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[:32]

    def _cost(self, usage, batch: bool) -> float:
        c = (usage.input_tokens * self.price_in
             + (usage.cache_creation_input_tokens or 0) * self.price_in * 1.25
             + (usage.cache_read_input_tokens or 0) * self.price_in * 0.1
             + usage.output_tokens * self.price_out) / 1e6
        return c * (0.5 if batch else 1.0)

    def _record(self, key: str, data, usage, batch: bool, stop: str) -> None:
        cost = self._cost(usage, batch)
        with self._lock:
            self.spent += cost
            self.calls += 1
            self.tokens["in"] += usage.input_tokens
            self.tokens["cache_write"] += usage.cache_creation_input_tokens or 0
            self.tokens["cache_read"] += usage.cache_read_input_tokens or 0
            self.tokens["out"] += usage.output_tokens
            row = {"key": key, "data": data, "stop": stop, "cost": round(cost, 6)}
            self._cache[key] = row
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.spent_path.write_text(json.dumps({"usd": round(self.spent, 6)}))

    def _guard(self, max_tokens: int, n: int = 1, batch: bool = False) -> None:
        # worst case for the next n calls: every token they could emit, at output price
        worst = n * max_tokens * self.price_out / 1e6 * (0.5 if batch else 1.0)
        if self.spent + worst > self.budget:
            raise BudgetExceeded(f"spent ${self.spent:.4f}; the next {n} call(s) could reach the "
                                 f"${self.budget:.2f} cap")

    @staticmethod
    def _parse(msg) -> tuple[object | None, str]:
        if msg.stop_reason == "refusal":
            return None, "refusal"
        if msg.stop_reason == "max_tokens":
            return None, "max_tokens"
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            return json.loads(text), msg.stop_reason
        except json.JSONDecodeError:
            return None, "bad_json"

    # ------------------------------------------------------------------ direct mode
    def ask(self, system: str, prompt: str, schema: dict, effort: str = "medium", max_tokens: int = 8000):
        params = self._params(system, prompt, schema, effort, max_tokens)
        k = self.key(params)
        if k in self._cache:
            with self._lock:
                self.cached_hits += 1
            return self._cache[k]["data"]
        with self._lock:
            self._guard(max_tokens)
        try:
            msg = self.client.messages.create(**params)
        except anthropic.APIStatusError as e:
            with self._lock:
                self.failures += 1
            print(f"   teacher error {e.status_code} (request {getattr(e, 'request_id', '?')}): {e.message[:120]}")
            return None
        data, stop = self._parse(msg)
        self._record(k, data, msg.usage, batch=False, stop=stop)
        return data

    def map(self, jobs: list[tuple], on_result: Callable[[str, object | None], None]) -> None:
        """jobs: (job_id, system, prompt, schema, effort, max_tokens). on_result(job_id, data) runs under a lock."""
        lock = threading.Lock()

        def run(job):
            jid, system, prompt, schema, effort, max_tokens = job
            data = self.ask(system, prompt, schema, effort, max_tokens)
            with lock:
                on_result(jid, data)

        with ThreadPoolExecutor(self.workers) as ex:
            for fut in [ex.submit(run, j) for j in jobs]:
                fut.result()          # re-raises BudgetExceeded and bugs instead of hiding them

    # ------------------------------------------------------------------ batch mode
    def run_batch(self, jobs: list[tuple], on_result: Callable[[str, object | None], None],
                  poll_s: int = 30, state_path: Path | None = None) -> None:
        """Same jobs as map(), sent as one Message Batch (50% off). Already-cached requests are not resent.
        The batch id is saved to state_path, so an interrupted run resumes waiting instead of paying again."""
        todo, by_id = [], {}
        for jid, system, prompt, schema, effort, max_tokens in jobs:
            params = self._params(system, prompt, schema, effort, max_tokens)
            k = self.key(params)
            if k in self._cache:
                self.cached_hits += 1
                on_result(jid, self._cache[k]["data"])
                continue
            if k in by_id:                    # identical request: send once, give every job the result
                by_id[k].append(jid)
                continue
            by_id[k] = [jid]
            todo.append(Request(custom_id=k, params=MessageCreateParamsNonStreaming(**params)))
        if not todo:
            return
        state = json.loads(state_path.read_text()) if state_path and state_path.exists() else {}
        batch_id = state.get("batch_id")
        if not batch_id:
            self._guard(max(j[5] for j in jobs), n=len(todo), batch=True)
            batch_id = self.client.messages.batches.create(requests=todo).id
            if state_path:
                state_path.write_text(json.dumps({"batch_id": batch_id}))
            print(f"   batch {batch_id}: {len(todo)} requests submitted")
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                break
            rc = b.request_counts
            print(f"   batch {b.processing_status}: {rc.succeeded} done, {rc.processing} processing", flush=True)
            time.sleep(poll_s)
        for r in self.client.messages.batches.results(batch_id):
            jids = by_id.get(r.custom_id, [])
            if r.result.type == "succeeded":
                data, stop = self._parse(r.result.message)
                self._record(r.custom_id, data, r.result.message.usage, batch=True, stop=stop)
            else:
                self.failures += 1
                data = None
            for jid in jids:
                on_result(jid, data)
        if state_path and state_path.exists():
            state_path.unlink()

    def report(self) -> str:
        t = self.tokens
        return (f"{self.calls} calls ({self.cached_hits} from cache, {self.failures} failed); tokens in "
                f"{t['in']:,} + cache write {t['cache_write']:,} + cache read {t['cache_read']:,}, out "
                f"{t['out']:,}; total spent ${self.spent:.4f} of ${self.budget:.2f}")
