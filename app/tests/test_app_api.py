"""End-to-end test of the app API the way the window uses it: load on a background thread, then ask
every kind of question from request threads. Needs the game, saves and the local model (app/tools/start_local_model.ps1). No Groq calls."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("USE_TF", "0")
# never touch the player's real memory of talks with Fahdon
import tempfile  # noqa: E402
os.environ["FAHDON_MEMORY_DIR"] = tempfile.mkdtemp(prefix="fahdon-memory-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.llm.local import LOCAL_MODEL_NAME, LocalEngine  # noqa: E402
from companion.ui.server import AppState, create_app  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data").is_dir()
                                or not LocalEngine().available(), reason="needs the game and the local model running")

# One question per evidence path: lore search (SQLite FTS + vectors), NPC, quest, history, stats, chit-chat.
QUESTIONS = [
    "Tell me a cool fact about Elder Scrolls lore",
    "Who is Delphine?",
    "What happened in Diplomatic Immunity so far?",
    "What did I do last session?",
    "How many dragon souls have I collected?",
    "hello friend",
]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    state = AppState()
    c = TestClient(create_app(state), base_url="http://127.0.0.1")
    c.headers["X-Fahdon-Token"] = state.token
    assert c.post("/api/load", json={}).status_code == 200
    deadline = time.time() + 180
    while time.time() < deadline:
        st = c.get("/api/status").json()
        if not st["loading"]["active"]:
            break
        time.sleep(0.3)
    assert st["loading"]["error"] is None, st["loading"]["error"]
    assert st["session"]["name"] == "Zjokovik"
    return c


def ask(client, path: str, body: dict) -> tuple[str, dict]:
    text, last = "", {}
    with client.stream("POST", path, json=body) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line:
                msg = json.loads(line)
                if "delta" in msg:
                    text += msg["delta"]
                else:
                    last = msg
    return text, last


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_question_kind_answers_without_error(client, question):
    text, last = ask(client, "/api/ask", {"question": question})
    assert "error" not in last, last
    assert last["fast"] or last["model"] == LOCAL_MODEL_NAME          # only the local model speaks as Fahdon
    assert last.get("done") and text.strip()


def test_journal_and_recap(client):
    assert len(client.get("/api/journal").json()["sessions"]) >= 10
    text, last = ask(client, "/api/recap", {"new": False})
    assert "error" not in last and text.strip()


def test_without_the_local_model_he_says_so(client, monkeypatch):
    monkeypatch.setattr(LocalEngine, "available", lambda self, force=False: False)
    text, last = ask(client, "/api/ask", {"question": "Who is Delphine?"})
    assert not text and last["error"] == "NO_ENGINE" and "local model" in last["message"]      # no cloud stand-in


def test_security(client):
    from fastapi.testclient import TestClient
    assert client.get("/api/status", headers={"X-Fahdon-Token": "wrong"}).status_code == 401
    evil = TestClient(client.app, base_url="http://evil.example.com")
    assert evil.get("/api/status").status_code == 403
