"""Phone access gate (companion.ui.remote): only Tailscale addresses, password login with lockout, and the
desktop-only endpoints (in-game plugin, Groq key, remote settings) unreachable from a remote device."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.ui.remote import MAX_FAILS, RemoteGate, RemoteStore, is_tailnet  # noqa: E402

DESKTOP_TOKEN = "desktop-secret"


class _State:
    token = DESKTOP_TOKEN


def _inner() -> FastAPI:
    """Stand-in for the desktop app with the same guard: host must be 127.0.0.1, token must be the desktop one."""
    app = FastAPI()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        from fastapi.responses import JSONResponse
        if request.headers.get("host", "").split(":")[0] != "127.0.0.1":
            return JSONResponse({"error": "forbidden host"}, status_code=403)
        if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/shot/") \
                and request.headers.get("x-fahdon-token") != DESKTOP_TOKEN:
            return JSONResponse({"error": "bad token"}, status_code=401)
        return await call_next(request)

    @app.get("/")
    def index():
        return {"page": True}

    @app.get("/api/status")
    def status(request: Request):
        return {"remote": request.headers.get("x-fahdon-remote")}

    @app.get("/api/shot/{f}")
    def shot(f: str, t: str = ""):
        return {"ok": t == DESKTOP_TOKEN}

    for path in ("/api/game/ask", "/api/key", "/api/remote/password"):
        app.post(path)(lambda: {"reached": True})
    return app


def _client(store: RemoteStore, ip: str = "100.101.102.103") -> httpx.AsyncClient:
    gate = RemoteGate(_inner(), _State(), store)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gate, client=(ip, 5555)),
                             base_url="http://100.64.0.1:8765")


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    s = RemoteStore(tmp_path / "remote.json")
    s.set_password("correct horse")
    return s


def test_tailnet_ranges():
    assert is_tailnet("100.101.102.103") and is_tailnet("fd7a:115c:a1e0::1")
    assert not is_tailnet("192.168.1.5") and not is_tailnet("8.8.8.8") and not is_tailnet("127.0.0.1")


def test_non_tailscale_addresses_are_refused(store):
    async def go():
        async with _client(store, ip="192.168.1.20") as c:
            assert (await c.get("/")).status_code == 403
            assert (await c.post("/api/login", json={"password": "correct horse"})).status_code == 403
    run(go())


def test_nothing_is_served_until_a_password_is_set(tmp_path):
    async def go():
        async with _client(RemoteStore(tmp_path / "none.json")) as c:
            assert (await c.get("/")).status_code == 403
    run(go())


def test_login_flow_and_token(store):
    async def go():
        async with _client(store) as c:
            assert (await c.get("/")).status_code == 200                       # the page itself (login screen)
            assert (await c.get("/api/status")).status_code == 401
            assert (await c.get("/api/status", headers={"x-fahdon-token": DESKTOP_TOKEN})).status_code == 401
            assert (await c.post("/api/login", json={"password": "wrong"})).status_code == 401
            r = await c.post("/api/login", json={"password": "correct horse"})
            tok = r.json()["token"]
            r = await c.get("/api/status", headers={"x-fahdon-token": tok, "x-fahdon-remote": "spoof"})
            assert r.status_code == 200 and r.json()["remote"] == "1"
            assert (await c.get(f"/api/shot/a.ess?t={tok}")).json()["ok"] is True
            for path in ("/api/game/ask", "/api/key", "/api/remote/password"):
                assert (await c.post(path, headers={"x-fahdon-token": tok})).status_code == 403
    run(go())


def test_lockout_after_wrong_passwords(store):
    async def go():
        async with _client(store) as c:
            for _ in range(MAX_FAILS):
                await c.post("/api/login", json={"password": "nope"})
            r = await c.post("/api/login", json={"password": "correct horse"})
            assert r.status_code == 429                                        # even the right one, for a while
    run(go())


def test_new_password_logs_out_old_devices(store):
    tok = store.new_token()
    assert store.token_ok(tok)
    store.set_password("another password")
    assert not store.token_ok(tok)
    assert store.check_password("another password") and not store.check_password("correct horse")
