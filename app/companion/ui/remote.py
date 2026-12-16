"""Phone / other-laptop access to the Fahdon app over Tailscale (a private network between your own devices).

Security model:
  - The remote server listens ONLY on this PC's Tailscale address (100.x.y.z), never on Wi-Fi/LAN/internet, and
    also refuses any client whose address isn't a Tailscale one. Tailscale encrypts the traffic (WireGuard).
  - A password you choose in the desktop app (stored only as a salted PBKDF2 hash). Logging in gives the device a
    random token (only its hash is stored), valid 30 days. 5 wrong passwords from an address lock it for 10 minutes.
  - Remote devices can chat, recap, read the journal and memory. They can NOT reach the in-game plugin endpoints,
    change the Groq key, or change remote-access settings: those stay desktop-only.
The gate wraps the same FastAPI app the desktop window uses; after checking the device token it hands the request
on with the desktop token, so the app itself needs no second auth path.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

PORT = 8765
TOKEN_DAYS = 30
MAX_FAILS, LOCK_S = 5, 600
_TAILNET = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48")]
BLOCKED = ("/api/game/", "/api/key", "/api/remote/")         # desktop-only


def config_path() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion" / "remote.json"


def is_tailnet(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    return any(a in n for n in _TAILNET)


def tailscale_ip() -> str | None:
    """This PC's Tailscale IPv4 address, or None if Tailscale isn't installed/connected."""
    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    if Path(exe).exists():
        try:
            out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=5,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.split()
            for ip in out:
                if is_tailnet(ip):
                    return ip
        except (OSError, subprocess.SubprocessError):
            pass
    try:                                       # fallback: any local address in Tailscale's range
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addr = str(info[4][0])
            if is_tailnet(addr):
                return addr
    except OSError:
        pass
    return None


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class RemoteStore:
    """remote.json: {"salt", "hash", "tokens": {sha256(token): expiry}}"""

    def __init__(self, path: Path | None = None):
        self.path = path or config_path()
        self.lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def enabled(self) -> bool:
        return bool(self.data.get("hash"))

    def set_password(self, password: str) -> None:
        salt = secrets.token_bytes(16)
        with self.lock:
            self.data = {"salt": salt.hex(), "hash": _hash(password, salt), "tokens": {}}   # logs out every device
            self._save()

    def disable(self) -> None:
        with self.lock:
            self.data = {}
            try:
                self.path.unlink()
            except OSError:
                pass

    def check_password(self, password: str) -> bool:
        if not self.enabled:
            return False
        return hmac.compare_digest(_hash(password, bytes.fromhex(self.data["salt"])), self.data["hash"])

    def new_token(self) -> str:
        tok = secrets.token_urlsafe(32)
        with self.lock:
            now = time.time()
            toks = {k: v for k, v in self.data.get("tokens", {}).items() if v > now}
            toks[_sha(tok)] = now + TOKEN_DAYS * 86400
            self.data["tokens"] = toks
            self._save()
        return tok

    def token_ok(self, tok: str) -> bool:
        return bool(tok) and self.data.get("tokens", {}).get(_sha(tok), 0) > time.time()


async def _send_json(send, status: int, obj: dict) -> None:
    body = json.dumps(obj).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]})
    await send({"type": "http.response.body", "body": body})


class RemoteGate:
    """ASGI wrapper in front of the desktop app, for requests arriving over Tailscale."""

    def __init__(self, app, state, store: RemoteStore):
        self.app, self.state, self.store = app, state, store
        self.fails: dict[str, list[float]] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return
        ip = (scope.get("client") or ("", 0))[0]
        if not is_tailnet(ip) or not self.store.enabled:
            return await _send_json(send, 403, {"error": "forbidden"})
        path = scope["path"]
        if path == "/api/login":
            return await self._login(ip, receive, send)
        if any(path.startswith(b) for b in BLOCKED):
            return await _send_json(send, 403, {"error": "desktop only"})
        headers = [(k, v) for k, v in scope["headers"]
                   if k not in (b"host", b"x-fahdon-token", b"x-fahdon-remote")]
        sent = dict(scope["headers"]).get(b"x-fahdon-token", b"").decode()
        query = scope.get("query_string", b"")
        if path.startswith("/api/shot/"):          # <img> can't send headers: token in ?t=
            from urllib.parse import parse_qs, urlencode
            q = parse_qs(query.decode())
            sent = (q.get("t") or [""])[0]
            q["t"] = [self.state.token]
            query = urlencode(q, doseq=True).encode()
        if path.startswith("/api/"):
            if not self.store.token_ok(sent):
                return await _send_json(send, 401, {"error": "login needed"})
            headers.append((b"x-fahdon-token", self.state.token.encode()))
        headers += [(b"host", b"127.0.0.1"), (b"x-fahdon-remote", b"1")]
        await self.app(dict(scope, headers=headers, query_string=query), receive, send)

    async def _login(self, ip, receive, send):
        now = time.time()
        recent = [t for t in self.fails.get(ip, []) if now - t < LOCK_S]
        self.fails[ip] = recent
        if len(recent) >= MAX_FAILS:
            return await _send_json(send, 429, {"error": "Too many wrong passwords. Try again in 10 minutes."})
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body") or len(body) > 4096:
                break
        try:
            pw = str(json.loads(body or b"{}").get("password", ""))
        except (json.JSONDecodeError, AttributeError):
            pw = ""
        if not self.store.check_password(pw):
            self.fails[ip].append(now)
            return await _send_json(send, 401, {"error": "Wrong password."})
        self.fails.pop(ip, None)
        return await _send_json(send, 200, {"token": self.store.new_token()})


class RemoteServer:
    """Starts/stops the Tailscale-only listener next to the desktop one."""

    def __init__(self, app, state):
        self.app, self.state = app, state
        self.store = RemoteStore()
        self.server = None
        self.ip: str | None = None
        self.error = ""

    def status(self) -> dict:
        ip = self.ip or tailscale_ip()
        return {"enabled": self.store.enabled, "running": self.server is not None and self.server.started,
                "tailscale_ip": ip, "url": f"http://{ip}:{PORT}/" if ip else None, "error": self.error}

    def start(self) -> None:
        if self.server is not None or not self.store.enabled:
            return
        import uvicorn
        self.ip = tailscale_ip()
        if not self.ip:
            self.error = "Tailscale isn't connected on this PC."
            return
        cfg = uvicorn.Config(RemoteGate(self.app, self.state, self.store), host=self.ip, port=PORT,
                             log_level="warning", lifespan="off")
        self.server = uvicorn.Server(cfg)
        threading.Thread(target=self._run, daemon=True).start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)

    def _run(self) -> None:
        server = self.server
        if server is None:
            return
        try:
            server.run()
        except (OSError, SystemExit) as e:
            self.error = f"Couldn't listen on {self.ip}:{PORT}: {e}"
        if not (self.server and self.server.started):
            self.server = None

    def stop(self) -> None:
        if self.server is not None:
            self.server.should_exit = True
            self.server = None
