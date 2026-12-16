"""Fahdon — start the app.

Usage:
    python fahdon.py            open the Fahdon window
    python fahdon.py --browser  open in your default web browser instead
    python fahdon.py --serve    only run the local server and print its URL (for testing)
"""
from __future__ import annotations

import atexit
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, str(Path(__file__).resolve().parent))

LOG_PATH = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion" / "fahdon.log"

# Started without a console (pythonw / Fahdon.bat): stdout and stderr are None, which breaks logging
# in uvicorn and the ML libraries. Send everything to a log file instead.
if sys.stdout is None or sys.stderr is None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _log = open(LOG_PATH, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log


def show_error(message: str) -> None:
    """A visible error even without a console."""
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Fahdon couldn't start", 0x10)
    except (AttributeError, OSError):
        print(message, file=sys.stderr)

import uvicorn  # noqa: E402

from companion.ui.server import AppState, create_app  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(state: AppState) -> tuple[str, uvicorn.Server]:
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(state), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    publish_ipc(state, port)
    if state.remote is not None:
        state.remote.start()            # phone access over Tailscale, if a password was set
    return f"http://127.0.0.1:{port}/?t={state.token}", server


def publish_ipc(state: AppState, port: int) -> None:
    """Tell the in-game plugin where to find us. Written under Documents (the game process can't see
    files Store-Python writes to AppData) and removed again when the app exits."""
    if state.env is None:
        return
    path = state.env.my_games_dir / "SKSE" / "Fahdon" / "ipc.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"port": port, "token": state.token, "pid": os.getpid()}), encoding="utf-8")

    def cleanup() -> None:
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
                path.unlink()
        except (OSError, ValueError):
            pass
    atexit.register(cleanup)


class JsApi:
    """Functions the page may call through window.pywebview.api."""

    def open_url(self, url: str) -> None:
        if url.startswith("https://"):
            webbrowser.open(url)


def main(argv: list[str]) -> None:
    state = AppState()
    url, server = start_server(state)
    if "--serve" in argv:
        print(url, flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return
    if "--browser" in argv:
        webbrowser.open(url)
        print("Fahdon is running in your browser. Close this window to stop it.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return
    import webview
    webview.create_window("Fahdon", url, width=1280, height=820, min_size=(960, 640),
                          background_color="#0c0c0d", js_api=JsApi())
    webview.start()
    server.should_exit = True


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as e:
        import traceback
        traceback.print_exc()
        show_error(f"{e.__class__.__name__}: {e}\n\nDetails were written to:\n{LOG_PATH}")
        sys.exit(1)
