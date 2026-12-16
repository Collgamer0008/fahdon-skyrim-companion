"""Local web backend for the Fahdon app window (served on 127.0.0.1 only, per-launch token)."""
from __future__ import annotations

import gzip
import io
import json
import re
import secrets
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..discovery import GameEnvironment, discover
from ..facts.recipes import SPOILER_NAMES
from ..formats.ess import read_header
from ..journal.summary import condense_session
from ..llm.gateway import GROQ_URL, KEYRING_SERVICE, KEYRING_USER, LLMError, get_api_key
from ..llm.local import LocalEngine
from ..orchestrator.session import HELP_TEXT, Session
from ..world.store import UESP_PACK
from .remote import RemoteServer

STATIC = Path(__file__).resolve().parent / "static"


@dataclass
class AppState:
    token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    env: GameEnvironment | None = None
    env_error: str | None = None
    session: Session | None = None
    loading: bool = False
    load_message: str = ""
    load_error: str | None = None
    spoiler: int = 1
    lock: threading.Lock = field(default_factory=threading.Lock)
    shots: dict[str, bytes] = field(default_factory=dict)
    uesp: dict | None = None
    game: dict | None = None            # set when the in-game plugin says hello
    target: dict | None = None          # what the crosshair points at right now
    scene: dict | None = None           # the player's live surroundings (place, time, weather, people nearby)
    remote: object | None = None        # RemoteServer: phone access over Tailscale (companion.ui.remote)


_LOCAL_PROBE = LocalEngine(check_every_s=5.0)      # is Fahdon's local model (llama-server) up?


def _ndjson(gen: Iterator[dict]) -> StreamingResponse:
    def body():
        for obj in gen:
            yield json.dumps(obj, ensure_ascii=False) + "\n"
    return StreamingResponse(body(), media_type="application/x-ndjson")


def create_app(state: AppState) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    try:
        state.env = discover()
    except FileNotFoundError as e:
        state.env_error = str(e)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):           # blocks DNS-rebinding from websites
            return JSONResponse({"error": "forbidden host"}, status_code=403)
        # <img> tags can't send headers: /api/shot checks its own ?t= token instead.
        if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/shot/") \
                and request.headers.get("x-fahdon-token") != state.token:
            return JSONResponse({"error": "missing or bad token"}, status_code=401)
        return await call_next(request)

    # ---- setup & status -----------------------------------------------------------------
    @app.get("/api/status")
    def status():
        env = state.env
        s = state.session
        return {
            "setup": {"game_found": env is not None, "game_dir": str(env.game_dir) if env else None,
                      "saves_dir": str(env.saves_dir) if env else None, "env_error": state.env_error,
                      "key_present": bool(get_api_key()), "local_model": _LOCAL_PROBE.available()},
            "loading": {"active": state.loading, "message": state.load_message, "error": state.load_error},
            "session": _session_info(s) if s else None,
            "spoiler": state.spoiler, "spoiler_names": SPOILER_NAMES, "help": HELP_TEXT,
            "uesp": _uesp_info(state),
            "game": state.game, "target": state.target, "scene": state.scene,
        }

    @app.post("/api/key")
    def set_key(payload: dict):
        key = (payload.get("key") or "").strip()
        if not key.startswith("gsk_"):
            raise HTTPException(400, "That doesn't look like a Groq key (they start with gsk_).")
        try:
            r = httpx.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        except httpx.HTTPError:
            raise HTTPException(502, "Couldn't reach Groq. Check your internet connection.")
        if r.status_code == 401:
            raise HTTPException(400, "Groq rejected this key.")
        if r.status_code != 200:
            raise HTTPException(502, f"Groq answered with HTTP {r.status_code}.")
        import keyring
        keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key)
        return {"ok": True}

    # ---- saves ------------------------------------------------------------------------------
    @app.get("/api/saves")
    def saves():
        if not state.env:
            return {"characters": []}
        chars: dict[str, dict] = {}
        files = sorted(state.env.saves_dir.glob("*.ess"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files:
            try:
                h, _ = read_header(p)
            except Exception:
                continue
            parts = p.stem.split("_")
            cid = parts[1] if len(parts) > 2 else h.player_name
            c = chars.setdefault(cid, {"id": cid, "name": h.player_name, "saves": []})
            hours, minutes = _play(h.game_date)
            c["saves"].append({"file": p.name, "level": h.player_level, "location": h.player_location,
                               "race": h.player_race.replace("Race", ""), "played": f"{hours} h {minutes} min",
                               "saved_at": datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b %Y, %H:%M"),
                               "kind": "".join(ch for ch in parts[0] if ch.isalpha())})
        return {"characters": list(chars.values())}

    @app.get("/api/shot/{file}")
    def shot(file: str, t: str = ""):
        if t != state.token or not state.env:
            raise HTTPException(401)
        path = (state.env.saves_dir / file).resolve()
        if path.parent != state.env.saves_dir.resolve() or path.suffix.lower() != ".ess":
            raise HTTPException(404)
        if file not in state.shots:
            from PIL import Image
            h, raw = read_header(path)
            mode = "RGBA" if len(raw) == h.shot_width * h.shot_height * 4 else "RGB"
            img = Image.frombytes(mode, (h.shot_width, h.shot_height), raw).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=85)
            state.shots[file] = buf.getvalue()
        return Response(state.shots[file], media_type="image/jpeg")

    @app.post("/api/load")
    def load(payload: dict):
        if not state.env:
            raise HTTPException(400, "Skyrim was not found.")
        if not get_api_key() and not _LOCAL_PROBE.available(force=True):
            raise HTTPException(400, "Start the local model (app/tools/start_local_model.ps1) or add your Groq key "
                                     "first.")
        if state.loading:
            return {"ok": True}
        file = payload.get("file")
        path = state.env.saves_dir / file if file else None
        state.loading, state.load_error, state.load_message = True, None, "Unrolling the scroll…"

        def work():
            try:
                s = Session(state.env, path, spoiler_level=state.spoiler, reuse=state.session,
                            progress=lambda m: setattr(state, "load_message", m))
                with state.lock:
                    state.session = s
            except Exception as e:
                state.load_error = f"{e.__class__.__name__}: {e}"
                traceback.print_exc()
            finally:
                state.loading = False
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    # ---- talking ---------------------------------------------------------------------------
    def _stream(make: callable, s: Session, with_sources: bool) -> Iterator[dict]:
        with state.lock:
            try:
                for piece in make():
                    yield {"delta": piece}
                done: dict = {"done": True}
                if with_sources and s.last:
                    t = s.last
                    done.update(fast=t.fast_path, sources={tag: t.sources.get(tag, "") for tag in t.cited},
                                model=t.stats.model if t.stats else None)
                yield done
            except LLMError as e:
                yield {"error": e.code, "message": str(e)}
            except Exception as e:
                traceback.print_exc()
                yield {"error": "INTERNAL", "message": f"{e.__class__.__name__}: {e}"}

    @app.post("/api/ask")
    def ask(payload: dict, request: Request):
        s = _need_session()
        q = (payload.get("question") or "").strip()
        if not q:
            raise HTTPException(400, "Empty question.")
        # asked from the app window while the game is running: still aware of the live surroundings
        scene = dict(state.scene) if state.scene and state.game else None
        source = "phone" if request.headers.get("x-fahdon-remote") else "app"
        return _ndjson(_stream(lambda: s.ask(q, scene=scene, source=source), s, True))

    @app.post("/api/recap")
    def recap(payload: dict):
        s = _need_session()
        return _ndjson(_stream(lambda: s.recap(refresh=bool(payload.get("new"))), s, False))

    @app.get("/api/memory")
    def memory():
        s = _need_session()
        return {"character": s.memory.character, "notes": s.memory.note_texts(),
                "recent": len(s.memory.recent), "file": str(s.memory.path)}

    @app.post("/api/memory/forget")
    def memory_forget(payload: dict):
        s = _need_session()
        with state.lock:
            s.forget_memory()
        return {"ok": True}

    # ---- phone access (desktop only: the remote gate blocks /api/remote/) -------------------------
    @app.get("/api/remote/status")
    def remote_status(request: Request):
        if request.headers.get("x-fahdon-remote"):
            raise HTTPException(403)
        return state.remote.status() if state.remote else {"enabled": False}

    @app.post("/api/remote/password")
    def remote_password(payload: dict, request: Request):
        if request.headers.get("x-fahdon-remote"):
            raise HTTPException(403)
        pw = str(payload.get("password") or "")
        if len(pw) < 8:
            raise HTTPException(400, "Use at least 8 characters.")
        state.remote.store.set_password(pw)
        state.remote.error = ""
        state.remote.start()
        return state.remote.status()

    @app.post("/api/remote/disable")
    def remote_disable(payload: dict, request: Request):
        if request.headers.get("x-fahdon-remote"):
            raise HTTPException(403)
        state.remote.stop()
        state.remote.store.disable()
        return state.remote.status()

    @app.post("/api/settings")
    def settings(payload: dict):
        if "spoiler" in payload:
            level = int(payload["spoiler"])
            if level not in SPOILER_NAMES:
                raise HTTPException(400, "Spoiler level must be 0-3.")
            state.spoiler = level
            if state.session:
                state.session.set_spoiler_level(level)
        return {"ok": True, "spoiler": state.spoiler}

    # ---- the in-game plugin --------------------------------------------------------------------
    @app.post("/api/game/hello")
    def game_hello(payload: dict):
        state.game = {"runtime": str(payload.get("runtime", "")), "plugin": str(payload.get("plugin", "")),
                      "connected_at": datetime.now().strftime("%H:%M:%S")}
        return {"ok": True, "app": "Fahdon", "session": state.session is not None}

    @app.post("/api/game/target")
    def game_target(payload: dict):
        """Crosshair target as FormKeys ({"plugin", "id"}) for the reference and its base object. {} = nothing."""
        state.target = _describe_target(state, payload) if payload else None
        if state.game is None:
            state.game = {"runtime": "?", "plugin": "?", "connected_at": datetime.now().strftime("%H:%M:%S")}
        state.game["last_seen"] = datetime.now().strftime("%H:%M:%S")
        return {"ok": True, "target": state.target}

    @app.post("/api/game/ask")
    def game_ask(payload: dict):
        """A question typed in the in-game overlay; answered about whatever the crosshair points at."""
        q = (payload.get("question") or "").strip()
        s = state.session
        if s is None:
            msg = ("Open your save in the Fahdon app first (pick it in the save list), then ask me again."
                   if not state.loading else "I'm still reading your journey. Ask again in a few seconds.")
            return _ndjson(iter([{"error": "NO_SESSION", "message": msg}]))
        if not q:
            return _ndjson(iter([{"error": "EMPTY", "message": "Ask me something first."}]))
        target = dict(state.target) if state.target else None
        scene = dict(state.scene) if state.scene else None
        style = payload.get("style") if payload.get("style") in ("chat", "quick") else "chat"
        return _ndjson(_stream(lambda: s.ask(q, target=target, scene=scene, style=style, source="game"), s, True))

    @app.post("/api/game/voice")
    async def game_voice(request: Request):
        """Voice mode: the body is a WAV recording of the player's question. Transcribe, then answer (streamed).
        The first NDJSON line is {"heard": "..."} so the plugin knows what was understood."""
        wav = await request.body()
        s = state.session
        if s is None:
            return _ndjson(iter([{"error": "NO_SESSION",
                                  "message": "Open your save in the Fahdon app first, then ask me again."}]))
        if len(wav) < 3200:                          # < 0.1 s of 16 kHz audio: a tap, not a question
            return _ndjson(iter([{"error": "EMPTY", "message": "I didn't hear anything. Hold V while you speak."}]))
        target = dict(state.target) if state.target else None
        scene = dict(state.scene) if state.scene else None
        hint = _voice_hint(s, target, scene)

        def run() -> Iterator[dict]:
            try:
                heard = s.llm.transcribe(wav, hint)
            except LLMError as e:
                yield {"error": e.code, "message": "I couldn't make out what you said. Try again?"
                       if e.code == "HTTP" else str(e)}
                return
            if not heard:
                yield {"error": "EMPTY", "message": "I didn't catch that. Try again?"}
                return
            yield {"heard": heard}
            yield from _stream(lambda: s.ask(heard, target=target, scene=scene, style="voice"), s, True)
        return _ndjson(run())

    @app.post("/api/game/scene")
    def game_scene(payload: dict):
        """Live surroundings from the plugin, sent when they change and whenever the overlay opens."""
        state.scene = payload or None
        if state.scene is not None:
            state.scene["received_at"] = datetime.now().strftime("%H:%M:%S")
        return {"ok": True}

    @app.post("/api/game/event")
    def game_event(payload: dict):
        kind = payload.get("type")
        if state.game is not None:
            state.game["last_event"] = f"{kind} at {datetime.now().strftime('%H:%M:%S')}"
        return {"ok": True}

    # ---- journal ------------------------------------------------------------------------------
    @app.get("/api/journal")
    def journal():
        s = _need_session()
        out = []
        for i, sess in enumerate(s.sessions):
            saves = []
            for en in sess.entries:
                saves.append({"file": en.save.file, "level": en.save.level, "location": en.save.location,
                              "hours": en.save.play_seconds // 3600,
                              "events": _display_events(en.events)})
            out.append({"label": sess.label, "summary": condense_session(sess, baseline=(i == 0)), "saves": saves})
        out.reverse()                                                  # newest first in the UI
        return {"sessions": out}

    def _need_session() -> Session:
        if state.session is None:
            raise HTTPException(409, "No save loaded yet.")
        return state.session

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    state.remote = RemoteServer(app, state)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


_VOICE_WORDS = ("Skyrim, Fahdon, Dovahkiin, Dragonborn, Thu'um, Jarl, Whiterun, Solitude, Windhelm, Riften, "
                "Markarth, Falkreath, Winterhold, Dawnstar, Morthal, Riverwood, Solstheim, Raven Rock, Delphine, "
                "Esbern, Paarthurnax, Alduin, Miraak, Hermaeus Mora, Dwemer, Falmer, Thalmor, Daedra, Sovngarde")


def _voice_hint(s: Session, target: dict | None, scene: dict | None) -> str:
    """Names the player is likely to say right now, so Whisper spells them right."""
    names: list[str] = []
    if target and target.get("name"):
        names.append(target["name"])
    if scene:
        names += [p for p in scene.get("places") or [] if p]
        names += [p.get("name", "") for p in scene.get("nearby") or [] if p.get("name")]
    for sl in s.report.storylines:
        if sl.current and sl.current.name:
            names.append(sl.current.name)
    seen = list(dict.fromkeys(n for n in names if n))
    return "A Skyrim player asks their companion a question. " + ", ".join(seen + [_VOICE_WORDS]) + "."


# What a base record type means to the player (point-and-ask picks its quick actions from this).
_TARGET_KINDS = {
    "NPC_": "person", "BOOK": "book", "DOOR": "door", "CONT": "container", "WEAP": "weapon", "ARMO": "armor",
    "AMMO": "ammo", "ALCH": "potion", "INGR": "ingredient", "MISC": "item", "SLGM": "item", "KEYM": "key",
    "SCRL": "scroll", "FURN": "furniture", "ACTI": "object", "FLOR": "plant", "TREE": "plant", "LIGH": "light",
}


def _formkey(d) -> tuple[str, int] | None:
    if isinstance(d, dict) and d.get("plugin") and isinstance(d.get("id"), int):
        return (str(d["plugin"]), d["id"])
    return None


def _describe_target(state: AppState, payload: dict) -> dict:
    """Resolve the plugin's FormKeys against the loaded world: proper name, kind, whether we know its text."""
    out = {"name": str(payload.get("name") or ""), "kind": "object", "ref": payload.get("ref"),
           "base": payload.get("base")}
    s = state.session
    base_fk = _formkey(payload.get("base"))
    if s is None or base_fk is None:
        return out
    info = s.world.forms.info(base_fk)
    if info is not None:
        out["kind"] = _TARGET_KINDS.get(info.type, "object")
        out["name"] = out["name"] or info.name or info.editor_id or ""
        out["editor_id"] = info.editor_id
        out["record"] = info.type
    if out["kind"] == "book":
        out["has_text"] = any(c.formkey == base_fk for c in s.world.lore.chunks if c.kind in ("book", "note"))
    if out["kind"] == "person":
        out["known_person"] = any(e.formkey == base_fk and e.kind == "npc" for e in s.world.entities)
    return out


def _uesp_info(state: AppState) -> dict | None:
    """Credit line data for the UESP lore pack, if installed (read once: the pack's last line)."""
    if not UESP_PACK.is_file():
        return None
    if state.uesp is None:
        last = None
        with gzip.open(UESP_PACK, "rt", encoding="utf-8") as f:
            for line in f:
                last = line
        meta = json.loads(last).get("__pack__", {}) if last else {}
        date = re.search(r"\d{4}-\d{2}-\d{2}", meta.get("dump", ""))
        state.uesp = {"articles": meta.get("articles", 0), "license": meta.get("license", "CC BY-SA 2.5"),
                      "dump_date": date.group(0) if date else "unknown date"}
    return state.uesp


def _play(game_date: str) -> tuple[int, int]:
    try:
        h, m, _ = (int(x) for x in game_date.split("."))
        return h, m
    except ValueError:
        return 0, 0


def _session_info(s: Session) -> dict:
    h = s.save.header
    lines = []
    for sl in s.report.storylines:
        qp = sl.current
        lines.append({"title": sl.title, "started": sl.started, "finished": sl.finished, "step": sl.step,
                      "total": sl.total, "quest": qp.name if qp else None,
                      "objective": "; ".join(qp.objective_texts(qp.state.active_objectives())) if qp and
                      not sl.finished else None})
    hours, minutes = _play(h.game_date)
    stats = s.report.stats
    return {"file": s.save_path.name, "engine": s.engine, "name": h.player_name, "level": h.player_level,
            "race": h.player_race.replace("Race", ""), "location": h.player_location,
            "played": f"{hours} h {minutes} min", "storylines": lines,
            "stats": {k: stats.get(k) for k in ("Quests Completed", "Dragon Souls Collected", "Shouts Learned",
                                                  "Locations Discovered", "Dungeons Cleared", "Books Read")},
            "startup_seconds": round(s.startup_seconds, 1)}


def _display_events(events) -> list[dict]:
    """Collapse each quest's journal lines to its latest one, so the timeline stays readable."""
    latest_line: dict[str, int] = {}
    for i, e in enumerate(events):
        if e.kind == "QUEST_ADVANCED" and e.quest:
            latest_line[e.quest] = i
    out = []
    for i, e in enumerate(events):
        if e.kind == "QUEST_ADVANCED" and latest_line.get(e.quest) != i:
            continue
        out.append({"kind": e.kind, "text": e.text})
    return out
