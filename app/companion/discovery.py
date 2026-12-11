"""Find the game install, saves folder and load order on the player's PC."""
from __future__ import annotations

import configparser
import os
import re
from dataclasses import dataclass
from pathlib import Path

GAME_REG_KEY = r"SOFTWARE\WOW6432Node\Bethesda Softworks\Skyrim Special Edition"
STEAM_REG_KEY = r"SOFTWARE\WOW6432Node\Valve\Steam"
GAME_DIR_NAMES = ("Skyrim Special Edition", "Skyrim Anniversary Edition")


@dataclass
class GameEnvironment:
    game_dir: Path
    data_dir: Path
    saves_dir: Path
    my_games_dir: Path
    language: str = "english"
    mod_manager: str = "manual"     # "vortex" | "mo2" | "manual"

    def plugins_txt(self) -> Path:
        return Path(os.environ.get("LOCALAPPDATA", "")) / "Skyrim Special Edition" / "plugins.txt"


def _registry_value(key: str, name: str) -> str | None:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _steam_library_game_dirs() -> list[Path]:
    steam = _registry_value(STEAM_REG_KEY, "InstallPath")
    if not steam:
        return []
    vdf = Path(steam) / "steamapps" / "libraryfolders.vdf"
    libs = [Path(steam)]
    if vdf.is_file():
        libs += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(errors="ignore"))]
    return [lib / "steamapps" / "common" / "Skyrim Special Edition" for lib in libs]


def find_game_dir(hint: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if hint:
        candidates.append(hint)
    installed = _registry_value(GAME_REG_KEY, "Installed Path")
    if installed:
        candidates.append(Path(installed))
    candidates += _steam_library_game_dirs()
    for c in candidates:
        if (c / "SkyrimSE.exe").is_file() and (c / "Data" / "Skyrim.esm").is_file():
            return c
    return None


def find_my_games_dir() -> Path:
    docs = Path.home() / "Documents"
    try:
        import ctypes.wintypes
        buf = ctypes.create_unicode_buffer(ctypes.wintypes.MAX_PATH)
        ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)   # CSIDL_PERSONAL
        if buf.value:
            docs = Path(buf.value)
    except (AttributeError, OSError):
        pass
    for name in ("Skyrim Special Edition", "Skyrim Special Edition GOG"):
        p = docs / "My Games" / name
        if p.is_dir():
            return p
    return docs / "My Games" / "Skyrim Special Edition"


def _ini_value(path: Path, section: str, key: str) -> str | None:
    if not path.is_file():
        return None
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    try:
        cp.read(path, encoding="utf-8-sig")
    except (configparser.Error, UnicodeDecodeError):
        return None
    return cp.get(section, key, fallback=None)


def discover(game_dir_hint: Path | None = None) -> GameEnvironment:
    game_dir = find_game_dir(game_dir_hint)
    if game_dir is None:
        raise FileNotFoundError("Skyrim Special Edition install not found")
    my_games = find_my_games_dir()
    saves = my_games / "Saves"
    for ini in ("SkyrimCustom.ini", "Skyrim.ini"):
        custom = _ini_value(my_games / ini, "General", "sLocalSavePath")
        if custom:
            p = Path(custom) if Path(custom).is_absolute() else my_games / custom
            if p.is_dir():
                saves = p
                break
    language = (_ini_value(my_games / "Skyrim.ini", "General", "sLanguage") or "english").lower()
    data = game_dir / "Data"
    manager = "vortex" if any(data.glob("vortex.deployment*.json")) or any(game_dir.glob("vortex.deployment*.json")) \
        else "manual"
    return GameEnvironment(game_dir, data, saves, my_games, language, manager)


def latest_save(env: GameEnvironment) -> Path | None:
    saves = list(env.saves_dir.glob("*.ess"))
    return max(saves, key=lambda p: p.stat().st_mtime) if saves else None
