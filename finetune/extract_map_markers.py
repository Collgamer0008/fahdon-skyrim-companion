"""Real map-marker positions from Skyrim.esm (Tamriel worldspace), for realistic synthetic "right now" scenes.

    python finetune/extract_map_markers.py     -> finetune/data/fahdon_v3/map_markers.json (git-ignored: game data)

A map marker is a REFR in a worldspace that carries an XMRK subrecord; its FULL is the place name and
DATA holds the position (x, y, z, then rotation). Skyrim's map: +y is north, +x is east; 1 unit = ~1.43 cm.
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from companion.discovery import discover  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.formats.plugin import Record  # noqa: E402

TAMRIEL = 0x3C
PERSISTENT = 0x400


def main() -> None:
    env = discover()
    gd = GameData(env.data_dir, env.language)
    p = gd.plugin("Skyrim.esm")
    mm = p._mm
    out = []
    for label, start, end in p.top_groups():
        if label != "WRLD":
            continue
        stack = [(start + 24, end, None)]
        while stack:
            pos, stop, world = stack.pop()
            while pos + 24 <= stop:
                typ, size, flags, formid = struct.unpack_from("<4sIII", mm, pos)
                if typ == b"GRUP":
                    gl, gt = struct.unpack_from("<II", mm, pos + 8)
                    stack.append((pos + size, stop, world))
                    stop, world = pos + size, (gl if gt == 1 else world)
                    pos += 24
                    continue
                if typ == b"REFR" and world is not None:
                    raw = mm[pos + 24:pos + 24 + size]
                    if flags & 0x40000:
                        raw = zlib.decompress(raw[4:])
                    rec = Record("REFR", flags, formid, bytes(raw))
                    subs = dict(rec.subrecords())
                    if "XMRK" in subs and "FULL" in subs and "DATA" in subs:
                        name = gd.lstring(p, subs["FULL"])
                        x, y, z = struct.unpack_from("<3f", subs["DATA"], 0)
                        mtype = subs.get("TNAM", b"\0\0")[0]
                        if name:
                            out.append({"name": name, "x": round(x), "y": round(y), "z": round(z), "type": mtype, "world": world})
                pos += 24 + size
    # child worldspaces (walled cities) share Tamriel's coordinates and hold the city markers; keep markers that
    # lie inside Tamriel's bounds, one per name
    tam = [m for m in out if m["world"] == TAMRIEL]
    x0, x1 = min(m["x"] for m in tam), max(m["x"] for m in tam)
    y0, y1 = min(m["y"] for m in tam), max(m["y"] for m in tam)
    seen, keep = set(), []
    for m in sorted(out, key=lambda m: m["world"] != TAMRIEL):
        if m["name"] not in seen and x0 <= m["x"] <= x1 and y0 <= m["y"] <= y1 and abs(m["z"]) < 60000:
            seen.add(m["name"])
            keep.append(m)
    out = keep
    dst = ROOT / "finetune" / "data" / "fahdon_v3" / "map_markers.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(out)} map markers -> {dst}")


if __name__ == "__main__":
    main()
