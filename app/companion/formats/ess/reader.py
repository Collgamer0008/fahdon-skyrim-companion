"""Skyrim SE/AE save (.ess) reader.

Layout follows the UESP "Save File Format" documentation for Skyrim SE, verified
against real saves. Pure parsing only: no game knowledge lives here.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import lz4.block

from ..binreader import BinReader, FormatError

MAGIC = b"TESV_SAVEGAME"

COMPRESSION_NONE = 0
COMPRESSION_ZLIB = 1
COMPRESSION_LZ4 = 2


@dataclass
class SaveHeader:
    version: int
    save_number: int
    player_name: str
    player_level: int
    player_location: str
    game_date: str
    player_race: str
    player_sex: int
    player_cur_exp: float
    player_lvlup_exp: float
    filetime: int
    shot_width: int
    shot_height: int
    compression: int


@dataclass
class GlobalData:
    type: int
    data: bytes


@dataclass
class ChangeForm:
    refid: int
    change_flags: int
    form_type: int
    version: int
    raw_length: int          # uncompressed length of data
    compressed: bool
    _data: bytes = field(repr=False)

    def data(self) -> bytes:
        if self.compressed:
            return zlib.decompress(self._data)
        return self._data


@dataclass
class SaveFile:
    path: Path
    header: SaveHeader
    screenshot: bytes
    form_version: int
    plugins: list[str]
    light_plugins: list[str]
    location_table: dict[str, int]
    global_data: list[GlobalData]
    change_forms: list[ChangeForm]
    form_id_array: list[int]
    visited_worldspaces: list[int]

    def global_by_type(self, t: int) -> GlobalData | None:
        for g in self.global_data:
            if g.type == t:
                return g
        return None


def _read_header(r: BinReader) -> SaveHeader:
    if r.bytes(13) != MAGIC:
        raise FormatError("not a Skyrim save (bad magic)")
    header_size = r.u32()
    start = r.pos
    h = SaveHeader(
        version=r.u32(),
        save_number=r.u32(),
        player_name=r.wstring(),
        player_level=r.u32(),
        player_location=r.wstring(),
        game_date=r.wstring(),
        player_race=r.wstring(),
        player_sex=r.u16(),
        player_cur_exp=r.f32(),
        player_lvlup_exp=r.f32(),
        filetime=r.u64(),
        shot_width=r.u32(),
        shot_height=r.u32(),
        compression=r.u16() if r.pos - start < header_size else COMPRESSION_NONE,
    )
    if r.pos - start != header_size:
        raise FormatError(f"header size mismatch: read {r.pos - start}, declared {header_size}")
    return h


def read_header(path: str | Path) -> tuple[SaveHeader, bytes]:
    """Read only the header and screenshot (cheap; for save pickers)."""
    with open(path, "rb") as f:
        head = f.read(64 * 1024)
    r = BinReader(head)
    h = _read_header(r)
    bpp = 4 if h.version >= 12 else 3
    need = r.pos + h.shot_width * h.shot_height * bpp
    if need > len(head):
        with open(path, "rb") as f:
            head = f.read(need)
    shot = head[r.pos:need]
    return h, shot


def _decompress_body(r: BinReader, h: SaveHeader) -> bytes:
    if h.compression == COMPRESSION_NONE:
        return r.bytes(r.remaining())
    uncompressed_len = r.u32()
    compressed_len = r.u32()
    blob = r.bytes(compressed_len)
    if h.compression == COMPRESSION_LZ4:
        body = lz4.block.decompress(blob, uncompressed_size=uncompressed_len)
    elif h.compression == COMPRESSION_ZLIB:
        body = zlib.decompress(blob)
    else:
        raise FormatError(f"unknown compression type {h.compression}")
    if len(body) != uncompressed_len:
        raise FormatError(f"decompressed {len(body)} bytes, expected {uncompressed_len}")
    return body


_LOCATION_FIELDS = (
    "form_id_array_count_offset",
    "unknown_table3_offset",
    "global_data_table1_offset",
    "global_data_table2_offset",
    "change_forms_offset",
    "global_data_table3_offset",
    "global_data_table1_count",
    "global_data_table2_count",
    "global_data_table3_count",
    "change_form_count",
)


def _read_global_table(r: BinReader, count: int) -> list[GlobalData]:
    out = []
    for _ in range(count):
        t = r.u32()
        n = r.u32()
        out.append(GlobalData(t, r.bytes(n)))
    return out


def _read_change_form(r: BinReader) -> ChangeForm:
    refid = r.refid()
    flags = r.u32()
    type_byte = r.u8()
    version = r.u8()
    size_kind = type_byte >> 6
    if size_kind == 0:
        l1, l2 = r.u8(), r.u8()
    elif size_kind == 1:
        l1, l2 = r.u16(), r.u16()
    elif size_kind == 2:
        l1, l2 = r.u32(), r.u32()
    else:
        raise FormatError(f"bad change form length kind at {r.pos}")
    compressed = l2 > 0
    data = r.bytes(l2 if compressed else l1)
    return ChangeForm(refid, flags, type_byte & 0x3F, version, l1, compressed, data)


def read_save(path: str | Path) -> SaveFile:
    path = Path(path)
    raw = path.read_bytes()
    r = BinReader(raw)
    h = _read_header(r)
    bpp = 4 if h.version >= 12 else 3
    screenshot = r.bytes(h.shot_width * h.shot_height * bpp)
    body = _decompress_body(r, h)

    b = BinReader(body)
    form_version = b.u8()
    plugin_info_size = b.u32()
    plugins_end = b.pos + plugin_info_size
    plugins = [b.wstring() for _ in range(b.u8())]
    # The declared size covers the light plugin list too (formVersion >= 78).
    light_plugins: list[str] = []
    if form_version >= 78:
        light_plugins = [b.wstring() for _ in range(b.u16())]
    if b.pos != plugins_end:
        raise FormatError("plugin info size mismatch")

    loc = {name: b.u32() for name in _LOCATION_FIELDS}
    b.skip(15 * 4)  # unused

    g1 = _read_global_table(b, loc["global_data_table1_count"])
    g2 = _read_global_table(b, loc["global_data_table2_count"])
    change_forms = [_read_change_form(b) for _ in range(loc["change_form_count"])]
    # Table 3's count is known to be off by one in some versions: read until
    # the form ID array position instead of trusting the count blindly.
    g3: list[GlobalData] = []
    for _ in range(loc["global_data_table3_count"] + 1):
        if b.remaining() < 8:
            break
        save_pos = b.pos
        t = b.u32()
        if not 1000 <= t <= 1100:
            b.pos = save_pos
            break
        n = b.u32()
        g3.append(GlobalData(t, b.bytes(n)))

    form_ids = [b.u32() for _ in range(b.u32())]
    visited = [b.u32() for _ in range(b.u32())]

    return SaveFile(
        path=path,
        header=h,
        screenshot=screenshot,
        form_version=form_version,
        plugins=plugins,
        light_plugins=light_plugins,
        location_table=loc,
        global_data=g1 + g2 + g3,
        change_forms=change_forms,
        form_id_array=form_ids,
        visited_worldspaces=visited,
    )
