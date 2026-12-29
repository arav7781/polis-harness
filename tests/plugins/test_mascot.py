"""Tests for Glaux, the Polis mascot (polis.mascot)."""

from __future__ import annotations

import io
import struct
import zlib
from xml.etree import ElementTree

import pytest

from polis import mascot


def decode_png(data: bytes) -> tuple[int, int, list[list[tuple[int, int, int, int]]]]:
    """A minimal decoder for the PNGs polis.mascot writes (8-bit RGBA, filter 0)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks.append((kind, body))
        pos += 12 + n
    assert chunks[0][0] == b"IHDR" and chunks[-1][0] == b"IEND"
    w, h, depth, ctype, _, _, _ = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (depth, ctype) == (8, 6)
    raw = zlib.decompress(b"".join(b for k, b in chunks if k == b"IDAT"))
    assert len(raw) == h * (1 + 4 * w)
    rows = []
    for y in range(h):
        line = raw[y * (1 + 4 * w):(y + 1) * (1 + 4 * w)]
        assert line[0] == 0
        rows.append([tuple(line[1 + 4 * x:5 + 4 * x]) for x in range(w)])
    return w, h, rows


def test_sprite_shape_and_palette():
    assert mascot.WIDTH == mascot.HEIGHT == 20
    assert all(len(r) == mascot.WIDTH for r in mascot.SPRITE)
    used = set("".join(mascot.SPRITE))
    assert used <= set(mascot.PALETTE)
    for part in "oblwenks":  # outline, body, belly, eye ring, iris, pupil, beak, shine
        assert part in used
    # the face is symmetric apart from the eye shine and the olive sprig
    for y, row in enumerate(mascot.SPRITE[:18]):
        diff = [x for x in range(20) if row[x] != row[19 - x]]
        assert all(row[x] == "s" or row[19 - x] == "s" for x in diff), (y, row)


def test_png_round_trip(tmp_path):
    p = mascot.write_png(str(tmp_path / "owl.png"), scale=4)
    w, h, rows = decode_png(open(p, "rb").read())
    assert (w, h) == (80, 80)
    assert rows[0][0][3] == 0                                   # transparent background
    assert rows[4 * 6][4 * 6] == mascot.PALETTE[mascot.SPRITE[6][6]]  # an eye pixel, scaled
    opaque = sum(1 for r in rows for px in r if px[3])
    assert opaque == 16 * sum(1 for r in mascot.SPRITE for c in r if c != ".")


def test_banner_png(tmp_path):
    p = mascot.write_banner_png(str(tmp_path / "b.png"), scale=2)
    w, h, rows = decode_png(open(p, "rb").read())
    assert w > 2 * h  # owl + wordmark, landscape
    assert rows[h // 2][w // 2][3] == 255  # the panel is opaque


def test_svg(tmp_path):
    p = mascot.write_svg(str(tmp_path / "owl.svg"), scale=8)
    root = ElementTree.parse(p).getroot()
    assert root.get("shape-rendering") == "crispEdges"
    assert root.get("width") == "160" and root.get("viewBox") == "0 0 20 20"
    rects = root.findall("{http://www.w3.org/2000/svg}rect")
    assert len(rects) == sum(1 for r in mascot.SPRITE for c in r if c != ".")


def test_render_plain_when_not_a_tty():
    text = mascot.render_ansi(stream=io.StringIO())
    assert "\x1b[" not in text
    lines = text.splitlines()
    assert len(lines) == mascot.HEIGHT and set("".join(lines)) <= set("#@+- ")
    assert mascot.render_ansi(color=False) == text


def test_render_respects_no_color(monkeypatch):
    class TTY(io.StringIO):
        def isatty(self):
            return True
    colored = mascot.render_ansi(stream=TTY())
    assert "\x1b[38;2;" in colored and "▀" in colored
    assert len(colored.splitlines()) == mascot.HEIGHT // 2  # two pixel rows per line
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b[" not in mascot.render_ansi(stream=TTY())


def test_render_scale():
    assert len(mascot.render_ansi(scale=2, color=False).splitlines()) == 2 * mascot.HEIGHT


def test_banner_text():
    b = mascot.banner("9.9.9", color=False)
    assert mascot.TAGLINE in b and "v9.9.9" in b and "\x1b[" not in b
    assert "#####" in b  # the block-letter wordmark
    c = mascot.banner("9.9.9", color=True)
    assert "\x1b[38;2;" in c and mascot.TAGLINE in c


def test_word_grid():
    g = mascot.word_grid("POLIS")
    assert len(g) == 7 and len(g[0]) == 5 * 5 + 4


@pytest.mark.parametrize("argv", [["--no-color"], ["--banner", "--no-color"]])
def test_module_main_prints(argv, capsys):
    assert mascot.main(argv) == 0
    out = capsys.readouterr().out
    assert "##" in out


def test_module_main_writes_assets(tmp_path, capsys):
    assert mascot.main(["--write", str(tmp_path), "--scale", "2"]) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["mascot-banner.png", "mascot.png", "mascot.svg"]
    assert decode_png((tmp_path / "mascot.png").read_bytes())[:2] == (40, 40)
