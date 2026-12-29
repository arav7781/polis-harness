"""Glaux, the Polis mascot: a small pixel-art owl on an olive sprig.

The little owl was the emblem of Athens, the original polis: it watched over
the city's agora, its coins and its laws. Glaux watches over a city of
agents. The sprite is original pixel art, drawn here as a grid of palette
letters, and rendered without any third-party library:

* :func:`render_ansi` - 24-bit colour half blocks for terminals (two pixel
  rows per text row), plain ASCII when colour is off, ``NO_COLOR`` is set
  or the stream is not a terminal;
* :func:`banner` - the owl beside a block-letter ``POLIS`` wordmark, the
  tagline and the version;
* :func:`write_png` / :func:`write_svg` - the sprite as an RGBA PNG (zlib +
  struct) or a crisp-edged SVG; :func:`write_banner_png` - owl + wordmark.

``python -m polis.mascot`` prints the owl; ``--write DIR`` writes
``mascot.png``, ``mascot.svg`` and ``mascot-banner.png`` into DIR.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import zlib
from typing import Iterable, Optional, Sequence, TextIO

NAME = "Glaux"
TAGLINE = "agents that coordinate, remember, and keep their word"

RGBA = tuple[int, int, int, int]

# -- the sprite ----------------------------------------------------------------

#: palette letter -> RGBA; "." is transparent
PALETTE: dict[str, RGBA] = {
    ".": (0, 0, 0, 0),
    "o": (0x2a, 0x1b, 0x2d, 255),   # outline, deep plum
    "b": (0x9c, 0x6b, 0x45, 255),   # body, warm brown
    "h": (0xb8, 0x86, 0x58, 255),   # body highlight
    "d": (0x6e, 0x48, 0x31, 255),   # wing shade
    "l": (0xf3, 0xe2, 0xbb, 255),   # belly
    "p": (0xbf, 0x91, 0x5f, 255),   # belly feather marks
    "w": (0xff, 0xfa, 0xee, 255),   # eye ring
    "e": (0xf6, 0xb9, 0x2b, 255),   # iris, amber
    "n": (0x1b, 0x10, 0x20, 255),   # pupil
    "s": (0xff, 0xff, 0xff, 255),   # eye shine
    "k": (0xf2, 0x8c, 0x28, 255),   # beak
    "K": (0xc2, 0x5e, 0x16, 255),   # beak tip
    "f": (0xf2, 0x8c, 0x28, 255),   # feet
    "r": (0x7a, 0x4e, 0x2c, 255),   # olive branch
    "g": (0x7d, 0xb2, 0x4f, 255),   # olive leaf
    "G": (0x4e, 0x82, 0x34, 255),   # olive leaf, dark
    "v": (0x5b, 0x3f, 0x6e, 255),   # olive fruit
}

# Left halves of the 20 x 20 sprite; each row is mirrored to make the right
# half, then the few asymmetric pixels (eye shine, leaves) are patched in.
_HALVES = [
    "...oo.....",   # 0  ear tufts
    "...obo....",
    "...ohbo...",
    "..obhbbooo",   # 3  crown
    ".obbwwwwbb",   # 4  eyes
    ".obwweewwb",
    ".obwennewb",
    ".obwennewk",   # 7  beak
    ".obwweewwk",
    ".odbwwwwbK",
    ".odbblllll",   # 10 belly, two bands of chevron feathers
    "odbblplplp",
    "odbbllplpl",
    "odbbllllll",
    "odbbllplpl",
    "odbblllpll",
    ".odbblllll",
    "..odbbllll",
    "...ooffooo",   # 18 feet
    "...rrffrrr",   # 19 olive branch
]

_PATCH = {
    (6, 5): "s", (6, 13): "s",          # eye shine, both eyes lit from the left
    (19, 0): "G", (19, 1): "g", (19, 2): "r", (18, 1): "g",   # sprig: leaves on the left ...
    (19, 17): "r", (19, 18): "g", (18, 18): "v", (18, 19): "g",  # ... an olive on the right
}


def _build() -> list[str]:
    rows = [list(h + h[::-1]) for h in _HALVES]
    for (y, x), c in _PATCH.items():
        rows[y][x] = c
    return ["".join(r) for r in rows]


SPRITE: list[str] = _build()
WIDTH, HEIGHT = len(SPRITE[0]), len(SPRITE)

# -- a 5x7 pixel font for the wordmark ----------------------------------------------

FONT_5X7: dict[str, list[str]] = {
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "I": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    " ": ["....."] * 7,
}

WORD_FG: RGBA = (0x2a, 0x1b, 0x2d, 255)        # same plum as the outline
WORD_SHADOW: RGBA = (0xf6, 0xb9, 0x2b, 255)    # amber, like the eyes
PANEL_BG: RGBA = (0xfd, 0xf6, 0xe3, 255)
PANEL_EDGE: RGBA = (0x2a, 0x1b, 0x2d, 255)


def word_grid(text: str, gap: int = 1) -> list[str]:
    """``text`` in the 5x7 font as rows of '#' and '.'."""
    rows = [""] * 7
    for i, ch in enumerate(text.upper()):
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for y in range(7):
            rows[y] += ("." * gap if i else "") + glyph[y]
    return rows


# -- pixels -------------------------------------------------------------------------

Pixels = list[list[RGBA]]


def pixels(sprite: Sequence[str] = SPRITE, scale: int = 1) -> Pixels:
    """The sprite as rows of RGBA tuples, each pixel repeated ``scale`` times."""
    scale = max(1, int(scale))
    out: Pixels = []
    for row in sprite:
        line = [PALETTE[c] for c in row for _ in range(scale)]
        for _ in range(scale):
            out.append(list(line))
    return out


def _blank(w: int, h: int, fill: RGBA = (0, 0, 0, 0)) -> Pixels:
    return [[fill] * w for _ in range(h)]


def _blit(dst: Pixels, src: Pixels, x0: int, y0: int) -> None:
    for y, row in enumerate(src):
        for x, px in enumerate(row):
            if px[3] and 0 <= y0 + y < len(dst) and 0 <= x0 + x < len(dst[0]):
                dst[y0 + y][x0 + x] = px


def _mask(grid: Sequence[str], color: RGBA, scale: int) -> Pixels:
    return [[color if c == "#" else (0, 0, 0, 0) for c in row for _ in range(scale)]
            for row in grid for _ in range(scale)]


def banner_pixels(scale: int = 8) -> Pixels:
    """Owl + ``POLIS`` wordmark on a cream panel with a 1-cell plum border."""
    owl = pixels(SPRITE, scale)
    word = word_grid("POLIS")
    ws = scale * 2  # the wordmark: 7 font rows ~ 3/4 of the owl's height
    text = _mask(word, WORD_FG, ws)
    shadow = _mask(word, WORD_SHADOW, ws)
    pad = scale * 3
    w = pad + len(owl[0]) + pad + len(text[0]) + ws // 2 + pad
    h = pad + max(len(owl), len(text)) + pad
    img = _blank(w, h, PANEL_BG)
    edge = max(1, scale // 2)
    for y in range(h):
        for x in range(w):
            if x < edge or y < edge or x >= w - edge or y >= h - edge:
                img[y][x] = PANEL_EDGE
    # round the panel's corners off by one cell
    for (cx, cy) in ((0, 0), (w - edge, 0), (0, h - edge), (w - edge, h - edge)):
        for y in range(cy, cy + edge):
            for x in range(cx, cx + edge):
                img[y][x] = (0, 0, 0, 0)
    _blit(img, owl, pad, pad)
    tx = pad + len(owl[0]) + pad
    ty = pad + (len(owl) - len(text)) // 2
    _blit(img, shadow, tx + ws // 2, ty + ws // 2)
    _blit(img, text, tx, ty)
    return img


# -- PNG and SVG ----------------------------------------------------------------------

def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(img: Pixels) -> bytes:
    """An 8-bit RGBA PNG (filter 0 on every row) of ``img``."""
    h = len(img)
    w = len(img[0]) if h else 0
    raw = bytearray()
    for row in img:
        raw.append(0)
        for px in row:
            raw.extend(px)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _chunk(b"IEND", b""))


def _write_bytes(path: str, data: bytes) -> str:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def write_png(path: str, scale: int = 16) -> str:
    """The owl as a transparent RGBA PNG, ``scale`` px per sprite pixel."""
    return _write_bytes(path, encode_png(pixels(SPRITE, scale)))


def write_banner_png(path: str, scale: int = 8) -> str:
    """The owl and the ``POLIS`` wordmark as a PNG."""
    return _write_bytes(path, encode_png(banner_pixels(scale)))


def svg(scale: int = 16) -> str:
    """The owl as SVG: one ``<rect>`` per opaque pixel, crisp edges."""
    w, h = WIDTH * scale, HEIGHT * scale
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {WIDTH} {HEIGHT}" shape-rendering="crispEdges">',
             f"<title>{NAME}, the Polis owl</title>"]
    for y, row in enumerate(SPRITE):
        for x, c in enumerate(row):
            r, g, b, a = PALETTE[c]
            if a:
                parts.append(f'<rect x="{x}" y="{y}" width="1" height="1" fill="#{r:02x}{g:02x}{b:02x}"/>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_svg(path: str, scale: int = 16) -> str:
    return _write_bytes(path, svg(scale).encode("utf-8"))


# -- terminal ------------------------------------------------------------------------

RESET = "\x1b[0m"


def color_allowed(stream: Optional[TextIO] = None) -> bool:
    """True when ``stream`` (default stdout) is a terminal and NO_COLOR is unset."""
    if os.environ.get("NO_COLOR"):
        return False
    stream = stream if stream is not None else sys.stdout
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _fg(c: RGBA) -> str:
    return f"\x1b[38;2;{c[0]};{c[1]};{c[2]}m"


def _bg(c: RGBA) -> str:
    return f"\x1b[48;2;{c[0]};{c[1]};{c[2]}m"


def halfblocks(img: Pixels) -> list[str]:
    """24-bit colour lines, two pixel rows per text row: ``▀`` with the
    upper pixel as foreground and the lower one as background."""
    lines = []
    for y in range(0, len(img), 2):
        top = img[y]
        bot = img[y + 1] if y + 1 < len(img) else [(0, 0, 0, 0)] * len(top)
        s = ""
        for t, b in zip(top, bot):
            if t[3] and b[3]:
                s += _fg(t) + _bg(b) + "▀"
            elif t[3]:
                s += RESET + _fg(t) + "▀"
            elif b[3]:
                s += RESET + _fg(b) + "▄"
            else:
                s += RESET + " "
        lines.append(s + RESET)
    return lines





def _shade(c: RGBA) -> str:
    if not c[3]:
        return " "
    lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0
    if lum < 0.25:
        return "#"
    if lum < 0.5:
        return "@"
    if lum < 0.75:
        return "+"
    return "-"


def plain(img: Pixels) -> list[str]:
    """ASCII: each pixel two characters wide, one text row per pixel row."""
    return ["".join(_shade(px) * 2 for px in row).rstrip() for row in img]


def render_ansi(scale: int = 1, color: bool = True, stream: Optional[TextIO] = None) -> str:
    """The owl for a terminal. Colour half blocks when ``color`` and the
    stream allows colour (a terminal, NO_COLOR unset); else plain ASCII."""
    img = pixels(SPRITE, scale)
    lines = halfblocks(img) if (color and color_allowed(stream)) else plain(img)
    return "\n".join(lines) + "\n"


def _word_lines(color: bool) -> list[str]:
    grid = word_grid("POLIS")
    if not color:
        return [row.replace(".", " ").rstrip() for row in grid]
    img = _mask(grid, PALETTE["e"], 1)
    return halfblocks(img)


def _visible_len(s: str) -> int:
    n, i = 0, 0
    while i < len(s):
        if s[i] == "\x1b":
            j = s.find("m", i)
            i = len(s) if j < 0 else j + 1
            continue
        n += 1
        i += 1
    return n


def banner(version: str = "", color: Optional[bool] = None, stream: Optional[TextIO] = None) -> str:
    """The owl beside the ``POLIS`` wordmark, the tagline and the version.

    ``color=None`` decides from ``stream`` (default stdout) and NO_COLOR."""
    use = color_allowed(stream) if color is None else bool(color)
    owl = halfblocks(pixels()) if use else plain(pixels())
    word = _word_lines(use)
    bold = "\x1b[1m" if use else ""
    dim = "\x1b[2m" if use else ""
    reset = RESET if use else ""
    right = list(word) + [""]
    right.append(f"{bold}{TAGLINE}{reset}")
    if version:
        right.append(f"{dim}v{version} · {NAME} the owl keeps watch{reset}")
    top = max(0, (len(owl) - len(right)) // 2)
    right = [""] * top + right
    width = max(_visible_len(s) for s in owl)
    lines = []
    for i in range(max(len(owl), len(right))):
        left = owl[i] if i < len(owl) else ""
        txt = right[i] if i < len(right) else ""
        if txt:
            lines.append(left + " " * (width - _visible_len(left)) + "   " + txt)
        else:
            lines.append(left if use else left.rstrip())
    return "\n".join(lines) + "\n"


# -- python -m polis.mascot ---------------------------------------------------------------

def write_assets(directory: str, scale: int = 16) -> list[str]:
    return [write_png(os.path.join(directory, "mascot.png"), scale),
            write_svg(os.path.join(directory, "mascot.svg"), scale),
            write_banner_png(os.path.join(directory, "mascot-banner.png"), max(1, scale // 2))]


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polis.mascot", description=__doc__.splitlines()[0])
    ap.add_argument("--write", metavar="DIR", help="write mascot.png, mascot.svg and mascot-banner.png")
    ap.add_argument("--scale", type=int, default=16, help="PNG/SVG pixels per sprite pixel (default 16)")
    ap.add_argument("--banner", action="store_true", help="print the banner instead of the owl")
    ap.add_argument("--no-color", action="store_true", help="plain ASCII")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.write:
        for p in write_assets(a.write, a.scale):
            print(f"wrote {p}")
        return 0
    if a.banner:
        from . import __version__
        sys.stdout.write(banner(__version__, color=False if a.no_color else None))
    else:
        sys.stdout.write(render_ansi(color=not a.no_color))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
