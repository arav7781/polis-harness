"""The README banner: a night sky of sub-agents that comes together into one owl.

    python docs/assets/make_banner.py [--out docs/assets]      # needs numpy and Pillow

Writes ``polis-banner.gif`` (the loop) and ``polis-banner.png`` (its finished frame, for readers who
prefer reduced motion). Everything is computed from Glaux's sprite in ``polis/mascot.py``: every
pixel of the owl is one agent.

The story, in one loop:

1. eighteen teams of agents drift like constellations, passing messages along faint lines;
2. the lead agent (a pixel of the owl's eye) calls; the call spreads as a ring;
3. as it reaches each team, its agents fly in and settle, branch and feet first, eyes last;
4. one agent freezes on the way. Another takes over its place. The frozen one wakes late, and the owl
   turns it away: a stale worker cannot overwrite finished work;
5. the owl wakes, the wordmark pours out of it, it blinks;
6. the agents go back to their constellations, where the loop began.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from polis.mascot import PALETTE, SPRITE, word_grid  # noqa: E402

W, H, FPS = 1680, 720, 20
ROWS, PER_ROW = 3, 6
TEAMS = ROWS * PER_ROW
CELL = 28                                 # one sprite pixel, assembled
OX, OY = 84, 80                           # the owl's top left corner
WX, WY, WCELL = 732, 212, 30              # the wordmark
SKY = (20, 13, 28)
PANEL = (30, 20, 41)
CREAM, AMBER, GREY, RED = (250, 238, 214), (246, 185, 43), (112, 104, 120), (222, 84, 74)
REMAP = {"o": (92, 64, 110), "n": (24, 14, 30), "v": (128, 92, 156)}     # the outline must show at night
T_CALL, T_FLY, T_WORD, T_OPEN, T_OUT, T_END = 1.7, 2.0, 5.7, 5.5, 9.6, 11.4
FRAMES = round(T_END * FPS)


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def out_back(x: float) -> float:
    x = min(1.0, max(0.0, x)) - 1
    return 1 + 2.1 * x ** 3 + 1.1 * x ** 2


def mix(a, b, t):
    return tuple(round(p + (q - p) * t) for p, q in zip(a, b))


class Agent:
    """One pixel: a home in its team's constellation, and a place in the picture."""

    def __init__(self, rng, color, tx, ty, size, team, order):
        self.color, self.tx, self.ty, self.size, self.team = color, tx, ty, size, team
        self.r = 20 + 96 * math.sqrt(rng.random())
        self.a = rng.random() * math.tau
        self.turn = rng.choice((-1, 1))                  # whole turns per loop, so the loop closes
        self.bob = rng.random() * math.tau
        self.small = rng.choice((7, 8, 8, 10))
        self.start = T_FLY + order
        self.dur = 0.95 + 0.35 * rng.random()
        self.bend = rng.uniform(-1, 1) * 120
        self.leave = T_OUT + rng.random() * 0.45

    def home(self, t: float, hubs) -> tuple[float, float]:
        ph = math.tau * t / T_END
        hx, hy = hubs[self.team]
        a = self.a + self.turn * ph
        return (hx + 10 * math.sin(ph + self.team) + self.r * 1.25 * math.cos(a),
                hy + 7 * math.cos(ph * 2 + self.team) + self.r * 0.62 * math.sin(a) + 4 * math.sin(2 * ph + self.bob))

    def at(self, t: float, hubs) -> tuple[float, float, float, float]:
        """(x, y, size, how settled 0..1) at time t; x, y is the pixel's centre."""
        hx, hy = self.home(t, hubs)
        k = ease((t - self.start) / self.dur)
        if t > self.leave:
            k = 1 - ease((t - self.leave) / (T_END - 0.05 - self.leave))
        dx, dy = self.tx - hx, self.ty - hy
        d = math.hypot(dx, dy) or 1
        s = math.sin(math.pi * k) * self.bend * min(1, d / 400)
        return hx + dx * k - dy / d * s, hy + dy * k + dx / d * s, self.small + (self.size - self.small) * k ** 3, k


def build(rng):
    hubs = [(236 + 232 * (i % PER_ROW) + (26 if i // PER_ROW % 2 else -26) + rng.uniform(-24, 24),
             150 + 210 * (i // PER_ROW) + rng.uniform(-22, 22)) for i in range(TEAMS)]
    owl, eyes = [], []
    n = len(SPRITE)
    for y, row in enumerate(SPRITE):
        for x, c in enumerate(row):
            if c == ".":
                continue
            col = REMAP.get(c, PALETTE[c][:3])
            face = 4 <= y <= 9 and c in "wens"
            order = 0.12 + (n - 1 - y) / n * 1.55 + (0.75 if face else 0) + rng.random() * 0.35
            a = Agent(rng, col, OX + x * CELL + CELL / 2, OY + y * CELL + CELL / 2, CELL, rng.randrange(TEAMS), order)
            a.cell = (x, y, c)
            (eyes if face else owl).append(a)
    word = []
    grid = word_grid("POLIS")
    for y, row in enumerate(grid):
        for x, c in enumerate(row):
            if c == "#":
                a = Agent(rng, CREAM, WX + x * WCELL + WCELL / 2, WY + y * WCELL + WCELL / 2, WCELL, rng.randrange(TEAMS), 0)
                a.wait = T_WORD + x / len(row) * 0.75 + rng.random() * 0.15
                word.append(a)
    return hubs, owl, eyes, word


def lids(t: float) -> float:
    """How open the eyes are."""
    if t < T_OPEN:
        return 0.0
    v = min(1.0, (t - T_OPEN) / 0.18)
    for b in (7.15, 8.75, 8.98):
        v = min(v, abs(t - b) / 0.085)
    return min(1.0, v)


def frame(i: int, hubs, owl, eyes, word, font, stars) -> Image.Image:
    t = i / FPS
    im = Image.new("RGB", (W, H), SKY)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, W - 5, H - 5), 22, fill=PANEL)
    for sx, sy, ph in stars:                              # far stars, one whole twinkle per loop or two
        v = 0.5 + 0.5 * math.sin(math.tau * t / T_END * ph[1] + ph[0])
        d.rectangle((sx, sy, sx + 1, sy + 1), fill=mix(PANEL, (120, 100, 146), 0.25 + 0.5 * v))

    def px(x, y, s, col):
        s = max(1, round(s))
        x0, y0 = round(x - s / 2), round(y - s / 2)
        d.rectangle((x0, y0, x0 + s - 1, y0 + s - 1), fill=col)

    agents = owl + eyes
    pos = [a.at(t, hubs) for a in agents]
    calm = [k < 0.02 for *_, k in pos]
    # messages between neighbours of a team, while they are home
    teams: dict = {}
    for a, p, c in zip(agents, pos, calm):
        if c:
            teams.setdefault(a.team, []).append((a, p))
    for tm, members in teams.items():
        members.sort(key=lambda m: m[0].a)
        step = max(1, len(members) // 9)
        ring = members[::step]
        for j in range(len(ring)):
            (a, p), (_, q) = ring[j], ring[(j + 1) % len(ring)]
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 210:
                d.line((p[0], p[1], q[0], q[1]), fill=mix(PANEL, (150, 118, 176), 0.32))
                f = (t * 0.9 + a.bob) % 1.0
                px(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, 2, mix(PANEL, AMBER, 0.8))
    # the call: a ring of square sparks from the lead agent
    lead = next(a for a in eyes if a.cell[2] == "e")
    lx, ly = lead.home(T_CALL, hubs)
    if T_CALL - 0.5 < t < T_CALL + 1.15:
        q = (t - T_CALL)
        if q > 0:
            rad = q * 1400
            fade = max(0.0, 1 - q / 1.15)
            for m in range(120):
                an = math.tau * m / 120
                x, y = lx + rad * math.cos(an), ly + rad * math.sin(an)
                if 10 < x < W - 10 and 10 < y < H - 10:
                    px(x, y, 3 if m % 2 else 4, mix(PANEL, AMBER, 0.75 * fade))

    # who freezes, who takes over, and the late one that is turned away
    frozen = next(a for a in owl if a.cell[:2] == (11, 13))
    spare = Agent(random.Random(5), frozen.color, frozen.tx, frozen.ty, CELL, 7, 0)
    spare.start, spare.dur, spare.bend = 4.35, 0.8, 90
    f_at = frozen.start + frozen.dur * 0.52
    fx, fy, _, _ = frozen.at(f_at, hubs)

    order = sorted(range(len(agents)), key=lambda j: pos[j][3])
    open_ = lids(t)
    for j in order:
        a = agents[j]
        x, y, s, k = pos[j]
        if a is frozen and f_at <= t < T_OUT:
            continue
        col = a.color
        if k < 0.02:
            tw = 0.62 + 0.38 * math.sin(math.tau * 3 * t / T_END + a.bob)
            base = a.color if sum(a.color) > 170 else (124, 90, 150)
            col = mix(PANEL, base, tw)
            hit = t - T_CALL - math.hypot(x - lx, y - ly) / 1400
            if 0 < hit < 0.22:
                col = mix(CREAM, col, hit / 0.22)
        elif k < 0.97:                                    # in flight: a short tail
            for back, al in ((0.10, 0.16), (0.05, 0.34)):
                bx, by, bs, bk = a.at(t - back, hubs)
                px(bx, by, max(2, bs * 0.6), mix(PANEL, a.color, al))
            col = mix(a.color, CREAM, 0.25) if sum(a.color) > 170 else (124, 90, 150)
        land = t - (a.start + a.dur * 0.97)
        if 0 <= land < 0.13 and k > 0.9:                  # checked in: one bright beat
            col = CREAM
        if k > 0.97 and a in eyes and t < T_OUT:          # eyelids
            cx, cy, c = a.cell
            row = cy - 4                                  # 0..5
            if open_ < 1 and (row < (1 - open_) * 6):
                col = (184, 134, 88) if row != 3 or open_ > 0.4 else (110, 72, 49)
        px(x, y, s, col)
    if a_lead := (T_CALL - 0.55 < t < T_FLY + 0.2):
        v = 0.5 + 0.5 * math.sin((t - T_CALL) * 18)
        hx, hy = lead.home(t, hubs)
        px(hx, hy, 11 + 4 * v * a_lead, mix(AMBER, CREAM, v * 0.6))

    if f_at <= t < T_OUT:
        dead = t - f_at
        if t < 6.55:
            shake = 0
            grey = mix(frozen.color, GREY, min(1, dead / 0.2))
            if t < 6.0:
                px(fx, fy + 10 * ease(dead / 1.2), 9, grey)
                if dead > 0.35 and int(dead * 5) % 2 == 0 and t < 4.6:
                    px(fx, fy + 10 * ease(dead / 1.2) - 13, 3, RED)       # its lease runs out
            else:                                         # awake again, too late
                q = (t - 6.0) / 0.55
                tx, ty = OX + 21.2 * CELL, frozen.ty
                y0 = fy + 10
                if q < 0.55:
                    e = ease(q / 0.55)
                    px(fx + (tx - fx) * e, y0 + (ty - y0) * e, 9, frozen.color)
                else:
                    e = (q - 0.55) / 0.45
                    px(tx + 70 * e, ty + 60 * e * e, 9 * (1 - 0.5 * e), mix(RED, PANEL, e * 0.85))
                    if e < 0.8:                           # the fence: a short column of light
                        for g in range(-3, 4):
                            px(OX + 20.7 * CELL, ty + g * 11, 5, mix(AMBER, PANEL, e))
        x, y, s, k = spare.at(t, hubs)
        if t >= spare.start - 0.05:
            col = CREAM if 0 <= t - (spare.start + spare.dur * 0.97) < 0.18 else spare.color
            px(x, y, s, col)

    # the wordmark pours out of the owl
    for a in word:
        if t < a.wait:
            continue
        k = (t - a.wait) / 0.62
        sx, sy = OX + 10 * CELL, OY + 13 * CELL
        if t > a.leave:
            q = ease((t - a.leave) / (T_END - 0.05 - a.leave))
            hx, hy = a.home(t, hubs)
            x, y = a.tx + (hx - a.tx) * q, a.ty + (hy - a.ty) * q
            if q < 0.98:
                px(x, y, WCELL * (1 - q) ** 1.5 + 1, mix(CREAM, PANEL, q ** 1.5))
            continue
        e = out_back(k)
        x, y = sx + (a.tx - sx) * e, sy + (a.ty - sy) * e - math.sin(math.pi * min(1, k)) * 60
        if k >= 1:
            px(x + 8, y + 8, WCELL, (150, 98, 28))
    for a in word:
        if t < a.wait or t > a.leave:
            continue
        k = (t - a.wait) / 0.62
        e = out_back(k)
        sx, sy = OX + 10 * CELL, OY + 13 * CELL
        x, y = sx + (a.tx - sx) * e, sy + (a.ty - sy) * e - math.sin(math.pi * min(1, k)) * 60
        px(x, y, 5 + (WCELL - 5) * min(1, max(0, k)), AMBER if k < 0.8 else CREAM)

    # the tagline, typed
    line = "many agents. one mind."
    if T_WORD + 1.2 < t < T_OUT + 0.3:
        n = int((t - T_WORD - 1.2) * 24)
        fade = min(1.0, max(0.0, (T_OUT + 0.3 - t) / 0.3))
        d.text((WX + 2, WY + 7 * WCELL + 34), line[:n], font=font, fill=mix(PANEL, (205, 184, 214), fade))
        if n <= len(line) + 6 and int(t * 6) % 2 == 0 and fade == 1:
            x = WX + 6 + d.textlength(line[:n], font=font)
            d.rectangle((x, WY + 7 * WCELL + 42, x + 17, WY + 7 * WCELL + 84), fill=AMBER)
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--sheet", default="", help="also write a contact sheet of frames here")
    a = ap.parse_args(argv)
    rng = random.Random(29)
    hubs, owl, eyes, word = build(rng)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 44)
    stars = [(rng.randrange(16, W - 16), rng.randrange(14, H - 14), (rng.random() * math.tau, rng.choice((1, 2))))
             for _ in range(220)]
    frames = [frame(i, hubs, owl, eyes, word, font, stars) for i in range(FRAMES)]
    out = Path(a.out)
    still = frames[round(8.2 * FPS)]
    still.save(out / "polis-banner.png", optimize=True)
    # one palette for the whole loop, taken from frames across it; no dithering, so flat areas stay flat
    strip = Image.new("RGB", (W, H * 12))
    for j in range(12):
        strip.paste(frames[j * (FRAMES - 1) // 11], (0, H * j))
    pal = strip.quantize(127, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out / "polis-banner.gif", save_all=True, append_images=q[1:], duration=1000 // FPS, loop=0,
              optimize=False, disposal=1)
    if a.sheet:
        ks = [0, 37, 40, 58, 72, 92, 108, 126]
        sh = Image.new("RGB", (W * 2, H * 4))
        for j, k in enumerate(ks):
            sh.paste(frames[min(k, FRAMES - 1)], (W * (j % 2), H * (j // 2)))
        sh.save(a.sheet)
    print(f"{FRAMES} frames, {(out / 'polis-banner.gif').stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
