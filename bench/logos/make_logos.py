"""Resize Polis's owl (studio/public/glaux.png) to the 128 px logo the charts use.

    /home/claude/benchenv/bin/python bench/logos/make_logos.py

The other logos are rasterized from SVG by make_logos.mjs (headless Chromium).
"""
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

im = Image.open(REPO / "studio" / "public" / "glaux.png").convert("RGBA")
im.resize((128, 128), Image.LANCZOS).save(HERE / "polis.png")
print("wrote", HERE / "polis.png")
