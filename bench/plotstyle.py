"""One look for every benchmark chart in this repo.

Static PNGs for the README, light mode. Rules (from the data-viz method we
follow): categorical colours in a fixed order, the same system always gets
the same colour (Polis is slot 1 everywhere), one y-axis per chart, thin
marks (2px lines, 8px markers, bars with rounded look and a 2px white gap),
recessive grid, a legend for two or more series plus direct labels at line
ends when there are four or fewer, text in text colours (never series
colours), and the numbers also go into a markdown table next to the chart.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

#: validated categorical palette, light mode, in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

#: fixed system -> slot assignment, so colours never move between charts
SYSTEM_ORDER = ["Polis", "LangGraph", "AutoGen", "CrewAI", "OpenAI Agents SDK",
                "Plain asyncio", "BM25", "No memory"]

#: the palette has 8 slots and all 8 are taken, so a system added later shares the
#: slot of one that never appears in the same chart: BM25 is drawn only in the
#: memory-benchmark charts (MEMORY.md) and No memory only in the LoCoMo answer charts;
#: OpenCode and DeepSeek Harness only in the harness and goal charts (HARNESSES.md, GOAL.md, SLM.md). ``check_distinct`` guards a chart against a clash.
SHARED_SLOTS = {"OpenCode": "BM25", "DeepSeek Harness": "No memory"}


def check_distinct(systems) -> None:
    """Raise if two different systems of one chart would get the same colour."""
    seen: dict = {}
    for s in systems:
        c = color(s)
        if c in seen and seen[c] != s:
            raise ValueError(f"{s} and {seen[c]} share a colour in one chart")
        seen[c] = s


#: baselines that are not harnesses: grey
GREYS = {"Keyword search, no harness": "#8c8c8c"}


def color(system: str) -> str:
    """The colour of a system. Unknown names take the next free slot."""
    if system in GREYS:
        return GREYS[system]
    if system in SHARED_SLOTS:
        return color(SHARED_SLOTS[system])
    if system not in SYSTEM_ORDER:
        SYSTEM_ORDER.append(system)
    i = SYSTEM_ORDER.index(system)
    if i >= len(SLOTS):
        raise ValueError("more than 8 series: fold extras into 'Other' or use small multiples")
    return SLOTS[i]


def setup(width: float = 7.2, height: float = 4.2):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "font.family": "DejaVu Sans",
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
    })
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    ax.set_axisbelow(True)
    return fig, ax


def line(ax, x, y, system: str, label_end: bool = True, color_of: str = "", **kw):
    """A 2px line with 8px markers; optional direct label at its end (text colour).
    ``color_of``: draw in another system's colour (a variant of it, e.g. "Polis
    (HTTP)" in Polis's colour, told apart by ``linestyle``)."""
    c = color(color_of or system)
    ax.plot(x, y, color=c, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
            label=system, **kw)
    if label_end and len(x):
        ax.annotate(system, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)


def bars(ax, labels, values, systems=None, fmt="{:,.0f}", horizontal=False):
    """Bars with a 2px white gap between them and a value label on each."""
    systems = systems or labels
    cols = [color(s) for s in systems]
    if horizontal:
        b = ax.barh(labels, values, color=cols, edgecolor=SURFACE, linewidth=2, height=0.62)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    else:
        b = ax.bar(labels, values, color=cols, edgecolor=SURFACE, linewidth=2, width=0.62)
        ax.grid(axis="x", visible=False)
    for rect, v in zip(b, values):
        if horizontal:
            ax.annotate(fmt.format(v), (rect.get_width(), rect.get_y() + rect.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
        else:
            ax.annotate(fmt.format(v), (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    return b


def save(fig, path: str, note: str = ""):
    """Save with a small grey footnote (what was measured, on what)."""
    bottom = 0.0
    if note:
        fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
        # reserve room for every line of the footnote (7.5 pt text, ~0.14 in a line)
        bottom = min(0.3, (0.06 + 0.14 * (note.count("\n") + 1)) / fig.get_figheight())
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# -- logos --------------------------------------------------------------------
#
# Each system's logo next to its name, so a reader finds it at a glance.
# Files and their sources: bench/logos/ (see NOTICE.md: the logos are their
# owners' trademarks, used only to identify each project; no affiliation or
# endorsement). A system without a logo (the plain-asyncio baseline, BM25,
# ...) keeps its text label only.

import os as _os  # noqa: E402

LOGO_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "logos")
_LOGO_FILES = {"Polis": "polis.png", "LangGraph": "langgraph.png", "AutoGen": "autogen.png",
               "CrewAI": "crewai.png", "OpenAI Agents SDK": "agents.png", "OpenCode": "opencode.png",
               "DeepSeek Harness": "deepseek.png"}
_logo_cache: dict = {}


def logo_file(system: str):
    """The logo PNG of a system (a name that starts with a known system's name,
    like "Polis (core bundle)", gets that system's logo), or None."""
    for name, f in _LOGO_FILES.items():
        if system == name or system.startswith(name + " ") or system.startswith(name + "("):
            p = _os.path.join(LOGO_DIR, f)
            return p if _os.path.exists(p) else None
    return None


def _logo_image(system: str, size: float):
    from matplotlib.offsetbox import OffsetImage
    p = logo_file(system)
    if p is None:
        return None
    if p not in _logo_cache:
        import matplotlib.image as mpimg
        _logo_cache[p] = mpimg.imread(p)
    img = _logo_cache[p]
    return OffsetImage(img, zoom=size / max(img.shape[0], img.shape[1]))


def logo_ticks(ax, systems, axis: str = "x", size: float = 20):
    """Put each system's logo between the axis and its tick label.

    ``systems`` are the categories in tick order (the names given to
    :func:`bars`). ``size`` is the logo's side in points; the tick labels are
    moved out by that much, so labels of systems without a logo line up with
    the others."""
    import matplotlib.transforms as mtrans
    from matplotlib.offsetbox import AnnotationBbox
    gap = 4
    if axis == "x":
        ax.tick_params(axis="x", pad=size + 2 * gap)
        trans = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    else:
        ax.tick_params(axis="y", pad=size + 2 * gap)
        trans = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
    for i, system in enumerate(systems):
        im = _logo_image(system, size)
        if im is None:
            continue
        xy, box = ((i, 0), (0, -(size / 2 + gap))) if axis == "x" else ((0, i), (-(size / 2 + gap), 0))
        ax.add_artist(AnnotationBbox(im, xy, xycoords=trans, xybox=box, boxcoords="offset points",
                                     frameon=False, annotation_clip=False, zorder=5))


def logo_at(ax, x, y, system: str, size: float = 16, dx: float = 0, dy: float = 0):
    """A system's logo at a data point (e.g. at a line's end), offset by
    (dx, dy) points. Does nothing for a system without a logo."""
    from matplotlib.offsetbox import AnnotationBbox
    im = _logo_image(system, size)
    if im is None:
        return
    ax.add_artist(AnnotationBbox(im, (x, y), xybox=(dx, dy), boxcoords="offset points", frameon=False,
                                 annotation_clip=False, zorder=5))



def logo_legend(ax, loc: str = "upper left", **kw):
    """A legend whose entries show each system's line mark followed by its logo
    (systems without a logo keep only the mark). Use for line charts, where
    logos at the line ends would collide."""
    from matplotlib.image import BboxImage
    from matplotlib.legend_handler import HandlerLine2D
    from matplotlib.transforms import Bbox, TransformedBbox

    class _Handler(HandlerLine2D):
        def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
            line_w = width * 0.5
            arts = super().create_artists(legend, orig, xdescent, ydescent, line_w, height, fontsize, trans)
            p = logo_file(orig.get_label())
            if p is not None:
                if p not in _logo_cache:
                    import matplotlib.image as mpimg
                    _logo_cache[p] = mpimg.imread(p)
                side = height * 1.2
                x0 = -xdescent + line_w + width * 0.12
                y0 = -ydescent + (height - side) / 2
                img = BboxImage(TransformedBbox(Bbox([[x0, y0], [x0 + side, y0 + side]]), trans))
                img.set_data(_logo_cache[p])
                arts.append(img)
            return arts

    handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, loc=loc, handler_map={h: _Handler() for h in handles},
                     handlelength=4.0, handleheight=1.2, labelspacing=0.6, **kw)
