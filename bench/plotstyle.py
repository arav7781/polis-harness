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


def color(system: str) -> str:
    """The colour of a system. Unknown names take the next free slot."""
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


def line(ax, x, y, system: str, label_end: bool = True, **kw):
    """A 2px line with 8px markers; optional direct label at its end (text colour)."""
    c = color(system)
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
    if note:
        fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
