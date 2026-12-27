"""The look of the README figures: Source Serif 4 (in ``fonts/``, SIL Open Font License), warm greys, two signal colours."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as Outline

FONTS = Path(__file__).resolve().parent / "fonts"
ASSETS = Path(__file__).resolve().parents[2] / "docs" / "assets"
WIDTH = 8.4  # inches; about 2.2 times the README column at 220 dpi

INK, TEXT, MUTED, RULE, PALE = "#2a211a", "#5a4e45", "#8a7d70", "#e6dfd8", "#d9d1c8"
CORRECT, WRONG, FOCUS = "#2f6db0", "#d4566a", "#dd9a14"
PANEL = {"plain": "#faf8f5", CORRECT: "#e9f1fa", WRONG: "#fbeef0", FOCUS: "#fdf4e1"}

CHECK = Outline([(-0.62, -0.02), (-0.16, -0.5), (0.68, 0.5)], [Outline.MOVETO, Outline.LINETO, Outline.LINETO])
CROSS = Outline([(-0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5)], [1, 2, 1, 2])


def canvas(height: float):
    """A blank drawing area, 100 units wide and ``100 * height / WIDTH`` units tall."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for file in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(str(file))
    mpl.rcParams.update({"font.family": "Source Serif 4", "font.size": 10.5, "text.color": INK, "pdf.fonttype": 42,
                         "lines.solid_capstyle": "round", "savefig.facecolor": "white", "mathtext.fontset": "custom",
                         "mathtext.rm": "Source Serif 4", "mathtext.it": "Source Serif 4:italic",
                         "mathtext.bf": "Source Serif 4:bold"})  # fmt: skip
    figure = plt.figure(figsize=(WIDTH, height))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, 100), ylim=(0, 100 * height / WIDTH))
    axes.axis("off")
    return figure, axes


def save(figure, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(ASSETS / f"{name}.{extension}", dpi=220)
    plt.close(figure)


def verdict_mark(
    axes, x: float, y: float, verdict: int, size: float = 11, alpha: float = 1.0, zorder: float = 5
) -> None:
    """A round mark: a check on blue for correct, a cross on red for incorrect, an empty ring for not judged."""
    colour = {1: CORRECT, -1: WRONG, 0: "white"}[verdict]
    edge = PALE if verdict == 0 else "white"
    axes.plot(x, y, "o", ms=size, mfc=colour, mec=edge, mew=1.3, alpha=alpha, zorder=zorder)
    if verdict:
        mark = CHECK if verdict == 1 else CROSS
        axes.plot(x, y, marker=mark, ms=size * 0.48, mec="white", mfc="none", mew=1.5, alpha=alpha, zorder=zorder + 1)


def words(axes, x: float, y: float, *lines: str, size: float = 10.5, middle: bool = False, step: float = 2.9, **style):
    """Text from baseline ``y`` downwards; with ``middle`` the line is centred on ``y``, as next to a mark."""
    if middle:
        y -= 0.3 * size * 100 / (72 * WIDTH)
    return [axes.text(x, y - step * i, line, fontsize=size, va="baseline", **style) for i, line in enumerate(lines)][0]


def panel(axes, x: float, y: float, width: float, height: float, colour: str = "plain", radius: float = 1.4) -> None:
    shape = f"round,pad=0,rounding_size={radius}"
    axes.add_patch(
        FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor=PANEL[colour], edgecolor="none", zorder=0)
    )


def arrow(axes, start, end, colour: str = MUTED, width: float = 1.4, bend: str = "arc3,rad=0") -> None:
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>,head_length=5,head_width=3", connectionstyle=bend,
                                   color=colour, lw=width, shrinkA=1, shrinkB=1, mutation_scale=1, zorder=3))  # fmt: skip
