"""The still figures of the README: docs/assets/pipeline and docs/assets/reported, as PNG and PDF."""

from __future__ import annotations

import numpy as np
from style import CORRECT, FOCUS, INK, MUTED, PALE, RULE, TEXT, WRONG, arrow, canvas, panel, save, verdict_mark, words

from verdicttree.claims import test_claim

COLOUR = {1: CORRECT, -1: WRONG, 0: PALE}


def heading(axes, x: float, y: float, letter: str, title: str, rest: str = "") -> None:
    axes.plot(x + 1.1, y, "o", ms=17, color=INK)
    words(axes, x + 1.1, y - 0.02, letter, middle=True, color="white", weight="bold", size=10.5, ha="center")
    text = words(axes, x + 3.6, y, title, middle=True, weight="bold", size=12.5)
    width = text.get_window_extent(axes.figure.canvas.get_renderer()).width / axes.figure.bbox.width * 100
    words(axes, x + 4.8 + width, y, rest, middle=True, size=10.2, color=MUTED)


def branch(axes, start: tuple, end: tuple, verdict: int) -> None:
    (x0, y0), (x1, y1) = start, end
    t = np.linspace(0, 1, 40)
    axes.plot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * (3 * t**2 - 2 * t**3), color=COLOUR[verdict], lw=2, zorder=2)
    verdict_mark(axes, x1, y1, verdict, 10.5)


def search(axes) -> None:
    panel(axes, 0.8, 41, 41.5, 36)
    heading(axes, 3, 73.4, "a", "Search", "for solutions, right and wrong")
    root, chosen, rows = (5.5, 58.2), (15, 58.2), (65.6, 58.2, 50.8)
    axes.plot(*root, "o", ms=8, color=INK, zorder=5)
    axes.plot([root[0], chosen[0]], [root[1], chosen[1]], color=FOCUS, lw=7, alpha=0.32, zorder=1)
    for y, verdict in zip(rows, (-1, 1, 1)):
        branch(axes, root, (15, y), verdict)
    for y, verdict in zip(rows, (1, 1, -1)):  # every new step is solved to the end
        branch(axes, chosen, (23.5, y), verdict)
        axes.plot([23.5, 34.5], [y, y], color=CORRECT, lw=2, ls=(0, (1.2, 1.6)), zorder=2)
        verdict_mark(axes, 29, y, 1, 10.5)
        verdict_mark(axes, 34.5, y, 1, 10.5)
        answer = "right" if verdict == 1 else "wrong"
        words(axes, 36, y, answer, middle=True, weight="semibold", size=10, color=COLOUR[verdict])
    for x, word in ((10.2, "select"), (19.2, "expand"), (29.2, "solve on")):
        words(axes, x, 46.6, word, ha="center", size=10.2, color=TEXT)
    axes.plot([34.5, 24.4], [44.1, 44.1], color=FOCUS, lw=1.5)
    arrow(axes, (15.1, 44.1), (5, 44.1), FOCUS, 1.5)
    words(axes, 19.8, 44.1, "pass back", middle=True, ha="center", size=10.2, color=FOCUS)


def check(axes) -> None:
    panel(axes, 44.6, 41, 54.6, 36)
    heading(axes, 46.8, 73.4, "b", "Check", "every step, with a tool")
    claim = "6*5/2 == 16"
    _, found = test_claim(claim)  # what the package really answers
    report = found.split(": ")[1].replace("FALSE", "false")
    words(axes, 47.5, 67.6, "the step", size=9.4, color=MUTED)
    words(axes, 47.5, 64.2, "“Base 6 and height 5 give", "the area 6 · 5 / 2 = 16.”", size=10.6)
    arrow(axes, (69.5, 63.4), (74.3, 63.4))
    words(axes, 75.5, 67.6, "its claim, in SymPy", size=9.4, color=MUTED)
    words(axes, 75.5, 63.4, claim, middle=True, size=10.4, family="DejaVu Sans Mono")
    arrow(axes, (81.6, 60.9), (81.6, 56.3))
    words(axes, 75.5, 53, "SymPy", middle=True, weight="bold", size=11, color=WRONG)
    words(axes, 75.5, 48.8, report, size=10.2, color=TEXT)
    arrow(axes, (74.3, 53), (69.5, 53))
    words(axes, 47.5, 53, "Judge model", middle=True, weight="bold", size=11)
    verdict_mark(axes, 65.4, 53, -1, 12)
    words(axes, 47.5, 48.8, "reads the step and the report,", "and weighs setup and logic", size=10.2, color=TEXT)


def label(axes) -> None:
    panel(axes, 0.8, 1.2, 60.2, 37.2)
    heading(axes, 3, 34.8, "c", "Label", "only where the steps and the answer agree")
    rows = [
        ([1, 1, 1, 1], 1, 4, "every step is used"),
        ([1, 1, -1, 1], -1, 3, "used up to the first mistake"),
        ([1, 1, 1, 1], -1, 0, "not used: a mistake was missed"),
        ([1, -1, 1, 1], 1, 0, "not used: probably a false alarm"),
    ]
    for x, word in ((3.2, "steps"), (20.8, "answer"), (32, "training data")):
        words(axes, x, 29.9, word, size=9.4, color=MUTED)
    for number, (verdicts, outcome, used, text) in enumerate(rows):
        y = 25.4 - 6.3 * number
        axes.plot([3, 58.8], [y + 3.15] * 2, color=RULE, lw=0.8)
        axes.plot([4.4, 17.6], [y, y], color=PALE, lw=1.6, zorder=1)
        for position, verdict in enumerate(verdicts):
            x = 4.4 + 4.4 * position
            axes.plot(x, y, "o", ms=11, color="#faf8f5", zorder=4)
            verdict_mark(axes, x, y, verdict, 10.5, alpha=1 if position < used else 0.28)
        answer = "right" if outcome == 1 else "wrong"
        words(axes, 20.8, y, answer, middle=True, weight="semibold", size=10.4, color=COLOUR[outcome])
        words(axes, 32, y, text, middle=True, size=10.4, color=INK if used else MUTED)


def train(axes) -> None:
    panel(axes, 63.2, 1.2, 36, 37.2)
    heading(axes, 65.4, 34.8, "d", "Train and test")
    words(axes, 66, 28.8, "Reward model", weight="bold", size=11, color=CORRECT)
    words(axes, 66, 25.2, "Qwen2.5-7B with LoRA learns to", "give a reason and a verdict", size=10.2, color=TEXT)
    axes.plot([66, 97], [18.6] * 2, color=RULE, lw=0.8)
    words(axes, 66, 14.2, "ProcessBench", weight="bold", size=11)
    words(axes, 66, 10.6, "Where is the first mistake?", size=10.2, color=TEXT)
    axes.plot([67.2, 67.2 + 5 * 4.6], [5.6, 5.6], color=PALE, lw=1.6, zorder=1)
    for position, verdict in enumerate((1, 1, 1, -1, 0, 0)):
        axes.plot(67.2 + 4.6 * position, 5.6, "o", ms=11, color="#faf8f5", zorder=4)
        verdict_mark(axes, 67.2 + 4.6 * position, 5.6, verdict, 10.5)


def pipeline() -> None:
    figure, axes = canvas(6.55)
    for part in (search, check, label, train):
        part(axes)
    save(figure, "pipeline")


def reported() -> None:
    """Average F1 on ProcessBench as printed in the GroundedPRM paper (arXiv:2510.14942), Tables 2 and 3."""
    samples = [10, 20, 30, 40]
    tree, human = [35.0, 36.4, 38.0, 39.7], [25.9, 32.7, 35.2, 39.0]
    figure, blank = canvas(3.3)
    top = 100 * 3.3 / 8.4
    words(blank, 3, top - 3.6, "Tree labels need fewer samples", weight="bold", size=12)
    words(blank, 3, top - 6.7, "average F1 on ProcessBench, by training samples", size=9.8, color=MUTED)
    words(blank, 60, top - 3.6, "Both signals are needed", weight="bold", size=12)
    words(blank, 60, top - 6.7, "average F1, labels made from ...", size=9.8, color=MUTED)

    axes = figure.add_axes((0.062, 0.125, 0.44, 0.60))
    for values, colour, away in ((tree, CORRECT, 8), (human, MUTED, -15)):
        axes.plot(samples, values, "-o", color=colour, lw=2.4, ms=7, mec="white", mew=1.4, clip_on=False, zorder=3)
        for x, value in zip(samples, values):
            place = {"textcoords": "offset points", "ha": "center", "fontsize": 9.4, "color": colour}
            axes.annotate(f"{value}", (x, value), (0, away), **place)
    axes.text(9, 38.9, "tree search (GroundedPRM)", color=CORRECT, weight="semibold", fontsize=10)
    axes.text(21.3, 28.6, "people (PRM800K)", color=TEXT, weight="semibold", fontsize=10)
    axes.set(xlim=(8, 42), ylim=(23, 42), xticks=samples, yticks=[25, 30, 35, 40])
    axes.set_xticklabels([f"{x}K" for x in samples])
    axes.grid(axis="y", color="#f1ece6", lw=0.9)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(RULE)
    axes.tick_params(length=0, colors=MUTED, labelsize=9.4, pad=5)

    bars = (("steps and answer", 39.7, CORRECT), ("steps only", 35.0, "#a9bfd8"), ("answer only", 1.7, "#a9bfd8"))
    for number, (name, value, colour) in enumerate(bars):
        y = 23.8 - 8.2 * number
        words(
            blank, 60, y + 2.5, name, size=10, color=TEXT if number else INK, weight="normal" if number else "semibold"
        )
        blank.barh(y, value / 40 * 30, height=2.7, left=60, color=colour, zorder=2)
        words(blank, 61.2 + value / 40 * 30, y, f"{value}", middle=True, size=10, color=INK)
    save(figure, "reported")


if __name__ == "__main__":
    pipeline()
    reported()
