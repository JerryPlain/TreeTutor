"""Set the paper figures of the README with LaTeX, as PDF and PNG in docs/assets.

``pipeline.tex`` and ``post_training.tex`` take their numbers from docs/demo/data/solver.json, which export_demo.py has
written from the runs; the numbers in ``reported.tex`` are those of the paper. Needs ``pdflatex`` with TikZ, and PyMuPDF
for the PNG.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs" / "assets"


def spread(heights: list[float], gap: float) -> list[float]:
    """Heights from the top down, moved apart as little as possible until neighbours are at least `gap` apart."""
    groups = [[height, 1] for height in heights]  # centre and size of the groups that touch each other
    i = 1
    while i < len(groups):
        (above, n), (below, m) = groups[i - 1], groups[i]
        if above - below >= gap * (n + m) / 2:
            i += 1
            continue
        groups[i - 1 : i + 1] = [[(n * above + m * below) / (n + m), n + m]]
        i = max(i - 1, 1)
    return [centre + gap * ((size - 1) / 2 - k) for centre, size in groups for k in range(size)]


def results() -> str:
    """The measured numbers as LaTeX macros: Easy for the short sums, Hard for the long ones."""
    data = json.loads((HERE.parents[1] / "docs/demo/data/solver.json").read_text())
    macros = {}
    for numbers, name in (("12", "Easy"), ("20", "Hard")):
        run, updates = data[numbers], data[numbers]["updates"]
        for when in ("before", "after"):
            macros[f"found{when.capitalize()}{name}"] = f"{run['prm'][when]['first_mistake_found']:.0f}"
        for kind in ("stops", "number", "calculation"):
            total, found = run["prm"]["kinds"][kind]
            macros[f"found{kind.capitalize()}{name}"] = f"{100 * found / total:.0f}"
        macros[f"rightStart{name}"] = f"{run['runs']['answer'][0][0]:.0f}"
        for kind, runs in run["runs"].items():
            kind = "".join(word.capitalize() for word in kind.split("_"))
            means = [sum(values) / len(runs) for values in zip(*runs)]
            paths = [" -- ".join(f"({u},{v:.1f})" for u, v in zip(updates, values)) for values in [means, *runs]]
            macros[f"right{kind}{name}"] = f"{means[-1]:.0f}"
            macros[f"mean{kind}{name}"] = paths[0]
            macros[f"runs{kind}{name}"] = ",".join(f"{{{path}}}" for path in paths[1:])
    # the names at the right end of the curves: at the height of their curve, but never on top of each other
    names = [("WorkExact", "exact check", "correct"), ("Answer", "answer only", "ink"),
             ("WorkBoth", "PRM + calculator", "correct"), ("WorkPrm", "PRM", "correct")]  # fmt: skip
    ends = sorted(((float(macros[f"right{kind}Hard"]), words, look) for kind, words, look in names), reverse=True)
    heights = spread([end for end, *_ in ends], 8.5)
    macros["curveNames"] = ",".join(f"{y:.1f}/{{{words}}}/{look}" for y, (_, words, look) in zip(heights, ends))
    # what goes wrong in the long sums: y / name / no mistake / stops too early / wrong number / wrong calculation
    rows = []
    for i, (words, kind, update) in enumerate((
        ("before", "answer", 0),
        ("answer only", "answer", 100),
        ("share, PRM, 20 updates", "both", 20),
        ("share, PRM", "both", 100),
        ("share, exact check", "exact", 100),
        ("progress, PRM", "work_prm", 100),
        ("progress, PRM + calculator", "work_both", 100),
        ("progress, exact check", "work_exact", 100),
    )):  # fmt: skip
        rows.append(
            [
                f"{4.02 - 0.41 * i:.2f}",
                f"{{{words}}}",
                *data["20"]["mistakes"][kind][data["20"]["updates"].index(update)],
            ]
        )
    macros["mistakeRows"] = ",".join("/".join(map(str, row)) for row in rows)
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())


def draw(name: str, dpi: int = 330) -> None:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "results.tex").write_text(results())
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        paths = os.environ | {"TEXINPUTS": f"{folder}:{os.environ.get('TEXINPUTS', '')}:"}
        done = subprocess.run(
            [*command, f"{name}.tex"], cwd=HERE, env=paths, capture_output=True, text=True, errors="replace"
        )
        if done.returncode:
            raise SystemExit(done.stdout[-3000:])
        shutil.copy(Path(folder) / f"{name}.pdf", ASSETS / f"{name}.pdf")
    with pymupdf.open(ASSETS / f"{name}.pdf") as document:
        document[0].get_pixmap(dpi=dpi).save(ASSETS / f"{name}.png")
    print(ASSETS / f"{name}.png")


if __name__ == "__main__":
    for figure in sys.argv[1:] or ("pipeline", "post_training", "reported"):
        draw(figure)
