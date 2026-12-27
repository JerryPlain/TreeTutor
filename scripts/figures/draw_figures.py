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
    # what goes wrong in the long sums: y / name / no mistake / stops too early / wrong number / wrong calculation
    names, rows = {"answer": "answer only", "both": "answer + PRM", "exact": "answer + exact"}, []
    for place, y in ((1, 3.22), (-1, 1.72)):
        for i, (kind, words) in enumerate(names.items()):
            rows.append([f"{y - 0.34 * i:.2f}", words, *data["20"]["mistakes"][kind][place]])
    rows.append(["4.02", "before", *data["20"]["mistakes"]["answer"][0]])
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
