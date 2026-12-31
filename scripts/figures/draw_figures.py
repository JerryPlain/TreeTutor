"""Set the figures of the README with LaTeX, as PDF and PNG in docs/assets.

``compare.tex``, ``post_training.tex`` and ``luck.tex`` take their numbers from docs/demo/data, which export_demo.py has
written from the runs. Those in ``reported.tex`` are from the paper, and those in ``pipeline.tex`` from docs/results.md.

    python scripts/figures/draw_figures.py                                    # the five figures of the README
    python scripts/figures/draw_figures.py card pipeline-night --out drawn    # the pipeline in brief, or for a dark page

Needs ``lualatex`` with TikZ, the fonts Source Sans 3 and STIX Two Math (in TeX Live the packages ``sourcesans`` and
``stix2-otf``), and PyMuPDF for the PNG.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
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


def tex(words: str) -> str:
    """A step as the solver has written it, for LaTeX, with a minus sign in place of the hyphen."""
    words = re.sub(r"\\boxed\{(.*?)\}", r"\1", words).replace("**", "")
    return re.sub(r"-(?= ?\d)", "−", words)


def tree_picture(tree: dict, middle: float, width: float, row: float) -> str:
    """The steps [parent, right, wrong or open] as a drawing. The way to the answer is thick, with a mark at its end."""
    steps, path = tree["steps"], tree["path"]
    below: dict[int, list[int]] = {}
    for i, (parent, _) in enumerate(steps):
        below.setdefault(parent, []).append(i)
    across, down, ends = {}, {}, 0

    def put(i: int, depth: int) -> None:
        nonlocal ends
        down[i] = depth
        for k in below.get(i, []):
            put(k, depth + 1)
        if i in below:
            across[i] = (across[below[i][0]] + across[below[i][-1]]) / 2
        else:
            across[i], ends = ends, ends + 1

    put(-1, 0)
    gap = min(0.42, width / max(1, ends - 1))
    down[-1] = 0.45  # the problem stands a little closer to the first step than the steps to each other
    place = {i: f"({middle + (across[i] - (ends - 1) / 2) * gap:.3f},{0.02 - down[i] * row:.3f})" for i in across}
    colour = {"right": "correct", "wrong": "mistake", "open": "line"}
    code, size = [], min(0.075, 0.42 * gap)
    for thick in (False, True):
        for i, (parent, look) in enumerate(steps):
            if (i in path) == thick:
                pen = "line width=1.3pt" if thick else "line width=0.5pt, opacity=0.6"
                code.append(f"\\draw[{colour[look]}, {pen}] {place[parent]} -- {place[i]};")
    code += [f"\\fill[{colour[look]}] {place[i]} circle[radius={size:.3f}cm];" for i, (_, look) in enumerate(steps)]
    if path:
        code.append(f"\\coordinate (end) at {place[path[-1]]}; \\{'yes' if tree['right'] else 'no'}{{end}}{{1}}")
    return "\n".join([*code, f"\\fill[ink] {place[-1]} circle[radius=0.08cm];"])


def one_problem() -> str:
    """The first problem of the demo page as LaTeX macros, before and after each part."""
    data = json.loads((HERE.parents[1] / "docs/demo/data/parts.json").read_text())["12"]
    row = data["problems"][data["first"]]
    before, after, said, search = row["before"], row["after"], row["said"], row["search"]

    def look(i: int, wrong: int) -> str:
        return "wrong" if i == wrong else "right" if wrong < 0 or i < wrong else "open"

    def listed(steps: list[str], *columns) -> str:
        cells = [[i + 1, tex(step), *(column(i) for column in columns)] for i, step in enumerate(steps)]
        return ",".join("/".join(f"{{{cell}}}" for cell in line) for line in cells)

    alone = {
        "steps": [[i - 1, look(i, before["wrong"])] for i in range(len(before["steps"]))],
        "right": before["right"],
    }
    alone["path"] = list(range(len(before["steps"])))
    grown = search | {"steps": [[parent, "right" if good else "wrong"] for parent, good, _ in search["steps"]]}
    depth = []
    for parent, _ in grown["steps"]:
        depth.append(1 if parent < 0 else depth[parent] + 1)
    macros = {
        "theProblem": tex(row["problem"]),
        "theAnswer": row["answer"],
        "lineCount": max(len(before["steps"]), len(after["steps"]), *depth),
        "judgedLines": listed(before["steps"], lambda i: look(i, said["before"]), lambda i: look(i, said["after"]),
                              lambda i: int(i == before["wrong"])),
        "solvedBefore": listed(before["steps"], lambda i: look(i, before["wrong"])),
        "solvedAfter": listed(after["steps"], lambda i: look(i, after["wrong"])),
        "searchPictures": tree_picture(alone, 7.6, 2.4, 0.37) + "\n" + tree_picture(grown, 10.6, 3.2, 0.37),
    }  # fmt: skip
    for when, end in (("Before", before), ("After", after), ("Search", search)):
        macros[f"done{when}"] = "right" if end["right"] else "wrong"
        macros[f"done{when}Says"] = "solved" if end["right"] else "a wrong answer"
    for when in ("before", "after"):
        name = when.capitalize()
        macros[f"said{name}"] = "none" if said[when] < 0 else f"line {said[when] + 1}"
        macros[f"said{name}Look"] = "correct" if said[when] == before["wrong"] else "mistake"
        for part in ("prm", "search", "solver"):
            macros[f"{part}{name}"] = f"{data['all'][part][when]:.0f}"
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())


def luck() -> str:
    """The questions for yes or no: the curves of every run, and one question before and after both trainings."""
    data = json.loads((HERE.parents[1] / "docs/demo/data/luck.json").read_text())
    macros = {}
    for measure, name in (("worked", "Worked"), ("answers", "Answers")):
        for kind, runs in data["shares"][measure].items():
            means = [sum(values) / len(runs) for values in zip(*runs)]
            paths = [" -- ".join(f"({u},{v:.1f})" for u, v in zip(data["updates"], run)) for run in [means, *runs]]
            key = kind.capitalize() + name
            macros[f"mean{key}"], macros[f"last{key}"] = paths[0], f"{means[-1]:.0f}"
            macros[f"runs{key}"] = ",".join(f"{{{path}}}" for path in paths[1:])
            macros[f"each{key}"] = ", ".join(f"{run[-1]:.0f}" for run in sorted(runs, key=lambda run: -run[-1]))
    first = data["first"]
    macros["theQuestion"] = tex(data["problems"][first][0])
    for name, (steps, wrong, _) in (
        ("Before", data["before"][first]),
        ("Answer", data["after"]["answer"][0][first]),
        ("Both", data["after"]["both"][0][first]),
    ):
        lines = []
        for i, step in enumerate(steps):
            look = ("no", "ink") if i == wrong else ("yes", "ink") if wrong < 0 or i < wrong else ("blank", "soft")
            first_half, *rest = step.split(" so ")  # the last line needs two rows
            lines.append([len(lines), tex(first_half), *look])
            lines += [[len(lines), tex("so " + half), "none", look[1]] for half in rest]
        macros[f"lines{name}"] = ",".join("/".join(f"{{{cell}}}" for cell in line) for line in lines)
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())


def draw(figure: str, out: Path, dpi: int = 330) -> Path:
    """One figure as PDF and PNG. With -night at the end of its name, it is drawn for a dark page."""
    name = figure.removesuffix("-night")
    source = f"{name}.tex" if figure == name else rf"\def\night{{}}\input{{{name}}}"
    numbers = {"compare": one_problem, "post_training": results, "luck": luck}
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "results.tex").write_text(numbers[name]() if name in numbers else "")
        command = ["lualatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        command += [f"-jobname={figure}", source]
        paths = os.environ | {"TEXINPUTS": f"{folder}:{os.environ.get('TEXINPUTS', '')}:"}
        done = subprocess.run(command, cwd=HERE, env=paths, capture_output=True, text=True, errors="replace")
        if done.returncode:
            raise SystemExit(done.stdout[-3000:])
        shutil.copy(Path(folder) / f"{figure}.pdf", out / f"{figure}.pdf")
    with pymupdf.open(out / f"{figure}.pdf") as document:
        size, pixel = document[0].rect, 72 / dpi
        page = pymupdf.Rect(0, 0, size.width // pixel * pixel, size.height // pixel * pixel)  # whole pixels only
        document[0].get_pixmap(dpi=dpi, clip=page).save(out / f"{figure}.png")
    return out / f"{figure}.png"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", default=["pipeline", "compare", "post_training", "luck", "reported"])
    parser.add_argument("--out", type=Path, default=ASSETS)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    for figure in options.figures:
        print(draw(figure, options.out))
