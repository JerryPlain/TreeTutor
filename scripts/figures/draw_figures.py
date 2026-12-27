"""Set the paper figures of the README with LaTeX: ``pipeline.tex`` and ``reported.tex``, as PDF and PNG in docs/assets.

Needs ``pdflatex`` with TikZ, and PyMuPDF for the PNG.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs" / "assets"


def draw(name: str, dpi: int = 330) -> None:
    with tempfile.TemporaryDirectory() as folder:
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        done = subprocess.run([*command, f"{name}.tex"], cwd=HERE, capture_output=True, text=True, errors="replace")
        if done.returncode:
            raise SystemExit(done.stdout[-3000:])
        shutil.copy(Path(folder) / f"{name}.pdf", ASSETS / f"{name}.pdf")
    with pymupdf.open(ASSETS / f"{name}.pdf") as document:
        document[0].get_pixmap(dpi=dpi).save(ASSETS / f"{name}.png")
    print(ASSETS / f"{name}.png")


if __name__ == "__main__":
    draw("pipeline")
    draw("reported")
