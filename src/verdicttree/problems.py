"""Load the problems, and keep apart those that the evaluation uses."""

from __future__ import annotations

import re

from .answers import last_boxed
from .tree import Problem

MATH = "EleutherAI/hendrycks_math"
PROCESS_BENCH = "Qwen/ProcessBench"
SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]  # fmt: skip


def math_problems(subjects: list[str] | None = None, split: str = "train") -> list[Problem]:
    """The MATH problems of the given subjects, one subject after the other in turn, so that any prefix is a mix."""
    from datasets import load_dataset

    columns = []
    for subject in subjects or SUBJECTS:
        rows = load_dataset(MATH, subject, split=split)
        column = []
        for index, row in enumerate(rows):
            answer = last_boxed(row["solution"])
            if answer:
                column.append(Problem(f"{subject}/{split}/{index}", row["problem"], answer, subject, row["level"]))
        columns.append(column)
    longest = max(map(len, columns))
    return [column[i] for i in range(longest) for column in columns if i < len(column)]


def fingerprint(text: str) -> str:
    """A problem's text without spacing, punctuation and case, to recognise it in another dataset."""
    return re.sub(r"[\W_]+", "", text).lower()


def held_out() -> set[str]:
    """Fingerprints of the problems that no training data may contain: ProcessBench and the MATH test set."""
    from datasets import load_dataset

    prints = {fingerprint(problem.text) for problem in math_problems(split="test")}
    for split in ("gsm8k", "math", "olympiadbench", "omnimath"):
        prints |= {fingerprint(text) for text in load_dataset(PROCESS_BENCH, split=split)["problem"]}
    return prints


def file_name(problem_id: str) -> str:
    return re.sub(r"[^\w.-]+", "_", problem_id) + ".json"
