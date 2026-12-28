"""The exact check of the sums and the rewards of the small run. Skipped without the extras "small" and "rl"."""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("trl")

from small_grpo import Reward, progress, score  # noqa: E402
from small_solver import calculates, is_correct, mistake  # noqa: E402
from treetutor.processbench import NO_ERROR  # noqa: E402

PROBLEM = "Compute 19 - 3 + 7."


@pytest.mark.parametrize(
    "steps, expected",
    [
        (["19 - 3 = 16", "16 + 7 = 23", r"The answer is \boxed{23}."], (NO_ERROR, "none")),
        (["7 - 3 = 4", "4 + 19 = 23", r"The answer is \boxed{23}."], (NO_ERROR, "none")),  # any order will do
        (["19 - 3 = 15", "15 + 7 = 22", r"The answer is \boxed{22}."], (0, "calculation")),
        (["19 - 3 = 16", "16 + 3 = 19"], (1, "number")),
        (["19 - 3 = 16", r"The answer is \boxed{16}."], (1, "stops")),
    ],
)
def test_first_mistake(steps, expected):
    assert mistake(PROBLEM, steps) == expected


def test_answer():
    assert is_correct(r"The answer is \boxed{23}.", "23")
    assert not is_correct("The answer is 23.", "23")  # it has to be in its box


def test_calculates():
    assert calculates("19 - 3 = 16") and calculates("16 = 16") and calculates(r"The answer is \boxed{23}.")
    assert not calculates("19 - 3 = 15") and not calculates("16 = 17")


def test_progress():
    steps = ["19 - 3 = 16", "16 = 16", "16 = 16"]  # the last two only fill the page
    assert progress(PROBLEM, steps, "own", 6) == 0.5
    assert progress(PROBLEM, steps, "problem", 6) == 0.5  # one of the two additions that the problem needs
    assert progress(PROBLEM, ["19 - 3 + 7 = 23"], "problem", 1) == 1  # both in one step


def test_score():
    # right or wrong, first mistake, points for, worth of the steps before the mistake
    assert score(True, NO_ERROR, "both", 1) == 2
    assert score(True, 1, "both", 0.25) == 1.25
    assert score(False, 3, "both", 0.75) == 0.75
    assert score(False, NO_ERROR, "both", 1) == 0  # there must be a mistake that was missed
    assert score(False, None, "both", 1) is None  # no verdict
    assert score(True, 0, "answer", 0) == 1
    assert score(True, 1, "steps", 0.25) == 0.25


@pytest.mark.parametrize(
    "out_of, expected",
    [
        ("own", [2, 0.5, 5 / 6]),
        ("longest", [1.5, 1 / 6, 5 / 6]),  # the solution that fills the page gets more than the one that stops
        ("problem", [2, 0.5, 0.5]),
    ],
)
def test_reward(tmp_path, out_of, expected):
    good = r"19 - 3 = 16\n16 + 7 = 23\nThe answer is \boxed{23}.".replace(r"\n", "\n")
    stops = r"19 - 3 = 16\nThe answer is \boxed{16}.".replace(r"\n", "\n")
    fills = "\n".join(["19 - 3 = 16"] + ["16 = 16"] * 4 + ["16 = 17"])
    reward = Reward("exact", out_of, False, None, None, 0, tmp_path / "first.jsonl")
    given = reward([[{"content": text}] for text in (good, stops, fills)], [PROBLEM] * 3, ["23"] * 3)
    assert given == pytest.approx(expected)
