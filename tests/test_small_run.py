"""The exact check of the sums and the rewards of the small run. Skipped without the extras "small" and "rl"."""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("trl")

from small_grpo import score  # noqa: E402
from small_solver import is_correct, mistake  # noqa: E402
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


def test_reward():
    # right or wrong, steps, first mistake, points for, out of how many steps
    assert score(True, 4, NO_ERROR, "both", 4) == 2
    assert score(True, 4, 1, "both", 4) == 1.25
    assert score(False, 4, 3, "both", 4) == 0.75
    assert score(False, 4, NO_ERROR, "both", 4) == 0  # there must be a mistake that was missed
    assert score(False, 4, None, "both", 4) is None  # no verdict
    assert score(False, 4, 3, "both", 12) == 0.25  # the longest solution of the group has twelve steps
    assert score(True, 4, 0, "answer", 4) == 1
    assert score(True, 4, 1, "steps", 4) == 0.25
