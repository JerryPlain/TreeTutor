"""The exact check of the sums and the rewards of the small run. Skipped without the extras "small" and "rl"."""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("trl")

from small_grpo import Reward, progress, score  # noqa: E402
from small_search import Reader, WithoutTree, WithTree, report, solution  # noqa: E402
from small_solver import GOAL, calculates, is_boxed, is_solved, make_sum, mistake, read, stated_answer  # noqa: E402
from treetutor.processbench import NO_ERROR  # noqa: E402
from treetutor.search import SearchSettings  # noqa: E402
from treetutor.tree import Problem  # noqa: E402

PROBLEM = "Compute 19 - 3 + 7."
QUESTION = "Is 19 - 3 + 7 larger than 25?"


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


@pytest.mark.parametrize(
    "steps, expected",
    [
        (["19 - 3 = 16", "16 + 7 = 23", r"23 is not larger than 25, so the answer is \boxed{no}."], (NO_ERROR, "none")),
        (["19 - 3 = 16", "16 + 7 = 23", "The answer is no."], (NO_ERROR, "none")),
        # right by luck: one mistake in the calculation, and the answer is right all the same
        (["19 - 3 = 15", "15 + 7 = 22", r"22 is not larger than 25, so the answer is \boxed{no}."], (0, "calculation")),
        (["19 - 3 = 16", r"16 is not larger than 25, so the answer is \boxed{no}."], (1, "stops")),
        ([r"The answer is \boxed{no}."], (0, "stops")),
        (["19 - 3 = 16", "16 + 7 = 23", r"22 is not larger than 25, so the answer is \boxed{no}."], (2, "number")),
        (["19 - 3 = 16", "16 + 7 = 23", r"23 is larger than 25, so the answer is \boxed{yes}."], (2, "calculation")),
        (
            ["19 - 3 = 16", "16 + 7 = 23", r"23 is not larger than 25, so the answer is \boxed{yes}."],
            (2, "calculation"),
        ),
        (["19 - 3 = 16", "16 + 7 = 23", r"The answer is \boxed{23}."], (2, "calculation")),  # yes or no?
    ],
)
def test_first_mistake_of_a_question(steps, expected):
    assert mistake(QUESTION, steps) == expected


def test_the_question_is_about_the_same_sum():
    for number in range(200):
        total, question = make_sum(number, 12, 29), make_sum(number, 12, 29, "larger")
        terms, limit = read(question.text)
        assert (terms, None) == read(total.text) and str(sum(terms)) == total.answer
        assert 1 <= abs(limit - sum(terms)) <= 5 and question.answer == ("yes" if sum(terms) > limit else "no")
    answers = [make_sum(number, 12, 29, "larger").answer for number in range(200)]
    assert 80 < answers.count("yes") < 120  # guessing is right every other time


def test_answer():
    boxed, bare = "16 + 7 = 23\nThe answer is \\boxed{23}.", "16 + 7 = 23\nThe answer is 23."
    assert is_boxed(boxed, "23") and not is_boxed(bare, "23")  # the training wants the box
    assert is_solved(boxed, "23") and is_solved(bare, "23")  # the test does not mind
    assert not is_solved("16 + 7 = 23", "23") and not is_solved("The answer is 22.", "23") and not is_solved("", "23")
    boxed, bare = r"23 is not larger than 25, so the answer is \boxed{No}.", "The answer is no."
    assert is_boxed(boxed, "no") and is_solved(boxed, "no") and is_solved(bare, "no") and not is_boxed(bare, "no")
    assert not is_solved(bare, "yes") and not is_solved("23 is not larger than 25.", "no")


def test_stated_answer():
    assert stated_answer(r"The answer is \boxed{23}.") == "23"
    assert stated_answer("The answer is 23.") == "23"  # good enough to stop
    assert stated_answer("16 + 7 = 23") is None and stated_answer("Now add 7.") is None


def test_calculates():
    assert calculates("19 - 3 = 16") and calculates("16 = 16") and calculates(r"The answer is \boxed{23}.")
    assert not calculates("19 - 3 = 15") and not calculates("16 = 17")
    assert calculates("-3 is larger than -5.") and calculates("-5 is not larger than -5.")
    assert not calculates("-5 is larger than -3.") and not calculates("3 is not larger than 2.")
    assert calculates("5 > 3, so the answer is yes.") and not calculates("69 > 81, so the answer is yes.")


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


class Adds:
    """Writes the right next line for 19 - 3 + 7."""

    def __init__(self):
        self.asked = []

    async def chat(self, messages, **_):
        done = messages[1]["content"].count("\nStep ")
        self.asked.append(done)
        return [f"Goal: {GOAL}Work: " + ("19 - 3 = 16", "16 + 7 = 23", "The answer is 23.")[done]]


class Calculator:
    """Checks the sums. A strict one accepts nothing at all."""

    def __init__(self, strict: bool = False):
        self.strict = strict

    async def check(self, problem, earlier, node):
        node.verdict = 1 if calculates(node.work) and not self.strict else -1

    async def grade(self, problem, node):
        node.answer = stated_answer(node.work)


@pytest.mark.parametrize("way, asked", [(WithTree, [1, 2]), (WithoutTree, [0, 1, 2])])
async def test_the_search_goes_on_where_the_first_solution_was_right(way, asked):
    first = {PROBLEM: ["19 - 3 = 16", "16 + 7 = 24", "The answer is 24."]}
    solver = Adds()
    search = way(solver, Calculator(), SearchSettings(children=1, max_depth=6), 20, first)
    tree = await search.run(Problem("p", PROBLEM, "23"))
    assert solver.asked == asked  # how many steps stand before each one that it writes
    assert solution(tree).answer == "23"
    result = report([tree])
    assert result["solved_in_one_go"] == 0 and result["solved"] == 100
    assert result["passed_the_check"] == result["passed_and_right"] == 1
    assert result["steps_written"] == 3 + len(asked)


@pytest.mark.parametrize("last, solved", [("The answer is 23.", 100), ("The answer is 24.", 0)])
async def test_the_first_answer_stays_if_no_solution_is_accepted(last, solved):
    first = {PROBLEM: ["19 - 3 = 16", "16 + 7 = 23", last]}
    search = WithTree(Adds(), Calculator(strict=True), SearchSettings(children=2, max_depth=6), 9, first)
    result = report([await search.run(Problem("p", PROBLEM, "23"))])
    assert result["passed_the_check"] == 0 and result["solved"] == result["solved_in_one_go"] == solved
    assert result["steps_written"] == 9


class Says(Reader):
    def __init__(self, **verdicts):
        self.verdicts = verdicts

    async def accepts(self, problem, steps, step):
        return self.verdicts[step]


@pytest.mark.parametrize("steps, expected", [("aa", NO_ERROR), ("abc", 1), ("acb", None), ("", NO_ERROR)])
async def test_the_marks_end_at_the_first_step_that_is_not_accepted(steps, expected):
    reader = Says(a=True, b=False, c=None)
    assert await reader.first_mistake(PROBLEM, list(steps)) == expected
