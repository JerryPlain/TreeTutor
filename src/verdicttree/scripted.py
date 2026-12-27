"""A stand-in for the language models, so that everything runs without a GPU: for the demo and for the tests.

It adds up a row of numbers, ``Compute 17 + 25 - 8 + 14.``, two at a time and in any order, so that there are many right
ways and many places to go wrong: now and then it slips. As judge it believes the calculator's report, except that it now
and then overlooks a wrong step. The demo page runs the same toy.
"""

from __future__ import annotations

import random
import re

from . import prompts
from .tree import Problem

_SUM = re.compile(r"(-?\d+) ([-+]) (\d+) = (-?\d+)")


def make_problem(number: int, length: int = 5) -> Problem:
    rng = random.Random(number)
    terms = [rng.randint(2, 29) * rng.choice((1, 1, 1, -1, -1) if i else (1,)) for i in range(length)]
    text = str(terms[0]) + "".join(f" {_signed(term)}" for term in terms[1:])
    return Problem(id=f"sums/{number}", text=f"Compute {text}.", answer=str(sum(terms)), subject="sums")


def is_right(step: str) -> bool:
    """Whether a scripted step is really right, to compare the labels with."""
    match = _SUM.search(step)
    return not match or int(match[1]) + int(match[2] + match[3]) == int(match[4])


def _signed(term: int) -> str:
    return f"{'-' if term < 0 else '+'} {abs(term)}"


class ScriptedChat:
    def __init__(self, slip_rate: float = 0.2, oversight_rate: float = 0.0, seed: int = 0):
        self.slip_rate = slip_rate
        self.oversight_rate = oversight_rate
        self.rng = random.Random(seed)

    async def chat(
        self, messages: list[dict], n: int = 1, temperature: float = 0.0, max_tokens: int = 1024
    ) -> list[str]:
        system, user = messages[0]["content"], messages[1]["content"]
        if system == prompts.PROPOSE:
            return [self._propose(user) for _ in range(n)]
        if system == prompts.CLAIMS:
            step = user.split("Step to restate:")[1]
            return ["\n".join(f"{a} == {b}" for a, b in re.findall(r"(-?\d+ [-+] \d+) = (-?\d+)", step)) or "none"]
        if system == prompts.JUDGE:
            return [self._judge(user.split("Step to check:")[1])]
        if system == prompts.REWARD:
            return [prompts.reward_answer(is_right(user.split("Next step:")[1]), "Recalculated.")]
        raise ValueError("unknown prompt")

    def _judge(self, step_and_report: str) -> str:
        step, report = step_and_report.split("Calculator report:")
        match = _SUM.search(step)
        if not match:
            return "This only states the number that is left.\nVerdict: correct"
        sum_, claimed = f"{match[1]} {match[2]} {match[3]}", match[4]
        if "FALSE" in report and self.rng.random() >= self.oversight_rate:
            truth = report.rsplit("the left side is ", 1)[1].strip()
            return f"{sum_} is {truth}, not {claimed}.\nVerdict: incorrect"
        return f"{sum_} is {claimed}, as the step says.\nVerdict: correct"

    def _propose(self, user: str) -> str:
        problem, steps = user.split("Steps so far:")
        terms = [int(sign + number) for sign, number in re.findall(r"([-+]?) ?(\d+)", problem.split("Compute")[1])]
        for first, sign, second, result in _SUM.findall(steps):  # what is left after the earlier steps
            place = terms.index(int(first))
            terms[place] = int(result)
            terms.pop(terms.index(int(sign + second), place + 1))
        if len(terms) == 1:
            return f"Goal: State the answer.\nWork: The answer is \\boxed{{{terms[0]}}}."
        first, second = (terms[i] for i in sorted(self.rng.sample(range(len(terms)), 2)))
        result = first + second
        if self.rng.random() < self.slip_rate:
            result += self.rng.choice([-10, -2, -1, 1, 2, 10])
        return f"Goal: Combine two of the {len(terms)} numbers.\nWork: {first} {_signed(second)} = {result}"
