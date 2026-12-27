"""Every prompt, and the function that reads the answer to it."""

from __future__ import annotations

import re

# 1. The policy model writes the next step.

PROPOSE = r"""You solve a math problem one step at a time. You are given the problem and the steps written so far. Write only the next step.

A step is one small piece of progress that a reader can check on its own: one formula, one substitution, one calculation or one conclusion. Do not repeat earlier steps, do not write several steps at once, and do not announce what comes later. Once the earlier steps settle the final answer, the next step only states it as \boxed{answer}.

Use exactly this form:
Goal: one sentence that says what this step is for
Work: the reasoning and the calculation of this step"""


def propose(problem: str, steps: list[str]) -> list[dict]:
    return _messages(
        PROPOSE, f"Problem:\n{problem}\n\nSteps so far:\n{numbered(steps)}\n\nWrite step {len(steps) + 1}."
    )


def read_step(text: str) -> tuple[str, str] | None:
    """Return the goal and the work, or None if the answer does not have the form that was asked for."""
    match = re.search(r"Goal:[\s*]*(.+?)[\s*]*\n[\s*]*Work:[\s*]*(.+)", text, re.DOTALL)
    if not match:
        return None
    goal, work = match.group(1).strip(), match.group(2).strip()
    work = re.split(r"\n\s*(?:\*\*)?(?:Goal:|Step \d+)", work)[0].strip()  # some models run on into the step after
    return (goal, work) if goal and work else None


# 2. The policy model restates the step's calculations as claims that SymPy can test.

CLAIMS = """You are given one step of a math solution. Restate its calculations as claims that a calculator can test.

Write one claim per line, at most four, each a single comparison in SymPy syntax:
  the expression that is computed == the value that the step gives for it

- Copy the numbers and results of the step exactly, even where you think they are wrong. Finding mistakes is the calculator's job.
- The left side must be a calculation, not a bare number or a name. Put known values in: write 3*4/2 == 6, not area == 6.
- Write * for every product and ** for powers.
- You may use sqrt, Rational, Abs, floor, ceiling, exp, log, sin, cos, tan, asin, acos, atan, rad, factorial, binomial, gcd, lcm, Mod, isprime, divisors, totient, Max, Min, expand, factor, simplify, solve, diff, integrate, limit, Sum, Product and Matrix.
- An equation is claimed through its solutions: solve(x**2 - 5*x + 6, x) == [2, 3].
- If the step contains nothing to calculate, write only: none

Example. Step: "The triangle has base 6 and height 5, so its area is 6 * 5 / 2 = 16."
6*5/2 == 16"""


def claims(problem: str, steps: list[str], step: str) -> list[dict]:
    return _messages(CLAIMS, f"Problem:\n{problem}\n\nEarlier steps:\n{numbered(steps)}\n\nStep to restate:\n{step}")


def read_claims(text: str) -> list[str]:
    lines = (re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line.strip()).strip("`") for line in text.splitlines())
    return [line for line in lines if re.search(r"==|!=|<|>", line)][:4]


# 3. The judge model decides whether the step is right.

JUDGE = """You check one step of a math solution. Take the earlier steps as correct and judge only the given step.

A calculator has tested the calculations of the step, and you see its report. The report is about calculations only, so a true claim does not make the step right: the formula, the setup and the logic must be right as well. A claim marked FALSE means that the step contains a wrong calculation, unless the claim does not say what the step says. If nothing could be tested, check the step yourself.

A step that is correct but does not finish the problem is correct. A step that only plans is correct if the plan is sound.

Give your reason in two to four sentences. Argue from the mathematics and do not mention the report, because your reader does not see it. Then end with one line, either
Verdict: correct
or
Verdict: incorrect"""


def judge(problem: str, steps: list[str], step: str, report: list[str]) -> list[dict]:
    report_text = "\n".join(report) or "nothing to test"
    return _messages(
        JUDGE,
        f"Problem:\n{problem}\n\nEarlier steps:\n{numbered(steps)}\n\nStep to check:\n{step}\n\nCalculator report:\n{report_text}",
    )


def read_judgement(text: str) -> tuple[int, str] | None:
    """Return +1 or -1 and the reason, or None if there is no verdict line."""
    matches = list(re.finditer(r"Verdict\W*(incorrect|correct)\b", text, re.IGNORECASE))
    if not matches:
        return None
    label = 1 if matches[-1].group(1).lower() == "correct" else -1
    return label, re.sub(r"[\s*#]+$", "", text[: matches[-1].start()]).strip()


# 4. The reward model: the same prompt for training and for evaluation.

REWARD = r"""You are given a math problem, the solution steps so far, which are correct, and the next step. Decide whether the next step is correct. Give a short reason, then your verdict as \boxed{correct} or \boxed{incorrect}."""


def reward(problem: str, steps: list[str], step: str) -> list[dict]:
    return _messages(REWARD, f"Problem:\n{problem}\n\nSteps so far:\n{numbered(steps)}\n\nNext step:\n{step}")


def reward_answer(correct: bool, reason: str = "") -> str:
    verdict = rf"\boxed{{{'correct' if correct else 'incorrect'}}}"
    return f"{reason}\n\n{verdict}" if reason else verdict


def read_reward(text: str) -> bool | None:
    """True, False, or None if there is no verdict. A missing verdict is never read as either of the two."""
    found = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*(correct|incorrect)\s*\}", text, re.IGNORECASE)
    return found[-1].lower() == "correct" if found else None


def numbered(steps: list[str]) -> str:
    return "\n\n".join(f"Step {number}. {step}" for number, step in enumerate(steps, 1)) or "(none)"


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
