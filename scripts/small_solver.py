"""The first half of the small reinforcement learning run: a reward model that knows the mistakes of one real solver.

    pip install -e ".[small]"
    vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --generation-config vllm
    python scripts/small_solver.py --solver http://localhost:8000/v1 --out runs/solver

In ``small_experiment.py`` a script plays the solver, and it only ever slips in the arithmetic. A real small model also
uses a number twice, turns a sign around or stops too early. Here Qwen2.5-0.5B-Instruct writes every step of the search
trees itself. The labels come from the usual rule, and the same small model is then fine-tuned on them to be the reward
model. At the end it marks new solutions of the solver, where the truth is known.

The judge is a stand-in for a large model: the exact check below, which overlooks one wrong step in ten.

A sum hardly ever comes out right by chance. ``--question larger`` asks about the same sums in another way: is the sum
larger than a number that is at most five away from it? Now a wrong solution gives the right answer every other time.

``--generation-config vllm`` turns off the settings that the model brings along. One of them makes a token less likely once
it has been written, and that hurts here: a sum is worked out by copying its numbers.
``small_grpo.py`` goes on from here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from small_experiment import judge, train
from treetutor import prompts
from treetutor.answers import last_boxed, normalize
from treetutor.dataset import build
from treetutor.generate import generate
from treetutor.processbench import NO_ERROR
from treetutor.sandbox import Sandbox
from treetutor.search import Search, SearchSettings
from treetutor.tree import Problem
from treetutor.verify import Verifier

SOLVE = r"""Compute the sum. Write one small calculation per line and nothing else, and then the answer. For example, for "Compute 95 - 48 + 203 - 71." write

95 - 48 = 47
47 + 203 = 250
250 - 71 = 179
The answer is \boxed{179}."""

COMPARE = r"""Find out whether the sum is larger than the number. Write one small calculation per line and nothing else, and then the answer. For example, for "Is 95 - 48 + 203 - 71 larger than 182?" write

95 - 48 = 47
47 + 203 = 250
250 - 71 = 179
179 is not larger than 182, so the answer is \boxed{no}."""

PROBLEM = re.compile(r"(?:Compute|Is) (\d[-+ \d]*?)(?:\.| larger than (-?\d+)\?)")
LARGER = re.compile(r"(-? ?\d+) (?:is (not )?larger than|>) (-? ?\d+)")
SIDE = r"(?:- ?)?\d+(?: ?[-+] ?\d+)"
SUM = re.compile(rf"{SIDE}+(?: ?= ?{SIDE}*)+")
COUNTER = re.compile(r"^[\s*#]*\d+[.)](?!\S)|\bstep \d+", re.IGNORECASE)  # "2.", "2)" or "Step 2" counts the lines
GOAL = "Next line.\n"  # the trees want a goal and the work for every step; here a step is a single line
FIRST_TEST, FIRST_CHECK = 2_000_000, 3_000_000  # problems for the solver's test and for the reward model's


# The task and its exact check


def make_sum(number: int, length: int, largest: int, question: str = "sum") -> Problem:
    """Problem number so-and-so: what is the sum, or, as a question for yes or no, is it larger than a limit nearby?"""
    rng = random.Random(f"{number}/{length}/{largest}")
    terms = [rng.randint(2, largest) * rng.choice((1, 1, 1, -1, -1) if i else (1,)) for i in range(length)]
    text = str(terms[0]) + "".join(f" {'-' if term < 0 else '+'} {abs(term)}" for term in terms[1:])
    name, total = f"{length}-{largest}/{number}", sum(terms)
    if question == "sum":
        return Problem(id=f"sums/{name}", text=f"Compute {text}.", answer=str(total), subject="sums")
    limit = total + rng.choice((-1, 1)) * rng.randint(1, 5)
    answer = "yes" if total > limit else "no"
    return Problem(id=f"larger/{name}", text=f"Is {text} larger than {limit}?", answer=answer, subject="sums")


def read(problem: str) -> tuple[list[int], int | None]:
    """The numbers that a problem adds up, and the limit that it compares the sum with, if it does."""
    terms, limit = PROBLEM.search(problem).groups()
    return numbers(terms), None if limit is None else int(limit)


def ask(problem: str) -> list[dict]:
    system = SOLVE if read(problem)[1] is None else COMPARE
    return [{"role": "system", "content": system}, {"role": "user", "content": problem}]


def split(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if re.search(r"\d|\b(yes|no)\b", line, re.IGNORECASE)]


def numbers(text: str) -> list[int]:
    return [int(sign + digits) for sign, digits in re.findall(r"([-+]?) ?(\d+)", text)]


def plain(step: str) -> str:
    """Write 5 + (-18) and 5 + -18 as 5 - 18, so that every sum has the same form."""
    step = re.sub(r"[()]", "", step.replace("\u2212", "-"))
    return re.sub(r"- ?- ?(?=\d)", "+ ", re.sub(r"\+ ?- ?(?=\d)", "- ", step))


def stated_answer(step: str) -> str | None:
    """The final answer, if the step gives one. An answer without its box is an answer, too."""
    step = plain(COUNTER.sub("", step))
    answer, found = last_boxed(step), [] if SUM.findall(step) else numbers(step)
    if answer is None and (said := re.search(r"\banswer(?: is)?\W+(yes|no)\b", step, re.IGNORECASE)):
        answer = said[1]
    if answer is None and len(set(found)) == 1 and re.search(r"answer|result|total|sum", step, re.IGNORECASE):
        answer = str(found[0])
    return answer


def untrue(step: str) -> str | None:
    """The first comparison in the step that does not hold, put right."""
    for first, no, second in LARGER.findall(step):
        first, second = numbers(first)[0], numbers(second)[0]
        if (first > second) == bool(no):
            return f"{first} is {'' if no else 'not '}larger than {second}."
    return None


def check(left: list[int], step: str, limit: int | None = None) -> tuple[bool, str, list[int]]:
    """Is the step right, why, and which numbers are left after it? ``limit`` is what the sum is compared with."""
    left, step = list(left), plain(COUNTER.sub("", step))
    chains = SUM.findall(step)
    if not chains and (same := re.fullmatch(r"\D*?(-? ?\d+) = (-? ?\d+)\D*", step)):  # 79 = 79 repeats what is known
        first, second = numbers(same[1])[0], numbers(same[2])[0]
        if first == second and first in left:
            return True, "This only repeats a number that is left.", left
        return False, f"{first} is not {second}." if first != second else f"{first} is not left.", left
    if "=" in step and not chains:
        return False, "This is not a sum of the numbers that are left.", left
    for chain in chains:
        first, *others = chain.split("=")
        terms, claimed = numbers(first), sum(numbers(others[-1]))
        for term in terms:
            if term not in left:
                return False, f"{term} is not one of the numbers that are left.", left
            left.remove(term)
        for other in others:
            if sum(numbers(other)) != sum(terms):
                return False, f"{first.strip()} is {sum(terms)}, not {sum(numbers(other))}.", [*left, claimed]
        left.append(claimed)
    answer = stated_answer(step)
    if (answer is not None or LARGER.search(step)) and len(left) != 1:
        return False, f"This is not the end: {len(left)} numbers are left.", left
    if answer is not None and limit is None:
        if normalize(answer) != str(left[0]):
            return False, f"The number that is left is {left[0]}, not {normalize(answer)}.", left
        return True, "It is the only number left.", left
    for number in [] if chains else numbers(step):
        if not {number, -number} & {*left, limit}:
            return False, f"{number} is not one of the numbers that are left.", left
    if false := untrue(step):
        return False, false, left
    if answer is not None:
        truth = f"{left[0]} is {'' if left[0] > limit else 'not '}larger than {limit}"
        if normalize(answer).lower() != ("yes" if left[0] > limit else "no"):
            return False, f"{truth}, so the answer is not {normalize(answer)}.", left
        return True, f"It is the only number left, and {truth}.", left
    if not chains:
        return True, "This only says what comes next.", left
    return True, "The numbers were left, and the sum is right.", left


def mistake(problem: str, steps: list[str]) -> tuple[int, str]:
    """The place of the first mistake, and what it is: "stops", "number" or "calculation"."""
    left, limit = read(problem)
    for place, step in enumerate(steps):
        right, reason, left = check(left, step, limit)
        if not right and "not the end" in reason:
            return place, "stops"  # gives an answer although there are numbers left
        if not right:
            return place, "number" if "left" in reason else "calculation"
    return NO_ERROR, "none"


def first_mistake(problem: str, steps: list[str]) -> int:
    return mistake(problem, steps)[0]


def calculates(step: str) -> bool:
    """Is every equation and every comparison in the step true? SymPy tests this in the full pipeline. It says nothing
    about the problem."""
    step = plain(COUNTER.sub("", step))
    chains = SUM.findall(step) or re.findall(r"-? ?\d+ = -? ?\d+", step)
    return all(len({sum(numbers(side)) for side in chain.split("=")}) == 1 for chain in chains) and not untrue(step)


def additions(steps: list[str]) -> int:
    """How many additions the steps do: 3 + 7 = 10 is one, 3 + 7 - 2 = 8 are two, and 74 = 74 is none."""
    chains = [chain for step in steps for chain in SUM.findall(plain(COUNTER.sub("", step)))]
    return sum(len(numbers(chain.split("=")[0])) - 1 for chain in chains)


def final_answer(steps: list[str]) -> str | None:
    """What a solution says in its last line; one without the box that the prompt asks for counts, too."""
    return stated_answer(steps[-1]) if steps else None


def is_solved(text: str, answer: str) -> bool:
    found = final_answer(split(text)) or last_boxed(text)
    return found is not None and normalize(found).lower() == answer


def is_boxed(text: str, answer: str) -> bool:
    """Does the right answer stand in the box? Only this earns the point for the answer in the training."""
    found = last_boxed(text)
    return found is not None and normalize(found).lower() == answer


# The two models that the search needs


class Solver:
    """The model writes the next step after the steps so far, in the same words as when it solves a whole problem."""

    def __init__(self, url: str, tokenizer):
        self.http = httpx.AsyncClient(
            base_url=url.rstrip("/") + "/", timeout=300, limits=httpx.Limits(max_connections=64)
        )
        self.tokenizer, self.name = tokenizer, None

    async def chat(self, messages, n=1, temperature=1.0, max_tokens=120) -> list[str]:
        problem, steps = messages[1]["content"].removeprefix("Problem:\n").split("\n\nSteps so far:\n")
        steps = steps.rsplit("\n\nWrite step", 1)[0]
        steps = [] if steps == "(none)" else [s.split(". ", 1)[1] for s in re.split(r"\n\n(?=Step \d+\. )", steps)]
        text = self.tokenizer.apply_chat_template(ask(problem), tokenize=False, add_generation_prompt=True)
        text += "".join(step.removeprefix(GOAL) + "\n" for step in steps)
        self.name = self.name or (await self.http.get("models")).json()["data"][0]["id"]
        body = {
            "model": self.name,
            "prompt": text,
            "n": n,
            "temperature": temperature,
            "max_tokens": 60,
            "stop": ["\n"],
        }
        reply = (await self.http.post("completions", json=body)).raise_for_status().json()
        written = [c["text"].strip() for c in reply["choices"] if c["finish_reason"] == "stop" and c["text"].strip()]
        return [f"Goal: {GOAL}Work: {line}" for line in written]


class Checker:
    """Restates the sums of a step for SymPy, and judges it with the exact check. Now and then it overlooks a mistake."""

    def __init__(self, oversight_rate: float):
        self.oversight_rate, self.rng = oversight_rate, random.Random(0)

    async def chat(self, messages, n=1, temperature=0.0, max_tokens=0) -> list[str]:
        system, user = messages[0]["content"], messages[1]["content"]
        if system == prompts.CLAIMS:
            step = plain(user.split("Step to restate:")[1])
            chains = [chain.split("=") for chain in SUM.findall(step)]
            claims = [f"{first} == {other}" for first, *others in chains for other in others]
            claims += [f"{a} - ({b}) {'<=' if no else '>'} 0" for a, no, b in LARGER.findall(step)]
            return ["\n".join(claims) or "none"]
        problem, rest = user.split("Earlier steps:")
        earlier, step = rest.split("Step to check:")
        left, limit = read(problem)
        for before in re.split(r"\n\n(?=Step \d+\. )", earlier.strip()):
            left = check(left, before.split(". ", 1)[-1], limit)[2]
        right, reason, _ = check(left, step.split("Calculator report:")[0], limit)
        if not right and self.rng.random() < self.oversight_rate:
            right, reason = True, "The numbers were left, and the sum is right."
        shown = ", ".join(map(str, left))
        return [f"Left: {shown}. {reason}\nVerdict: {'correct' if right else 'incorrect'}"]


async def grow(url: str, tokenizer, folder: Path, problems: int, length: int, largest: int, question: str) -> dict:
    solver, checker = Solver(url, tokenizer), Checker(oversight_rate=0.1)
    sums = [make_sum(number, length, largest, question) for number in range(problems)]

    class Policy:  # the solver writes the steps, the checker restates them
        async def chat(self, messages, **options):
            return await (solver if messages[0]["content"] == prompts.PROPOSE else checker).chat(messages, **options)

    async with Sandbox(workers=8) as sandbox:
        search = Search(Policy(), Verifier(Policy(), checker, sandbox), SearchSettings(max_depth=length + 4))
        return dict(await generate(search, sums, folder))


# How good is the reward model on this solver?


@torch.inference_mode()
def solve(
    model, tokenizer, asked: list[list[dict]], max_new_tokens: int = 256, batch: int = 256, sample=False
) -> list[str]:
    was_training, texts = model.training, []
    model.eval()
    for start in range(0, len(asked), batch):
        part = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in asked[start : start + batch]
        ]
        inputs = tokenizer(part, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        with torch.autocast(model.device.type, dtype=torch.bfloat16):
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=sample, top_k=0, top_p=1.0,
                                    temperature=1.0, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)  # fmt: skip
        texts += tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    model.train(was_training)
    return texts


def compare(rows: list[dict]) -> dict[str, float]:
    """The reward model's verdicts next to the truth."""
    wrong = [row for row in rows if row["label"] != NO_ERROR]
    right = [row for row in rows if row["label"] == NO_ERROR]
    place = lambda row: len(row["steps"]) if row["prediction"] in (NO_ERROR, None) else row["prediction"]  # noqa: E731
    return {
        "solutions": len(rows),
        "with_a_mistake": len(wrong),
        "first_mistake_found": 100 * sum(row["prediction"] == row["label"] for row in wrong) / max(1, len(wrong)),
        "right_ones_accepted": 100 * sum(row["prediction"] == NO_ERROR for row in right) / max(1, len(right)),
        "mistake_missed_or_seen_late": 100 * sum(place(row) > row["label"] for row in wrong) / max(1, len(wrong)),
        "no_verdict": 100 * sum(row["prediction"] is None for row in rows) / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/solver"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--solver", metavar="URL", help="a vLLM server with the same model; only needed for the search")
    parser.add_argument("--problems", type=int, default=1000, help="to search and to learn from")
    parser.add_argument("--numbers", type=int, default=12, help="how many numbers a problem adds up")
    parser.add_argument("--largest", type=int, default=29, help="the largest of them")
    parser.add_argument("--question", choices=("sum", "larger"), default="sum",
                        help="what is the sum, or is it larger than a number close to it: yes or no")  # fmt: skip
    parser.add_argument("--stage", choices=("search", "train", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rate", type=float, default=1e-4)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    if args.stage != "train":
        size = (args.problems, args.numbers, args.largest, args.question)
        print("search:", asyncio.run(grow(args.solver, tokenizer, args.out / "trees", *size)))
        counts = build(args.out / "trees", args.out / "data")
        for file in (args.out / "data").glob("*.jsonl"):
            file.write_text(file.read_text().replace(json.dumps(GOAL)[1:-1], ""))
        print("labels:", dict(counts), flush=True)
    if args.stage == "search":
        return

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to("cuda")
    sums = [make_sum(FIRST_CHECK + number, args.numbers, args.largest, args.question) for number in range(300)]
    torch.manual_seed(0)
    texts = solve(model, tokenizer, [ask(p.text) for p in sums], 20 * args.numbers, sample=True)
    rows = [{"problem": p.text, "steps": split(text)} for p, text in zip(sums, texts)]
    rows = [row | {"label": first_mistake(row["problem"], row["steps"])} for row in rows if row["steps"]]
    report = {"model": args.model, "problems": args.problems, "numbers": args.numbers, "largest": args.largest,
              "question": args.question, "epochs": args.epochs}  # fmt: skip
    for when in ("before", "after"):
        if when == "after":
            file = args.out / "data" / "tree_train.jsonl"
            torch.cuda.empty_cache()  # the long prompts of the marking before have filled the card
            model, report["loss"] = train(model, tokenizer, file, args.epochs, args.batch, args.rate)
            model.save_pretrained(args.out / "model")
            tokenizer.save_pretrained(args.out / "model")
        judged = judge(model, tokenizer, rows, 64, 60 + 9 * args.numbers, repetition_penalty=1.0)
        report[when] = compare(judged)
        print(when, json.dumps(report[when]), flush=True)
        with open(args.out / f"{when}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(json.dumps(row) + "\n" for row in judged)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
