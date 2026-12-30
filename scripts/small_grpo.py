"""Reinforcement learning on a small scale: a solver learns from the reward model of ``small_solver.py``.

    pip install -e ".[small,rl]"
    python scripts/small_solver.py --solver http://localhost:8000/v1 --out runs/solver
    vllm serve runs/solver/model --served-model-name prm --port 8001 --gpu-memory-utilization 0.2 --generation-config vllm
    python scripts/small_grpo.py --prm http://localhost:8001/v1 --reward both --out runs/grpo/both_0

The solver, Qwen2.5-0.5B-Instruct, writes eight solutions to each problem. GRPO makes those that score above the average
of their group more likely and the others less likely. The score is one of four:

    answer   1 if the final answer is right and stands in its box, else 0
    both     the same, plus up to 1 more for the steps before the first mistake that the reward model finds
    steps    only the points for the steps, to see what happens without the answer
    exact    like both, but with the exact check in place of the reward model: marks that are never wrong

What the steps are worth depends on ``--out-of``: their share of the solution (own), their number compared with the
longest of the eight (longest), or the part of the problem's additions that they have done (problem). The first
teaches the solver to stop early and the second to fill the page, so ``--out-of problem`` is the one to use. With
``--calculate``, a calculator helps the reward model.

The problems are the toy sums again, new ones for the training and others for the test, so every step can be checked
exactly. ``exact`` shows what a perfect reward model would be worth. The other three never see the exact check.

With ``--question larger``, the answer is yes or no, and a wrong solution has it right every other time. The reward model
must come from ``small_solver.py --question larger``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")

import httpx
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from small_solver import (
    FIRST_TEST,
    additions,
    ask,
    calculates,
    first_mistake,
    is_boxed,
    is_solved,
    make_sum,
    read,
    solve,
    split,
)
from treetutor import prompts
from treetutor.processbench import NO_ERROR


def problems(first: int, count: int, length: int, largest: int, question: str = "sum") -> list[dict]:
    rows = []
    for number in range(first, first + count):
        problem = make_sum(number, length, largest, question)
        rows.append({"prompt": ask(problem.text), "problem": problem.text, "answer": problem.answer})
    return rows


def progress(problem: str, steps: list[str], out_of: str, longest: int) -> float:
    """What the steps before the first mistake are worth, between 0 and 1."""
    if out_of == "problem":  # a problem with 20 numbers needs 19 additions
        return min(1.0, additions(steps) / (len(read(problem)[0]) - 1))
    return len(steps) / longest


def score(right: bool, mistake: int | None, kind: str, share: float) -> float | None:
    """The reward of one solution. ``mistake`` is the first step that the reward model calls wrong."""
    if kind == "answer":
        return float(right)
    if mistake is None:
        return None  # no verdict: leave the solution out
    if kind == "steps":
        return share
    if not right and mistake == NO_ERROR:
        return 0.0  # there must be a mistake, and the reward model has missed it
    return right + share


class Reward:
    """Asks the reward model about every step of every solution at once. It runs on a vLLM server."""

    def __init__(self, kind: str, out_of: str, calculate: bool, url: str | None, tokenizer, max_tokens: int, log: Path):
        self.kind, self.out_of, self.calculate = kind, out_of, calculate
        self.tokenizer, self.max_tokens, self.log = tokenizer, max_tokens, log
        self.http = httpx.Client(base_url=(url or "http://localhost").rstrip("/") + "/", timeout=600)
        self.__name__ = kind

    def ask(self, texts: list[str]) -> list[bool | None]:
        body = {"model": "prm", "prompt": texts, "temperature": 0, "max_tokens": self.max_tokens}
        choices = self.http.post("completions", json=body).raise_for_status().json()["choices"]
        return [prompts.read_reward(choice["text"]) for choice in sorted(choices, key=lambda c: c["index"])]

    def verdicts(self, asked: list[list[dict]]) -> list[bool | None]:
        texts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in asked]
        parts = [texts[start : start + 128] for start in range(0, len(texts), 128)]
        with ThreadPoolExecutor(32) as pool:  # all at once; the server decides how many it works on
            return [verdict for part in pool.map(self.ask, parts) for verdict in part]

    def first_mistakes(self, problems: list[str], solutions: list[list[str]]) -> list[int | None]:
        """The first step of each solution that is called wrong, or None if there is a step without a verdict before."""
        if self.kind == "exact":
            return [first_mistake(p, s) for p, s in zip(problems, solutions)]
        asked = [prompts.reward(p, s[:i], step) for p, s in zip(problems, solutions) for i, step in enumerate(s)]
        if self.kind == "answer" or not asked:
            return [NO_ERROR] * len(solutions)
        verdicts, found = iter(self.verdicts(asked)), []
        for steps in solutions:
            said = [next(verdicts) for _ in steps]
            if self.calculate:
                said = [verdict if calculates(step) else False for verdict, step in zip(said, steps)]
            place = next((i for i, verdict in enumerate(said) if verdict is not True), NO_ERROR)
            found.append(None if place != NO_ERROR and said[place] is None else place)
        return found

    def __call__(self, completions, problem, answer, **_) -> list[float | None]:
        texts = [completion[0]["content"] for completion in completions]
        steps = [split(text) for text in texts]
        longest: dict[str, int] = {}  # of the solutions to the same problem
        for p, s in zip(problem, steps):
            longest[p] = max(longest.get(p, 0), len(s))
        rows = []
        for p, text, a, s, mistake in zip(problem, texts, answer, steps, self.first_mistakes(problem, steps)):
            right = is_boxed(text, a)
            before = s[:mistake] if mistake is not None and mistake != NO_ERROR else s
            share = progress(p, before, self.out_of, longest[p] if self.out_of == "longest" else max(1, len(s)))
            reward = score(right, mistake, self.kind, share) if s else 0.0
            rows.append({"problem": p, "steps": s, "right": right, "mistake": mistake, "reward": reward})
        if not self.log.exists():  # keep the groups of the first update, to look at
            self.log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return [row["reward"] for row in rows]


def measure(texts: list[str], rows: list[dict]) -> dict[str, float]:
    steps = [split(text) for text in texts]
    right = [is_solved(text, row["answer"]) for text, row in zip(texts, rows)]
    whole = [first_mistake(row["problem"], s) == NO_ERROR for row, s in zip(rows, steps)]
    return {
        "right_answer": 100 * sum(right) / len(rows),
        "right_answer_and_every_step": 100 * sum(r and w for r, w in zip(right, whole)) / len(rows),
        "steps_written": sum(map(len, steps)) / len(rows),
    }


class Test(TrainerCallback):
    """Greedy answers to the test problems, before the first update and then every few updates."""

    def __init__(self, tokenizer, rows, every: int, max_new_tokens: int, folder: Path, info: dict):
        self.tokenizer, self.rows, self.every, self.length = tokenizer, rows, every, max_new_tokens
        self.folder, self.report, self.began = folder, info | {"test": []}, time.time()

    def run(self, model, step: int) -> None:
        texts = solve(model, self.tokenizer, [row["prompt"] for row in self.rows], self.length)
        self.report["test"].append({"update": step, **measure(texts, self.rows)})
        print(json.dumps(self.report["test"][-1]), f"{time.time() - self.began:.0f} s", flush=True)
        (self.folder / "report.json").write_text(json.dumps(self.report, indent=2) + "\n")
        with open(self.folder / f"solutions_{step:04d}.jsonl", "w", encoding="utf-8") as out:
            for row, text in zip(self.rows, texts):
                out.write(json.dumps({"problem": row["problem"], "answer": row["answer"], "solution": text}) + "\n")

    def on_train_begin(self, args, state, control, model=None, **_):
        self.run(model, 0)

    def on_step_end(self, args, state, control, model=None, **_):
        if state.global_step % self.every == 0:
            self.run(model, state.global_step)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reward", choices=("answer", "both", "steps", "exact"), default="both")
    parser.add_argument(
        "--out-of",
        choices=("own", "longest", "problem"),
        default="own",
        help="what the steps before the first mistake are compared with: all steps of the solution, the steps of the "
        "longest solution in the group, or the additions that the problem needs",
    )
    parser.add_argument(
        "--calculate",
        action="store_true",
        help="a step with a wrong calculation is a mistake, whatever the reward model says",
    )
    parser.add_argument("--prm", metavar="URL", help="a vLLM server with the reward model")
    parser.add_argument("--solver", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("runs/grpo"))
    parser.add_argument("--numbers", type=int, default=12, help="how many numbers a problem adds up")
    parser.add_argument("--largest", type=int, default=29, help="the largest of them")
    parser.add_argument("--question", choices=("sum", "larger"), default="sum",
                        help="what is the sum, or is it larger than a number close to it: yes or no")  # fmt: skip
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--group", type=int, default=8, help="solutions per problem")
    parser.add_argument("--batch", type=int, default=16, help="problems per update")
    parser.add_argument("--rate", type=float, default=2e-6)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--every", type=int, default=20, help="updates between two tests")
    parser.add_argument("--max-tokens", type=int, help="of a solution; by default 160 and 8 more for every number")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.max_tokens = args.max_tokens or 160 + 8 * args.numbers
    args.out.mkdir(parents=True, exist_ok=True)

    size = (args.numbers, args.largest, args.question)
    training = problems(10_000 + 100_000 * args.seed, args.updates * args.batch, *size)
    test = problems(FIRST_TEST, args.test, *size)
    known = {row["problem"] for row in test}
    training = [row for row in training if row["problem"] not in known]
    tokenizer = AutoTokenizer.from_pretrained(args.solver)
    reward = Reward(
        args.reward, args.out_of, args.calculate, args.prm, tokenizer, 60 + 9 * args.numbers,
        args.out / "first_update.jsonl",
    )  # fmt: skip
    settings = GRPOConfig(
        output_dir=str(args.out / "trainer"), max_steps=args.updates, learning_rate=args.rate, warmup_steps=10,
        num_generations=args.group, per_device_train_batch_size=args.batch * args.group // 8,
        gradient_accumulation_steps=8, temperature=1.0,  # one update in eight parts, to fit on the card with the server
        max_completion_length=args.max_tokens, bf16=True, seed=args.seed, logging_steps=5, save_strategy="no",
        report_to="none", disable_tqdm=True, gradient_checkpointing=False,
    )  # fmt: skip
    info = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    solver = AutoModelForCausalLM.from_pretrained(args.solver, dtype=torch.float32)
    trainer = GRPOTrainer(
        model=solver, processing_class=tokenizer, reward_funcs=reward, args=settings,
        train_dataset=Dataset.from_list(training),
        callbacks=[Test(tokenizer, test, args.every, args.max_tokens, args.out, info)],
    )  # fmt: skip
    trainer.train()
    (args.out / "log.json").write_text(json.dumps(trainer.state.log_history, indent=1) + "\n")


if __name__ == "__main__":
    main()
