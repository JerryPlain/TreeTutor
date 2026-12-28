"""New problems, solved with the reward model as the guide: with a tree search, and without one.

    vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --gpu-memory-utilization 0.4 --generation-config vllm
    vllm serve runs/sums12/prm/model --served-model-name prm --port 8001 --gpu-memory-utilization 0.4 \\
        --generation-config vllm
    python scripts/small_search.py --solver http://localhost:8000/v1 --prm http://localhost:8001/v1 \\
        --first runs/sums12/answer_0/solutions_0000.jsonl --out runs/sums12/search

It begins with the solution that the solver writes in one go (small_grpo.py has kept them from before its training). The
reward model reads it step by step, with a calculator at its side. Neither of them knows the answer. When a step is
called wrong, there are two ways to go on:

    without   start again from scratch
    with      go back to a step that was called right, and write on from the most promising one: the tree search

Both stop at the first whole solution in which no step is called wrong, or when the solver has written ``--budget`` steps
for each number of the problem. If there is none until then, the first solution stays the answer.

``marks_before.jsonl`` and ``marks_after.jsonl`` hold what the reward model alone says to the first solutions. Before its
fine-tuning, it is the same model as the solver.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
from collections import Counter
from pathlib import Path

import httpx
from transformers import AutoTokenizer

from small_experiment import read_verdict
from small_solver import GOAL, Solver, calculates, compare, final_answer, first_mistake, split, stated_answer
from treetutor import prompts
from treetutor.answers import normalize
from treetutor.generate import generate
from treetutor.llm import ChatClient, Incomplete
from treetutor.processbench import NO_ERROR
from treetutor.search import Search, SearchSettings
from treetutor.tree import Node, Problem, Tree


class Reader:
    """The reward model, before or after its fine-tuning."""

    def __init__(self, url: str, max_tokens: int):
        name = httpx.get(f"{url.rstrip('/')}/models").json()["data"][0]["id"]
        self.model, self.max_tokens = ChatClient(url, name, max_concurrency=128), max_tokens

    async def accepts(self, problem: str, steps: list[str], step: str) -> bool | None:
        """Is the next step right? None if there is no verdict."""
        try:
            answer = await self.model.chat(prompts.reward(problem, steps, step), max_tokens=self.max_tokens)
        except Incomplete:
            return None
        return read_verdict(answer[0])  # before its fine-tuning, it does not use the box yet

    async def first_mistake(self, problem: str, steps: list[str]) -> int | None:
        """The first step that it calls wrong, or None if there is a step without a verdict before."""
        for i, step in enumerate(steps):
            if (right := await self.accepts(problem, steps[:i], step)) is not True:
                return i if right is False else None
        return NO_ERROR


class Guide:
    """Takes the place of the checks that know the truth: the reward model, and a calculator."""

    def __init__(self, prm: Reader):
        self.prm = prm

    async def check(self, problem: Problem, earlier: list[str], node: Node) -> None:
        steps = [step.removeprefix(GOAL) for step in earlier]
        right = calculates(node.work) and await self.prm.accepts(problem.text, steps, node.work)
        node.verdict = 1 if right else -1

    async def grade(self, problem: Problem, node: Node) -> None:
        node.answer = stated_answer(node.work)  # nobody says whether it is the right one


def solution(tree: Tree) -> Node | None:
    """The end of the first whole solution without a step that was called wrong."""
    return next((node for node in tree.nodes if node.answer is not None and node.verdict > 0), None)


def is_right(tree: Tree, end: Node | None = None) -> bool:
    """Is the answer at this end of the tree right? Without an end: that of the solution written in one go."""
    answer = end.answer if end else final_answer(tree.settings["first"])
    return answer is not None and normalize(answer) == tree.problem.answer


class WithTree(Search):
    """The search of the pipeline, but the right answer is not known.

    So what comes back from a path is how far it got before the first step that is called wrong. The next round goes on
    at the front of the most promising branch. If no way on is found there, that step is a dead end, too, and the search
    goes back further.
    """

    def __init__(
        self, solver: Solver, guide: Guide, settings: SearchSettings, budget: int, first: dict[str, list[str]]
    ):
        super().__init__(solver, guide, settings)
        self.budget, self.first, self.written = budget, first, Counter()

    async def run(self, problem: Problem) -> Tree:
        tree, rng = Tree(problem, vars(self.settings).copy()), random.Random(problem.id)
        await self._begin(tree, self.first[problem.text])
        while self._goes_on(tree):
            await self.round(tree, rng)
        tree.settings["written"] = self.written[problem.id]
        return tree

    async def _begin(self, tree: Tree, steps: list[str]) -> None:
        """The first branch: what the solver has written in one go, up to the first step that is called wrong."""
        tree.settings["first"], self.written[tree.problem.id] = steps, len(steps)
        node = tree.root
        for step in steps[: self.settings.max_depth]:
            node = tree.add(node, GOAL.strip(), step, "first")
            await self._check(tree, [node])
            if node.verdict < 0:
                break
        if steps:
            self._back_up(tree, node)

    def _goes_on(self, tree: Tree) -> bool:
        return self.written[tree.problem.id] < self.budget and solution(tree) is None

    async def _propose(self, problem: Problem, earlier: list[str], number: int) -> list[tuple[str, str]]:
        self.written[problem.id] += number  # everything that the solver writes counts, also what is there already
        return await super()._propose(problem, earlier, number)

    async def round(self, tree: Tree, rng: random.Random) -> None:
        tree.rounds += 1
        node = self._select(tree, rng)
        fresh = [child for child in await self._expand(tree, node) if child.verdict > 0]
        for path in await asyncio.gather(*(self._roll_out(tree, child) for child in fresh)):
            self._back_up(tree, path[-1])
        if not fresh:  # no way on from here
            node.closed = node is not tree.root
            self._back_up(tree, node)

    def _select(self, tree: Tree, rng: random.Random) -> Node:
        """Walk down by UCT, as far as there is a way on."""
        node = tree.root
        while children := [tree.nodes[i] for i in node.children if not tree.nodes[i].closed]:
            bonus = self.settings.exploration * math.sqrt(math.log(node.visits + 1))
            scores = [child.value + bonus / math.sqrt(child.visits + 1) for child in children]
            node = children[scores.index(max(scores))]
        return node

    async def _roll_out(self, tree: Tree, start: Node) -> list[Node]:
        """Write on from ``start``, one step at a time, until there is an answer or a step is called wrong."""
        path = [start]
        while path[-1].verdict > 0 and path[-1].depth < self.settings.max_depth and self._goes_on(tree):
            proposals = await self._propose(tree.problem, [step.step for step in tree.path(path[-1])], 1)
            if not proposals:
                break
            path.append(tree.add(path[-1], *proposals[0], "rollout"))
            await self._check(tree, path[-1:])
        return path

    async def _check(self, tree: Tree, nodes: list[Node]) -> None:
        await super()._check(tree, nodes)
        for node in nodes:
            node.closed = node.verdict < 0 or node.answer is not None or node.depth >= self.settings.max_depth

    def _back_up(self, tree: Tree, end: Node) -> None:
        far = (end.depth - (end.verdict < 0)) / self.settings.max_depth
        for node in [tree.root, *tree.path(end)]:
            node.visits += 1
            node.total += far


class WithoutTree(WithTree):
    """One solution after the other, each of them from scratch."""

    def _select(self, tree: Tree, rng: random.Random) -> Node:
        tree.root.children = []  # a new start does not know the earlier ones
        return tree.root


WAYS = {"without": WithoutTree, "with": WithTree}


def report(trees: list[Tree]) -> dict[str, float]:
    """How many problems are solved, in one go and in the end, what the check lets pass, and how many steps it takes."""
    share = lambda hits: 100 * sum(hits) / len(trees)  # noqa: E731
    passed = [(tree, end) for tree in trees if (end := solution(tree))]
    return {
        "problems": len(trees),
        "solved_in_one_go": share(map(is_right, trees)),
        "solved": share(is_right(tree, solution(tree)) for tree in trees),
        "passed_the_check": len(passed),
        "passed_and_right": sum(is_right(tree, end) for tree, end in passed),
        "steps_written": sum(tree.settings["written"] for tree in trees) / len(trees),
    }


async def mark(reader: Reader, first: dict[str, list[str]], file: Path) -> None:
    """What the reward model alone says to the first solutions."""
    said = await asyncio.gather(*(reader.first_mistake(*solution) for solution in first.items()))
    rows = [
        {"problem": problem, "steps": steps, "label": first_mistake(problem, steps), "prediction": place}
        for (problem, steps), place in zip(first.items(), said)
    ]
    file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(file.stem, json.dumps(compare(rows)), flush=True)


async def solve(args) -> None:
    solver = Solver(args.solver, AutoTokenizer.from_pretrained(args.model))
    rows = [json.loads(line) for line in args.first.read_text().splitlines()]
    first = {row["problem"]: split(row["solution"]) for row in rows}
    problems = [Problem(f"sums/test/{i}", row["problem"], row["answer"], "sums") for i, row in enumerate(rows)]
    length = max(text.count(" + ") + text.count(" - ") + 1 for text in first)  # numbers in a problem
    prm = Reader(args.prm, 60 + 9 * length)
    results = {}
    for name in args.ways:
        settings = SearchSettings(
            children=args.children if name == "with" else 1, max_depth=length + 4, exploration=args.curiosity
        )
        search = WAYS[name](solver, Guide(prm), settings, args.budget * length, first)
        folder = args.out / name
        await generate(search, problems, folder, in_flight=args.in_flight)
        results[name] = report([Tree.load(file) for file in folder.glob("*.json")])
        print(name, json.dumps(results[name]), flush=True)
    if len(results) == len(WAYS):
        (args.out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
        await mark(Reader(args.solver, 60 + 9 * length), first, args.out / "marks_before.jsonl")
        await mark(prm, first, args.out / "marks_after.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", metavar="URL", required=True, help="a vLLM server with the solver")
    parser.add_argument("--prm", metavar="URL", required=True, help="a vLLM server with the reward model")
    parser.add_argument("--first", type=Path, required=True, help="the solver's own solutions, from small_grpo.py")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="the solver, for its tokenizer")
    parser.add_argument("--out", type=Path, default=Path("runs/search"))
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    parser.add_argument("--budget", type=int, default=10, help="steps to write, for each number of the problem")
    parser.add_argument("--children", type=int, default=3, help="next steps that the tree tries at one place")
    parser.add_argument("--curiosity", type=float, default=0.5, help="c in UCT")
    parser.add_argument("--in-flight", type=int, default=300, help="problems at the same time")
    args = parser.parse_args()
    asyncio.run(solve(args))


if __name__ == "__main__":
    main()
