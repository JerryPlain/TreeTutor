"""Monte Carlo tree search over reasoning steps.

One round has the four moves of the textbook. Select: walk down the tree by UCT to a step that has not been expanded.
Expand: sample its next steps and check them. Simulate: solve the problem to the end from each of them. Backpropagate:
give every step on the way what came of it.

Every new step is solved to the end, also one that was judged wrong: a verdict only becomes a label when the final answer
confirms it (see dataset.py), and a mistake next to a right step from the same start is the most telling sample there is.
"""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass

from . import prompts
from .answers import last_boxed
from .llm import Chat, Incomplete
from .tree import Node, Problem, Tree
from .verify import Verifier


@dataclass
class SearchSettings:
    rounds: int = 8  # searches per problem, at most
    children: int = 3  # next steps sampled per expansion (K)
    max_depth: int = 12  # steps per solution, at most
    exploration: float = 1.414  # c in UCT
    outcome_weight: float = 1.0  # beta: how much the final answer counts next to the steps
    decay: float = 0.9  # gamma: how much of a result each step further up receives
    want_right: int = 3  # stop once there are this many solutions with a right answer ...
    want_wrong: int = 3  # ... and this many with a wrong one
    temperature: float = 1.0
    step_tokens: int = 800
    seed: int = 0


def returns(verdicts: list[int], outcome: int, outcome_weight: float) -> list[float]:
    """For each step of a finished solution: how well did it go from there? Between -1 and 1.

    The average verdict of the steps that follow and the final outcome, weighted 1 to ``outcome_weight``. The last step
    has nothing after it but the outcome.
    """
    results = []
    for position in range(len(verdicts)):
        later = verdicts[position + 1 :]
        if later:
            results.append((sum(later) / len(later) + outcome_weight * outcome) / (1 + outcome_weight))
        else:
            results.append(float(outcome))
    return results


class Search:
    def __init__(self, policy: Chat, verifier: Verifier, settings: SearchSettings):
        self.policy = policy
        self.verifier = verifier
        self.settings = settings

    async def run(self, problem: Problem) -> Tree:
        tree = Tree(problem, vars(self.settings).copy())
        rng = random.Random(f"{self.settings.seed}/{problem.id}")
        for _ in range(self.settings.rounds):
            outcomes = [node.outcome for node in tree.nodes]
            enough = outcomes.count(1) >= self.settings.want_right and outcomes.count(-1) >= self.settings.want_wrong
            if tree.root.closed or enough:
                break
            await self.round(tree, rng)
        return tree

    async def round(self, tree: Tree, rng: random.Random) -> None:
        tree.rounds += 1
        node = self._select(tree, rng)
        fresh = await self._expand(tree, node)
        for path in await asyncio.gather(*(self._roll_out(tree, child) for child in fresh)):
            self._back_up(tree, path)
        self._close(tree)

    def _select(self, tree: Tree, rng: random.Random) -> Node:
        """Walk down by UCT to the first node that has not been expanded."""
        node = tree.root
        while node.expanded:
            children = [tree.nodes[i] for i in node.children if not tree.nodes[i].closed]
            bonus = self.settings.exploration * math.sqrt(math.log(node.visits + 1))
            scores = [child.value + bonus / math.sqrt(child.visits + 1) for child in children]
            node = rng.choice([child for child, score in zip(children, scores) if score == max(scores)])
        return node

    async def _expand(self, tree: Tree, node: Node) -> list[Node]:
        """Sample next steps for a node. A step left over from a rollout counts as one of its children."""
        node.expanded = True
        earlier = [step.step for step in tree.path(node)]
        known = {_squeeze(tree.nodes[i].work) for i in node.children}
        fresh = []
        for goal, work in await self._propose(
            tree.problem, earlier, max(1, self.settings.children - len(node.children))
        ):
            if _squeeze(work) not in known:  # the same step twice would only split its statistics
                known.add(_squeeze(work))
                fresh.append(tree.add(node, goal, work, "expansion"))
        await self._check(tree, fresh)
        return fresh

    async def _roll_out(self, tree: Tree, start: Node) -> list[Node]:
        """Write on from ``start``, one step at a time, until there is an answer. The new steps stay in the tree."""
        path = [start]
        while last_boxed(path[-1].work) is None and path[-1].depth < self.settings.max_depth:
            proposals = await self._propose(tree.problem, [step.step for step in tree.path(path[-1])], 1)
            if not proposals:
                break
            path.append(tree.add(path[-1], *proposals[0], "rollout"))
        await self._check(tree, path[1:])  # all at once: a check needs the earlier steps, not their verdicts
        return path

    async def _propose(self, problem: Problem, earlier: list[str], number: int) -> list[tuple[str, str]]:
        for _ in range(3):
            try:
                texts = await self.policy.chat(
                    prompts.propose(problem.text, earlier), n=number,
                    temperature=self.settings.temperature, max_tokens=self.settings.step_tokens,
                )  # fmt: skip
            except Incomplete:
                continue
            steps = [step for step in map(prompts.read_step, texts) if step]
            if steps:
                return steps
        return []

    async def _check(self, tree: Tree, nodes: list[Node]) -> None:
        async def check(node: Node) -> None:
            earlier = [step.step for step in tree.path(node)[:-1]]
            await asyncio.gather(
                self.verifier.check(tree.problem, earlier, node), self.verifier.grade(tree.problem, node)
            )
            node.visits, node.total = 1, float(node.verdict)  # the step's own verdict is its first piece of evidence

        await asyncio.gather(*(check(node) for node in nodes))

    def _back_up(self, tree: Tree, path: list[Node]) -> None:
        """Credit each step of a new path with what followed it, and the steps above with a faded share."""
        results = returns([step.verdict for step in path], path[-1].outcome, self.settings.outcome_weight)
        for step, result in zip(path, results):
            step.visits += 1
            step.total += result
        share = (path[0].verdict + results[0]) / 2
        node = path[0]
        while node.parent is not None:
            node = tree.nodes[node.parent]
            share *= self.settings.decay
            node.visits += 1
            node.total += share

    def _close(self, tree: Tree) -> None:
        """Mark what need not be visited again: ends, steps at the depth limit, and nodes whose children are all closed."""
        for node in reversed(tree.nodes):  # children come after their parents
            node.closed = bool(
                node.answer is not None
                or node.depth >= self.settings.max_depth
                or (node.expanded and all(tree.nodes[i].closed for i in node.children))
            )


def _squeeze(text: str) -> str:
    return "".join(text.split()).lower()
