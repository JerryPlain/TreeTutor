"""Does the search earn its keep? With the toy solver: the same number of written steps, spent in four ways.

Counts, per 100 written steps, the different steps that get a label, the mistakes among them, and the mistakes that sit
next to a right step from the same start. It shows how the search spends its steps, not what a language model gains.

    python scripts/compare_search.py
"""

from __future__ import annotations

import argparse
import asyncio
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from verdicttree.dataset import tree_samples
from verdicttree.scripted import ScriptedChat, make_problem
from verdicttree.search import Search, SearchSettings
from verdicttree.tree import Node, Tree
from verdicttree.verify import Verifier


class Here:
    """Stands in for the sandbox: the claims are plain sums, so they can be tested in this process."""

    async def call(self, function, *arguments):
        return function(*arguments)


class RandomSearch(Search):
    def _select(self, tree: Tree, rng: random.Random) -> Node:
        return rng.choice([node for node in tree.nodes if not node.expanded and not node.closed])


class BreadthFirstSearch(Search):
    def _select(self, tree: Tree, rng: random.Random) -> Node:
        return min((node for node in tree.nodes if not node.expanded and not node.closed), key=lambda node: node.depth)


class Independent(Search):
    """Solutions from scratch, one after the other."""

    def _select(self, tree: Tree, rng: random.Random) -> Node:
        return tree.root


WAYS = {"tree search (UCT)": Search, "tree search, breadth first": BreadthFirstSearch,
        "tree search, random step": RandomSearch, "independent solutions": Independent}  # fmt: skip


async def grow(way: str, seed: int, length: int, slips: float, budget: int) -> Tree:
    model = ScriptedChat(slip_rate=slips, oversight_rate=0.05, seed=seed)
    problem = make_problem(seed, length)
    verifier = Verifier(model, model, Here())
    independent = way == "independent solutions"
    settings = SearchSettings(max_depth=length, seed=seed, children=1 if independent else 3)
    search = WAYS[way](model, verifier, settings)
    tree = Tree(problem)
    rng = random.Random(seed)
    while len(tree.nodes) - 1 < budget and not tree.root.closed:
        if independent:
            tree.root.children, earlier = [], tree.root.children  # a fresh start does not know the earlier ones
            await search.round(tree, rng)
            tree.root.children = earlier + tree.root.children
        else:
            await search.round(tree, rng)
    return tree


def measure(job: tuple) -> Counter:
    tree = asyncio.run(grow(*job))
    found = {(tuple(sample.steps), sample.step): sample.correct for sample in tree_samples(tree, Counter())}
    right_from = {start for (start, _), correct in found.items() if correct}
    mistakes = [start for (start, _), correct in found.items() if not correct]
    return Counter(written=len(tree.nodes) - 1, labelled=len(found), mistakes=len(mistakes),
                   beside=sum(start in right_from for start in mistakes))  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=int, default=200)
    parser.add_argument("--length", type=int, default=9, help="numbers in the row, so steps in a solution")
    parser.add_argument("--slips", type=float, default=0.2, help="how often the solver is wrong")
    parser.add_argument("--steps", type=int, default=200, help="steps to write per problem")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"{'per 100 written steps':28}{'labelled':>10}{'mistakes':>10}{'mistakes beside a right step':>30}")
    with ProcessPoolExecutor(args.workers) as pool:
        for way in WAYS:
            jobs = [(way, seed, args.length, args.slips, args.steps) for seed in range(args.problems)]
            total = sum(pool.map(measure, jobs, chunksize=8), Counter())
            rates = [100 * total[key] / total["written"] for key in ("labelled", "mistakes", "beside")]
            print(f"{way:28}{rates[0]:10.1f}{rates[1]:10.1f}{rates[2]:30.1f}")


if __name__ == "__main__":
    main()
