"""The search tree: one node per reasoning step."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Problem:
    id: str
    text: str
    answer: str
    subject: str = ""
    level: str = ""


@dataclass
class Node:
    id: int
    parent: int | None
    depth: int = 0
    goal: str = ""
    work: str = ""
    born: str = "root"  # "root", "expansion" or "rollout"
    round: int = 0  # of the search that wrote it, counted from 1
    # Is the step right? Filled in by verify.py.
    verdict: int = 0  # +1 correct, -1 incorrect, 0 no verdict
    tool: str = "unknown"  # "confirmed", "refuted" or "unknown"
    report: list[str] = field(default_factory=list)
    reason: str = ""
    # Does it finish the problem?
    answer: str | None = None  # the boxed answer, if this step gives one
    outcome: int = 0  # +1 the answer is right, -1 wrong, 0 the node is not an end
    # Search statistics.
    visits: int = 0
    total: float = 0.0
    expanded: bool = False
    closed: bool = False  # nothing left to explore below
    children: list[int] = field(default_factory=list)

    @property
    def value(self) -> float:
        return self.total / self.visits if self.visits else 0.0

    @property
    def step(self) -> str:
        return f"{self.goal}\n{self.work}"


class Tree:
    def __init__(self, problem: Problem, settings: dict | None = None):
        self.problem = problem
        self.settings = settings or {}
        self.nodes = [Node(id=0, parent=None, visits=1)]
        self.rounds = 0

    @property
    def root(self) -> Node:
        return self.nodes[0]

    def add(self, parent: Node, goal: str, work: str, born: str) -> Node:
        node = Node(
            id=len(self.nodes), parent=parent.id, depth=parent.depth + 1, goal=goal, work=work, born=born,
            round=self.rounds,
        )  # fmt: skip
        self.nodes.append(node)
        parent.children.append(node.id)
        return node

    def path(self, node: Node) -> list[Node]:
        """The steps from the first one down to ``node``; the root is not a step."""
        steps = []
        while node.parent is not None:
            steps.append(node)
            node = self.nodes[node.parent]
        return steps[::-1]

    def finished(self) -> list[list[Node]]:
        """Every path that ends in an answer."""
        return [self.path(node) for node in self.nodes if node.outcome]

    def save(self, file: Path) -> None:
        """Write the tree in one go, so that an interrupted run never leaves half a file."""
        data = {
            "problem": asdict(self.problem),
            "settings": self.settings,
            "nodes": [asdict(node) for node in self.nodes],
        }
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, file)

    @classmethod
    def load(cls, file: Path) -> Tree:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        tree = cls(Problem(**data["problem"]), data["settings"])
        tree.nodes = [Node(**node) for node in data["nodes"]]
        tree.rounds = max(node.round for node in tree.nodes)
        return tree
