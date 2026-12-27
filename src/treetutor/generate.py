"""Search many problems at once and write one JSON file per tree."""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .llm import LLMError
from .problems import file_name
from .search import Search
from .tree import Problem


async def generate(search: Search, problems: Iterable[Problem], folder: Path, in_flight: int = 32) -> Counter:
    """Grow a tree for each problem that has none in ``folder`` yet. Problems that fail are listed, not hidden."""
    folder.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    slots = asyncio.Semaphore(in_flight)

    async def one(problem: Problem) -> None:
        file = folder / file_name(problem.id)
        if file.exists():
            counts["done before"] += 1
            return
        async with slots:
            try:
                tree = await search.run(problem)
            except LLMError as error:
                counts["failed"] += 1
                with open(folder / "failures.jsonl", "a", encoding="utf-8") as log:
                    log.write(json.dumps({"id": problem.id, "error": str(error)}) + "\n")
                return
        tree.save(file)
        counts["trees"] += 1
        counts["steps"] += len(tree.nodes) - 1
        counts["right answers"] += sum(node.outcome == 1 for node in tree.nodes)
        counts["wrong answers"] += sum(node.outcome == -1 for node in tree.nodes)
        if counts["trees"] % 10 == 0:
            print(dict(counts), file=sys.stderr, flush=True)

    await asyncio.gather(*(one(problem) for problem in problems))
    return counts
