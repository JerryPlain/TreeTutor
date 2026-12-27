"""Turn trees into training data: one sample per step, labelled only where both signals agree."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from . import prompts
from .tree import Node, Tree


@dataclass
class Sample:
    problem_id: str
    problem: str
    steps: list[str]  # the earlier steps, all correct
    step: str  # the step to judge
    correct: bool
    reason: str = ""

    def messages(self) -> list[dict]:
        answer = prompts.reward_answer(self.correct, self.reason)
        return [*prompts.reward(self.problem, self.steps, self.step), {"role": "assistant", "content": answer}]


def usable_steps(path: list[Node]) -> tuple[list[Node], str]:
    """Return the steps of a finished solution whose verdicts can be trusted, and what kind of solution it is.

    A chain of correct steps ends in the right answer, and a wrong answer needs a wrong step somewhere. Where the
    verdicts and the answer do not fit together, some verdict is wrong and nobody knows which, so nothing is used.
    """
    verdicts = [node.verdict for node in path]
    right = path[-1].outcome == 1
    if not right and -1 in verdicts:
        # What follows the first mistake builds on it, so it is neither correct nor a mistake of its own.
        path = path[: verdicts.index(-1) + 1]
        kind = "wrong answer, first mistake found"
    elif right and -1 not in verdicts:
        kind = "right answer, every step correct"
    elif right:
        return [], "dropped: right answer, but a step judged incorrect"
    else:
        return [], "dropped: wrong answer, but no step judged incorrect"
    if any(node.verdict == 0 for node in path):
        return [], "dropped: a step without a verdict"
    return path, kind


def tree_samples(tree: Tree, counts: Counter) -> list[Sample]:
    """Samples of one tree. A step that several solutions share gives one sample."""
    chosen: dict[int, Node] = {}
    for path in tree.finished():
        steps, kind = usable_steps(path)
        counts[kind] += 1
        chosen.update({node.id: node for node in steps})
    samples = []
    for node in chosen.values():
        if node.tool == "refuted" and node.verdict == 1:
            counts["(steps) judged correct against a false calculation"] += 1
            continue
        earlier = [step.step for step in tree.path(node)[:-1]]
        samples.append(Sample(tree.problem.id, tree.problem.text, earlier, node.step, node.verdict == 1, node.reason))
    return samples


def balance(samples: list[Sample], correct_per_incorrect: float, rng: random.Random) -> list[Sample]:
    """Thin out the more frequent label. A model that sees few mistakes learns to wave everything through."""
    correct = [sample for sample in samples if sample.correct]
    incorrect = [sample for sample in samples if not sample.correct]
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    correct = correct[: round(len(incorrect) * correct_per_incorrect)]
    incorrect = incorrect[: round(len(correct) / correct_per_incorrect)]
    mixed = correct + incorrect
    rng.shuffle(mixed)
    return mixed


def is_validation(problem_id: str, share: float) -> bool:
    """Split by problem, so that no problem is in both parts, and the same way in every run."""
    return int(hashlib.sha256(problem_id.encode()).hexdigest()[:8], 16) / 2**32 < share


def write(samples: Iterable[Sample], folder: Path, name: str, validation: float, counts: Counter) -> None:
    """Write ``<name>_train.jsonl`` and ``<name>_val.jsonl`` and register both for LLaMA-Factory."""
    folder.mkdir(parents=True, exist_ok=True)
    info_file = folder / "dataset_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    parts: dict[str, list[Sample]] = {"train": [], "val": []}
    for sample in samples:
        parts["val" if is_validation(sample.problem_id, validation) else "train"].append(sample)
    for part, part_samples in parts.items():
        file = folder / f"{name}_{part}.jsonl"
        with open(file, "w", encoding="utf-8") as out:
            for sample in part_samples:
                out.write(
                    json.dumps({"id": sample.problem_id, "messages": sample.messages()}, ensure_ascii=False) + "\n"
                )
        info[f"{name}_{part}"] = {
            "file_name": file.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant",
                     "system_tag": "system"},
        }  # fmt: skip
        counts[f"{part}: correct steps"] = sum(sample.correct for sample in part_samples)
        counts[f"{part}: incorrect steps"] = sum(not sample.correct for sample in part_samples)
    info_file.write_text(json.dumps(info, indent=2) + "\n")
    (folder / f"{name}_stats.json").write_text(json.dumps(dict(counts), indent=2) + "\n")


def build(trees: Path, folder: Path, name: str = "tree", correct_per_incorrect: float = 1.0, limit: int | None = None,
          validation: float = 0.05, held_out: frozenset[str] | set[str] = frozenset(), seed: int = 0) -> Counter:  # fmt: skip
    """Read every tree in a folder and write the training data."""
    from .problems import fingerprint

    counts: Counter = Counter()
    samples = []
    for file in sorted(trees.glob("*.json")):
        tree = Tree.load(file)
        if fingerprint(tree.problem.text) in held_out:
            counts["(problems) left out: used in the evaluation"] += 1
            continue
        counts["(problems) read"] += 1
        samples += tree_samples(tree, counts)
    counts["(steps) labelled correct"] = sum(sample.correct for sample in samples)
    counts["(steps) labelled incorrect"] = sum(not sample.correct for sample in samples)
    write(balance(samples, correct_per_incorrect, random.Random(seed))[:limit], folder, name, validation, counts)
    return counts
