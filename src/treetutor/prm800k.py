"""The human baseline: steps labelled by human annotators, from OpenAI's PRM800K, in the same form as ours."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from .dataset import Sample, balance, write
from .problems import fingerprint

SOURCE = "tasksource/PRM800K"


def samples_from(record: dict) -> Iterator[Sample]:
    """Every rated step of one PRM800K record. Ratings are +1, 0 (neutral) and -1; neutral steps are left out."""
    problem = record["question"]["problem"].strip()
    earlier: list[str] = []
    for step in record["label"]["steps"]:
        completions = step["completions"] or []
        for completion in completions:
            if completion["rating"] in (1, -1) and not completion.get("flagged"):
                yield Sample(
                    fingerprint(problem), problem, list(earlier), completion["text"].strip(), completion["rating"] == 1
                )
        chosen = step["chosen_completion"]
        if step.get("human_completion"):
            earlier.append(step["human_completion"]["text"].strip())
        elif chosen is not None and completions[chosen]["rating"] != -1:
            earlier.append(completions[chosen]["text"].strip())
        else:
            return


def build(folder: Path, limit: int, held_out: set[str], name: str = "prm800k", correct_per_incorrect: float = 1.0,
          validation: float = 0.05, seed: int = 0, file: Path | None = None) -> Counter:  # fmt: skip
    if file is None:
        from huggingface_hub import hf_hub_download

        file = Path(hf_hub_download(SOURCE, "phase2_train.jsonl", repo_type="dataset"))
    counts: Counter = Counter()
    unique: dict[tuple, Sample] = {}
    with open(file, encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            if fingerprint(record["question"]["problem"]) in held_out:
                counts["(solutions) left out: used in the evaluation"] += 1
                continue
            counts["(solutions) read"] += 1
            for sample in samples_from(record):
                unique[(sample.problem_id, *sample.steps, sample.step)] = sample
    counts["(steps) labelled correct"] = sum(sample.correct for sample in unique.values())
    counts["(steps) labelled incorrect"] = sum(not sample.correct for sample in unique.values())
    write(
        balance(list(unique.values()), correct_per_incorrect, random.Random(seed))[:limit],
        folder,
        name,
        validation,
        counts,
    )
    return counts
