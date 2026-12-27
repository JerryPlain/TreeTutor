"""Evaluate a reward model on ProcessBench: find the first wrong step of a solution, or say that there is none."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from . import prompts
from .llm import Chat, Incomplete

SPLITS = ("gsm8k", "math", "olympiadbench", "omnimath")
NO_ERROR = -1


async def first_error(
    model: Chat, problem: str, steps: Sequence[str], max_tokens: int = 1024
) -> tuple[int | None, list[str]]:
    """Judge one step after the other and stop at the first one called incorrect.

    Returns its index, -1 if every step passes, or None if the model gives no verdict somewhere. None is not turned into
    an error at that step: that would credit the model with mistakes that it did not find.
    """
    answers = []
    for index, step in enumerate(steps):
        try:
            answer = (await model.chat(prompts.reward(problem, list(steps[:index]), step), max_tokens=max_tokens))[0]
        except Incomplete:
            return None, answers
        answers.append(answer)
        correct = prompts.read_reward(answer)
        if correct is None:
            return None, answers
        if not correct:
            return index, answers
    return NO_ERROR, answers


def score(labels: Sequence[int], predictions: Sequence[int | None]) -> dict[str, float]:
    """ProcessBench's metrics in percent, and how often the model gave no verdict."""
    with_error = [label == guess for label, guess in zip(labels, predictions) if label != NO_ERROR]
    without = [label == guess for label, guess in zip(labels, predictions) if label == NO_ERROR]
    error_accuracy = 100 * sum(with_error) / len(with_error) if with_error else 0.0
    correct_accuracy = 100 * sum(without) / len(without) if without else 0.0
    total = error_accuracy + correct_accuracy
    return {
        "error_accuracy": error_accuracy,
        "correct_accuracy": correct_accuracy,
        "f1": 2 * error_accuracy * correct_accuracy / total if total else 0.0,
        "no_verdict": 100 * sum(guess is None for guess in predictions) / max(1, len(predictions)),
        "solutions": len(predictions),
    }


async def evaluate(model: Chat, folder: Path, splits: Sequence[str] = SPLITS, limit: int | None = None,
                   in_flight: int = 64) -> dict[str, dict[str, float]]:  # fmt: skip
    from datasets import load_dataset

    folder.mkdir(parents=True, exist_ok=True)
    slots = asyncio.Semaphore(in_flight)

    async def one(row: dict) -> dict:
        async with slots:
            guess, answers = await first_error(model, row["problem"], row["steps"])
        return {"id": row["id"], "label": row["label"], "prediction": guess, "answers": answers}

    results = {}
    for split in splits:
        rows = load_dataset("Qwen/ProcessBench", split=split)
        if limit and limit < len(rows):
            rows = rows.shuffle(seed=0).select(range(limit))
        judged = await asyncio.gather(*(one(row) for row in rows))
        with open(folder / f"{split}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in judged)
        results[split] = score([record["label"] for record in judged], [record["prediction"] for record in judged])
        print(f"{split:14s}" + "  ".join(f"{name} {value:.1f}" for name, value in results[split].items()), flush=True)
    results["average"] = {
        name: sum(result[name] for result in results.values()) / len(splits)
        for name in ("error_accuracy", "correct_accuracy", "f1", "no_verdict")
    }
    print(f"{'average':14s}" + "  ".join(f"{name} {value:.1f}" for name, value in results["average"].items()))
    (folder / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
