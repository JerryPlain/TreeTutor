"""Write the data of the demo page: real search trees, training examples, and a model before and after fine-tuning.

    python scripts/small_experiment.py --out runs/small
    verdicttree generate --config configs/generate.yaml --out runs/math --limit 100
    python scripts/export_demo.py --small runs/small --trees runs/math/trees/a.json runs/math/trees/b.json

Nothing is picked or polished on the way: the page shows every test solution, and the trees as the search has left them.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from verdicttree.dataset import tree_samples, usable_steps
from verdicttree.tree import Tree

ROOT = Path(__file__).resolve().parents[1]


def read_lines(file: Path) -> list[dict]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def judgements(small: Path) -> dict:
    """Every test solution with its first wrong step (-1: none), and what the model said before and after."""
    before, after = read_lines(small / "before.jsonl"), read_lines(small / "after.jsonl")
    return {
        "solutions": [
            {
                "problem": old["problem"],
                "steps": [step.split("\n", 1)[1] for step in old["steps"]],
                "truth": old["label"],
                "before": {"found": old["prediction"], "answers": old["answers"]},
                "after": {"found": new["prediction"], "answers": new["answers"]},
            }
            for old, new in zip(before, after, strict=True)
        ]
    }


def training(small: Path, shown: int) -> dict:
    report = json.loads((small / "report.json").read_text())
    trees = [json.loads(file.read_text()) for file in sorted((small / "trees").glob("*.json"))]
    samples = read_lines(small / "data" / "tree_train.jsonl")
    examples = [
        {"question": sample["messages"][1]["content"], "answer": sample["messages"][2]["content"]}
        for sample in random.Random(0).sample(samples, shown)
    ]
    return {
        "problems": len(trees),
        "steps": sum(len(tree["nodes"]) - 1 for tree in trees),
        "labels": report["labels"],
        "examples_total": len(samples),
        "examples": examples,
        "loss": report["loss"],
        "epochs": report["epochs"],
        "minutes": report["minutes"],
        "scores": report["scores"],
    }


def step_uses(tree: Tree) -> dict[int, str]:
    """What becomes of every step: "correct" or "incorrect" as a training example, or why it is not used."""
    uses: dict[int, str] = {}
    for path in tree.finished():
        used, kind = usable_steps(path)
        for node in path:
            if node in used:
                uses[node.id] = "correct" if node.verdict == 1 else "incorrect"
            else:
                uses.setdefault(node.id, "after the first mistake" if used else kind.removeprefix("dropped: "))
    kept = len(tree_samples(tree, Counter()))
    for node in tree.nodes[1:]:
        if uses.get(node.id) == "correct" and node.tool == "refuted":
            uses[node.id] = "the calculator and the judge disagree"
        uses.setdefault(node.id, "no answer was reached")
    assert kept == sum(use in ("correct", "incorrect") for use in uses.values())
    return uses


def real_tree(file: Path) -> dict:
    tree = Tree.load(file)
    uses = step_uses(tree)
    keys = ("parent", "round", "goal", "work", "report", "tool", "verdict", "reason", "answer", "outcome")
    return {
        "problem": tree.problem.text,
        "answer": tree.problem.answer,
        "nodes": [{key: getattr(node, key) for key in keys} | {"use": uses[node.id]} for node in tree.nodes[1:]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--small", type=Path, help="a folder of small_experiment.py")
    parser.add_argument("--trees", type=Path, nargs="+", help="tree files of the search")
    parser.add_argument("--examples", type=int, default=40, help="training examples to show")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data")
    args = parser.parse_args()
    parts = {}
    if args.small:
        parts["judgements"] = judgements(args.small)
        parts["training"] = training(args.small, args.examples)
    if args.trees:
        parts["trees"] = [real_tree(file) for file in args.trees]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in parts.items():
        file = args.out / f"{name}.json"
        file.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(file, round(file.stat().st_size / 1000), "kB")


if __name__ == "__main__":
    main()
