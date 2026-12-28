"""Write the data of the demo page: real search trees, training examples, and a model before and after fine-tuning.

    python scripts/small_experiment.py --out runs/small
    treetutor generate --config configs/generate.yaml --out runs/math --limit 100
    python scripts/export_demo.py --small runs/small --trees runs/math/trees/a.json runs/math/trees/b.json
    python scripts/export_demo.py --solvers runs/sums12 runs/sums20  # what small_solver.py and small_grpo.py have left

Nothing is picked or polished on the way: the page shows every test solution, and the trees as the search has left them.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from treetutor.dataset import tree_samples, usable_steps
from treetutor.processbench import NO_ERROR
from treetutor.tree import Tree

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


MISTAKES = ("none", "stops", "number", "calculation")


def goes_wrong(row: dict) -> str:
    """The first mistake of a solution. Who writes no answer at all has stopped too early, too."""
    from small_solver import is_correct, mistake, split

    kind = mistake(row["problem"], split(row["solution"]))[1]
    return "stops" if kind == "none" and not is_correct(row["solution"], row["answer"]) else kind


def post_training(folder: Path, shown: int = 30) -> dict:
    """One length of the sums: the reward model, and every solver that was trained with or without it.

    All runs with their share of right answers at every test, and what goes wrong in how many of the solutions. Of the
    first run with each reward also which of the test problems it solves, and its solutions to the first of them, with
    the place of the first mistake.
    """
    from small_solver import additions, first_mistake, is_correct, mistake, numbers, split

    prm = json.loads((folder / "prm" / "report.json").read_text())
    counts = json.loads((folder / "prm" / "data" / "tree_stats.json").read_text())
    trees = [json.loads(file.read_text()) for file in sorted((folder / "prm" / "trees").glob("*.json"))]
    outcomes = Counter(node["outcome"] for tree in trees for node in tree["nodes"])
    keys = ("solutions", "with_a_mistake", "first_mistake_found", "right_ones_accepted")
    data = {
        "numbers": prm["numbers"],
        "searched": {
            "problems": len(trees),
            "steps": sum(len(tree["nodes"]) - 1 for tree in trees),
            "solutions": {"right": outcomes[1], "wrong": outcomes[-1]},
            "labels": {"right": counts["(steps) labelled correct"], "wrong": counts["(steps) labelled incorrect"]},
            "examples": {"right": counts["train: correct steps"], "wrong": counts["train: incorrect steps"]},
        },
        "prm": {when: {key: round(prm[when][key], 1) for key in keys} for when in ("before", "after")},
        "runs": {}, "lines": {}, "mistakes": {}, "solved": {}, "solutions": {},
    }  # fmt: skip
    # does the reward model see every kind of mistake? [how many there are, how many of them it finds]
    kinds = {kind: [0, 0] for kind in MISTAKES}
    for row in read_lines(folder / "prm" / "after.jsonl"):
        place, kind = mistake(row["problem"], row["steps"])
        kinds[kind][0] += 1
        kinds[kind][1] += row["prediction"] == place
    data["prm"]["kinds"] = kinds
    for kind in ("answer", "both", "exact", "far_both", "far_exact", "work_prm", "work_both", "work_exact", "steps"):
        folders = sorted(run.parent for run in folder.glob(f"{kind}_*/log.json"))  # written when a run is over
        if not folders:
            continue
        tests = [json.loads((run / "report.json").read_text())["test"] for run in folders]
        updates = [test["update"] for test in tests[0]]
        assert data.setdefault("updates", updates) == updates, folders[0]
        assert all([test["update"] for test in run] == updates for run in tests), kind
        data["runs"][kind] = [[round(test["right_answer"], 1) for test in run] for run in tests]
        data["lines"][kind] = [
            round(sum(run[i]["steps_written"] for run in tests) / len(tests), 1) for i in range(len(updates))
        ]
        data["mistakes"][kind] = []
        for update in updates:  # of all runs with this reward together, in per cent
            rows = [row for run in folders for row in read_lines(run / f"solutions_{update:04d}.jsonl")]
            seen = Counter(map(goes_wrong, rows))
            data["mistakes"][kind].append([round(100 * seen[name] / len(rows), 1) for name in MISTAKES])
        data["solved"][kind], data["solutions"][kind] = [], []
        for update in updates:
            rows = read_lines(folders[0] / f"solutions_{update:04d}.jsonl")
            data["problems"] = [[row["problem"], row["answer"]] for row in rows[:shown]]
            right = [int(is_correct(row["solution"], row["answer"])) for row in rows]
            data["solved"][kind].append("".join(map(str, right)))
            steps = [split(row["solution"]) for row in rows[:shown]]
            data["solutions"][kind].append(
                [[s, first_mistake(row["problem"], s), r] for row, s, r in zip(rows, steps, right)]
            )
    # the solutions of the first update, eight to a problem, with what the reward model has said and the truth
    data["groups"] = []
    for row in read_lines(folder / "both_0" / "first_update.jsonl"):
        if not data["groups"] or data["groups"][-1]["problem"] != row["problem"]:
            data["groups"].append({"problem": row["problem"], "solutions": []})
        truth = first_mistake(row["problem"], row["steps"])
        before = row["steps"] if row["mistake"] in (None, NO_ERROR) else row["steps"][: row["mistake"]]
        done = [additions(before), len(numbers(row["problem"])) - 1]  # so many of the additions that it takes
        data["groups"][-1]["solutions"].append(
            {key: row[key] for key in ("steps", "right", "mistake", "reward")} | {"truth": truth, "done": done}
        )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--small", type=Path, help="a folder of small_experiment.py")
    parser.add_argument("--trees", type=Path, nargs="+", help="tree files of the search")
    parser.add_argument("--solvers", type=Path, nargs="+", metavar="FOLDER",
                        help="one folder per length, with prm from small_solver.py and answer_0, both_0, ... from small_grpo.py")  # fmt: skip
    parser.add_argument("--examples", type=int, default=40, help="training examples to show")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data")
    args = parser.parse_args()
    parts = {}
    if args.small:
        parts["judgements"] = judgements(args.small)
        parts["training"] = training(args.small, args.examples)
    if args.trees:
        parts["trees"] = [real_tree(file) for file in args.trees]
    if args.solvers:
        runs = map(post_training, args.solvers)
        parts["solver"] = {str(run["numbers"]): run for run in runs}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in parts.items():
        file = args.out / f"{name}.json"
        file.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(file, round(file.stat().st_size / 1000), "kB")


if __name__ == "__main__":
    main()
