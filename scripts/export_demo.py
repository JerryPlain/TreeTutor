"""Write the data of the demo page: the same problems before and after each part, real search trees, the two trainings.

    treetutor generate --config configs/generate.yaml --out runs/math --limit 100
    python scripts/export_demo.py --trees runs/math/trees/a.json runs/math/trees/b.json
    python scripts/export_demo.py --solvers runs/sums12 runs/sums20
    python scripts/export_demo.py --luck runs/larger12

A folder of ``--solvers`` holds what the small run has left: ``prm`` from small_solver.py, ``answer_0``, ``both_0`` and so
on from small_grpo.py, and ``search`` from small_search.py. The folder of ``--luck`` holds the same for the questions that
are answered with yes or no, without a search. Nothing is polished on the way: the page shows the trees as the search has
left them, and test problems as they follow each other.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from treetutor.dataset import tree_samples, usable_steps
from treetutor.problems import file_name
from treetutor.processbench import NO_ERROR
from treetutor.tree import Tree

ROOT = Path(__file__).resolve().parents[1]


def read_lines(file: Path) -> list[dict]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def training(folder: Path, shown: int) -> dict:
    """How the reward model has learned: the counts from the problems to the examples, some of the examples, the loss."""
    report = json.loads((folder / "report.json").read_text())
    counts = json.loads((folder / "data" / "tree_stats.json").read_text())
    trees = [json.loads(file.read_text()) for file in sorted((folder / "trees").glob("*.json"))]
    samples = read_lines(folder / "data" / "tree_train.jsonl")
    chosen = random.Random(0).sample(samples, shown)
    loss = report["loss"]
    return {
        "problems": len(trees),
        "steps": sum(len(tree["nodes"]) - 1 for tree in trees),
        "labels": {"right": counts["(steps) labelled correct"], "wrong": counts["(steps) labelled incorrect"]},
        "examples_total": len(samples),
        "examples": [{"question": s["messages"][1]["content"], "answer": s["messages"][2]["content"]} for s in chosen],
        "loss": [round(sum(part) / len(part), 4) for part in (loss[k : k + 9] for k in range(0, len(loss), 9))],
        "epochs": report.get("epochs", 2),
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
    from small_solver import is_solved, mistake, split

    kind = mistake(row["problem"], split(row["solution"]))[1]
    return "stops" if kind == "none" and not is_solved(row["solution"], row["answer"]) else kind


def solved(file: Path) -> float:
    """The share of right answers in a file with solutions of the solver."""
    from small_solver import is_solved

    rows = read_lines(file)
    return round(100 * sum(is_solved(row["solution"], row["answer"]) for row in rows) / len(rows), 1)


def searched(file: Path) -> dict:
    """A new problem, solved with the reward model as the guide: every step, and the way to the solution."""
    from small_search import is_right, solution

    tree = Tree.load(file)
    end = solution(tree)
    return {
        "steps": [[node.parent - 1, int(node.verdict > 0), node.work] for node in tree.nodes[1:]],
        "path": [node.id - 1 for node in tree.path(end)] if end else [],  # empty: the first answer stays
        "right": int(is_right(tree, end)),
    }


def passes_with_sums(folder: Path) -> int:
    """How many of the solutions that pass the check do any sums at all? The others are only words."""
    from small_search import solution
    from small_solver import additions

    trees = map(Tree.load, folder.glob("*.json"))
    return sum(additions([node.work for node in tree.path(end)]) > 0 for tree in trees if (end := solution(tree)))


def goes_back(search: dict) -> bool:
    """Has the search tried another way somewhere after the first step, and found the answer there?"""
    parents = [parent for parent, _, _ in search["steps"]]
    return any(parents.count(parents[step]) > 1 for step in search["path"][1:])


def typical(results: list[list[bool]], length: int) -> int:
    """Where to cut out so many neighbours that their results are as close as possible to those of all."""

    def shares(part: list[list[bool]]) -> list[float]:
        return [sum(column) / len(part) for column in zip(*part)]

    whole = shares(results)
    return min(
        range(len(results) - length + 1),
        key=lambda i: sum(abs(a - b) for a, b in zip(shares(results[i : i + length]), whole)),
    )


def before_and_after(folder: Path, shown: int = 12) -> dict:
    """The same new problems before and after each part: the reward model, the search that it guides, and the solver.

    The page shows a typical part of them, as they follow each other, and opens at one where every part matters.
    """
    from small_solver import first_mistake, is_solved, split

    prm = json.loads((folder / "prm" / "report.json").read_text())
    search = json.loads((folder / "search" / "report.json").read_text())
    runs = [run.parent for run in sorted(folder.glob("work_both_*/log.json"))]  # points for the answer and for progress
    last = [sorted(run.glob("solutions_*.jsonl"))[-1] for run in runs]
    first = folder / "answer_0" / "solutions_0000.jsonl"
    written = {"before": read_lines(first), "after": read_lines(last[0])}
    marks = {when: read_lines(folder / "search" / f"marks_{when}.jsonl") for when in ("before", "after")}
    rows = []
    for number, start in enumerate(written["before"]):
        text, answer = start["problem"], start["answer"]
        row = {"problem": text.removeprefix("Compute ").rstrip("."), "answer": answer}
        for when, solutions in written.items():
            assert solutions[number]["problem"] == marks[when][number]["problem"] == text
            steps = split(solutions[number]["solution"])
            right = is_solved(solutions[number]["solution"], answer)
            row[when] = {"steps": steps, "wrong": first_mistake(text, steps), "right": int(right)}
        row["said"] = {when: judged[number]["prediction"] for when, judged in marks.items()}
        row["search"] = searched(folder / "search" / "with" / file_name(f"sums/test/{number}"))
        rows.append(row)
    kinds = ("before", "search", "after")
    results = [[row[k]["right"] for k in kinds] + [row["said"]["after"] == row["before"]["wrong"]] for row in rows]
    start = typical(results, shown)
    problems = rows[start : start + shown]

    def worth(row: dict) -> int:
        """Does every part make a difference to this problem, and does the search go back in it?"""
        marked = row["said"]["before"] != row["before"]["wrong"] == row["said"]["after"]
        differs = marked and not row["before"]["right"] and row["search"]["right"] and row["after"]["right"]
        return differs + (differs and goes_back(row["search"]))

    alone = solved(first)
    return {
        "first": max(range(shown), key=lambda i: (worth(problems[i]), -i)),
        "start": start,
        "problems": problems,
        "all": {
            "prm": {when: round(prm[when]["first_mistake_found"], 1) for when in ("before", "after")},
            "search": {"before": alone, "after": round(search["with"]["solved"], 1)},
            "solver": {"before": alone, "after": round(sum(map(solved, last)) / len(last), 1)},
        },
        "searched": {
            "steps": round(search["with"]["steps_written"], 1),
            "passed": search["with"]["passed_the_check"],
            "right": search["with"]["passed_and_right"],
            "sums": passes_with_sums(folder / "search" / "with"),
            "from_scratch": round(search["without"]["solved"], 1),
            "steps_from_scratch": round(search["without"]["steps_written"], 1),
        },
        "wrong_solutions": prm["after"]["with_a_mistake"],
        "trainings": len(runs),
    }


def post_training(folder: Path, shown: int = 30) -> dict:
    """One length of the sums: the reward model, and every solver that was trained with or without it.

    All runs with their share of right answers at every test, and what goes wrong in how many of the solutions. Of the
    first run with each reward also which of the test problems it solves, and its solutions to the first of them, with
    the place of the first mistake.
    """
    from small_solver import additions, first_mistake, is_solved, mistake, numbers, split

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
        data["runs"][kind] = [[solved(run / f"solutions_{update:04d}.jsonl") for update in updates] for run in folders]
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
            right = [int(is_solved(row["solution"], row["answer"])) for row in rows]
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
        terms = numbers(row["problem"].removeprefix("Compute"))
        done = [additions(before), len(terms) - 1]  # so many of the additions that it takes
        # the point for the answer is only for one that stands in its box
        bare = not row["right"] and is_solved("\n".join(row["steps"]), str(sum(terms)))
        data["groups"][-1]["solutions"].append(
            {key: row[key] for key in ("steps", "right", "mistake", "reward")}
            | {"truth": truth, "done": done}
            | ({"bare": 1} if bare else {})
        )
    return data


def right_by_luck(folder: Path, shown: int = 12) -> dict:
    """The questions for yes or no: does the solver still do the work if only the answer earns points?

    For every run and test the share of solutions with all calculations right (all that the points for progress count),
    with the right answer, and with the right answer and every line right. Then a typical part of the test problems, with
    the solution before the training and those of every run after it.
    """
    from small_solver import additions, first_mistake, is_solved, read, split

    def judge(row: dict) -> dict:
        steps = split(row["solution"])
        wrong = first_mistake(row["problem"], steps)
        done = additions(steps if wrong == NO_ERROR else steps[:wrong])
        right = is_solved(row["solution"], row["answer"])
        worked = done >= len(read(row["problem"])[0]) - 1
        return {"steps": steps, "wrong": wrong, "right": int(right), "worked": int(worked)}

    prm = json.loads((folder / "prm" / "report.json").read_text())
    kinds = {kind: sorted(run.parent for run in folder.glob(f"{kind}_*/log.json")) for kind in ("answer", "both")}
    updates = [int(file.stem[-4:]) for file in sorted(kinds["answer"][0].glob("solutions_*.jsonl"))]
    judged = {
        kind: [[list(map(judge, read_lines(run / f"solutions_{u:04d}.jsonl"))) for u in updates] for run in runs]
        for kind, runs in kinds.items()
    }
    measures = {
        "worked": lambda row: row["worked"],
        "answers": lambda row: row["right"],
        "every_line": lambda row: row["right"] and row["wrong"] == NO_ERROR,
    }
    shares = {
        name: {
            kind: [[round(100 * sum(map(measure, rows)) / len(rows), 1) for rows in run] for run in runs]
            for kind, runs in judged.items()
        }
        for name, measure in measures.items()
    }
    rows = read_lines(kinds["answer"][0] / "solutions_0000.jsonl")
    results = [
        [row[key] == 1 for run in (judged["answer"][0][0], *(judged[kind][0][-1] for kind in kinds))
         for row in [run[number]] for key in ("right", "worked")]
        for number in range(len(rows))
    ]  # fmt: skip
    start = typical(results, shown)
    part = range(start, start + shown)
    slim = ("steps", "wrong", "right")

    def shown_of(run: list[dict]) -> list[list]:
        return [[run[number][key] for key in slim] for number in part]

    def worth(number: int) -> bool:
        """Is the answer right both times, once by luck and once by work?"""
        lucky, earned = (judged[kind][0][-1][number] for kind in ("answer", "both"))
        return lucky["right"] and not lucky["worked"] and earned["right"] and earned["wrong"] == NO_ERROR

    return {
        "numbers": prm["numbers"],
        "prm": {when: {key: round(prm[when][key], 1) for key in ("with_a_mistake", "first_mistake_found")}
                for when in ("before", "after")},
        "updates": updates,
        "shares": shares,
        "first": max(range(shown), key=lambda i: (worth(start + i), -i)),
        "problems": [[rows[number]["problem"], rows[number]["answer"]] for number in part],
        "before": shown_of(judged["answer"][0][0]),
        "after": {kind: [shown_of(run[-1]) for run in runs] for kind, runs in judged.items()},
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", type=Path, nargs="+", help="tree files of the search")
    parser.add_argument(
        "--solvers", type=Path, nargs="+", metavar="FOLDER", help="the small run, one folder per length"
    )
    parser.add_argument("--luck", type=Path, metavar="FOLDER", help="the small run with questions for yes or no")
    parser.add_argument("--examples", type=int, default=40, help="training examples to show")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data")
    args = parser.parse_args()
    parts = {}
    if args.trees:
        parts["trees"] = [real_tree(file) for file in args.trees]
    if args.solvers:
        runs = list(map(post_training, args.solvers))
        parts["solver"] = {str(run["numbers"]): run for run in runs}
        parts["training"] = training(args.solvers[0] / "prm", args.examples)
        parts["parts"] = {str(run["numbers"]): before_and_after(folder) for run, folder in zip(runs, args.solvers)}
    if args.luck:
        parts["luck"] = right_by_luck(args.luck)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in parts.items():
        file = args.out / f"{name}.json"
        file.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(file, round(file.stat().st_size / 1000), "kB")


if __name__ == "__main__":
    main()
