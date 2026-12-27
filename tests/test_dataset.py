import json
from collections import Counter

from verdicttree import prm800k
from verdicttree.cli import main
from verdicttree.dataset import tree_samples
from verdicttree.scripted import is_right
from verdicttree.tree import Problem, Tree


def solution(verdicts: list[int], outcome: int, tools: list[str] | None = None) -> Tree:
    tree = Tree(Problem("p", "problem", "1"))
    node = tree.root
    for number, verdict in enumerate(verdicts):
        node = tree.add(node, f"goal {number}", f"work {number}", "rollout")
        node.verdict = verdict
        node.tool = tools[number] if tools else "unknown"
    node.outcome = outcome
    return tree


def labels(tree: Tree) -> list[bool]:
    return [sample.correct for sample in tree_samples(tree, Counter())]


def test_both_signals_have_to_agree():
    assert labels(solution([1, 1, 1], 1)) == [True, True, True]
    assert labels(solution([1, -1, 1], -1)) == [True, False]  # nothing after the first mistake
    assert labels(solution([1, -1, 0], -1)) == [True, False]
    assert labels(solution([1, 1, 1], -1)) == []  # a mistake was overlooked, somewhere
    assert labels(solution([1, -1, 1], 1)) == []  # a false alarm, probably
    assert labels(solution([1, 0, 1], 1)) == []


def test_a_false_calculation_is_never_labelled_correct():
    assert labels(solution([1, 1], 1, ["refuted", "confirmed"])) == [True]
    sample = tree_samples(solution([1, 1], 1, ["refuted", "confirmed"]), Counter())[0]
    assert sample.step.endswith("work 1") and sample.steps[0].endswith("work 0")


def test_shared_steps_are_counted_once():
    tree = solution([1, 1], 1)
    other = tree.add(tree.nodes[1], "goal", "other", "expansion")
    other.verdict, other.outcome = -1, -1
    assert sorted(labels(tree)) == [False, True, True]


def test_demo_labels_are_right(tmp_path, capsys):
    """The judge overlooks a tenth of the mistakes; the labels must be right all the same."""
    main(["demo", "--out", str(tmp_path), "--problems", "20"])
    assert "Known answer" in capsys.readouterr().out
    rows = [json.loads(line) for name in ("train", "val") for line in open(tmp_path / f"data/tree_{name}.jsonl")]
    assert len(rows) > 20
    for row in rows:
        roles = [message["role"] for message in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        step = row["messages"][1]["content"].split("Next step:")[1]
        assert (r"\boxed{correct}" in row["messages"][2]["content"]) == is_right(step)
    info = json.loads((tmp_path / "data/dataset_info.json").read_text())
    assert info["tree_train"]["formatting"] == "sharegpt"
    train, val = (
        {json.loads(line)["id"] for line in open(tmp_path / f"data/tree_{n}.jsonl")} for n in ("train", "val")
    )
    assert not train & val


def test_prm800k_record():
    def said(text, rating):
        return {"text": text, "rating": rating, "flagged": None}

    record = {
        "question": {"problem": "Q"},
        "label": {
            "steps": [
                {
                    "completions": [said("a", 1), said("b", -1), said("c", 0)],
                    "human_completion": None,
                    "chosen_completion": 0,
                },
                {"completions": [said("d", -1)], "human_completion": {"text": "h"}, "chosen_completion": None},
                {"completions": [said("e", -1)], "human_completion": None, "chosen_completion": 0},
                {"completions": [said("f", 1)], "human_completion": None, "chosen_completion": 0},
            ]
        },
    }
    found = [(sample.steps, sample.step, sample.correct) for sample in prm800k.samples_from(record)]
    assert found == [([], "a", True), ([], "b", False), (["a"], "d", False), (["a", "h"], "e", False)]
