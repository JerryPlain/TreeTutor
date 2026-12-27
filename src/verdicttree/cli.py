"""The command line: ``verdicttree demo | generate | show | build | prm800k | evaluate``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import fields
from pathlib import Path

import yaml

from .search import Search, SearchSettings
from .tree import Tree


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="verdicttree", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="the whole data pipeline on toy problems, without a GPU or a model")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    demo.add_argument("--problems", type=int, default=20)
    demo.set_defaults(run=_demo)

    generate = commands.add_parser("generate", help="grow search trees for MATH problems")
    generate.add_argument("--config", type=Path, default=Path("configs/generate.yaml"))
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--limit", type=int, help="number of problems (default: all)")
    generate.add_argument("--part", default="1/1", help="2/4: only the second of four parts, for several jobs at once")
    generate.add_argument("--subjects", nargs="+", help="MATH subjects (default: all seven)")
    generate.add_argument("--policy-url", help="overrides policy.base_url of the config")
    generate.add_argument("--judge-url", help="overrides judge.base_url of the config")
    generate.set_defaults(run=_generate)

    show = commands.add_parser("show", help="print a tree")
    show.add_argument("tree", type=Path)
    show.add_argument("--full", action="store_true", help="also print the work, the tool's report and the reason")
    show.set_defaults(run=_show)

    build = commands.add_parser("build", help="turn trees into training data")
    build.add_argument("trees", type=Path)
    build.set_defaults(run=_build)

    human = commands.add_parser("prm800k", help="the human-labelled baseline in the same form")
    human.set_defaults(run=_prm800k)
    for command, name in ((build, "tree"), (human, "prm800k")):
        command.add_argument("--out", type=Path, default=Path("data"))
        command.add_argument("--name", default=name)
        command.add_argument("--limit", type=int, required=command is human, help="number of samples")
        command.add_argument("--correct-per-incorrect", type=float, default=1.0)
        command.add_argument("--seed", type=int, default=0)

    evaluate = commands.add_parser("evaluate", help="ProcessBench")
    evaluate.add_argument("--url", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--splits", nargs="+", default=["gsm8k", "math", "olympiadbench", "omnimath"])
    evaluate.add_argument("--limit", type=int, help="solutions per split (default: all)")
    evaluate.set_defaults(run=_evaluate)

    options = parser.parse_args(arguments)
    return options.run(options) or 0


def _demo(options: argparse.Namespace) -> None:
    from .dataset import build
    from .generate import generate
    from .sandbox import Sandbox
    from .scripted import ScriptedChat, make_problem
    from .verify import Verifier

    async def run():
        async with Sandbox(workers=2) as sandbox:
            model = ScriptedChat(slip_rate=0.2, oversight_rate=0.1)
            search = Search(model, Verifier(model, model, sandbox), SearchSettings())
            return await generate(search, map(make_problem, range(options.problems)), options.out / "trees")

    _print("Search", asyncio.run(run()))
    _print("Training data", build(options.out / "trees", options.out / "data"))
    files = sorted((options.out / "trees").glob("*.json"))
    example = max((Tree.load(file) for file in files), key=lambda tree: {n.outcome for n in tree.nodes} >= {1, -1})
    print("\nOne of the trees:\n")
    print_tree(example)
    print(f"\nEverything is in {options.out}.")


def _generate(options: argparse.Namespace) -> int:
    from .generate import generate
    from .llm import ChatClient
    from .problems import fingerprint, held_out, math_problems
    from .sandbox import Sandbox
    from .verify import Verifier

    config = yaml.safe_load(options.config.read_text())
    known = {field.name for field in fields(SearchSettings)}
    if unknown := set(config.get("search", {})) - known:
        raise SystemExit(f"{options.config}: unknown search settings {sorted(unknown)}")
    excluded = held_out()
    problems = [p for p in math_problems(options.subjects) if fingerprint(p.text) not in excluded][: options.limit]
    part, parts = map(int, options.part.split("/"))
    problems = problems[part - 1 :: parts]

    async def run():
        policy_config, judge_config = dict(config["policy"]), dict(config["judge"])
        judge_tokens = judge_config.pop("max_tokens", 4096)
        policy_config["base_url"] = options.policy_url or policy_config["base_url"]
        judge_config["base_url"] = options.judge_url or judge_config["base_url"]
        policy, judge = ChatClient(**policy_config), ChatClient(**judge_config)
        async with Sandbox(**config.get("sandbox", {})) as sandbox:
            search = Search(
                policy, Verifier(policy, judge, sandbox, judge_tokens), SearchSettings(**config.get("search", {}))
            )
            try:
                return await generate(search, problems, options.out, config.get("problems_in_flight", 32))
            finally:
                await policy.close()
                await judge.close()

    counts = asyncio.run(run())
    _print(f"{len(problems)} problems", counts)
    if counts["failed"]:
        print(f"See {options.out / 'failures.jsonl'}; run the same command again to retry them.", file=sys.stderr)
    return 1 if counts["failed"] else 0


def _show(options: argparse.Namespace) -> None:
    print_tree(Tree.load(options.tree), options.full)


def _build(options: argparse.Namespace) -> None:
    from .dataset import build

    counts = build(
        options.trees, options.out, options.name, options.correct_per_incorrect, options.limit, seed=options.seed
    )
    _print(f"{options.out}/{options.name}_train.jsonl", counts)


def _prm800k(options: argparse.Namespace) -> None:
    from .prm800k import build
    from .problems import held_out

    counts = build(
        options.out, options.limit, held_out(), options.name, options.correct_per_incorrect, seed=options.seed
    )
    _print(f"{options.out}/{options.name}_train.jsonl", counts)


def _evaluate(options: argparse.Namespace) -> None:
    from .llm import ChatClient
    from .processbench import evaluate

    async def run():
        model = ChatClient(options.url, options.model)
        try:
            await evaluate(model, options.out, options.splits, options.limit)
        finally:
            await model.close()

    asyncio.run(run())


def print_tree(tree: Tree, full: bool = False) -> None:
    marks = {1: "✓", -1: "✗", 0: "?"}
    ends = {1: "  = right answer", -1: "  = wrong answer", 0: ""}
    print(f"{tree.problem.text}\nKnown answer: {tree.problem.answer}\n")

    def walk(node, indent: str) -> None:
        for position, index in enumerate(node.children):
            child, last = tree.nodes[index], position == len(node.children) - 1
            text = " ".join(child.work.split())
            text = text if full or len(text) <= 90 else text[:87] + "..."
            print(
                f"{indent}{'└─' if last else '├─'} {marks[child.verdict]} {text}  [{child.value:+.2f}]{ends[child.outcome]}"
            )
            below = indent + ("   " if last else "│  ")
            if full:
                for line in [*child.report, *child.reason.splitlines()]:
                    print(f"{below}   | {line}")
            walk(child, below)

    walk(tree.root, "")


def _print(title: str, counts: dict) -> None:
    print(f"\n{title}")
    width = max(map(len, counts), default=0)
    for name, count in counts.items():
        print(f"  {name:{width}s}  {count}")


if __name__ == "__main__":
    sys.exit(main())
