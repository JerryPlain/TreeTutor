"""The whole pipeline once, on a small scale: search, label, fine-tune, and compare the model before and after.

    pip install -e ".[small]"
    python scripts/small_experiment.py --out runs/small

The problems are the toy sums of ``treetutor demo``, and the model is Qwen2.5-0.5B-Instruct. It is fine-tuned (LoRA) on
the labels that the search and the checks have produced, and never sees a true one. Before and after, it has to find the
first wrong step in solutions of new problems, where the truth is known. The metrics are those of ProcessBench.

On a GPU this takes a few minutes; without one, about an hour.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")  # plain PyTorch is enough, and nothing more to download

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from treetutor import prompts
from treetutor.dataset import build
from treetutor.generate import generate
from treetutor.processbench import NO_ERROR, score
from treetutor.sandbox import Sandbox
from treetutor.scripted import ScriptedChat, is_right, make_problem
from treetutor.search import Search, SearchSettings
from treetutor.verify import Verifier

FIRST_TEST_PROBLEM = 1_000_000  # far away from the training problems


async def grow(folder: Path, problems: int) -> None:
    async with Sandbox(workers=8) as sandbox:
        model = ScriptedChat(slip_rate=0.2, oversight_rate=0.1)
        search = Search(model, Verifier(model, model, sandbox), SearchSettings())
        print("search:", dict(await generate(search, map(make_problem, range(problems)), folder)), flush=True)


async def write_solutions(count: int) -> list[dict]:
    """Solutions of new problems, half of them with a mistake, and where the first one is."""
    solver, found = ScriptedChat(slip_rate=0.2, seed=1), {True: [], False: []}
    number = FIRST_TEST_PROBLEM
    while min(map(len, found.values())) < count // 2:
        problem, steps = make_problem(number), []
        while not steps or "boxed" not in steps[-1]:
            goal, work = prompts.read_step((await solver.chat(prompts.propose(problem.text, steps)))[0])
            steps.append(f"{goal}\n{work}")
        wrong = [i for i, step in enumerate(steps) if not is_right(step)]
        row = {"id": problem.id, "problem": problem.text, "steps": steps, "label": wrong[0] if wrong else NO_ERROR}
        found[bool(wrong)].append(row)
        number += 1
    return [row for group in found.values() for row in group[: count // 2]]


def read_verdict(answer: str) -> bool | None:
    """The boxed verdict, or else the last time the answer says "correct" or "incorrect".

    The model has not learned the form of the answer yet when it is tested the first time. That must not count against it.
    """
    verdict = prompts.read_reward(answer)
    if verdict is None and (words := re.findall(r"\b(incorrect|not correct|wrong|correct|right)\b", answer.lower())):
        verdict = words[-1] in ("correct", "right")
    return verdict


@torch.inference_mode()
def judge(model, tokenizer, rows: list[dict], batch: int = 32, max_new_tokens: int = 200, **options) -> list[dict]:
    """Every solution, one step after the other, until the model calls one incorrect."""
    model.eval()
    results = [row | {"answers": [], "prediction": NO_ERROR, "open": True} for row in rows]
    while waiting := [r for r in results if r["open"] and len(r["answers"]) < len(r["steps"])]:
        for start in range(0, len(waiting), batch):
            part = waiting[start : start + batch]
            texts = [
                tokenizer.apply_chat_template(
                    prompts.reward(r["problem"], r["steps"][: len(r["answers"])], r["steps"][len(r["answers"])]),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in part
            ]
            inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id, **options)  # fmt: skip
            answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            for r, answer in zip(part, answers):
                verdict = read_verdict(answer)
                r["answers"].append(answer.strip())
                if verdict is not True:
                    r["prediction"] = None if verdict is None else len(r["answers"]) - 1
                    r["open"] = False
    for r in results:
        del r["open"]
    return results


def train(model, tokenizer, file: Path, epochs: int, batch: int, rate: float, seed: int = 0):
    samples = []
    for line in file.read_text().splitlines():
        messages = json.loads(line)["messages"]
        question = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(question)["input_ids"]
        answer = tokenizer(messages[2]["content"] + tokenizer.eos_token)["input_ids"]
        samples.append((ids + answer, [-100] * len(ids) + answer))  # it learns the answer, not the question
    settings = LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, settings)
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=rate)
    steps = epochs * (len(samples) // batch)
    warm_up = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: min((k + 1) / warm_up, max(0.02, (steps - k) / (steps - warm_up)))
    )
    rng, step, began, curve = random.Random(seed), 0, time.time(), []
    print(f"train: {len(samples)} samples, {steps} updates", flush=True)
    for _ in range(epochs):
        rng.shuffle(samples)
        for start in range(0, len(samples) - batch + 1, batch):
            part = samples[start : start + batch]
            longest = max(len(ids) for ids, _ in part)
            pad, device = tokenizer.pad_token_id, model.device
            ids = torch.tensor([ids + [pad] * (longest - len(ids)) for ids, _ in part], device=device)
            labels = torch.tensor([labels + [-100] * (longest - len(labels)) for _, labels in part], device=device)
            mask = torch.tensor([[1] * len(ids) + [0] * (longest - len(ids)) for ids, _ in part], device=device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            curve.append(round(loss.item(), 4))
            step += 1
            if step % 20 == 0:
                print(f"  {step}/{steps}  loss {loss.item():.3f}  {time.time() - began:.0f} s", flush=True)
    return model.merge_and_unload(), curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/small"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--problems", type=int, default=300, help="to search and to learn from")
    parser.add_argument("--test", type=int, default=200, help="solutions to judge")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=1e-4)
    args = parser.parse_args()

    asyncio.run(grow(args.out / "trees", args.problems))
    counts = build(args.out / "trees", args.out / "data")
    rows = asyncio.run(write_solutions(args.test))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)

    report = {"model": args.model, "problems": args.problems, "labels": dict(counts), "scores": {}}
    labels = [row["label"] for row in rows]
    for when in ("before", "after"):
        if when == "after":
            began = time.time()
            model, report["loss"] = train(model, tokenizer, args.out / "data" / "tree_train.jsonl", args.epochs,
                                          args.batch, args.rate)  # fmt: skip
            report["epochs"], report["minutes"] = args.epochs, round((time.time() - began) / 60)
            model.save_pretrained(args.out / "model")  # small_grpo.py goes on from here
            tokenizer.save_pretrained(args.out / "model")
        began = time.time()
        judged = judge(model, tokenizer, rows)
        report["scores"][when] = score(labels, [r["prediction"] for r in judged])
        text = "  ".join(f"{name} {value:.1f}" for name, value in report["scores"][when].items())
        print(f"{when}: {text}  ({time.time() - began:.0f} s)", flush=True)
        with open(args.out / f"{when}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in judged)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
