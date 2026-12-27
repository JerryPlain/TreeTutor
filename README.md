<div align="center">

# VerdictTree

**MCTS-Guided Data Generation for Process Reward Models**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#1--install)
[![Search](https://img.shields.io/badge/search-MCTS-6f42c1)](#how-it-works)
[![Checks](https://img.shields.io/badge/checks-SymPy%20%2B%20judge%20model-3B5526?logo=sympy&logoColor=white)](#how-it-works)
[![Benchmark](https://img.shields.io/badge/benchmark-ProcessBench-2a9d8f)](https://huggingface.co/datasets/Qwen/ProcessBench)
[![Tests](https://github.com/JerryPlain/VerdictTree/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/VerdictTree/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/VerdictTree/"><img src="docs/assets/film.webp" width="100%" alt="A chain of calculations ends in a wrong answer, and nothing says which step is to blame. The search goes back, tries another next step, and the mistake shows. The tree grows to 718 checked steps. The steps that are surely right or surely wrong become training examples, a small model learns them, and then it finds the first mistake in new solutions: 46 of 200 right before, 200 after."/></a>

<sub>From a wrong answer to a model that finds the mistake. The tree is a toy problem; the examples, the learning curve and the verdicts are those of the <a href="#before-and-after">small experiment</a> below.</sub>

**[Interactive demo](https://jerryplain.github.io/VerdictTree/)** · **[Method in detail](docs/method.md)**

[Before and after](#before-and-after) · [Why search](#why-search) · [How it works](#how-it-works) · [Reported results](#reported-results) · [Getting started](#getting-started) · [Limits](#what-it-does-not-show) · [Citation](#citation)

</div>

A language model solves a problem in many steps, and one slip spoils the rest. The final answer says *that* something went wrong, not *where*. A
**process reward model** judges every single step, but to train one you need a label for every step, and people are slow and expensive.

VerdictTree makes these labels without people. It lets a model write a whole tree of solutions, checks every step with a calculator and a second model,
and keeps a label only where the steps and the final answer tell the same story.

- **The mistake shows by comparison.** From the same start, one next step leads to the right answer and another one does not.
- **Calculations are calculated.** Every step is restated as claims that SymPy tests. A judge model reads the result and looks at the setup and the logic.
- **Two signals have to agree.** If every step looks right but the answer is wrong, something was overlooked, and nothing of that solution is used.
- **From problems to a benchmark.** Search, training data, a baseline with human labels, a training recipe and the evaluation on ProcessBench.
- **Runs on a laptop first.** `verdicttree demo` runs the whole data pipeline with a toy solver, without a GPU or a model.

## Before and after

What does a model gain from such data? One script runs the whole loop on a small scale, in a few minutes on one GPU: it searches 300 sums, labels the steps,
fine-tunes Qwen2.5-0.5B on them, and lets it judge 200 solutions of new problems. The steps come from the toy solver, which slips on purpose, and are checked
by SymPy and a toy judge, which misses one mistake in ten. The training never sees a true label.

| Qwen2.5-0.5B-Instruct | right on 100 solutions with a mistake | right on 100 without one | F1 |
|---|:---:|:---:|:---:|
| before | 45 | 1 | 2.0 |
| **after fine-tuning on 2,088 searched examples** | **100** | **100** | **100.0** |

"Right" means that it names exactly the first wrong step, or says that there is none. Before, the model called the very first step wrong in 180 of the 200
solutions, so most of its hits were luck. The [demo page](https://jerryplain.github.io/VerdictTree/#judge) has all 200 solutions with every word the model
said to them. Sums are easy, so this shows that the loop works, not how well it does on hard problems (an earlier run with
twice the learning rate got 199 of the 200). For those, see the
[reported results](#reported-results).

```bash
pip install -e ".[small]"
python scripts/small_experiment.py --out runs/small
```

## Why search

Why not simply write more solutions? Because each of them starts from zero. The search returns to steps that went well, and so it reuses what it already
knows to be right. With the toy solver, 200 problems, and the same number of written steps for everyone:

| per 100 written steps | steps with a label | different mistakes | mistakes next to a right step from the same start |
|---|:---:|:---:|:---:|
| **tree search (UCT)** | **51.3** | **9.2** | **3.2** |
| tree search, breadth first | 38.4 | 7.0 | 2.5 |
| tree search, random step | 31.7 | 5.9 | 3.0 |
| independent solutions | 44.5 | 8.5 | 2.4 |

A tree alone is not enough: grown breadth first or at random, it labels fewer steps than independent solutions do. What pays is the choice of where to look next.
`python scripts/compare_search.py` prints this table in about ten seconds. It shows how the search spends its steps, not what a language model gains.

## How it works

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="The pipeline in four parts. Search: select a step, expand it, solve on to an answer, pass the result back. Check: a step is restated as a claim, SymPy tests it, and a judge model gives the verdict. Label: a solution is used whole if every step and the answer are right, up to the first mistake if the answer is wrong, and not at all if steps and answer disagree. Train and test: a reward model learns to give a reason and a verdict, and is tested on ProcessBench."/></p>

**a · Search.** One round has four moves. *Select*: walk down the tree along the best score, the value of a step so far plus a bonus for steps that were
seldom tried (UCT). *Expand*: write three other next steps from there. *Solve on*: go on from each of them until there is an answer. *Pass back*: every
step on the way learns how it went from there.

**b · Check.** The policy model restates the calculations of a step as claims such as `6*5/2 == 16`. SymPy tests them in a separate process with a time
limit. The judge model sees the step and the report, and gives the verdict: a true calculation can still answer the wrong question.

**c · Label.** A chain of right steps ends in the right answer, and a wrong answer needs a wrong step somewhere. Steps are used only where this holds, and
after the first mistake everything is cut, because it builds on that mistake.

**d · Train and test.** One sample is one step: the problem, the steps before it, and as target a short reason with `\boxed{correct}` or
`\boxed{incorrect}`. ProcessBench then asks for the first wrong step of solutions by other models.

[docs/method.md](docs/method.md) has the formulas, the prompts in use, and what differs from GroundedPRM and why.

## Reported results

VerdictTree follows the method of [GroundedPRM](https://arxiv.org/abs/2510.14942) (Zhang et al., 2025). **The numbers below are from that paper, not from
this repository.** They show what such labels can be worth.

<p align="center"><img src="docs/assets/reported.png" width="100%" alt="Left: average F1 on ProcessBench against the number of training samples. Labels from tree search: 35.0, 36.4, 38.0 and 39.7 at 10, 20, 30 and 40 thousand samples. Labels by people: 25.9, 32.7, 35.2 and 39.0. Right: labels from steps and answer together 39.7, from steps only 35.0, from the answer only 1.7."/></p>

Before the fine-tuning, the same model, Qwen2.5-7B-Instruct, has an average F1 of 32.6 according to the
[ProcessBench paper](https://arxiv.org/abs/2412.06559) (table 3, majority of eight answers; 36.8 with a single greedy answer, table 9).

| F1 on ProcessBench | samples | GSM8K | MATH | OlympiadBench | Omni-MATH | average |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GroundedPRM** | 40K | 43.4 | **47.0** | **33.8** | **34.4** | **39.7** |
| Same model, labels by people (PRM800K) | 40K | 43.1 | 46.0 | 32.9 | 34.0 | 39.0 |
| Math-Shepherd-PRM-7B, the best other one with automatic labels | 445K | **47.9** | 29.5 | 24.8 | 23.8 | 31.5 |

<sub>From tables 1 and 2 of the paper, which lists five more models.</sub>

## Getting started

### 1 · Install

```bash
git clone https://github.com/JerryPlain/VerdictTree.git && cd VerdictTree
pip install -e ".[dev]"
```

### 2 · Look at the pipeline, without a GPU

```bash
# 20 toy problems: trees and training data in runs/demo
verdicttree demo

# one tree, step by step
verdicttree show runs/demo/trees/sums_0.json

pytest -q
```

### 3 · Serve two models

Any server with the OpenAI chat API will do. With [vLLM](https://docs.vllm.ai), in an environment of its own:

```bash
# writes the steps and the claims
bash scripts/serve_model.sh Qwen/Qwen2.5-7B-Instruct 8007

# judges them; here on 2 GPUs
bash scripts/serve_model.sh deepseek-ai/DeepSeek-R1-Distill-Qwen-32B 8003 2
```

### 4 · Grow trees, and turn them into training data

```bash
# without --limit: all 7,500 problems; with --part 1/4 and so on, four jobs share them
verdicttree generate --config configs/generate.yaml --out runs/math --limit 100

# writes data/tree_train.jsonl and data/tree_val.jsonl
verdicttree build runs/math --out data
```

`generate` picks up where it stopped when it is started again. It takes its problems from the MATH training set, and `build` leaves out every problem
that also appears in the MATH test set or in ProcessBench.

For the baseline with human labels, in exactly the same form:

```bash
verdicttree prm800k --out data --limit 40000
```

### 5 · Train and merge

With [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). `build` has already registered the data in `data/dataset_info.json`.

```bash
# LoRA on Qwen2.5-7B-Instruct, with the paper's hyperparameters
llamafactory-cli train configs/train.yaml
llamafactory-cli export configs/merge.yaml
```

### 6 · Evaluate on ProcessBench

```bash
bash scripts/serve_model.sh checkpoints/verdicttree-7b 8010
verdicttree evaluate --url http://localhost:8010/v1 \
  --model checkpoints/verdicttree-7b --out runs/processbench
```

An answer without a verdict counts as wrong, and is also reported on its own, so that a broken output format cannot pass for a found mistake.

<details>
<summary><b>Repository structure</b></summary>

```
src/verdicttree/
  search.py        the tree search: select, expand and check, solve on, pass back
  verify.py        one step: claims, SymPy's report, the judge's verdict
  claims.py        which claims are allowed, and how SymPy tests them
  sandbox.py       helper processes with a time limit
  dataset.py       from trees to labelled steps
  prm800k.py       the human-labelled baseline in the same form
  processbench.py  the evaluation
  prompts.py       every prompt, next to the function that reads its answer
  scripted.py      the toy solver behind the demo and the tests
  llm.py, tree.py, answers.py, problems.py, generate.py, cli.py
configs/           search, training and merging
scripts/           the small experiment, the comparison of searches, a model server, the figures, the data of the demo page
docs/              the method in detail, and the demo page
tests/
```

</details>

## What it does not show

- **Not run at the scale of the paper.** Its own numbers are those of the small experiment on sums, and the demo page shows a few trees that Qwen2.5 has
  grown on real problems. Whether it reaches the paper's scores on ProcessBench is open.
- **The judge can be wrong.** SymPy covers calculations. Whether a formula fits the problem is for the judge model to say, and the final answer catches
  only a part of its errors.
- **Mathematics with a checkable answer.** The label rule needs a known final answer, so proofs and open questions are out of reach.

## Citation

If VerdictTree is useful to you, please cite this repository ([`CITATION.cff`](CITATION.cff)) and the paper whose method it follows:

```bibtex
@misc{zhang2025groundedprm,
  title         = {GroundedPRM: Tree-Guided and Fidelity-Aware Process Reward Modeling for Step-Level Reasoning},
  author        = {Yao Zhang and Yu Wu and Haowei Zhang and Weiguo Li and Haokun Chen and Jingpei Wu and Guohao Li and Zhen Han and Volker Tresp},
  year          = {2025},
  eprint        = {2510.14942},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

## Acknowledgements

The method is that of [GroundedPRM](https://arxiv.org/abs/2510.14942) ([official code](https://github.com/YaoZ720/GroundedPRMCode)); VerdictTree is a new
implementation and contains none of its code or data. The data comes from [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math),
[PRM800K](https://github.com/openai/prm800k) and [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench). The work is done by
[SymPy](https://www.sympy.org), [vLLM](https://github.com/vllm-project/vllm), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and
[Qwen2.5](https://github.com/QwenLM/Qwen2.5). The code is under the [MIT License](LICENSE); [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the rest.
