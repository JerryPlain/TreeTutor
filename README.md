<div align="center">

# TreeTutor

**Tree-Guided Process Reward Modeling and Post-Training for Step-Level Reasoning**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#1--install)
[![Search](https://img.shields.io/badge/search-MCTS-6f42c1)](#how-it-works)
[![Post-training](https://img.shields.io/badge/post--training-GRPO-d98e04)](#e-post-train-the-solver-with-grpo)
[![Checks](https://img.shields.io/badge/checks-SymPy%20%2B%20judge%20model-3B5526?logo=sympy&logoColor=white)](#how-it-works)
[![Benchmark](https://img.shields.io/badge/benchmark-ProcessBench-2a9d8f)](https://huggingface.co/datasets/Qwen/ProcessBench)
[![Tests](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/TreeTutor/"><img src="docs/assets/film.webp" width="100%" alt="A chain of calculations ends in a wrong answer, and nothing says which step is to blame. The search goes back, tries another next step, and the mistake shows. The tree grows to 718 checked steps. The steps that are surely right or surely wrong become training examples, a small model learns them, and then it finds the first mistake in new solutions: 46 of 200 right before, 200 after."/></a>

<sub>From a wrong answer to a model that finds the mistake. The tree is a toy problem; the examples, the learning curve and the verdicts come from <a href="scripts/small_experiment.py">small_experiment.py</a>, the first half of the pipeline in five minutes.</sub>

**[Interactive demo](https://jerryplain.github.io/TreeTutor/)** · **[Method in detail](docs/method.md)**

[What comes out](#what-comes-out) · [How it works](#how-it-works) · [Why search](#why-search) · [Reported results](#reported-results) · [Getting started](#getting-started) · [Limits](#what-it-does-not-show) · [What comes next](#what-comes-next) · [Citation](#citation)

</div>

A language model solves a problem in many steps, and one slip spoils the rest. The final answer says *that* something went wrong, not *where*. A
**process reward model (PRM)** judges every single step, but to train one you need a label for every step, and human annotation is slow and expensive.

TreeTutor makes these labels without human annotators, and goes on from there to the end: tree search writes and labels the data, a reward model is fine-tuned on it, and that
model helps to train the solver itself with reinforcement learning.

- **The mistake shows by comparison.** From the same start, one next step leads to the right answer and another one does not.
- **Calculations are calculated.** Every step is restated as claims that SymPy tests. A judge model reads the result and looks at the setup and the logic.
- **Two signals have to agree.** If every step looks right but the answer is wrong, something was overlooked, and nothing of that solution is used.
- **The whole loop.** Tree search (MCTS), labels, fine-tuning of the reward model, post-training of the solver (GRPO), and the evaluation on ProcessBench.
- **Runs on a laptop first.** `treetutor demo` runs the whole data pipeline with a toy solver, without a GPU or a model.

## What comes out

The whole loop, run on a small scale: the problems are sums, one small model (Qwen2.5-0.5B-Instruct) is the solver and, in a second copy, the reward model, and one GPU is enough.

| on new problems | before | after |
|---|:---:|:---:|
| **Reward model**: finds the first mistake of a wrong solution | 24 % | **73 %** |
| **Solver**: right answers, sums of 12 numbers | 36 % | **90 %** |
| **Solver**: right answers, sums of 20 numbers | 2 % | **72 %** |

<sub>The solver after 100 updates with the best of the four rewards below.</sub>

<p align="center"><img src="docs/assets/post_training.png" width="100%" alt="(a) The reward model finds 73 instead of 24 per cent of the first mistakes in sums of 12 numbers, and 67 instead of 26 in sums of 20. It finds 94 per cent of the solutions that stop too early, 68 per cent of the wrong numbers and 49 per cent of the wrong calculations. (b) Right answers of the solver during 100 GRPO updates. With the answer alone as the reward they rise from 36 to 90 per cent for 12 numbers and from 2 to 72 for 20 numbers. With answer and reward model: 86 and 21. With answer and exact check: 90 and 67. With the reward model alone: 0. (c) The kinds of first mistakes in sums of 20 numbers. After 20 updates with points for steps, more than 80 per cent of the solutions stop too early. After 100 updates with the reward model, 53 per cent have a wrong calculation, and with the exact check 6 per cent."/></p>

### Which reward teaches the solver best?

The solver was trained four times on the same problems, each time with other points for its solutions:

| points for | 12 numbers | 20 numbers |
|---|:---:|:---:|
| *before the training* | *36 %* | *2 %* |
| **the answer** | **90 %** | **72 %** |
| the answer and the steps, judged by the reward model | 86 % | 21 % |
| the answer and the steps, judged by an exact check | 90 % | 67 % |
| only the steps, judged by the reward model | 0 % | 0 % |

<sub>Right answers to 300 new problems after 100 updates, average of three runs with different random seeds.</sub>

**The solver learns a lot, but here the answer alone is the best teacher.** That is not what one hopes for, and the solutions show why (part c of the figure):

1. **Writing less pays.** The points for the steps are the share of right ones, and a solution that stops after eight easy lines has a high share. After 20 updates, 82 % of the
   solutions stop before all 20 numbers are used; with the answer alone it is 9 %. The solver has to find its way back from there. With points for steps only, it never
   does: it writes one line, `19 - 3 = 16`, and is done. The exact check does not prevent this, so the flaw is in the way of counting, not in the reward model.
2. **The solver keeps the mistakes that the reward model does not see.** The reward model finds 94 % of the solutions that stop too early, but only 49 % of the wrong
   calculations. After the training, a wrong calculation is the first mistake in 53 % of the solutions. With the exact check it is 6 %.

A solver learns what it gets points for, not what was meant. Sums are also a task where the answer says a lot. Whether the steps help more where the answer hardly ever
comes out right by chance is [open](#what-comes-next).

### Run it yourself

```bash
pip install -e ".[small,rl]"   # and vLLM, best in an environment of its own
```

**1. Search and reward model** (20 minutes). The solver writes 1,000 search trees, the steps get their labels, and the reward model learns from them:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 \
  --gpu-memory-utilization 0.4 --generation-config vllm

python scripts/small_solver.py --solver http://localhost:8000/v1 \
  --numbers 12 --out runs/sums12/prm
```

**2. Solver** (15 to 30 minutes for each training). Stop the first server, and start one with the reward model. `--reward` is `answer`, `both`, `exact` or `steps`:

```bash
vllm serve runs/sums12/prm/model --served-model-name prm --port 8001 \
  --gpu-memory-utilization 0.17 --generation-config vllm

python scripts/small_grpo.py --prm http://localhost:8001/v1 \
  --numbers 12 --reward both --seed 0 --out runs/sums12/both_0
```

The times are for one NVIDIA A40. `--generation-config vllm` matters: without it, the server quietly uses the model's own settings, and one of them is a penalty for repeated
words, which spoils sums. The [demo page](https://jerryplain.github.io/TreeTutor/#solver) shows real solutions, their rewards, and what the solver learns from them.

<details>
<summary><b>The numbers behind it</b></summary>

| | 12 numbers | 20 numbers |
|---|:---:|:---:|
| problems searched | 1,000 | 1,000 |
| steps written | 46,289 | 85,579 |
| steps with a safe label | 10,834 | 9,027 |
| training examples, half of them mistakes | 3,243 | 2,942 |
| first mistakes found, before → after | 24.4 % → 73.2 % (of 246) | 25.9 % → 66.9 % (of 293) |
| right solutions accepted, before → after | 0 % → 75.9 % (of 54) | 0 of 7 → 1 of 7 |
| right answers, points for the answer (three runs) | 90.7, 89.7, 90.0 | 74.7, 73.7, 69.0 |
| … answer and steps, reward model | 84.0, 87.7, 87.3 | 15.7, 5.7, 40.7 |
| … answer and steps, exact check | 86.7, 91.0, 91.7 | 67.0, 66.3, 68.7 |
| … steps only | 0, 0, 0 | 0, 0, 0 |

One training: 100 updates, 16 problems per update, 8 solutions per problem, learning rate 2 · 10⁻⁶. The judge of the search is a program that knows the truth and
misses one mistake in ten on purpose, because a perfect one does not exist in practice.

</details>

## How it works

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="The method in six parts. (a) Tree search: select the most promising step, let the solver write three possible next steps, write on until there is an answer, and give every step above the score of that answer, plus one or minus one. (b) Every step is checked: SymPy tests whether it is calculated right, and a judge model whether the idea is right. (c) Labels are kept only where steps and answer agree. (d) The process reward model learns to say what is wrong with a step, and is tested on ProcessBench. (e) The solver writes eight solutions to one problem, the reward model judges every step, and GRPO makes the solutions that are better than the average of the group more likely. (f) What is compared. Safe labels per 100 written steps: tree search 51, separate tries 45, breadth first 38, random 32. First mistakes found by the reward model: 24 per cent before and 73 after fine-tuning for sums of 12 numbers, 26 and 67 for 20 numbers. Right answers of the solver for 12 and 20 numbers: 36 and 2 per cent before the training, 90 and 72 with points for the answer only, 86 and 21 with answer and reward model, 90 and 67 with answer and exact check, 0 and 0 with the reward model only. F1 on ProcessBench, from the paper: tree search 39.7, human labels 39.0."/></p>

Three models take part. The **solver** solves problems, the **judge** is its strict but slow teacher, and the **process reward model (PRM)** learns to judge
like the teacher, but fast enough to be asked about every step while the solver trains.

| | what it does | in the full pipeline | in the [small run](#what-comes-out) |
|---|---|---|---|
| **Solver** | writes the steps in (a), and is trained in (e) | Qwen2.5-7B-Instruct | Qwen2.5-0.5B-Instruct |
| **SymPy** | the calculator: a Python library for exact mathematics | the same | the same |
| **Judge model** | says whether a step is right, and why | DeepSeek-R1-Distill-Qwen-32B | a program that knows the truth, and misses one mistake in ten on purpose |
| **PRM** | is trained in (d) on the labels from (c), and judges in (e) | Qwen2.5-7B-Instruct | Qwen2.5-0.5B-Instruct |

### (a) Tree search

One round has four moves, and a problem gets at most eight rounds.

1. **Select.** Go down the tree to the step that looks most promising: it has a good score so far, or it has hardly been tried.
2. **Expand.** The solver writes three possible next steps from there (`children: 3`, the *K* of the literature).
3. **Simulate.** From each of them it writes on, one step after the other, until it states an answer. How many steps that takes is up to the solver; there is
   only an upper limit (`max_depth: 12`). Every path has to reach an answer, because only an answer can be compared with the known one.
4. **Backpropagate.** Whether a path was good shows only at its end: +1 for a right answer, −1 for a wrong one. That result is written back to the steps on the
   way there. Without it, the next round would not know where to go on, and the search would be guessing.

What comes back to a step is the average of two things: the verdicts of the steps after it, and the answer. Its score is the average of all that it has received,
beginning with its own verdict. For *19 − 3 + 7*, with the known answer 23:

| first step | its own verdict | the steps after it | answer | comes back | score |
|---|:---:|:---:|:---:|:---:|:---:|
| 19 − 3 = 16 | +1 | +1 | 23, right: +1 | (1 + 1) / 2 = 1 | (1 + 1) / 2 = **1** |
| 19 − 3 = 15 | −1 | +1 | 22, wrong: −1 | (1 − 1) / 2 = 0 | (−1 + 0) / 2 = **−0.5** |

The next round goes on from the first one. Steps further up receive a share that gets smaller with the distance. **The score only decides where to search. It does
not say whether a step is right**: that is the job of (b).

### (b) Check every step

Two questions, and two that answer them. *Is it calculated right?* The solver restates the step as claims such as `6*5/2 == 16`, and SymPy tests them. *Is it the
right idea?* The judge model reads the problem, the earlier steps, the step and SymPy's report, and gives a verdict and a reason.

Neither can do without the other. `6*5 == 30` is true, but it is not the area of a triangle: SymPy cannot know that. And if SymPy says *false*, the step may still be
fine, because the claim was copied wrongly or the step rounds a number. If the judge accepts a step that SymPy has refuted, nobody can be sure, and the step is not used.

### (c) Keep the safe labels

No human labels anything. A verdict becomes a label only where it fits the answer:

| verdicts of the steps | answer | used for training | why |
|---|---|---|---|
| all right | right | all steps | everything fits |
| one is wrong | wrong | the steps up to the first mistake | what follows builds on the mistake |
| all right | wrong | nothing | a mistake was missed somewhere |
| one is wrong | right | nothing | probably a false alarm |

**How many examples does this give?** In the [small run](#what-comes-out), 1,000 sums of 12 numbers give 46,289 written steps, 10,834 of them with a safe label, and 3,243 training
examples, half of them mistakes. (There are many more right steps than wrong ones, so only a part of them is used.) The paper trains on 40,000.

### (d) Fine-tune the reward model

One example is one step. The model sees the problem, the steps before it and the step, and learns to answer with a short reason and `\boxed{correct}` or
`\boxed{incorrect}` (LoRA). It is tested on [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench), a public benchmark by the Qwen team: 3,400 solutions
of math problems, in which human annotators have marked the first wrong step. The task is to find that step, or to say that there is none.

### (e) Post-train the solver with GRPO

Now the reward model is fixed, and the solver learns. It writes eight solutions $o_1, \dots, o_8$ to the same problem, and each gets a reward:

```math
r_i = \underbrace{[\text{answer right}]}_{\text{1 or 0, from the known answer}} + \underbrace{\frac{\text{steps before the first mistake}}{\text{all steps}}}_{\text{from the PRM}}
```

A reward alone says little: 1.25 is good for a hard problem and poor for an easy one. So each solution is compared with its group, and the solver $\pi_\theta$ is changed
so that it writes what was better than the average more often, and what was worse less often:

```math
A_i = \frac{r_i - \bar r}{\mathrm{std}(r)}, \qquad \text{maximise} \;\; \sum_i A_i \, \log \pi_\theta(o_i \mid \text{problem})
```

| four solutions | answer | reward | minus the average (1.00) | $A_i$ | from now on |
|---|:---:|:---:|:---:|:---:|---|
| every step is right | right | 1 + 4/4 = 2.00 | +1.00 | +1.19 | much more often |
| a mistake in step 2, and a lucky answer | right | 1 + 1/4 = 1.25 | +0.25 | +0.30 | more often |
| a mistake only in step 4 | wrong | 0 + 3/4 = 0.75 | −0.25 | −0.30 | less often |
| wrong from the first step | wrong | 0 + 0/4 = 0.00 | −1.00 | −1.19 | much less often |

<sub>A worked example, not a measurement. If the PRM finds no mistake although the answer is wrong, it has missed one, and the reward is 0. The formula is GRPO for the case that every batch
is used once, as here. In general it contains the ratio $\rho$ of the new to the old probability, limited as in PPO: $\min(\rho A,\ \mathrm{clip}(\rho, 0.8, 1.2)\, A)$.</sub>

**Why GRPO and not PPO?** PPO needs a second network, the critic, that predicts how much reward to expect. For a language model that is another large model, and it is
hard to train when the only reward comes at the end of a long text. GRPO asks the same question eight times and takes the average instead. The price: if all eight
are right, or all eight are wrong, there is nothing to learn from the answer. The verdicts on the steps still tell the eight apart. That is the idea; whether it pays off is a
question for the [measurements](#which-reward-teaches-the-solver-best).

The method comes from [DeepSeekMath](https://arxiv.org/abs/2402.03300), and the training uses [`GRPOTrainer`](https://huggingface.co/docs/trl/main/en/grpo_trainer) from TRL. Only the reward is written here.

[docs/method.md](docs/method.md) has the remaining formulas, and what differs from GroundedPRM and why.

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

## Reported results

TreeTutor follows the method of [GroundedPRM](https://arxiv.org/abs/2510.14942) (Zhang et al., 2025). **The numbers below are from that paper, not from
this repository.** They show what such labels can be worth.

<p align="center"><img src="docs/assets/reported.png" width="100%" alt="(a) Average F1 on ProcessBench against the number of training samples. Labels from tree search (GroundedPRM): 35.0, 36.4, 38.0 and 39.7 at 10, 20, 30 and 40 thousand samples. Human annotation (PRM800K): 25.9, 32.7, 35.2 and 39.0. (b) Labels based on steps and answer together 39.7, on steps only 35.0, on the answer only 1.7."/></p>

<sub>(a) The same model, trained on labels from tree search or on PRM800K, where human annotators have judged every step. (b) Labels from tree search,
made with both signals or with one of them.</sub>

Before the fine-tuning, the same model, Qwen2.5-7B-Instruct, has an average F1 of 32.6 according to the
[ProcessBench paper](https://arxiv.org/abs/2412.06559) (table 3, majority of eight answers; 36.8 with a single greedy answer, table 9).

| F1 on ProcessBench | samples | GSM8K | MATH | OlympiadBench | Omni-MATH | average |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GroundedPRM** | 40K | 43.4 | **47.0** | **33.8** | **34.4** | **39.7** |
| Same model, human annotation (PRM800K) | 40K | 43.1 | 46.0 | 32.9 | 34.0 | 39.0 |
| Math-Shepherd-PRM-7B, the best other one with automatic labels | 445K | **47.9** | 29.5 | 24.8 | 23.8 | 31.5 |

<sub>From tables 1 and 2 of the paper, which lists five more models.</sub>

## Getting started

### 1 · Install

```bash
git clone https://github.com/JerryPlain/TreeTutor.git && cd TreeTutor
pip install -e ".[dev]"
```

### 2 · Look at the pipeline, without a GPU

```bash
# 20 toy problems: trees and training data in runs/demo
treetutor demo

# one tree, step by step
treetutor show runs/demo/trees/sums_0.json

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
treetutor generate --config configs/generate.yaml --out runs/math --limit 100

# writes data/tree_train.jsonl and data/tree_val.jsonl
treetutor build runs/math --out data
```

`generate` picks up where it stopped when it is started again. It takes its problems from the MATH training set, and `build` leaves out every problem
that also appears in the MATH test set or in ProcessBench.

For the baseline with human labels, in exactly the same form:

```bash
treetutor prm800k --out data --limit 40000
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
bash scripts/serve_model.sh checkpoints/treetutor-7b 8010
treetutor evaluate --url http://localhost:8010/v1 \
  --model checkpoints/treetutor-7b --out runs/processbench
```

An answer without a verdict counts as wrong, and is also reported on its own, so that a broken output format cannot pass for a found mistake.

### 7 · Post-train a solver

[The small run](#run-it-yourself) does it from the first search tree to the trained solver, on one GPU. For other problems, give
[`small_grpo.py`](scripts/small_grpo.py) your own prompts and answers; the reward and the calls to the reward model stay the same.

<details>
<summary><b>Repository structure</b></summary>

```
src/treetutor/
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
scripts/           small_solver.py and small_grpo.py: the small run of the whole loop; the comparison of searches, a model server,
                   the figures, the data of the demo page
docs/              the method in detail, and the demo page
tests/
```

</details>

## What it does not show

- **Not run at the scale of the paper.** Its own numbers are those of the small run on sums, and the demo page shows a few trees that Qwen2.5 has
  grown on real problems. Whether it reaches the paper's scores on ProcessBench is open.
- **One small model and one kind of problem.** The comparison of the rewards says something about sums and a model with half a billion parameters, not about reward models in general.
- **The judge can be wrong.** SymPy covers calculations. Whether a formula fits the problem is for the judge model to say, and the final answer catches
  only a part of its errors.
- **Mathematics with a checkable answer.** The label rule needs a known final answer, so proofs and open questions are out of reach.

## What comes next

1. **Points that do not pay for stopping.** Count the right steps out of those of the longest solution in the group instead of the solution's own (`--out-of longest` in
   [`small_grpo.py`](scripts/small_grpo.py)). Then a solution that stops after eight lines of twenty has gone less than half the way.
2. **The next round.** A solver that has learned makes other mistakes than the ones that the reward model has seen. So the better solver should write new trees, and the reward
   model should learn from them again. This is the dashed arrow in the [figure](#how-it-works).
3. **Blame only what is wrong.** One number for the whole solution also punishes the right steps before the mistake. [Save the Good Prefix](https://arxiv.org/abs/2601.18984)
   holds back the penalty until the first mistake.
4. **Real mathematics.** The 7B model and competition problems, where the right answer seldom comes by chance. All the parts are here; it takes more GPU time.

Others have met the same problem. [PURE](https://arxiv.org/abs/2504.15275) reports that training breaks down when step rewards are simply added up, and that it lasts longer
when the worst step counts. [PAPO](https://arxiv.org/abs/2603.26535) saw solutions grow longer and longer while fewer were right.

## Citation

If TreeTutor is useful to you, please cite this repository ([`CITATION.cff`](CITATION.cff)) and the paper whose method it follows:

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

The method is that of [GroundedPRM](https://arxiv.org/abs/2510.14942) ([official code](https://github.com/YaoZ720/GroundedPRMCode)); TreeTutor is a new
implementation and contains none of its code or data. The data comes from [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math),
[PRM800K](https://github.com/openai/prm800k) and [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench). The work is done by
[SymPy](https://www.sympy.org), [vLLM](https://github.com/vllm-project/vllm), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and
[Qwen2.5](https://github.com/QwenLM/Qwen2.5). The code is under the [MIT License](LICENSE); [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the rest.
