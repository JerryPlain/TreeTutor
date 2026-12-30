<div align="center">

# TreeTutor

**Tree-Guided Process Reward Modeling and Post-Training for Step-Level Reasoning**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Search](https://img.shields.io/badge/search-MCTS-6f42c1)](#how-it-works)
[![Post-training](https://img.shields.io/badge/post--training-GRPO-d98e04)](#how-it-works)
[![Tests](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/TreeTutor/"><picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/film-night.webp">
<img src="docs/assets/film.webp" width="100%" alt="Monte Carlo tree search on the sum 29 + 6 − 11 − 17 − 25 + 7, move by move: selection, expansion, simulation, backpropagation. The steps turn blue where they are right and red where they are mistakes. Then the process reward model ticks four steps of a new solution and marks the mistake in the fifth, and while GRPO trains the solver, the share of solved problems rises from 43 % to 91 %.">
</picture></a>

**[Pick a problem and compare](https://jerryplain.github.io/TreeTutor/#compare)** · **[Watch it explained, 3 min](https://jerryplain.github.io/TreeTutor/#video)** · **[The method in detail](docs/method.md)**

</div>

A language model solves a problem in many steps, and one slip spoils the rest. The final answer says *that* something went wrong, not *where*.
TreeTutor trains a model that finds the place, without labels from human annotators, and lets it teach the model that solves the problems:

1. **Tree search (MCTS) writes the training data.** The solver tries every problem in many ways. A calculator and a judge model check each step, and a step
   becomes an example only if the checks and the final answer agree.
2. **Fine-tuning makes a process reward model (PRM).** It reads a solution step by step and points at the first mistake.
3. **Post-training (GRPO) makes a better solver.** The solver practises, the reward model marks its solutions, and what is better than average is written more often.

**Is it worth marking the steps?** Not always: where a right answer cannot be luck, points for the answer alone train the solver just as well. Where it can, they teach it to guess.
On questions for yes or no, the solver stops calculating, and the share of solutions with only right calculations falls from 36 to 0 %. With points for the steps it rises to 85 %
([below](#when-the-answer-can-be-luck-the-steps-have-to-count)).

## What each part changes

The reward model has two uses: it can guide a search while a problem is being solved, and it can train the solver.

<p align="center"><img src="docs/assets/compare.png" width="100%" alt="The sum 12 − 21 + 12 + 13 + 2 − 2 + 2 − 20 − 17 + 26 + 20 − 19 = 8, before and after each part. (a) Fine-tuning: before it, the reward model calls the first line of a solution wrong; after it, it finds the real first mistake, in line 6. Over all wrong solutions it finds 24 per cent of the first mistakes before and 73 per cent after. (b) Tree search: in one go, the solver gives a wrong answer. With the reward model reading along, it goes back several times and finds the right one. It solves 43 per cent of the new problems in one go and 55 per cent with the search. (c) Post-training: the solver makes a mistake before and none after it. It solves 43 per cent of the new problems before and 91 per cent after."/></p>

| measured on 300 new problems | sums of 12 numbers | sums of 20 numbers |
|---|:---:|:---:|
| **Fine-tuning**: the reward model finds the first mistake of a wrong solution | 24 % → **73 %** | 26 % → **67 %** |
| **Tree search**: the same solver, guided by the reward model, finds the answer | 43 % → **55 %** | 6 % → 5 % |
| **Post-training**: the trained solver finds the answer in one go | 43 % → **91 %** | 6 % → **65 %** |

<sub>A small run of the whole way, on one GPU: the problems are sums, and the solver and the reward model are both Qwen2.5-0.5B-Instruct. The figure shows one of twelve typical problems; the others are
on <a href="https://jerryplain.github.io/TreeTutor/#compare">the demo page</a>.</sub>

**A search is only as good as its judge.** With 12 numbers, the reward model accepts 172 solutions, and 150 of them are right. With 20 numbers it accepts 53, and 2 are right: 35 of them contain no sum
at all, only words in which it finds no mistake. The tree itself adds little here. Starting again from scratch after every mistake, with as many steps, solves 57 % and 5 %.
Post-training changes the solver itself: it gets better at both lengths, and needs no search any more.

## How it works

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="The method in five parts. (a) Tree search: select the most promising step, let the solver write three possible next steps, write on until there is an answer, and give every step above the score of that answer, plus one or minus one. (b) Every step is checked: SymPy tests whether it is calculated right, and a judge model whether the idea is right. (c) Labels are kept only where steps and answer agree. (d) The process reward model learns to say what is wrong with a step, and is tested on ProcessBench. (e) The solver writes eight solutions to one problem. Each gets one point for the right answer, plus its progress before the first mistake, which the reward model finds together with a calculator. GRPO makes the solutions that are better than the average of the group more likely."/></p>

| | what it does | full pipeline | small run |
|---|---|---|---|
| **Solver** | writes the steps in (a), is trained in (e) | Qwen2.5-7B-Instruct | Qwen2.5-0.5B-Instruct |
| **Calculator** | tests in (b) whether a step is calculated right | SymPy | SymPy |
| **Judge model** | says in (b) whether a step is the right idea | DeepSeek-R1-Distill-Qwen-32B | a program that knows the truth, and misses one mistake in ten on purpose |
| **Reward model (PRM)** | learns in (d) to judge like (b), only much faster, and marks the solutions in (e) | Qwen2.5-7B-Instruct | Qwen2.5-0.5B-Instruct |

**(a) Tree search.** One round has four moves. *Select* a step that looks promising: it went well so far, or it has hardly been tried. *Expand* it: the solver writes
three possible next steps. *Simulate*: from each of them it writes on until there is an answer. *Backpropagate*: every step on the way receives the result, so that the
next round knows where to go on. A problem gets at most eight rounds.

**(b) Two checks.** A calculator can test whether `6*5/2 == 16` is true. It cannot say whether this is the right formula for a triangle. So a judge model reads the
problem, the earlier steps, the step and the calculator's report, and decides. If it accepts a step that the calculator has refuted, nobody can be sure, and the step is not used.

**(c) Safe labels only.** No human labels anything. A verdict becomes a label only where it fits the final answer: if every step looks right but the answer is wrong,
something was overlooked, and nothing of that solution is used. In the small run, 1,000 problems give 46,289 written steps, 10,834 safe labels and 3,243 training examples, half of
them mistakes.

**(d) The reward model.** One example is one step. The model sees the problem, the steps before it and the step, and learns to answer with a short reason and
`\boxed{correct}` or `\boxed{incorrect}`. The public test is [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench): 3,400 solutions in which human annotators have
marked the first wrong step. Once it is trained, it can also take the place of the checks in (b): then the search solves new problems whose answer nobody has told it.

**(e) Post-training.** The solver $\pi_\theta$ writes eight solutions $o_1, \dots, o_8$ to a problem, and each gets a reward for its answer and for how far it got:

```math
r_i = \underbrace{[\text{answer right}]}_{\text{1 or 0}} + \underbrace{\frac{\text{steps done before the first mistake}}{\text{steps that the problem needs}}}_{\text{found by the reward model and a calculator}}
```

A reward alone says little, because 1.25 is good for a hard problem and poor for an easy one. So each solution is compared with its group. What was better than the average becomes more likely,
what was worse less likely:

```math
A_i = \frac{r_i - \bar r}{\mathrm{std}(r)}, \qquad \text{maximise} \;\; \sum_i A_i \, \log \pi_\theta(o_i \mid \text{problem})
```

This is GRPO, from [DeepSeekMath](https://arxiv.org/abs/2402.03300). The training uses [`GRPOTrainer`](https://huggingface.co/docs/trl/main/en/grpo_trainer) from TRL; the reward is written here.

<details>
<summary><b>Why GRPO and not PPO?</b></summary>
<br>

PPO needs a second network, the critic, that predicts how much reward to expect. For a language model that is another large model, and it is hard to train when the only reward comes at the end
of a long text. GRPO asks the same question eight times and takes the average instead. The price: if all eight answers are right, or all eight are wrong, the answer teaches nothing. The points for the
steps still tell the eight apart.

</details>

<details>
<summary><b>How a result is passed back in the tree</b></summary>
<br>

What comes back to a step is the average of two things: the verdicts of the steps after it, and the answer. Its score is the average of all that it has received, beginning with its own verdict.
For *19 − 3 + 7*, with the known answer 23:

| first step | its own verdict | the steps after it | answer | comes back | score |
|---|:---:|:---:|:---:|:---:|:---:|
| 19 − 3 = 16 | +1 | +1 | 23, right: +1 | (1 + 1) / 2 = 1 | (1 + 1) / 2 = **1** |
| 19 − 3 = 15 | −1 | +1 | 22, wrong: −1 | (1 − 1) / 2 = 0 | (−1 + 0) / 2 = **−0.5** |

The next round goes on from the first one. The score only decides where to search. Whether a step is right is for the checks in (b) to say.

</details>

[docs/method.md](docs/method.md) has all formulas and settings, and what differs from the paper whose method this project follows.

## Quick start

**Without a GPU.** A toy solver runs the whole data pipeline in a few seconds:

```bash
git clone https://github.com/JerryPlain/TreeTutor.git && cd TreeTutor
pip install -e ".[dev]"

treetutor demo                                  # 20 toy problems: trees and training data in runs/demo
treetutor show runs/demo/trees/sums_0.json      # one tree, step by step
pytest -q
```

<details>
<summary><b>The small run, on one GPU</b>: every number in the table above</summary>
<br>

It needs Python 3.11 or newer, and [vLLM](https://docs.vllm.ai), best in an environment of its own. The times are for one NVIDIA A40.

```bash
pip install -e ".[small,rl]"

# 1. The solver writes 1,000 search trees, and the reward model learns from them (20 minutes)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --gpu-memory-utilization 0.4 --generation-config vllm
python scripts/small_solver.py --solver http://localhost:8000/v1 --numbers 12 --out runs/sums12/prm

# 2. The solver learns from the reward model (15 to 45 minutes). Stop the first server before: the memory is needed
vllm serve runs/sums12/prm/model --served-model-name prm --port 8001 --gpu-memory-utilization 0.17 --generation-config vllm
python scripts/small_grpo.py --prm http://localhost:8001/v1 --numbers 12 \
  --reward both --out-of problem --calculate --seed 0 --out runs/sums12/work_both_0

# 3. The solver from before the training, guided by the reward model (about 10 minutes). Both servers have to run
python scripts/small_search.py --solver http://localhost:8000/v1 --prm http://localhost:8001/v1 \
  --first runs/sums12/work_both_0/solutions_0000.jsonl --out runs/sums12/search
```

| option of step 2 | what it changes |
|---|---|
| `--reward answer` | points for the answer only; needs no reward model |
| `--reward exact` | an exact check in place of the reward model |
| `--out-of own` | points for the share of right steps, not for progress |
| `--calculate` | a calculator helps the reward model: a step that is calculated wrong is wrong |
| `--question larger` | the same sums as questions for yes or no; needs a reward model from step 1 with the same option |

`--generation-config vllm` matters. Without it, the server quietly uses the model's own settings, and one of them is a penalty for repeated words, which spoils sums.
It was run with Python 3.12, vLLM 0.36 and TRL 1.20.

</details>

<details>
<summary><b>The full pipeline</b>: competition problems and a model with 7 billion parameters</summary>
<br>

```bash
# 1. Serve two models; any server with the OpenAI chat API will do
bash scripts/serve_model.sh Qwen/Qwen2.5-7B-Instruct 8007                    # writes the steps
bash scripts/serve_model.sh deepseek-ai/DeepSeek-R1-Distill-Qwen-32B 8003 2  # judges them, on 2 GPUs

# 2. Grow trees and turn them into training data (without --limit: all 7,500 problems of the MATH training set)
treetutor generate --config configs/generate.yaml --out runs/math --limit 100
treetutor build runs/math --out data

# 3. Fine-tune with LLaMA-Factory; build has already registered the data
llamafactory-cli train configs/train.yaml
llamafactory-cli export configs/merge.yaml

# 4. Test on ProcessBench
bash scripts/serve_model.sh checkpoints/treetutor-7b 8010
treetutor evaluate --url http://localhost:8010/v1 --model checkpoints/treetutor-7b --out runs/processbench
```

`generate` picks up where it stopped, and `--part 1/4` and so on lets four jobs share the problems. `build` leaves out every problem that also appears in the MATH test set or in ProcessBench.
`treetutor prm800k --out data --limit 40000` writes the baseline with human labels in the same form. An answer without a verdict counts as wrong and is also reported on its own.

</details>

## Which reward teaches the solver best?

A solution always gets one point for a right answer. The question is what the second point should be for. So the solver was trained again and again on the same problems, and only that point was different.

<p align="center"><img src="docs/assets/post_training.png" width="100%" alt="(a) The reward model finds 73 instead of 24 per cent of the first mistakes in sums of 12 numbers, and 67 instead of 26 in sums of 20. It finds 94 per cent of the solutions that stop too early, 68 per cent of the wrong numbers and 49 per cent of the wrong calculations. (b) Right answers of the solver to sums of 20 numbers during 100 GRPO updates. They start at 6 per cent. With points for the answer only they rise to 72. With more points for the share of right steps: 21 if the reward model judges the steps, 67 with an exact check. With more points for real progress: 45 with the reward model, 65 with reward model and calculator, 73 with the exact check. (c) The kinds of first mistakes. With points for the share of right steps, 82 per cent of the solutions stop too early after 20 updates. With the reward model alone as the judge, a wrong calculation is the first mistake in about half of the solutions in the end; with a calculator at its side in 6 per cent."/></p>

| one more point for | mistakes found by | 12 numbers | 20 numbers |
|---|---|:---:|:---:|
| *before the training* | | *43 %* | *6 %* |
| nothing: only the answer counts | | 90 % | 72 % |
| the **share** of right steps | the reward model | 86 % | 21 % |
| | an exact check | 90 % | 67 % |
| real **progress** | the reward model and a calculator | 91 % | 65 % |
| | an exact check | 91 % | 73 % |

<sub>Right answers to 300 new problems after 100 updates, average of three runs with different random seeds; for 20 numbers, the answer only and progress were run five times.</sub>

**Count progress, not steps.** With points for the *share* of right steps, writing less pays: after 20 updates, 82 % of the solutions stop before all 20 numbers are used. With points for their *number*, the solver
fills the page with lines like `74 = 74`. So the second point is for progress: the additions that are done before the first mistake, out of the 19 that a sum of 20 numbers needs.

**The solver keeps the mistakes that nobody sees.** The reward model finds 94 % of the solutions that stop too early, but only 49 % of the wrong calculations. As the only judge, it leaves the solver at 45 %. With a calculator at
its side it is 65 %, and with a check that finds every mistake 73 %.

**In sums, the answer alone teaches just as well**: 72 %. A sum hardly ever comes out right by chance, so a right answer already says that the steps are right. The next experiment takes that away.

### When the answer can be luck, the steps have to count

The same sums of 12 numbers, asked for yes or no: *is the sum larger than 38?* The number is at most five away from the sum, and a guess is right every other time. The whole way was run again: a new tree search
over 1,000 such questions, a new reward model (it finds 72 % of the first mistakes, 33 % before the fine-tuning), and three trainings of the solver with each reward.

<p align="center"><img src="docs/assets/luck.png" width="100%" alt="(a) The share of solutions with all calculations right, during 100 GRPO updates. It starts at 36 per cent. With points for the answer only it falls to 0 after 40 updates, in all three trainings. With points for answer and progress it rises to 85. (b) Right answers. They start at 47 per cent. With points for the answer only they stay at a coin toss: 51, 49 and 48. With points for answer and progress, one training rises to 79, the other two stay at 50 and 48. (c) One of the questions. Before the training the first line is wrong. After the training with points for the answer only, the fourth line is wrong, the solver arrives at 96, writes that 96 is not larger than 38, and its answer no is right by luck. After the training with points for progress, all twelve lines are right."/></p>

**Points for the answer teach guessing.** A guess earns as much as a calculation and is shorter. After 60 updates, not one of the 300 solutions has all its calculations right, in any of the three trainings. The solver writes 4 to
8 lines where 12 are needed, and it is right as often as a coin.

**Points for progress keep the work honest.** The solutions with only right calculations rise from 36 to 84, 86 and 85 %.

**What earns no point of its own is left to luck.** Progress counts the additions, but not the last line, which compares the sum with the number. One training has learned it all the same, and its right answers rise from 47 to 79 %. One is
still at a coin toss. And one has ended with the same sentence under every calculation: *79 is not larger than 81, so the answer is yes.*

<details>
<summary><b>Every run</b></summary>
<br>

| | 12 numbers | 20 numbers |
|---|:---:|:---:|
| problems searched | 1,000 | 1,000 |
| steps written | 46,289 | 85,579 |
| steps with a safe label | 10,834 | 9,027 |
| training examples, half of them mistakes | 3,243 | 2,942 |
| first mistakes found, before → after | 24.4 % → 73.2 % (of 246) | 25.9 % → 66.9 % (of 293) |
| right solutions accepted, before → after | 0 % → 75.9 % (of 54) | 0 of 7 → 1 of 7 |
| right answers before the training | 43.3 | 5.7 |
| … with the reward model as the guide: tree search | 54.7 | 4.7 |
| … starting again from scratch, with as many steps | 57.0 | 5.3 |
| solutions that it accepts in the tree search | 172, of which 150 are right | 53, of which 2 are right |
| … when starting again from scratch | 170, of which 157 are right | 21, none of them right |
| right answers after it, points for the answer only | 90.7, 89.7, 90.0 | 74.7, 73.7, 69.0, 70.3, 72.7 |
| … and the share of right steps, reward model | 84.0, 87.7, 87.3 | 15.7, 5.7, 40.7 |
| … and the share of right steps, exact check | 86.7, 91.0, 91.7 | 67.0, 66.3, 68.7 |
| … and the number of right steps, reward model | | 0.0, 48.0, 65.7 |
| … and the number of right steps, exact check | | 2.7, 33.3, 48.7 |
| … and progress, reward model | | 39.7, 35.7, 59.3 |
| … and progress, reward model and calculator | 92.3, 90.7, 90.7 | 52.7, 66.0, 74.3, 73.7, 59.7 |
| … and progress, exact check | 87.3, 94.0, 90.7 | 80.0, 75.3, 75.0, 71.3, 65.0 |
| the share of right steps, without the answer | 0, 0, 0 | 0, 0, 0 |

One training is 100 updates, 16 problems per update and 8 solutions per problem, with a learning rate of 2 · 10⁻⁶. The last row of the table is what happens without a point for the answer: the solver writes one line, `19 - 3 = 16`, and is done.
An answer counts as right with or without the `\boxed{}` that the prompt asks for. In the training, only a boxed one earns the point.

The questions for yes or no, 12 numbers, three trainings with each reward:

| | before | points for the answer only | … and progress, reward model and calculator |
|---|:---:|:---:|:---:|
| right answer, and every line right (chosen as the measure before the runs) | 15.7 | 0.0, 0.0, 0.0 | 42.3, 67.0, 0.3 |
| all calculations right, whatever the last line says | 36 | 0.0, 0.0, 0.0 | 84.3, 86.3, 85.3 |
| right answers | 46.7 | 50.7, 48.0, 48.7 | 50.3, 79.0, 48.0 |
| lines written per question | 10.5 | 7.9, 4.1, 5.4 | 12.1, 12.2, 12.2 |

The tree search wrote 38,328 steps for these questions. Of the 1,276 solutions with a right answer, the judge found a wrong step in 1,133: here a right answer says almost nothing, and the label rule leaves these solutions out.

</details>

## At full size, as published

TreeTutor follows the method of [GroundedPRM](https://arxiv.org/abs/2510.14942) (Zhang et al., 2025). **These numbers are from that paper, not from this repository.** They show what such labels can be worth.

<p align="center"><img src="docs/assets/reported.png" width="100%" alt="(a) Average F1 on ProcessBench against the number of training samples. Labels from tree search (GroundedPRM): 35.0, 36.4, 38.0 and 39.7 at 10, 20, 30 and 40 thousand samples. Human annotation (PRM800K): 25.9, 32.7, 35.2 and 39.0. (b) Labels based on steps and answer together 39.7, on steps only 35.0, on the answer only 1.7."/></p>

<sub>(a) The same model, trained on labels from tree search or on PRM800K, where human annotators have judged every step. (b) Labels from tree search, made with both signals or with one of them.
Before the fine-tuning, the same model has an average F1 of 32.6 (<a href="https://arxiv.org/abs/2412.06559">ProcessBench</a>, table 3).</sub>

## Limits and next steps

- **Small scale.** The numbers of this repository come from sums and a model with half a billion parameters. Whether it reaches the paper's scores on ProcessBench is open: all the parts are here, it takes more GPU time.
- **Only problems with a known answer.** The label rule needs it, so proofs and open questions are out of reach. The judge can be wrong as well, and the answer catches only a part of its errors.
- **Every step needs a point.** The last line of the yes-or-no questions earns none of its own, and two of three trainings have not learned it. A reward that counts the conclusion as a step, too, is the obvious next try.
- **Progress that nobody can count.** A sum of 20 numbers needs 19 additions, but nobody knows how many steps a competition problem takes. The search can estimate it: a step is progress if the chance
  of a right answer goes up. [Rewarding Progress](https://arxiv.org/abs/2410.08146) trains reward models on exactly this.
- **The next round.** The better solver makes other mistakes, so it should write new trees, and the reward model should learn from them again. This is the dashed arrow in the figure.

## Repository

```
src/treetutor/   the search, the checks, the label rule, ProcessBench, and the prompts
configs/         search, training and merging at full size
scripts/         small_solver.py, small_grpo.py and small_search.py: the small run; figures, demo data, model server
docs/            the method in detail, and the demo page
tests/
```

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

The method is that of [GroundedPRM](https://arxiv.org/abs/2510.14942) ([official code](https://github.com/YaoZ720/GroundedPRMCode)); TreeTutor is a new implementation and contains none of its code or data. The data comes from
[MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math), [PRM800K](https://github.com/openai/prm800k) and [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench). The work is done by
[SymPy](https://www.sympy.org), [vLLM](https://github.com/vllm-project/vllm), [TRL](https://github.com/huggingface/trl), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and
[Qwen2.5](https://github.com/QwenLM/Qwen2.5). The code is under the [MIT License](LICENSE); [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the rest.
