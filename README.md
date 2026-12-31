<div align="center">

# TreeTutor

**Tree-Guided Process Reward Modeling and Post-Training for Step-Level Reasoning**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#getting-started)
[![Search](https://img.shields.io/badge/search-MCTS-6f42c1)](#1-tree-search-mcts)
[![Post-training](https://img.shields.io/badge/post--training-GRPO-d98e04)](#5-post-training-with-grpo)
[![Tests](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/TreeTutor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/TreeTutor/"><picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/film-night.webp">
<img src="docs/assets/film.webp" width="100%" alt="Animation of the pipeline. A Monte Carlo tree search on the sum 29 + 6 − 11 − 17 − 25 + 7 goes through selection, expansion, simulation and backpropagation. The process reward model then marks four steps of a new solution as right and the fifth as a mistake. While GRPO trains the solver, the share of solved problems rises from 43 % to 91 %.">
</picture></a>

**[Interactive demo](https://jerryplain.github.io/TreeTutor/#compare)** · **[Video, 3 min](https://jerryplain.github.io/TreeTutor/#video)** · **[Method in detail](docs/method.md)** · **[All results](docs/results.md)**

</div>

A language model solves a maths problem in many small steps, and one wrong step is usually enough to make the final answer wrong. The answer does not show which step it was. A *process reward model* (PRM) is a second model that reads the solution and says for each step whether it is correct. Its training data usually comes from people who check solutions by hand, which is slow and expensive.

TreeTutor creates this data automatically. A tree search writes many solutions to the same problem, a calculator and a larger language model check every step, and a step is only used if these checks fit the final answer. The finished reward model then helps to train the *solver*, the language model that solves the problems.

We ran the whole pipeline on a small scale, with sums as problems, models with half a billion parameters, and a program that takes the place of the larger language model. For sums of 12 numbers, the reward model finds the first mistake in 73 % of the wrong solutions, compared with 24 % before its training. The solver that was trained with it solves 91 % of new problems, compared with 43 % before. A reward for the correct answer alone works about equally well here. For [yes/no questions](#yesno-questions), however, where a guess is correct half of the time, it teaches the solver to guess. The solver only learns to calculate correctly there if its steps are rewarded as well.

## Motivation

A language model can be rewarded for its final answer (*outcome reward*) or for its steps (*process reward*). The answer is easy to check, but a solution that reaches it by luck gets the full reward, and a solution with one small mistake at the end gets nothing. A process reward can tell these cases apart, but it needs a reward model that was trained on many labelled steps.

The paper [GroundedPRM](https://arxiv.org/abs/2510.14942) (Zhang et al., 2025) shows how such labels can be created automatically, with a tree search and checks of every step. TreeTutor is a new implementation of this method, with some [differences](docs/method.md#what-differs-from-groundedprm). In addition, it trains a solver with the reward model and compares different rewards for this training.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="The pipeline in two stages. Stage one, a reward model learns from the tree search: (a) a Monte Carlo tree search for the problem 19 − 3 + 7 with selection, expansion, simulation and backpropagation, repeated for up to 8 rounds. (b) SymPy checks the calculation of every step and the judge its reasoning; 19 + 3 = 22 is calculated correctly but has the wrong sign. (c) Steps are used for the training if the checks fit the final answer. (d) The reward model is fine-tuned on 3,243 steps and finds 73 instead of 24 per cent of the first mistakes. Stage two, the solver learns from the reward model: (e) the solver writes eight solutions, the reward model and a calculator mark them, and each gets 1 for the correct answer plus its progress before the first mistake. GRPO makes the solutions above the average more likely, and the solver then solves 91 instead of 43 per cent of new sums."/></p>

The pipeline has two stages with five parts, (a) to (e) in the figure, which sections 1 to 5 explain in this order. In the first stage, a reward model learns from the tree search. In the second stage, the solver learns from the reward model. The figure and all our results come from a run on sums with these models and tools:

| | Role | In our run |
|---|---|---|
| **Solver** | writes the solutions and is trained in part 5 | Qwen2.5-0.5B-Instruct |
| **Calculator** | tests in part 2 whether a calculation is correct | SymPy |
| **Judge** | decides in part 2 whether a step is correct | a program that knows the truth and misses one mistake in ten on purpose |
| **Reward model (PRM)** | learns in part 4 to recognise wrong steps | Qwen2.5-0.5B-Instruct, fine-tuned with LoRA |

For competition problems, no program knows the truth about every step, so the judge has to be a larger language model. The repository contains the code and the settings for this [full pipeline](#getting-started), but we have not run it.

The running example is the problem *19 − 3 + 7* with the answer 23. All formulas and settings are in [docs/method.md](docs/method.md).

### 1. Tree search (MCTS)

The reward model needs many correct and many wrong steps to learn from. If the solver wrote separate solutions, each of them would start from zero. In a *Monte Carlo tree search* (MCTS), solutions to the same problem share their first steps and form a tree. Every node is a step, and every path down to an answer is a solution. The search runs in up to eight rounds with four parts each:

1. *Selection*: follow the most promising steps down to one that has not been continued yet.
2. *Expansion*: let the solver write three possible next steps.
3. *Simulation*: let it write on from each of them until there is an answer.
4. *Backpropagation*: pass the result back to every step on the path.

For the selection, the search stores two numbers for each step. $`N`$ counts the results that the step has received, and $`Q`$ is their average, between −1 and 1. The first result is the check of the step itself, +1 if it is correct and −1 if it is wrong. Every new solution through the step adds another result $`u`$, in which the checks of the later steps and the final answer count half each. $`N`$ then grows by one, and the average becomes $`Q \leftarrow Q + (u - Q) / N`$. For two solutions to the example, this gives:

| First step | Check of this step | Checks of the later steps | Final answer | Result $`u`$ | $`Q`$ | $`N`$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 19 − 3 = 16 | +1 | +1 | 23, correct: +1 | (1 + 1) / 2 = 1 | (1 + 1) / 2 = **1** | 2 |
| 19 − 3 = 15 | −1 | +1 | 22, wrong: −1 | (1 − 1) / 2 = 0 | (−1 + 0) / 2 = **−0.5** | 2 |

The selection prefers steps with a high $`Q`$, but also steps with a small $`N`$, because these have rarely been tried (the UCT rule). Here, the next round continues from *19 − 3 = 16*. This step is already in the tree, so it receives a smaller share of the new results ([formula](docs/method.md#search)). In a test with a simulated solver, this search gave 51.3 labelled steps per 100 written ones, compared with 44.5 for separate solutions.

### 2. Checks of each step

A step can contain a wrong calculation, or a correct calculation that does not fit the problem. Every step is therefore checked twice, as part (b) of the figure shows for three first steps of the example.

First, [SymPy](https://www.sympy.org), a Python library for algebra, tests the calculation. It refutes *19 − 3 = 15*, because the result is 16, but it has no objection to *19 + 3 = 22*. Then the *judge* looks at the problem, the steps so far and the result of SymPy. It decides whether the step is correct and gives a reason, for example that the 3 has to be subtracted and not added. If it accepts a step that SymPy has refuted, the step is not used.

### 3. Selection of the training data

The judge also makes mistakes, and these would become wrong labels. For the training problems, however, the correct answer is known. If a solution has the correct answer and all its steps were accepted, all steps are used as examples. If the answer is wrong and a mistake was found, the steps up to and including this mistake are used. The later ones build on it and are left out. In all other cases, the checks do not fit the answer, and nothing is used.

The second solution in the example has the wrong answer 22. If the judge has found the mistake in *19 − 3 = 15*, this step becomes an example of a wrong step. If it has accepted all steps, it has missed a mistake, and the solution is left out.

In the small run, the solver wrote 46,289 steps for 1,000 problems, and 10,834 of them received a label. Most of these were correct, so correct steps were removed at random until both kinds were equally frequent. This left 3,243 training examples.

### 4. Process reward model (PRM)

For a new problem, the correct answer is not known, and a large language model as the judge is slow. The reward model therefore learns to recognise wrong steps by itself. It is a language model that is fine-tuned on the training examples. For each step, it answers with a short reason and a verdict:

```
Problem:       Compute 19 - 3 + 7.
Steps so far:  (none)
Next step:     19 - 3 = 15

Answer:        Left: 19, -3, 7. 19 - 3 is 16, not 15.  \boxed{incorrect}
```

The first step that it calls incorrect counts as the first mistake. The full pipeline tests this on [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench), a collection of 3,400 solutions in which human annotators have marked the first wrong step.

### 5. Post-training with GRPO

The reward model finds mistakes, but the solver still makes them. The solver is therefore trained further with reinforcement learning. It writes eight solutions $`o_1, \dots, o_8`$ to a problem, and each gets a reward for its answer and for its progress before the first mistake:

```math
r_i = \underbrace{[\text{answer correct}]}_{\text{1 or 0}} + \underbrace{\frac{\text{steps done before the first mistake}}{\text{steps that the problem needs}}}_{\text{found by the reward model and a calculator}}
```

Part (e) of the figure shows four solutions to a problem that needs four steps. The third one does three of them before its first mistake and ends with a wrong answer, so its reward is 0 + 3/4 = 0.75. Whether this is good depends on the other solutions to the same problem. *Group Relative Policy Optimization* (GRPO), from the paper [DeepSeekMath](https://arxiv.org/abs/2402.03300), therefore compares each reward with the average $`\bar r`$ of the group, in units of the standard deviation:

```math
A_i = \frac{r_i - \bar r}{\mathrm{std}(r)}, \qquad \text{maximise} \;\; \sum_i A_i \, \log \pi_\theta(o_i \mid \text{problem})
```

The solver $`\pi_\theta`$ will write solutions with a positive $`A_i`$ more often and those with a negative one less often. In the figure, the average is 1.00, so the third solution becomes less likely.

PPO, the other common method, needs a second network, the *critic*, which predicts the expected reward. For a language model, this is another large model, and it is hard to train if the only reward comes at the end of a long text. GRPO uses the average of the group instead. If all eight answers are correct or all are wrong, however, a reward for the answer alone teaches nothing, while the progress can still differ. The training uses the [`GRPOTrainer`](https://huggingface.co/docs/trl/main/en/grpo_trainer) from TRL.

## Results

### Effect of each part

The figure and the table show the effect of each part. In the *guided tree search*, the solver stays the same, but it solves new problems in a tree search, in which the reward model and a calculator take the place of the checks in part 2. The search goes back whenever they find a mistake.

<p align="center"><img src="docs/assets/compare.png" width="100%" alt="One sum of 12 numbers, before and after each part, with the results on 300 new problems. (a) Fine-tuning: the reward model finds the first mistake of the solution only after it; 24 and 73 per cent of the first mistakes found. (b) Tree search: in one go, the solver gives a wrong answer, and with the search it finds the right one; 43 and 55 per cent solved. (c) Post-training: the solver makes a mistake before and none after it; 43 and 91 per cent solved."/></p>

| Measured on 300 new problems | Sums of 12 numbers | Sums of 20 numbers |
|---|:---:|:---:|
| **Fine-tuning**: first mistakes found by the reward model | 24 % → **73 %** | 26 % → **67 %** |
| **Guided tree search**: problems solved by the untrained solver | 43 % → **55 %** | 6 % → 5 % |
| **Post-training**: problems solved by the solver without a search | 43 % → **91 %** | 6 % → **65 %** |

<sub>Small run on one GPU. The figure shows one of twelve typical problems, and the others are on <a href="https://jerryplain.github.io/TreeTutor/#compare">the demo page</a>.</sub>

The guided tree search only helps if the reward model is reliable. With 12 numbers, 150 of the 172 solutions that it accepts are correct. With 20 numbers, only 2 of 53 are. If the solver starts from the beginning after every mistake, it does about equally well, so the tree itself adds little here. The post-training improves the solver itself, so it no longer needs a search.

### Comparison of rewards

To see what the reward for the progress contributes, we trained the solver several times on the same problems and changed only this part of the reward.

<p align="center"><img src="docs/assets/post_training.png" width="100%" alt="(a) First mistakes found by the reward model: 73 instead of 24 per cent for sums of 12 numbers, 67 instead of 26 for 20 numbers. By kind: 94 per cent of the solutions that stop too early, 68 per cent of the wrong numbers, 49 per cent of the wrong calculations. (b) Correct answers to sums of 20 numbers during 100 GRPO updates for each reward, starting at 6 per cent; the final values are in the table below. (c) Kinds of first mistakes for each reward. With the reward model alone, about half of the solutions end up with a wrong calculation as the first mistake; with a calculator in addition, 6 per cent."/></p>

| Reward for the answer and ... | Mistakes found by | 12 numbers | 20 numbers |
|---|---|:---:|:---:|
| *before the training* | | *43 %* | *6 %* |
| nothing else | | 90 % | 72 % |
| the **share** of correct steps | the reward model | 86 % | 21 % |
| | an exact check | 90 % | 67 % |
| the **progress** | the reward model and a calculator | 91 % | 65 % |
| | an exact check | 91 % | 73 % |

<sub>Correct answers to 300 new problems after 100 updates, averaged over three training runs (five for "nothing else" and for the progress with 20 numbers). The exact check is a program that finds every mistake.</sub>

For these sums, a reward for the answer alone is about as good as one for the answer and the progress. A wrong calculation hardly ever leads to the correct sum, so a correct answer already shows that the steps are correct.

Other rewards for the steps can even do harm. If the *share* of correct steps is rewarded, short solutions have an advantage, and after 20 updates 82 % of the solutions stop too early. If the *number* of correct steps is rewarded, the solver adds useless lines such as `74 = 74`. The mistakes also have to be found reliably. The reward model alone finds only 49 % of the wrong calculations. Without a calculator, the solver therefore reaches 45 % on the longer sums, compared with 65 % with one.

### Yes/no questions

In a yes/no question, a wrong solution can have the correct answer by luck. We therefore ran the whole pipeline again with sums of 12 numbers in the form *Is 19 − 3 + 7 larger than 25?* Here, a guess is correct half of the time. The solver was trained three times with each of two rewards.

<p align="center"><img src="docs/assets/luck.png" width="100%" alt="(a) Share of solutions with all calculations correct during 100 GRPO updates, starting at 36 per cent. With a reward for the answer only it falls to 0, with a reward for answer and progress it rises to 85. (b) Correct answers, starting at 47 per cent. With a reward for the answer only they stay near 50; with a reward for answer and progress, one of three runs rises to 79. (c) One question. With a reward for the answer only, the fourth line of the solution is wrong, and its answer is correct by luck. With a reward for answer and progress, all twelve lines are correct."/></p>

| Share of 300 new questions, in % | Before | Reward for the answer only | Reward for answer and progress |
|---|:---:|:---:|:---:|
| correct answer and every line correct | 15.7 | 0.0, 0.0, 0.0 | 42.3, 67.0, 0.3 |
| all calculations correct | 36 | 0.0, 0.0, 0.0 | 84.3, 86.3, 85.3 |
| correct answer | 46.7 | 50.7, 48.0, 48.7 | 50.3, 79.0, 48.0 |

<sub>The three numbers under each reward are the three training runs. The first row was chosen as the measure before the runs, and the second one was added afterwards.</sub>

If only the answer is rewarded, a guess earns as much as a calculation and is shorter to write. After 60 updates, none of the 300 solutions has all its calculations correct, in any of the three runs. If the progress is rewarded as well, about 85 % of the solutions contain only correct calculations.

The answers, however, improve in only one of these runs. They depend on the last line, which compares the sum with the other number and gets no reward of its own. In the first run, the solver still guesses there, and in the third, it almost always writes the same kind of sentence, for example "79 is not larger than 81, so the answer is yes".

### Published results of GroundedPRM

The numbers in this section are **from the paper and were not measured with this repository**. They show how useful labels from a tree search can be at full scale.

<p align="center"><img src="docs/assets/reported.png" width="100%" alt="(a) Average F1 on ProcessBench against the number of training samples. Labels from tree search (GroundedPRM): 35.0, 36.4, 38.0 and 39.7 at 10, 20, 30 and 40 thousand samples. Human annotation (PRM800K): 25.9, 32.7, 35.2 and 39.0. (b) Labels based on steps and answer together 39.7, on steps only 35.0, on the answer only 1.7."/></p>

<sub>(a) The same model, trained on labels from the tree search or from human annotators (PRM800K). (b) Labels from the tree search, based on the steps, the answer or both. Before the fine-tuning, this model has an average F1 of 32.6 (<a href="https://arxiv.org/abs/2412.06559">ProcessBench</a>, table 3).</sub>

## Limitations

- Our results come from sums and a model with half a billion parameters. Whether TreeTutor reaches the scores of the paper on ProcessBench has not been tested, because this needs more GPU time.
- The training problems need a known answer, so proofs and open questions are excluded. The comparison with the answer also finds only some of the errors of the judge.
- The progress is easy to measure for sums. For competition problems it would have to be estimated, for example by how much a step raises the chance of a correct answer ([Rewarding Progress](https://arxiv.org/abs/2410.08146)).
- For yes/no questions, a reward that counts the final comparison as a step has not been tested.
- Only one round of the pipeline has been run. The improved solver makes other mistakes and could write new trees for the next reward model.

## Getting started

Parts 1 to 3 can be tried without a GPU. A small program then takes the place of the language models, and the run takes a few seconds:

```bash
git clone https://github.com/JerryPlain/TreeTutor.git && cd TreeTutor
pip install -e ".[dev]"

treetutor demo                                  # 20 toy problems: trees and training data in runs/demo
treetutor show runs/demo/trees/sums_0.json      # one tree, step by step
pytest -q
```

<details>
<summary><b>Small run on one GPU</b> (the results on sums)</summary>
<br>

It needs Python 3.11 or newer and [vLLM](https://docs.vllm.ai), best in a separate environment. The times are for one NVIDIA A40.

```bash
pip install -e ".[small,rl]"

# 1. The solver writes 1,000 search trees, and the reward model is trained on them (20 minutes)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --gpu-memory-utilization 0.4 --generation-config vllm
python scripts/small_solver.py --solver http://localhost:8000/v1 --numbers 12 --out runs/sums12/prm

# 2. The solver is trained with the reward model (15 to 45 minutes). Stop the first server before: the memory is needed
vllm serve runs/sums12/prm/model --served-model-name prm --port 8001 --gpu-memory-utilization 0.17 --generation-config vllm
python scripts/small_grpo.py --prm http://localhost:8001/v1 --numbers 12 \
  --reward both --out-of problem --calculate --seed 0 --out runs/sums12/work_both_0

# 3. Guided tree search with the untrained solver (about 10 minutes). Both servers have to run
python scripts/small_search.py --solver http://localhost:8000/v1 --prm http://localhost:8001/v1 \
  --first runs/sums12/work_both_0/solutions_0000.jsonl --out runs/sums12/search
```

| Option of step 2 | What it changes |
|---|---|
| `--reward answer` | only the answer is rewarded; no reward model is needed |
| `--reward exact` | an exact check takes the place of the reward model |
| `--out-of own` | the share of correct steps is rewarded instead of the progress |
| `--calculate` | a calculator helps the reward model, so that a step with a wrong calculation always counts as wrong |
| `--question larger` | the same sums as yes/no questions; needs a reward model from step 1 with the same option |

Without `--generation-config vllm`, the server uses the settings that come with the model, including a penalty for repeated words, which does harm to sums. The small run was made with Python 3.12, vLLM 0.36 and TRL 1.20.

</details>

<details>
<summary><b>Full pipeline</b> for competition problems, with a model of 7 billion parameters</summary>
<br>

```bash
# 1. Serve two models; any server with the OpenAI chat API works
bash scripts/serve_model.sh Qwen/Qwen2.5-7B-Instruct 8007                    # the solver
bash scripts/serve_model.sh deepseek-ai/DeepSeek-R1-Distill-Qwen-32B 8003 2  # the judge model, on 2 GPUs

# 2. Run the tree search and turn the trees into training data (without --limit: all 7,500 problems of the MATH training set)
treetutor generate --config configs/generate.yaml --out runs/math --limit 100
treetutor build runs/math --out data

# 3. Fine-tune with LLaMA-Factory; build has already registered the data
llamafactory-cli train configs/train.yaml
llamafactory-cli export configs/merge.yaml

# 4. Test on ProcessBench
bash scripts/serve_model.sh checkpoints/treetutor-7b 8010
treetutor evaluate --url http://localhost:8010/v1 --model checkpoints/treetutor-7b --out runs/processbench
```

If `generate` is stopped, it continues later where it was. With `--part 1/4` to `--part 4/4`, four jobs share the problems. `build` leaves out every problem that also appears in the MATH test set or in ProcessBench. `treetutor prm800k --out data --limit 40000` writes the baseline with human labels in the same format. In the test, an answer without a verdict counts as wrong and is also reported separately.

</details>

## Repository structure

```
src/treetutor/   tree search, checks, selection of the training data, ProcessBench, and the prompts
configs/         settings of the full pipeline for the search, the training and the merging
scripts/         small_solver.py, small_grpo.py and small_search.py for the small run;
                 scripts for the figures, the demo data and the model server
docs/            method in detail, all results, and the demo page
tests/
```

## Citation

If you use TreeTutor, please cite this repository ([`CITATION.cff`](CITATION.cff)) and the paper whose method it follows:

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

TreeTutor follows the method of [GroundedPRM](https://arxiv.org/abs/2510.14942) ([official code](https://github.com/YaoZ720/GroundedPRMCode)) and contains none of its code or data. The data comes from [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math), [PRM800K](https://github.com/openai/prm800k) and [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench). The implementation uses [SymPy](https://www.sympy.org), [vLLM](https://github.com/vllm-project/vllm), [TRL](https://github.com/huggingface/trl), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and [Qwen2.5](https://github.com/QwenLM/Qwen2.5). The code is under the [MIT License](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the licences of everything else.
