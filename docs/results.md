# Results of the small runs

This page lists every run behind the [results in the README](../README.md#results). The problems are sums of 12 or 20 numbers, and the solver and the reward model are both Qwen2.5-0.5B-Instruct.
The commands are in the README under [Getting started](../README.md#getting-started), and the rewards are defined in [method.md](method.md#post-training-the-solver).
Correct answers are given in per cent of 300 new problems.

## Training data and reward model

| | 12 numbers | 20 numbers |
|---|:---:|:---:|
| problems searched | 1,000 | 1,000 |
| steps written | 46,289 | 85,579 |
| steps with a label | 10,834 | 9,027 |
| training examples, half of them mistakes | 3,243 | 2,942 |
| first mistakes found, before → after the fine-tuning | 24.4 % → 73.2 % (of 246) | 25.9 % → 66.9 % (of 293) |
| correct solutions accepted, before → after the fine-tuning | 0 % → 75.9 % (of 54) | 0 of 7 → 1 of 7 |

## Guided tree search

The solver has not been trained here. For comparison, it also starts from the beginning whenever the reward model or the calculator finds a mistake, and writes as many steps as in the tree search.

| | 12 numbers | 20 numbers |
|---|:---:|:---:|
| correct answers in one go | 43.3 | 5.7 |
| correct answers with the guided tree search | 54.7 | 4.7 |
| correct answers when starting from the beginning | 57.0 | 5.3 |
| solutions accepted in the guided tree search | 172, of which 150 are correct | 53, of which 2 are correct |
| solutions accepted when starting from the beginning | 170, of which 157 are correct | 21, none of them correct |

With 20 numbers, 35 of the 53 accepted solutions contain no sum at all, only words in which the reward model finds no mistake.

## Rewards for the solver

Correct answers after the training. Each number is one training run with its own random seed.

| Reward for | Mistakes found by | 12 numbers | 20 numbers |
|---|---|:---:|:---:|
| *before the training* | | *43.3* | *5.7* |
| the answer only | | 90.7, 89.7, 90.0 | 74.7, 73.7, 69.0, 70.3, 72.7 |
| the answer and the share of correct steps | the reward model | 84.0, 87.7, 87.3 | 15.7, 5.7, 40.7 |
| | an exact check | 86.7, 91.0, 91.7 | 67.0, 66.3, 68.7 |
| the answer and the number of correct steps | the reward model | | 0.0, 48.0, 65.7 |
| | an exact check | | 2.7, 33.3, 48.7 |
| the answer and the progress | the reward model | | 39.7, 35.7, 59.3 |
| | the reward model and a calculator | 92.3, 90.7, 90.7 | 52.7, 66.0, 74.3, 73.7, 59.7 |
| | an exact check | 87.3, 94.0, 90.7 | 80.0, 75.3, 75.0, 71.3, 65.0 |
| the share of correct steps, without the answer | the reward model | 0, 0, 0 | 0, 0, 0 |

One training run has 100 updates with 16 problems per update and 8 solutions per problem, at a learning rate of 2 · 10⁻⁶. In the last row, where the answer is not rewarded, the solver writes a single line, `19 - 3 = 16`, and stops.

An answer counts as correct with or without the `\boxed{}` that the prompt asks for. During the training, however, only a boxed answer is rewarded.

## Yes/no questions

The questions have the form *Is 19 − 3 + 7 larger than 25?*, but with 12 numbers, and the second number is at most five away from the sum. The solver was trained three times with each reward.
[method.md](method.md#questions-that-can-be-answered-by-luck) describes the plan of this experiment, which was fixed before the runs.

| Per cent of 300 new questions | Before the training | Reward for the answer only | Reward for the answer and the progress (reward model and calculator) |
|---|:---:|:---:|:---:|
| correct answer and every line correct (chosen as the measure before the runs) | 15.7 | 0.0, 0.0, 0.0 | 42.3, 67.0, 0.3 |
| all calculations correct, whatever the last line says | 36 | 0.0, 0.0, 0.0 | 84.3, 86.3, 85.3 |
| correct answer | 46.7 | 50.7, 48.0, 48.7 | 50.3, 79.0, 48.0 |
| lines written per question (a number, not per cent) | 10.5 | 7.9, 4.1, 5.4 | 12.1, 12.2, 12.2 |

A complete solution has 12 lines, 11 additions and the comparison.

The tree search wrote 38,328 steps for 1,000 of these questions. It found 1,276 solutions with a correct answer, and 1,133 of them were found to contain a wrong step. A correct answer therefore says very little about the steps here, and these solutions were not used as training data.
The reward model finds 72 % of the first mistakes after its fine-tuning, compared with 33 % before.
