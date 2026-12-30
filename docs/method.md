# The method in detail

## Search

A node of the tree is one reasoning step, and the path from the root to it is a partial solution. A node $s$ keeps a number of visits $N(s)$ and a value
$Q(s)$ between -1 and 1. One round of [`search.py`](../src/treetutor/search.py) has four moves.

**Select.** Start at the root. While the current node has been expanded, go to the child with the highest score:

```math
\mathrm{score}(a) = Q(a) + c \sqrt{\frac{\ln (N(s) + 1)}{N(a) + 1}}
```

The first part prefers steps that went well. The second part grows for steps that were seldom tried, so that nothing is given up after a single
failure. The default is $c = 1.414$. Branches in which every solution is finished are skipped.

**Expand and check.** Sample $K = 3$ next steps and give each a verdict $v \in \lbrace -1, 1 \rbrace$, or 0 if the judge did not answer. A step that is already
there is not added twice.

**Simulate.** From every new step, write one step after the other until there is an answer. How many steps that takes is up to the model; there is only an
upper limit of 12. All of these steps are checked as well, and they stay in the tree, so later rounds can branch off from them.

**Backpropagate.** Whether a path was good shows only at its end, so the result is written back to the steps that led there. Let a new path have the verdicts $v_1, \dots, v_n$ and the outcome $F = 1$ for a right answer, $F = -1$ for a wrong one. Step $i$ receives

```math
u_i = \frac{\frac{1}{n-i} \sum_{j > i} v_j + \beta F}{1 + \beta} \quad (i < n), \qquad u_n = F
```

with $\beta = 1$: the average of the verdicts that follow and of the answer. $Q(s)$ is the mean of everything a node has received, beginning with its own verdict. The steps above the
new path receive $\gamma^k \cdot (v_1 + u_1) / 2$ at a distance of $k$ steps, with $\gamma = 0.9$.

The search ends after 8 rounds, or as soon as it has three solutions with a right answer and three with a wrong one.

$Q$ says where to search next, and nothing else. It never decides whether a step is right. That is what the checks are for, and the labels come from them.

### Is a tree worth it?

Why not simply write more solutions? Because each of them starts from zero. The search returns to steps that went well, and so it reuses what it already knows to be right. With the
toy solver, 200 problems, and the same number of written steps for everyone:

| per 100 written steps | steps with a label | different mistakes | mistakes next to a right step from the same start |
|---|:---:|:---:|:---:|
| **tree search (UCT)** | **51.3** | **9.2** | **3.2** |
| tree search, breadth first | 38.4 | 7.0 | 2.5 |
| tree search, random step | 31.7 | 5.9 | 3.0 |
| independent solutions | 44.5 | 8.5 | 2.4 |

A tree alone is not enough: grown breadth first or at random, it labels fewer steps than independent solutions do. What pays is the choice of where to look next.
`python scripts/compare_search.py` prints this table in about ten seconds. It shows how the search spends its steps, not what a language model gains.

## Checks

1. The policy model restates the calculations of a step as at most four claims in SymPy syntax. It is told to copy the numbers as they are, also when
   they look wrong.
2. [`claims.py`](../src/treetutor/claims.py) parses each claim and lets only a fixed list of functions and operators through; the text is never
   passed to Python's `eval`. [`sandbox.py`](../src/treetutor/sandbox.py) tests it in a helper process that is stopped after a time limit.
3. The judge model reads the problem, the earlier steps, the step and SymPy's report, and answers with a reason and a verdict.

The final answer is compared with the reference by [Math-Verify](https://github.com/huggingface/Math-Verify).

## Labels

| final answer | verdicts of the steps | what is used |
|---|---|---|
| right | all correct | every step, as correct |
| wrong | at least one incorrect | the steps up to the first mistake; that one as incorrect |
| wrong | all correct | nothing: a mistake was overlooked |
| right | at least one incorrect | nothing: probably a false alarm |
| any | a step before the cut has no verdict | nothing |

A step that was judged correct although SymPy refuted one of its claims is left out on its own. A step that several solutions share gives one sample.
At the end, correct and incorrect samples are balanced, and the validation part is split off by problem, so that no problem is on both sides.

## Solving new problems with the reward model as the guide

While the training data is written, the right answers are known. [`small_search.py`](../scripts/small_search.py) uses the same search where nobody knows them: the reward model and a calculator take the
place of the checks, and a step counts as right if both of them accept it.

1. The search begins with the solution that the solver writes in one go. It is read step by step, up to the first step that is called wrong.
2. Each round goes down the tree to the most promising place, as above, and the solver writes $K = 3$ next steps there. From those that are accepted it writes on until a step is
   called wrong or there is an answer.
3. There is no right answer to compare with, so what comes back from a path is how far it got before the first step that was called wrong. A place from which no way on is found is a dead end,
   and the search goes back further.
4. It stops at the first whole solution in which every step is accepted, or when 10 steps have been written for each number of the problem. If there is none until then, the first solution stays the answer.

$K = 3$ and $c = 0.5$ were chosen on 200 other problems. The control is to start again from scratch whenever a step is called wrong, with the same guide and as many steps:

| | 12 numbers | 20 numbers |
|---|:---:|:---:|
| solved in one go | 43.3 % | 5.7 % |
| solved with the **tree search** | 54.7 % | 4.7 % |
| solved when starting again **from scratch** | 57.0 % | 5.3 % |
| accepted solutions in the tree search | 172, of which 150 are right | 53, of which 2 are right |
| accepted solutions from scratch | 170, of which 157 are right | 21, none of them right |
| steps written per problem, tree search and from scratch | 66 and 67 | 186 and 195 |

With 12 numbers the reward model can be trusted: about nine of ten solutions that it accepts are right. The gain comes from the reward model and not from the tree, because going back to
a right step is no better than starting again.

With 20 numbers neither way helps. A search looks for a solution that is accepted, not for one that is right, so it finds what the judge overlooks: 35 of the 53 accepted solutions contain no sum at all,
only words, and an answer that comes from nowhere.

## Post-training the solver

[`small_grpo.py`](../scripts/small_grpo.py) trains the solver $\pi_\theta$ with the [`GRPOTrainer`](https://huggingface.co/docs/trl/main/en/grpo_trainer) of TRL. It writes
$G = 8$ solutions $o_1, \dots, o_G$ to a problem, and each gets the reward

```math
r_i = [\text{answer right}] + p_i, \qquad 0 \le p_i \le 1
```

or 0 if no mistake is found although the answer is wrong, because then one was missed. For $p_i$, the reward model goes through the $n_i$ steps of the solution and calls the first $k_i$ of them
right; without a mistake, $k_i = n_i$. There are three ways to count these steps:

| `--out-of` | $p_i$ | what the solver learns from it |
|---|---|---|
| `own` | $k_i / n_i$, the share of right steps | to stop early: a short solution has few mistakes |
| `longest` | $k_i / \max_j n_j$, their number, compared with the longest solution of the group | to fill the page: `74 = 74` is a right step as well |
| `problem` | the additions in the first $k_i$ steps, out of those that the problem needs (19 for 20 numbers) | to get on |

A calculator can help the reward model (`--calculate`): the first mistake is then the first step that the reward model calls wrong or that is calculated wrong. The other rewards of the
comparison are only the first term (`answer`), only the second (`steps`), and both with an exact check in place of the reward model (`exact`). A solution without a verdict is left out.

Each solution is compared with its group, and the update raises the probability of its tokens $t$ or lowers it:

```math
A_i = \frac{r_i - \bar r}{\mathrm{std}(r) + 10^{-4}}, \qquad
L = -\frac{1}{T} \sum_{i,t} \min\!\big(\rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1 - \varepsilon, 1 + \varepsilon)\, A_i\big), \qquad
\rho_{i,t} = \frac{\pi_\theta(o_{i,t})}{\pi_{\text{old}}(o_{i,t})}
```

with $\varepsilon = 0.2$ and $T$ the number of all tokens in the batch. Every batch is used once, so $\rho = 1$ at the time of the update, and there is no penalty for the distance to the
first model.

Four solutions to a problem that needs four steps, as a worked example and not a measurement:

| four solutions | answer | reward | minus the average (1.00) | $A_i$ | from now on |
|---|:---:|:---:|:---:|:---:|---|
| every step is right | right | 1 + 4/4 = 2.00 | +1.00 | +1.19 | much more often |
| a mistake in step 2, and a lucky answer | right | 1 + 1/4 = 1.25 | +0.25 | +0.30 | more often |
| a mistake only in step 4 | wrong | 0 + 3/4 = 0.75 | −0.25 | −0.30 | less often |
| wrong from the first step | wrong | 0 + 0/4 = 0.00 | −1.00 | −1.19 | much less often |

In the small run:

| | |
|---|---|
| solver and reward model | Qwen2.5-0.5B-Instruct; the reward model with a merged LoRA, the solver with all its weights |
| one update | 16 problems, 8 solutions to each, sampled at temperature 1 |
| training | 100 updates, learning rate $2 \cdot 10^{-6}$ after 10 updates of warm-up |
| test | greedy answers to 300 other problems, every 20 updates |
| seeds | 0, 1 and 2; for 20 numbers also 3 and 4 with points for the answer only and for progress (reward model and calculator, or exact check); each has its own 1,600 training problems, and all rewards see the same ones |

In the training, an answer earns its point only in the `\boxed{}` that the prompt asks for. In the tests, the last answer that is stated counts, with or without the box. That makes a difference only
before the training: the first solver gets 43 % of the sums of 12 numbers right, and 36 % right and in a box.

In a sum, a program can say what is wrong. The first mistake is one of three kinds: a *wrong calculation* (`49 - 14 = 36`), a *wrong number* (one that is not in the
problem, has the wrong sign or was used before), or the solution *stops too early* (it states an answer although there are numbers left, or never states one).

### Questions that can be answered by luck

`--question larger` asks about the same sums in another way: *Is 19 - 3 + 7 larger than 25?* The number is 1 to 5 away from the sum, above or below it with the same chance, so a guess is right every other time.
A solution ends with a comparison: `23 is not larger than 25, so the answer is \boxed{no}.` The exact check tests it like every other step, and the calculator knows `larger than` as well.

Everything before the solver was made anew for these questions: 1,000 searched trees with 38,328 steps, 6,892 safe labels, and a reward model that finds 72 % of the first mistakes (33 % before its fine-tuning). Of the
1,276 searched solutions with the right answer, only 143 passed the judge in every step.

The plan was fixed before the runs: points for the answer only against points for answer and progress (reward model and calculator), three trainings each with the settings below. The measure is the
share of 300 test questions with the right answer *and* every line right. If the second reward had not been better, the exact check would have shown whether the reward model or the idea is to blame. It was better: 42, 67 and 0.3 %
against 0, 0 and 0 %.

The 0.3 % deserve a second look, and so there is another measure, which was added afterwards: all calculations right, whatever the last line says. It is what the points for progress count, and it is 84, 86 and 85 %. In the third training
only the comparison went wrong: the solver writes the same words under every calculation. A comparison earns a point only through the answer. When all eight solutions of a group say *yes*, there is nothing left to compare.

### What others have found

Points for steps are known to be tricky. [PURE](https://arxiv.org/abs/2504.15275) reports that training breaks down when step rewards are simply added up, and that it lasts longer
when the worst step counts. [PAPO](https://arxiv.org/abs/2603.26535) saw solutions grow longer and longer while fewer were right. [Save the Good Prefix](https://arxiv.org/abs/2601.18984) holds back the
penalty until the first mistake, so that the right steps before it are not blamed. [Rewarding Progress](https://arxiv.org/abs/2410.08146) trains reward models on the chance of a right answer that a step
adds, which does not need to know how many steps a problem takes.

## Problems that must not be used

[`problems.py`](../src/treetutor/problems.py) compares normalised problem texts. Everything that appears in the MATH test set or in ProcessBench is kept
out of the training data. This matters most for the human-labelled baseline: PRM800K contains problems of the MATH test set, and 27,788 of its 97,782
solutions are left out for this reason.

## What differs from GroundedPRM

| | GroundedPRM, as described in the paper | TreeTutor | why |
|---|---|---|---|
| calculator | Wolfram Alpha | SymPy | free, offline, the same answer every time |
| solved to the end | one trajectory from the new node | one from every new step | a verdict becomes a label only with an answer to confirm it; otherwise a wrong step next to a right one is lost |
| steps written on the way | verified, used for the reward | also stay in the tree | they are already paid for |
| verdict of the last step | not part of the reward | checked like the others | it can be wrong as well |
| label of a step | sign of the combined reward | the step's own verdict, if verdicts and answer agree | a right step is not blamed for a later mistake |
| training sample | the whole trace, with labels and explanations | one step, with a reason and a verdict | the reward model can judge a step as soon as it is written |

One idea did not survive testing. After three right solutions, an early version turned the score around and looked for mistakes. In the toy comparison
that cost between a fifth and almost half of the labels, and of the mistakes too: it kept digging below a mistake, where nothing can be used.
