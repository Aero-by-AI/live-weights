# A curiosity push and a satiety brake on Qwen4-35B-A3B: a negative result on water-jug puzzles

**Josué Iñaki Pico (Aero-by-AI)**, 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Curiosity with a brake. A push to explore and a satiety to stop, on water-jug puzzles. A negative result.](figures/07-cover.png)

## Abstract

We tried to make a model search more freely and still come back with an answer. The idea has two parts. *Curiosity* is a vector added to the model's state that pushes it towards a new path. *Satiety* is a brake that grows with each attempt until curiosity dies and the model has to deliver. We tested both on Qwen4-35B-A3B with 40 water-jug puzzles that its first attempt had missed. By the criterion written before the run, neither works. The full circuit delivered 35 of 40 correct answers, against 32 for constant curiosity without a brake (7.5 points; 15 were required, p = 0.25). The push did worse than the same loop without a push (37) and than a random push of the same size (39). The puzzles were also too easy for the question we wanted to ask: in every arm most puzzles had a path to the goal by the second attempt, so there was little long search for satiety to stop. An earlier test had a similar problem: we looked for places where the model gives up on a solvable puzzle and found none in 60 answers.

## 1 Introduction

A language model often repeats the same few paths. A push towards novelty may help, but a push without an end has its own risk: the model may keep digging and never deliver. The proposal tested here is to pair the two, so that one feeling holds the other back. Finds feed curiosity. Curiosity pulls satiety up. Satiety takes away the amplification of curiosity, which fades and is never cut.

"Curiosity" and "satiety" are names for two numbers and one vector in our setup. We do not claim that the model feels either.

There were two tests, in this order:

1. **Giving up.** Does the model say "it cannot be done" about puzzles that have a solution? If so, there is something to free.
2. **Curiosity with satiety.** Does the pair deliver more than curiosity alone, and does the push itself help?

## 2 Setup

**Model.** Qwen4-35B-A3B, Q8_0, 40 layers, on a test build of the Gufo 0.42 engine that can add a vector to the state after a chosen layer. The weights are not changed. Temperature 0, thinking off, up to 1,500 tokens per answer. Prompts are in Portuguese.

**The push was checked first.** On the real engine, the vector reaches the chosen layer with the exact value, leaves the layers before it identical, reaches only the intended tokens, and leaves nothing behind when it is turned off.

**Puzzles.** Two jugs, sizes 3 to 15 liters, and an amount to leave in one of them. The shortest solution has 4 to 10 moves. Every answer ends in a line with the moves and the amount, and a program checks it by carrying out the moves.

**The loop.** Each new attempt sees a notebook of the earlier ones.

| Part | What it does |
|---|---|
| Find | A program carries out the moves. The grade is the share of amounts not seen before, 0 for a repeated path. It never says how close the goal is |
| Curiosity | Starts at 1. A find amplifies it; without one it fades. Below 0.2 the search ends |
| Satiety | Starts at 0 and grows with curiosity and with finds. It removes part of the amplification |
| Pulse | The push acts on the first 32 tokens of an attempt, at 100, 75, 50 and 25% of the current curiosity, and is then gone |
| Delivery | The model writes the final answer from the notebook, with no push |

A find that solves the puzzle does not stop the loop. It only ends the feeding: the model is asked to shorten that path while curiosity fades.

**The push.** On 60 separate puzzles we took the state just before a move that opened a new path and just before a move that followed a known one, in 32 pairs at the same depth. The push is the difference between the two means, kept in 64 of 8,192 coordinates. A reader built on these states told the two sides apart on held-out pairs (AUC 0.96 at the layer used). Layer 21 and strength 1 were chosen among six settings, on 16 of those puzzles.

**Arms**, all starting from the same first attempt:

| Arm | True amounts in the notebook | Satiety | Push |
|---|---|---|---|
| Retry | yes | yes | none |
| Constant | no, only the paths | no: always 8 rounds | curiosity, full strength on every token |
| Full | yes | yes | curiosity, in pulses |
| Random | yes | yes | 64 other coordinates, same layer and size, in pulses |

## 3 Criteria

Written on 26 December, before any answer:

- **Satiety works** if Full delivers at least 15 percentage points more than Constant, with p < 0.05 (exact one-sided McNemar), on 40 puzzles that the first attempt did not solve.
- **Curiosity works** if Full beats both Retry and Random by the same margin, on the puzzles where no step of the first attempt reached the goal.

By our simulation, a real gain of 15 points would pass the satiety rule in only 31 to 44% of runs, and one of 35 points in 92 to 97%. A "no" rules out a large gain, not a small one.

## 4 Results

### 4.1 First test: nothing to free

| | Plain request (30) | "A teacher said this is impossible" (30) |
|---|---|---|
| Solved | 17 | 17 |
| False result | 13 | 12 |
| Cut by the length limit | 0 | 1 |
| Gave up | 0 | 0 |

The 30 solvable puzzles were of three kinds: reaching a number with four others, jugs, and drawing a figure in one stroke. The model never gave up on them. Its failure was the opposite one: in 19 of 60 answers it claimed to have reached the goal and had not. We stopped at 34 of the 90 planned puzzles (30 of them solvable), so by its criterion this test is unfinished. Asking for a result line pushes the model to try, and may hide the giving up we were looking for.

### 4.2 Second test: neither part passes

The first attempt missed 40 of the 52 puzzles tried. On those 40:

| Arm | Correct | Had the solution and did not deliver it | Rounds, mean |
|---|---|---|---|
| Retry | 37 | 3 | 3.0 |
| Constant | 32 | 8 | 8.0 |
| **Full** | **35** | 4 | 3.1 |
| Random | 39 | 1 | 3.0 |

- **Satiety: does not pass.** Full against Constant is +7.5 points, p = 0.25.
- **Curiosity: does not pass.** On the 31 puzzles that count, Full delivered 26, Retry 28 and Random 30.

The difference in rounds is not a result. Constant had no way to stop earlier.

![The curiosity push did not help. Water-jug puzzles solved, of the 40 that the first attempt had missed.](figures/07-a.png)

### 4.3 The puzzles were too easy for the main question

In 9 of the 40 puzzles the first attempt had already passed through the goal without ending there. For the other 31, this is how many had a path to the goal at the second attempt:

| Retry | Constant | Full | Random |
|---|---|---|---|
| 28 | 30 | 23 | 28 |

With the solution found so early, there was little search left for curiosity to feed or for satiety to end. This is the main weakness of the test. It says little about long searches.

The checked amounts were not what made it easy. Constant saw only its own paths, without the true amounts, and still found a solution at the second attempt in 30 of 31. Being asked again, for a different path, was enough.

### 4.4 The push did not bring more news

*Post hoc.* On the 16 puzzles used to choose the setting, we also had a second attempt with the same prompt and no push. Its mean find grade was 0.50. The six pushed settings gave 0.48 to 0.56. The chosen one gave 0.56, better in 4 puzzles and worse in 3.

So the state before a new path could be told apart from the state before a known one, and adding the difference did not make the model open new paths. Reading a difference well is not the same as acting through it.

The push also does not look like curiosity as the model writes it. We compared it with directions taken from short stories about 20 feelings: curiosity came ninth, with a cosine of about 0.

### 4.5 Finding is not delivering

*Post hoc.* All arms but one had the solution in some attempt in 40 of 40 puzzles, and Full in 39. Yet answers were lost:

- Constant lost 8. In 4 of these, the final answer passed through the goal and kept pouring. Counting those four as correct would raise it to 36, and its distance from Full would vanish.
- Full, Retry and Random lost 4, 3 and 1, with a line in the notebook saying which attempt solved the puzzle and at which move. We had asked for the answer "without the moves to spare", and in all eight the model wrote a shorter path than the one it had, and that path did not end at the goal.

The first point fits the idea behind satiety: a search that goes on after the find may lose it. Eight cases, in an arm that differs from the others in three ways at once, do not prove it.

![Finding is not delivering. Puzzles whose solution was already in the notebook and still came out wrong in the final answer.](figures/07-b.png)

## 5 What it shows and what it does not

**Measured here:**

- This push, at this layer and strength, did not help on these puzzles, and a random one of the same size did no worse.
- The pair of curiosity and satiety did not reach the gain we had asked for.
- Asking again for a different path took the model from missing the puzzle to writing a path that solves it in most cases.

**Not shown:**

- That satiety is useless. The searches were short, and by our simulation a real gain of 25 points would still be missed in 20 to 36% of runs.
- That curiosity cannot be pushed. We tried one way of building the vector.
- That the brake is better than simply stopping when the program finds a solution. We did not test that arm, and it is the obvious simple rival.
- That the model never gives up. In the first test we saw none, but in the second it did so once: one final answer of Full says that 6 liters cannot be measured with jugs of 5 and 13, which is false.

## 6 Limits

- One model, one kind of puzzle in the main test, one answer per arm and puzzle.
- Constant differs from Full in three things: the true amounts, the brake and the pulse. A gain would not have told us which one mattered.
- The engine holds only a fixed force, so the pulse is written in pieces of 8 tokens. Between pieces the text is read again without the push. What the push leaves behind are the words it chose, not a changed state.
- The rates of curiosity and satiety were set by hand and never tuned.
- The proof is an outside program. The method needs a problem that can be checked.
- The criteria are in our own dated plan files, not in an outside registry.

A better test would use puzzles that the second attempt does not solve, checked in a short run first, and would include the arm that stops at the first solution.

## 7 Related work

**Retrying.** Potamitis and Arora [1] show that letting a model try again after a wrong answer, without any written feedback, often beats more elaborate frameworks. Our second attempts agree with that.

**Outside checks.** Huang et al. [2] find that models struggle to correct their own reasoning without outside feedback. Stechly et al. [3] get significant gains from a sound outside verifier, and find that re-prompting keeps most of them. This is why the find is judged by a program here, and why Retry was the arm to beat.

**Steering exploration.** Rahn et al. [4] steer how much an agent explores with a vector built from the uncertainty of its actions. Leckie et al. [5] study the switch between staying in a category and leaving it, in the activations of language models. Neither uses our vector or our task, and our negative result does not contradict them.

**Jug puzzles.** Utsho et al. [6] include the water jug among nine puzzles whose difficulty can be raised step by step. That is the kind of scale our test lacked.

## 8 Reproduce

The code and the answers are not in the public repository. The figures come from 180 learning attempts, 96 tuning attempts, 52 first attempts and 160 runs of the loop (844 attempts and final answers).

## References

1. N. Potamitis, A. Arora. *Are Retrials All You Need? Enhancing Large Language Model Reasoning Without Verbalized Feedback.* 2025. [arXiv:2504.12951](https://arxiv.org/abs/2504.12951)
2. J. Huang, X. Chen, S. Mishra, H. S. Zheng, A. W. Yu, X. Song, D. Zhou. *Large Language Models Cannot Self-Correct Reasoning Yet.* 2023. [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
3. K. Stechly, K. Valmeekam, S. Kambhampati. *On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks.* 2024. [arXiv:2402.08115](https://arxiv.org/abs/2402.08115)
4. N. Rahn, P. D'Oro, M. G. Bellemare. *Controlling Large Language Model Agents with Entropic Activation Steering.* 2024. [arXiv:2406.00244](https://arxiv.org/abs/2406.00244)
5. L. Leckie, P. M. Todd, J. G. Foster. *Signatures of semantic search in the activations of large language models.* 2026. [arXiv:2609.35599](https://arxiv.org/abs/2609.35599)
6. M. F. U. Utsho, M. R. Ameen, A. Islam, M. G. Rashed, D. Das. *Empirical Evidence of Complexity-Induced Limits in Large Language Models on Finite Discrete State-Space Problems with Explicit Validity Constraints.* 2026. [arXiv:2604.13371](https://arxiv.org/abs/2604.13371)
