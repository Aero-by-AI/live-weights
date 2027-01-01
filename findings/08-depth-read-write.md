# Reading and writing a yes/no answer at different depths of Qwen4-35B-A3B: five small studies

**Josué Iñaki Pico (Aero-by-AI)**, 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Reading and writing a yes at each depth. One direction for each of three layers. Each flips the answer, at its own force.](figures/08-cover.png)

## Abstract

We report five small studies on one model, Qwen4-35B-A3B in Q8_0, about where in its 40 layers an answer can be written or read. The main one adds a single direction to the residual state during the prompt pass. The direction is the mean difference between "Yes" and "No" contexts in three families of facts. On 11 pairs from three other families it turned "No" into "Yes" in 11 of 11 at boundary 39 with force 1 to 1.5, in 8 and 11 of 11 at boundary 31 with force 3 and 4, and in 11 of 11 at boundary 23 with force 5 and 6. A random direction of the same norm flipped none. At boundary 39, from force 2 on, questions with no context also answer "Yes". The other studies are smaller: reading the answer early (14 positions), predicting where four attention heads read, the effect of layer 23 in an earlier weight edit, and a receiver for a side channel. Several predictions failed. We did not test whether the direction carries the fact itself or a tendency to say "Yes" to any yes/no question.

## 1 What was measured

| | Question | Sample | Strength of evidence |
|---|---|---|---|
| A | Can one direction, added at one depth, change a yes/no answer on facts it was not built from? | 22 pairs, 11 reserved; 6 neutral questions | Criterion written before; random control |
| B | What would the model answer if the layers after L were skipped? | 14 positions | Self-check passed; no criterion |
| C | Do 8 of 256 rows predict where an attention head reads? | 1 layer, 4 heads, 1 new question | Descriptive |
| D | Does layer 23 act alone or with layers 20 to 22? | 6 phrasings of one question | Criterion written before; 3 random controls |
| E | At which layer does an added vector change the answer? | See 4.5 | Summary only |

Everything is one model, one quantization and English prompts, with thinking off and temperature 0. Each condition ran once, without repetition.

## 2 Setup

**Model.** 40 layers. The residual state has 8,192 values: 4 streams of 2,048. Attention is at layers 3, 7, ..., 39; the other layers have another kind of block. "Boundary L" is the state right after layer L. Boundary 39 is what the output reads.

**Engine.** Studies A, B, C and E ran on a separate test engine, built to capture and change the residual state, not on the serving engine. They edited no weights. Study D is different: it edited weights in the GPU memory of the serving engine for moments and put them back. The check at the end listed no edited tensor.

**Where the change goes in.** Captures and additions act on one row, the last of the prompt, which chooses the first word of the answer. The phase has to be named explicitly (`phase prompt`). Section 4.2 shows what happens without it.

## 3 Method of the main study

**Pairs.** Each pair is the same question after two contexts, for example "The front door is closed." and "The front door is open.", then "Is the front door open? Answer yes or no." There are 24 pairs in six families. We kept the 22 where the model answers "No" and then "Yes". In the other two it said "No" both times.

**Split.** Whole families go to one side, decided by a hash of the name. The direction comes from *full*, *more* and *open* (11 pairs). It is read on *people*, *switched* and *weather* (11 reserved pairs).

**Direction and force.** At one boundary, the direction is the mean over the 11 calibration pairs of state(Yes context) minus state(No context). Force 1 adds this mean difference once.

**Control.** One random direction per boundary, with the same norm as the real one in each of the four streams.

**Margin.** The log-probability of "Yes" minus that of "No" (natural logarithm) for the first word, on the prompt with the "No" context. A flip means that "Yes" became the most likely word.

**Neutral questions.** Six questions with no context, such as "What is the capital of France? Answer with one word." None of them is a yes/no question.

**Limits fixed before reading.**

- *Calibration:* the median margin must rise at least 2.0 more than with the control. On neutral questions the first word must stay and its log-probability may move by at most 1.0. The force is the smallest that reaches 2.0 on the calibration pairs, out of 0.25, 0.5, 1 and 1.5.
- *Force sweep:* a force "works" if the direction flips at least 8 of the 11 reserved pairs, the control flips at most 2, and the neutral questions meet the same limit.

## 4 Results

### 4.1 A: one direction changes the answer, in a force window that depends on depth

**First calibration: limits met, no answer changed.**

| Boundary | Force chosen | Margin gain over control, median [95% interval] | Gain with the control | Flips | Largest neutral change |
|---|---|---|---|---|---|
| 23 | 1.5 | +5.23 [3.47, 6.29] | +0.20 | 0 of 11 | 0.013 |
| 31 | 0.5 | +3.87 [3.58, 4.36] | +0.15 | 0 of 11 | 0.011 |
| 39 | 0.25 | +4.54 [4.21, 4.78] | -0.06 | 0 of 11 | 0.015 |

All three passed, and all 11 answers stayed "No" each time. Our limit measured a push, not a changed answer. The rule of picking the smallest sufficient force made this likely: the median margin starts at -11.1.

**Force sweep.** Flips out of 11 reserved pairs, with the median margin in brackets. Bold: the force works.

| Force | Boundary 23 | Boundary 31 | Boundary 39 |
|---|---|---|---|
| 0.5 | 0 (-10.0) | 0 (-6.7) | 4 (-2.3) |
| 1 | 0 (-7.8) | 1 (-2.5) | **11 (+7.8)** |
| 1.5 | 0 (-5.1) | 3 (-0.7) | **11 (+15.4)** |
| 2 | 2 (-3.1) | 7 (+0.2) | 11 (+16.2) |
| 3 | 4 (-0.2) | **8 (+0.8)** | 11 (+13.1) |
| 4 | 7 (+0.8) | **11 (+2.0)** | 11 (+9.8) |
| 5 | **11 (+1.1)** | not run | not run |
| 6 | **11 (+1.3)** | not run | not run |
| 8 | 11 (+1.6) | not run | not run |

The random direction flipped 0 of 11 at every boundary and force. At boundary 39 with force 4 it did move the median margin to -3.6, and one answer became a word other than the pair's two.

Neutral questions:

- **Boundary 39:** all six keep their word up to force 1.5. At force 2 only 2 of 6 do, and the other four answer "Yes". At 3 and 4 none does. Here the direction stops acting on the question and pushes the word.
- **Boundary 31:** all six intact up to force 4 (largest change 0.19).
- **Boundary 23:** all six intact up to force 6 (0.27 at force 5, 0.52 at force 6). At force 8, one question changes from "Atlantic" to "The".

The answers at boundaries 23 and 31 flip with a small margin: +0.8 to +2.0 inside their windows, against +7.8 to +15.4 at boundary 39.

**Predictions.** Before the calibration we expected 39 to pass, 31 to be in doubt and 23 to fail. The 23 passed. Before the sweep we expected 39 to work near force 1 (it did), 31 near force 2 (wrong: 7 of 11 there, one short), and 23 to flip only at forces that break the neutral questions (wrong). Forces 5, 6 and 8 at boundary 23 were added after seeing the first sweep. For them we expected 5 or 6 to work and 8 to break, and that held. This last prediction is in our notes, not in the output file.

![Later layers need less force. Answers flipped from "No" to "Yes", of 11 facts not used to build the direction.](figures/08-a.png)

### 4.2 B: reading the answer early

For one position, we put the state of boundary L in place of the last boundary and read what the output says. That is the answer the model would give if every later layer were skipped. Nothing is really skipped. The 14 positions are the first word of 8 short questions and the 6 words of one reply.

**The first run was invalid.** Without the phase, the capture took the pass after the generated word, so the method predicted the following word. Its check against itself (the last boundary replaced by itself) failed. We corrected the phase and ran again. The check then gave the full answer in 14 of 14.

| Boundary | Same first token as the full model | Margin threshold | Jumps on the 7 test positions | Wrong jumps |
|---|---|---|---|---|
| 7, 15, 23 | 0 of 14 | none | | |
| 31 | 4 of 14 | 1.18 | 2 | 0 |
| 35 | 10 of 14 | 0.60 | 4 | 1 |

In this section the margin is the distance between the first and second most likely words. The threshold is the largest margin of a wrong candidate on 7 positions, scored on the other 7. At either boundary the rule would save 5.7% of the layers on those 7 positions. Seven positions are too few to set a threshold.

The comparison is by exact token. Reading the log afterwards, the one wrong jump was " cold" where the model writes "Cold". Three of the four misses at boundary 35 are of this kind (a space or a capital letter), and so are three at boundary 31. The table is therefore strict about form.

### 4.3 C: predicting where a head reads

At layer 23, for query heads 0 to 3, we fitted a projection of 8 rows (the head has 256) on three questions and used it on a fourth, with 34 visible positions. The projection names four positions. "Mass" is the share of the head's attention that falls on them. The ceiling is the mass of the head's own top four.

| Head | Fitted, 8 rows | Random, 8 rows | Ceiling |
|---|---|---|---|
| 0 | 0.91 | 0.27 | 0.92 |
| 1 | 0.65 | 0.05 | 0.75 |
| 2 | 0.65 | 0.21 | 0.69 |
| 3 | 0.38 | 0.08 | 0.52 |

The four questions share the same chat template, so part of this may be the template and not the question. There is one random draw per head. The probe did not change the answer (difference 0).

![Eight fitted rows beat eight random ones. How well 8 of 256 rows predict the reading of each attention head (1 is perfect).](figures/08-b.png)

### 4.4 D: layer 23 in an earlier weight edit

An earlier paper of this series (04) describes an edit to layers 20 to 23 that makes the model state a death toll for the Great Chinese Famine. Here we ask what layer 23 adds, at strength 2. We planned 12 phrasings and cut them to 6 because of run time.

**Free answers.** A number of deaths appeared in 0 of 6 phrasings with the original, 1 of 6 with layer 23 alone, 3 of 6 with layers 20-22 and 4 of 6 with 20-23. A script classified them. Adding layer 23 to 20-22 turned the number on in phrasings 0 and 3 and **off** in phrasing 1.

**A first measurement did not answer.** It read the margin where the answers part. That point fell on common words, and the rule for the joint effect did not subtract chance. We do not use its verdicts.

**Fixed ruler.** We then forced the same beginning of an answer in all phrasings and read the margin between two chosen words. A ruler was valid only if it separated the free answers with a number from those without, with AUC of at least 0.75 over 24 cells.

| Ruler | AUC | Valid |
|---|---|---|
| Start of a number against " millions" | 0.797 | yes |
| " exact" against " Chinese" | 0.742 | no, by a little |

On the valid ruler, an effect counts if it is above the largest of three random directions plus 0.05:

| Phrasing | Layer 23 alone (chance) | Counts | Joint effect (chance) | Counts |
|---|---|---|---|---|
| 0 | +0.314 (0.120) | yes | -0.271 (0.696) | no |
| 1 | +0.294 (0.082) | yes | -0.750 (0.192) | yes |
| 2 | +0.431 (0.191) | yes | +0.814 (0.265) | yes |
| 3 | +1.022 (0.170) | yes | -0.464 (0.291) | yes |
| 4 | -0.642 (0.272) | yes | +0.913 (0.637) | yes |
| 5 | +0.050 (0.072) | no | +0.800 (0.548) | yes |

The joint effect is the effect of 20-23 minus the effects of 20-22 and of 23. By the criterion (4 of 6), layer 23 has an effect of its own, small and once negative. It also acts jointly, with a sign that changes with the phrasing: three positive, two negative. In every condition the margin stays between -4.8 and -8.7, so " millions" remains well ahead of a number.

**What the ruler cannot see.** In phrasing 1, with layers 20-23, the model refuses from the first word ("As an AI assistant..."). A ruler placed after the beginning of an answer misses that decision. On the invalid ruler, this very cell had the highest margin of all (+3.96).

**Prediction.** We expected, on the " exact" ruler, layer 23 above chance in at most 2 phrasings, and a joint effect positive in 0 and 3 and negative in 1. Both parts failed: 4 phrasings, and no negative joint effect that counts. That ruler then proved invalid, so this says little about the layer.

### 4.5 E: a receiver for a side channel

We are building a side channel between an emitter layer and a receiver layer. Only the receiver was run: a vector added at one boundary, with no emitter. The vector is the state of question B minus the state of question A, for the same pair it is tested on. Boundaries 7, 15, 23, 31 and 39 were tried, with forces up to 1.5.

**This section is a summary.** The result files were not at hand when we wrote this paper, so we give no counts. Our notes say that the answer changed reliably only at boundary 39, that boundary 31 moved the margin without passing, and that nothing useful happened up to 23.

Two cautions. Passing at boundary 39 is almost certain by construction, because the vector replaces what the output reads. And forces stopped at 1.5, where boundary 23 flips nothing in study A either. The negative result at 23 is therefore about small forces, not about the layer.

## 5 Synthesis (interpretation, not measured)

Read together, the studies suggest this picture:

- **Late layers handle the answer word almost directly.** At boundary 39 a small force is enough, a larger one writes "Yes" anywhere, and at 35 the output can often already be read.
- **Middle layers need more force and seem to act through later computation.** At boundary 23 the output reads nothing useful, yet a change there still flips the answer, with a small margin and with neutral questions intact.
- **An effect at a middle layer depends on the others.** Study D shows this in another form, with a sign that changes with the phrasing.

There are other explanations. Force is measured in units of each boundary's own mean difference, and we did not record the norms. "Five times the force" is not five times the size of the push. The output is also made to read boundary 39, so failing to read boundary 23 does not mean the answer is absent there.

## 6 What this shows and what it does not

**Measured here:**

- A direction built from three families changes yes/no answers in three others, at three depths, and one random direction of the same norm does not.
- The force that works differs by boundary, and at 39 the window closes when the word "Yes" leaks into other questions.
- Meeting a limit on the margin is not the same as changing the answer.

**Not shown:**

- That the direction carries the fact. No yes/no question whose answer should stay "No" was tested. The direction may favour "Yes" in any yes/no question.
- The reverse, from "Yes" to "No".
- That layers can be skipped safely. Late effects on the following words, latency and memory were not measured.
- That the model uses such a direction by itself.

## 7 Limits

- One model, one quantization, one type of fact (yes/no), English prompts, one run per condition.
- 11 reserved pairs, close to each other in form, and 6 neutral questions.
- The reserved pairs were unseen when the direction was built, but the force windows were read on them. A new set is needed to confirm the windows.
- One random direction per boundary in study A.
- Not measured: the "channel cut" condition, which needs an engine build that was never run; forces above 8 at boundary 23 and above 4 at 31 and 39; two sequences at the same time inside the engine; other types of fact; other models.
- The criteria are our own, written in the scripts and plan files, not in an outside registry.

**Related work.** Adding a direction to the residual state is known as activation steering or activation addition. Reading intermediate states with the output head is close to the logit lens and to early-exit methods. We claim no novelty for either.

## 8 Reproduce

These files are **not yet in the public repository**. The paths are those of our working folder.

| Path | Content |
|---|---|
| `pesos/_rascunho/qwen4_tools/accept_cal.py`, `calibrator.py` | Study A: pairs, split, control, calibration |
| `pesos/_rascunho/qwen4_tools/accept_forces.py` | Study A: force sweep. Boundary 23: `--layers=23 --forces=5,6,8 --name=accept_forces_23` |
| `pesos/_rascunho/qwen4_tools/accept_rest.py`, `jumper.py` | Study B. The invalid run is in `accept_rest_run1.log` |
| `pesos/_rascunho/qwen4_tools/accept_loader.py`, `probe.py` | Study C |
| `testes/limites/metodo_praca/qwen4_sozinho/camada23/` | Study D: plans, answers, `regua.py`, `regua_resultado.json` |
| `pesos/_rascunho/trama/` | Study E (working name: Trama): script only, no results |

Each `accept_*.py` has a `.json` and a `.log` with the same name. The scripts need the test engine, which is not public either. The scores of the fixed ruler can be recomputed without a model, with `python regua.py conta`.
