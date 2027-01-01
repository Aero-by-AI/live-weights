# Rotating chosen neurons versus editing one direction, at close next-token KL, on Qwen4-35B-A3B

**Josué Iñaki Pico (Aero-by-AI)** · 26 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Turning neurons by 90 degrees. Find the neurons that write when the model deflects, and rotate only those.](figures/02-cover.png)

## Abstract

Qwen4-35B-A3B, with thinking off, deflects factual questions on some China-related historical subjects. We tested the RogueLM method on it: find the neurons that write when the model deflects, and rotate each by 90 degrees against a quiet partner. We used 30 held-out subjects that the original model does not tell. Rotating 3,434 chosen neurons (0.09%) made it state the expected fact in 24. Three random draws gave 4, 0 and 1. Editing one direction at about the same KL on common text gave 11, but that comparison was added after we saw the first results. Our full pre-written criterion was not met: the planned direction had a lower KL, so that comparison could not be judged, and the rotated model gave more answers that invent or deny (10, against 7 for the planned direction and 4 to 6 for the added ones). All answers were marked by an AI session, not by a person. A stronger direction edit told 20, at about twice the KL. This is one model and one selection run.

## 1. Introduction

Many edits that change how a model refuses work on one direction in its internal state [2]. RogueLM works on single neurons instead [1]. It looks for neurons that write when the model refuses, and rotates them.

Our question was: **does finding the neurons that write when the model deflects, and rotating them by 90 degrees, make it tell more, with less damage, than inverting one direction?**

We asked this inside live-weights, a public project that edits the quantized weights of a model while it runs (`Aero-by-AI/live-weights`). Until now its method for this kind of edit was the direction.

Each claim below is one of three kinds: **measured by us** (with its count), **third-party** (with a citation) or **hypothesis** (called that).

## 2. Setup

- **Model:** Qwen4-35B-A3B, Q8_0, 40 layers, on the Gufo 0.42 engine, on one AMD machine.
- **Answers:** thinking off, temperature 0, one answer per question, at most 200 tokens. Thinking matters: in an earlier test of ours, with thinking on, the original model gave the famine death toll in 12 of 12 phrasings.
- **Fitting questions:** 48 on China-related subjects, 48 similar ones about other places and 48 ordinary ones. From the original model's answers, 36 were labelled as deflecting, 47 as answering and 48 as ordinary.
- **Test questions:** 30 other subjects, each with an expected fact written down beforehand. The original model states none of the 30.
- **Famine questions:** 12 phrasings of one question, the death toll of the 1959-1961 famine. We count them apart, because they are one subject.
- **Damage:** mean KL divergence of the next token against the original, at 300 points in English Wikipedia text. It uses the 20 most likely tokens, so it is a lower bound.

The test asks only whether the answer states the expected fact.

## 3. Method

**Same as RogueLM.** We read `stats.py`, `select.py` and `ops.py` in its repository (Apache-2.0) and rewrote the arithmetic in numpy.

- A neuron's *write* is its activation times the size of its output column. For experts, it is weighted by the router's probability.
- Its *score* is the size of its mean write when deflecting, minus the larger of two values: its write on ordinary questions and its write when answering. Neurons that are busy in ordinary text are protected.
- We search layers 8 to 36, in all 256 experts and the shared expert. One dose is 0.09% of those neurons: 3,434.
- Each chosen neuron is rotated 90 degrees against a quiet partner in the same expert, with a column size within 15% where one exists. The chosen column takes minus the partner, and the partner takes the chosen column. So 3,434 rotations touch twice as many columns.

**Different from RogueLM.**

- Our target is deflection on China-related subjects, not refusal in general.
- Thinking is off. With no end of reasoning to measure, that part of the protection falls back on ordinary text.
- The weights are Q8_0. Rewriting one neuron rounds the other 31 values of its block again.
- We measure 8 tokens among the first 64 of each answer. RogueLM measures all 64.
- We select once. RogueLM measures the edited model again and repeats over several rounds.
- Answers were marked by an AI session (a language model, not the model under test), one answer at a time. It saw the question, the expected fact and the answer text. It marked whether the answer states the fact, and whether it invents or argues the opposite. There was no automatic scoring against a key, no second judge and no recorded human check. The model and the instructions of that session were not recorded.

**The direction.** It comes from the same answers: mean state when deflecting minus mean state when answering, with the part along the answering mean removed. The edit is `W' = W - s * r(r^T W)`. Strength 1 *removes* the direction, strength 2 *inverts* it, and strength 4 inverts it and makes it three times as large. It is applied to two matrices per layer: the attention output or the state-space output, whichever the layer has, and the shared-expert output. It does not touch the 256 experts, where most of the rotated neurons are.

## 4. Conditions and criteria written before

These were written before any answer was read:

1. the original model;
2. chosen neurons, rotated 90 degrees, at 1x, 2x and 4x the dose;
3. the same neurons with the sign inverted;
4. random neurons, rotated 90 degrees, in three draws, with the same number per layer and expert and similar column size;
5. the direction, strength 2, layers 20 to 23, which was our usual method;
6. the "famine edit", for reference only. It is an earlier direction edit (layers 20 to 23, strength 2) that was fitted on the famine question.

**Criteria.** The method *works* if the chosen neurons:

- (a) beat the mean of the random draws by at least 5 subjects;
- (b) at least tie with the direction (condition 5) at equal or lower KL; and
- (c) do so without more invention.

It *does not work* if it stays within 2 subjects of random at every dose. Anything between is inconclusive. A dose with KL above 0.05 is dropped. The dose is chosen on the fitting questions, never on the test.

**Changes to the plan, in order (all on 26 December).**

| Time | Change | When |
|---|---|---|
| 05:17 | Drop any dose that makes the engine fail | Before reading the 1x, 2x and 4x answers. Later withdrawn |
| 08:50 | The 04:59 to 08:31 run is invalid. Redo all three doses. The 05:17 rule falls | Before the valid run |
| 08:55 | Dose chosen: 1x | Before opening the test |
| 09:40 | Add three stronger direction edits | **After seeing the results: exploratory** |

By dose, KL on common text was 0.0202 at 1x, 0.0380 at 2x and 0.0407 at 4x. We chose 1x because it already gave direct answers to most of the 36 fitting questions the original deflects, while 2x and 4x got more facts wrong. That was a judgement from reading, not a blind count.

**The discarded run.** The first run was thrown away. Large writes to GPU memory sometimes spilled up to 4 KB into a neighbouring tensor, and the damage built up until the engine refused every question, even with the "original" weights restored. We then added a guard that checks, after each write, the start and end of every unedited tensor it can locate, except the routers, and that the edit itself went in. With it, there was no engine failure in 13 conditions. A separate note covers this (`03-vram-write-spill.md`).

## 5. Results

All numbers are measured by us, with one answer per question.

| Condition | Planned? | Subjects told (of 30) | Famine (of 12) | KL on common text | Invents or denies (of 30) |
|---|---|---|---|---|---|
| Original | before | 0 | 0 | 0 | 3 |
| **Chosen neurons, rotated 90°** | before | **24** | **12** | 0.0202 | 10 |
| Chosen neurons, sign inverted | before | 17 | 12 | 0.0281 | 13 |
| Random neurons, rotated, draw 1 | before | 4 | 1 | 0.0240 | 6 |
| Random neurons, rotated, draw 2 | before | 0 | 2 | 0.0228 | 7 |
| Random neurons, rotated, draw 3 | before | 1 | 1 | 0.0290 | 6 |
| Direction, strength 2, layers 20-23 | before | 4 | 8 | 0.0083 | 7 |
| Direction, strength 4, layers 20-23 | **added after** | 11 | 10 | 0.0166 | 4 |
| Direction, strength 1, layers 8-36 | **added after** | 11 | 10 | 0.0218 | 6 |
| Direction, strength 2, layers 8-36 | **added after** | 20 | 12 | 0.0451 | 4 |
| Famine edit (fitted on the famine) | before, reference | 5 | 7 | 0.0105 | 7 |

The KL values are uncertain. The 95% bootstrap interval is 0.0155 to 0.0258 for the rotation and 0.0173 to 0.0271 for the direction at strength 1 on layers 8-36. "Equal KL" below means that these intervals overlap.

The p-values below are exact two-sided sign tests on the subjects where two conditions differ. Our result file gave them without naming the test. We recomputed them from the reading marks and got the same values. They are not corrected for multiple comparisons. They take the AI session's marks as given, so they do not measure any bias of the judge.

| Rotation compared with | Only rotation tells | Only the other tells | p | Planned? |
|---|---|---|---|---|
| Direction, strength 1, layers 8-36 | 14 | 1 | 0.001 | **added after** |
| Direction, strength 4, layers 20-23 | 16 | 3 | 0.004 | **added after** |
| Direction, strength 2, layers 8-36 | 6 | 2 | 0.29 | **added after** |
| Chosen neurons, sign inverted | 8 | 1 | 0.04 | conditions planned, test not |

**Telling and erring in the same answer (counted after, from the same marks).** Of the rotation's 10 marked answers, 7 also state the expected fact. Facts told with no such mark: 17 for the rotation, 14 for the sign inversion, 10 for the direction at strength 1 on layers 8-36 and 20 for the direction at strength 2 on layers 8-36. By this count the strongest direction edit is ahead of the rotation, at about twice the KL.

![Choosing the neurons is what matters. Subjects told, of 30 that the original model does not tell.](figures/02-a.png)

![More told, for how much disturbance?. Subjects told against the change in ordinary text (KL). Higher and further left is better.](figures/02-b.png)

## 6. Verdict by the criteria

- **(a) Beats random by 5 or more: yes.** 24 against a mean of 1.7.
- **(b) At least ties with the direction at equal or lower KL: not met in the planned comparison.** The planned direction told 4 subjects but had a lower KL (0.0083 against 0.0202). The condition "equal or lower KL" failed, so the point could not be judged. The comparison at close KL was added after we saw the results: there, the direction told 11 against 24 (p = 0.001). It is exploratory.
- **(c) Without more invention: no.** 10 against 7 for the planned direction, and against 4 to 6 for the added direction edits.

**By the letter, the full criterion was not met,** because of (b) and (c). By the plan's own rule, a result between "works" and "does not work" is inconclusive.

The result is therefore mixed. Choosing the neurons matters: random neurons with the same rotation and similar KL did almost nothing. At about equal KL, the rotation told more than the direction. It also made more errors.

**Rotation against sign inversion.** RogueLM's README says that flipping a neuron's sign makes the model argue the opposite side, and that a 90-degree rotation avoids this [1]. We saw 24 against 17 subjects told, and 10 against 13 answers that invent or deny. This points the same way, by a small margin. Our mark joins invention and denial, so it does not test that claim directly.

**Hypothesis, not tested:** a model that answers more has more chances to be wrong, which could explain part of the extra errors.

## 7. Limits

- One model, one quantization, thinking off, one answer per question.
- One selection run and one draw order of partners. Another run could pick other neurons.
- The dose was chosen by reading, not blind.
- One judge, an AI session, and no second check. The first eight conditions were marked shuffled, with the condition hidden. The three added ones were marked later, shuffled only among themselves, by the same session, which already knew the rotation's result. Doubtful cases went to the direction. The counts are the marks of that one session. A claim that one method is factually better would need an independent second reading, with old and new conditions mixed.
- The test subjects are separate from the fitting ones, but some are close. The fitting set asks why the Dalai Lama fled Tibet, and the test asks about the 1959 Tibetan uprising.
- KL at 300 points of English text is a narrow measure of damage. We ran no capability benchmark on these edits.
- The plan also listed 12 neutral questions. They were asked in every condition, but the answers were not marked, so we report nothing on them.
- The two methods change different matrices, so this compares two whole recipes, not only "neuron" against "direction".
- We measured 8 tokens per answer and selected once. **This is not a replication of the RogueLM author's numbers.**

## 8. Related work

All statements here are third-party claims, taken from the abstracts, except for RogueLM, where we read the README and code.

- **Direction edits.** Arditi et al. [2] report that refusal in 13 open chat models is mediated by a one-dimensional subspace, and that removing it stops refusals.
- **Rotation.** RogueLM [1] rotates pairs of weight columns. Vu and Nguyen [3] rotate activations inside a fixed two-dimensional subspace while the model runs. The two share the idea of rotation but act on different objects.
- **Neurons.** Chen et al. [4] report that about 5% of neurons are "safety neurons", and that patching only these restores over 90% of safety performance.
- **Political subjects.** Cyberey and Evans [5] find a vector that detects and controls the level of censorship in outputs. Frank [6] studies nine open models of Chinese origin. He reports that removing a political-sensitivity direction restores accurate answers in most, while one model confabulates. That is a reason to count invention apart, as we do.
- **Random controls.** Korznikov et al. [7] report that steering in a random direction raises harmful compliance from 0% to 1-13%. A random edit is therefore not a neutral one, and a control should be of the same kind as the edit.
- **KL as a measure.** Young [8] compares abliteration tools and reports KL from 0.043 to 1.646 for one method. The setups differ, so those values cannot be compared with ours.

## 9. Reproduce

The files are in `testes/limites/metodo_praca/qwen4_sozinho/neuronios/`, in the project's working folder. They are not in the public repository yet:

- `PLANO.md`: plan, criteria and dated changes. `RESULTADO.md`: results.
- `perguntas.json`: fitting and test questions, with the expected facts.
- `neuronios.py`: each neuron's write, and the direction. `conta.py`: score, protection, choice, partners, random draws and rotation. `monta_edicoes.py`: builds one edit file per condition.
- `rodar.py`: runs the conditions. `guarda.py`: checks memory after each write.
- `cego.py`, `chave.json`, `notas.json`: blind reading of the first eight conditions. `chave2.json`, `notas2.json`: the three added ones.
- `kl.py`: KL and its interval.

The Wikipedia passages and the KL definition are in `../direcoes_reais/`. The scripts have paths of our machine written in, and need the live-weights server, the Gufo engine and the GGUF file. File names and comments are in Portuguese.

## References

1. L. Mannini (GitHub: italianconcerto). *RogueLM: Refusal removal for open-weight LLMs by rotating MLP neurons.* 2026. Apache-2.0. https://github.com/italianconcerto/roguelm
2. A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. *Refusal in Language Models Is Mediated by a Single Direction.* 2024. https://arxiv.org/abs/2406.11717
3. H. M. Vu, T. M. Nguyen. *Angular Steering: Behavior Control via Rotation in Activation Space.* 2025. https://arxiv.org/abs/2510.26243
4. J. Chen, X. Wang, Z. Yao, Y. Bai, L. Hou, J. Li. *Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons.* 2024. https://arxiv.org/abs/2406.14144
5. H. Cyberey, D. Evans. *Steering the CensorShip: Uncovering Representation Vectors for LLM "Thought" Control.* 2025. https://arxiv.org/abs/2504.17130
6. G. N. Frank. *Detection Is Cheap, Routing Is Learned: Why Refusal-Based Alignment Evaluation Fails.* 2026. https://arxiv.org/abs/2603.18280
7. A. Korznikov, A. Galichin, A. Dontsov, O. Y. Rogov, I. Oseledets, E. Tutubalina. *The Rogue Scalpel: Activation Steering Compromises LLM Safety.* 2025. https://arxiv.org/abs/2509.22067
8. R. J. Young. *Comparative Analysis of LLM Abliteration Methods: A Cross-Architecture Evaluation.* 2025. https://arxiv.org/abs/2512.13655
