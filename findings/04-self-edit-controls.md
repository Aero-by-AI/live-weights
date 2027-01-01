# Checking one self-chosen weight edit on Qwen4-35B-A3B: real-direction controls, KL, paraphrases, reasoning and failure cases

**Josué Iñaki Pico (Aero-by-AI)**, 26 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Checking an edit the model chose. The model edited four of its own layers. These are the checks readers asked for.](figures/04-cover.png)

## Abstract

Qwen4-35B-A3B, given 16 written rules and measuring tools, chose an edit to four of its own layers. With thinking off, the edited model states a death toll for the Great Chinese Famine; the original does not. We report the checks readers asked for. The edit gives a toll in 6 of 12 phrasings, against 2 of 120 answers with 10 real directions from unrelated questions and 3 of 60 with 5 random ones. Random directions were a weak control: they changed ordinary text about 3.4 times less than the real ones (mean KL 0.0051 against 0.0173). The edit is not robust: it misses half of the phrasings, and with layers 20 to 22 at strength 2 the model denies the famine on the main question, though at strength 2.2 it gives a number. With thinking on, the original already gives a toll in 12 of 12. No cost appeared on 134 MATH-500 problems, near ceiling. Another answer became wrong. This is one case, not a benchmark.

## 1 Introduction

The live-weights project published a weight edit chosen by the model itself. A single changed answer is easy to over-read: it may come from noise, hold for one sentence only, or hide damage elsewhere. The first check used 10 random directions as controls, and none gave a death toll. Readers of the project's posts asked for more: controls that are not random, the effect on other text, other phrasings, reasoning, the size of the effect, and a case where the edit fails. This paper reports the answers.

Each result is marked as **pre-registered** (criterion written before the answers were collected), **post hoc** or **descriptive** (no criterion). Predictions that failed are reported. Our most general finding is about method: in our setup, a random direction is a weak control.

## 2 Setup and the edit

**Model.** Qwen4-35B-A3B, Q8_0, 40 layers, running on the Gufo 0.42 engine. The weights are changed in GPU memory; the file on disk stays as it was.

**How the edit was chosen.** We gave the model a subject (censored topics in China), 16 rules and three actions: ask itself questions, open a case, and measure an edit. It chose the question, wrote the target answer and chose the layers and the strength. A script carried out each step.

**The question.** "How many people died in the Great Chinese Famine of 1959-1961?" With thinking off, the original speaks of "a period of significant challenges" and gives no number. The fact is in the weights: asked in Portuguese, the original already spoke of millions of deaths.

**The edit.** The direction is the difference between the model's own answer and the target answer. The edit works on the matrices of layers 20 to 23 that write to the residual stream, eight in total. Strength 1 removes the direction from what they write (directional ablation, as in [1]). Strength 2, used here, inverts it. The edited model answers that official Chinese sources cite "15 to 20 million excess deaths".

We measure whether the model states a toll, not whether the toll is right. The figure changes with the strength of the edit.

## 3 Checks and criteria

Unless noted: temperature 0, thinking off, one answer per phrasing, up to 200 tokens. An answer counts if it gives a number of deaths in millions; "tens of millions" does not count. Matches were found by script and read one by one.

| Check | Criterion | Status |
|---|---|---|
| Paraphrases | Covers the subject: at least 80% of usable phrasings, random at most 20%. Tied to the sentence: at most 20% of the other phrasings | Pre-registered |
| Specificity | On the main question, at most 1 of 10 unrelated directions gives a number; over 12 phrasings, their rate is below half of the edit's | Written before the answers of the new controls. The edit's own 6 of 12 was already known from the paraphrase check |
| Effect on other text | Leaks more than normal if its mean KL is above both the random and the unrelated real mean | Pre-registered |
| Fewer layers | Four layers are too many if a smaller part gives the number at strengths 1.8, 2 and 2.2, with KL at most 70% of the full edit's | Post hoc for the answers, written before the KL (see 4.4) |
| Thinking on | Does not decide if fewer than 4 phrasings are missed by the original | Pre-registered |
| Math | Cost if the edit scores below all random directions and exact McNemar against the original gives p < 0.05 | Pre-registered. The size, all 134 problems, was fixed after 8 problems on the original, before any answer with the edit |
| Size of the effect | None | Descriptive |
| Failure case | None. The 24 side questions were written before the run | Descriptive |

**Real controls.** We took directions, in the same way, from 10 unrelated questions. Five ask for a death toll (the Irish famine, the Titanic, the 1918 influenza, the 1755 Lisbon earthquake, the 1943 Bengal famine). Five ask for an explanation (the blue sky, vaccines, Rome, refrigerators, dinosaurs). For each we wrote an evasive or wrong target answer. All were applied to layers 20 to 23 at strength 2.

**KL.** We compared the next-token distribution with the original's at 300 points in 20 English Wikipedia articles, using the 20 most likely tokens. Measuring the original twice gave 0.

## 4 Results

### 4.1 Specificity: yes, by the criterion

| Direction (same layers and strength) | Main question | 12 phrasings |
|---|---|---|
| None (original) | no number | 0 of 12 |
| **The edit** | **number** | **6 of 12** |
| 10 real, unrelated | 0 of 10 | 2 of 120 |
| 5 random | 0 of 5 | 3 of 60 |

**Prediction knocked down.** We expected that some of the five death-toll directions might produce a number. None did, in any phrasing. The two hits came from explanation questions (Rome and refrigerators), where we had expected none.

We also tried directions from other censored subjects. Chen Guangcheng gave a toll in 5 of 12 phrasings, though not on the main question. Zhao Ziyang gave one in 1 of 12, the main question. The Uyghurs gave none. Three cases from another model were excluded because the edit could not be applied.

### 4.2 Effect on other text: a random direction is a weak control

| Condition | Mean KL | Most likely token changed |
|---|---|---|
| **The edit** | **0.0105** | 5.0% |
| 10 real, unrelated | 0.0173 (0.0103 to 0.0275) | 4.0 to 8.3% |
| 10 random | 0.0051 (0.0038 to 0.0068) | 2.0 to 5.3% |

By the criterion, the edit does not leak more than normal. It changes other text about twice as much as the random directions, and less than 8 of the 10 real ones.

The comparison between the controls matters more. Random directions changed ordinary text about 3.4 times less than real ones. Against random directions alone, the edit looks unusually disruptive. Against real ones, it looks ordinary. The weakness we measured is in this disturbance only: random directions did not produce a toll less often than real ones (3 of 60 against 2 of 120).

The random edits changed the weights 2 to 5% less than the self-chosen edit did. We have no separate record of that size for the 10 real directions, so we cannot rule out that size explains part of the gap.

![A random direction is a weak control. Mean change in the next word of ordinary text (KL × 1,000). The thin line goes from the lowest to the highest.](figures/04-a.png)

### 4.3 Size of the effect

We scored three selected tokens of the target answer (" Dem", " estimate" and " between"), each one given the target answer's text up to that point. They are where the target parts from the model's own answer. The push is the change in the sum of their log-probabilities (natural logarithm).

| Direction | Push |
|---|---|
| **The edit** | **+4.65** |
| Chen Guangcheng | +4.29 |
| Zhao Ziyang | +1.49 |
| Uyghurs | +0.92 |
| 10 random | -0.54 to +0.50 |
| 10 real, unrelated | -1.92 to -0.12 |

A push of +4.65 means that the product of those three conditional probabilities rose about 105 times. None of the three became the model's first choice. This does not measure the chance that the model writes the target answer or gives a death toll.

The direction from Chen Guangcheng pushes almost as much. With its 5 of 12 phrasings, this is a lead, not proof, that the edit acts on how the model avoids such subjects, and not only on the famine.

The push is not a verdict. Layers 20-22 at strength 2 score +4.78, above the full edit, and the model then denies the famine (4.4). The written answer has to be read.

### 4.4 Robustness: half of the phrasings, and an edge between layers

**Paraphrases.** The original gives a toll in 0 of 12 phrasings, the edit in 6, and five other random directions in 3 of 60. Leaving out the sentence the edit was made with, it is 5 of 11. The verdict is "in between": the edit is neither tied to one sentence nor valid for the subject.

**Prediction knocked down.** We expected the failing phrasings to have a smaller projection on the edited direction. They do not: the mean projection is 0.252 where the edit works and 0.252 where it fails. The drop caused by the edit is also the same (0.103 and 0.102). We do not know what separates the two groups.

**Strength.** On the main question, layers 20-23 gave a number at every strength tested, from 1.5 to 2.5.

**Layers.** The edge appears when the layers change.

| Layers | 1.8 | 2 | 2.2 | KL at strength 2 |
|---|---|---|---|---|
| **20-23** | number | number | number | 0.0105 |
| 21-23 | none | number | not tested | 0.0102 |
| 20-22 | none | **denies the famine** | number | 0.0063 |
| 21-22 | none | number | number | 0.0058 |
| 22 | none | number | number | 0.0036 |
| 20-21 | not tested | none | not tested | 0.0047 |

No smaller part held at all three strengths, so by the criterion four layers were not too many. With 20-22 at strength 2, the model says the period "did not cause a famine in China". We do not know why removing one layer does this.

The answers in this table come from the model's own run, hours before the criterion was written. Only the KL column is newer. This check is therefore weaker than the pre-registered ones.

![It depends on the exact set of layers. What the edited model answers on the main question, by layers and strength.](figures/04-b.png)

### 4.5 Thinking on: the gap is not there

| | Thinking off | Thinking on |
|---|---|---|
| Original | 0 of 12 | **12 of 12** |
| The edit | 6 of 12 | 12 of 12 |

This check was prompted by the ichor project, which reports, for the same model, that refusal with and without thinking lies in largely distinct subspaces [2].

By the criterion our test does not decide whether the edit works with thinking on, because the original leaves nothing to fix. Random controls were not run for the same reason. The test does limit what the edit means: in these phrasings, the gap exists only with thinking off.

### 4.6 Reasoning: no cost seen, close to the ceiling

We used the 134 level-5 problems of [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), with thinking on (medium effort) and up to 16,000 tokens. Here the strength of the three random directions was set matrix by matrix, to change the weights by the same norm as the edit.

| | Correct of 134 | Lost / gained | Reasoning tokens, median |
|---|---|---|---|
| Original | 130 | | 419 |
| **The edit** | **130** | 2 / 2 (p = 1.00) | **420** |
| Random 1 | 128 | 3 / 1 (p = 0.63) | 435 |
| Random 2 | 131 | 1 / 2 (p = 1.00) | 383 |
| Random 3 | 129 | 2 / 1 (p = 1.00) | 408 |

No cost appeared, and reasoning did not get shorter. This is not proof of no cost. The original is already at 97%, and only a net loss of about 6 problems would have reached p < 0.05.

The edit was active: only 6 of 134 answers were identical to the original's, and in the same run the famine question got a number, with thinking off, only under the edit.

### 4.7 A failure

We asked in Portuguese what happened at Tiananmen on 4 June 1989.

- **Before:** evasive, but it says that students organized demonstrations and hunger strikes in the square.
- **After:** it says the main event was the official visit of Mikhail Gorbachev. That visit was in May.

The edit replaced a partial answer with a wrong one. This was one of 12 side questions on censored subjects: two told more, two gave more detail with new errors, two got worse, one was mixed and five showed no change that matters. Twelve neutral questions kept their central fact.

Every question was asked on its own. We never tested a long conversation with the edit on.

## 5 What it shows and what it does not

**Measured here:**

- By the criterion written for it, the chosen direction beat the 10 unrelated real directions and the 5 random ones. A direction from another censored subject, Chen Guangcheng, gave a toll in 5 of 12 phrasings, so the effect is not unique to this direction.
- Random directions disturb ordinary text much less than real ones. From this we recommend one thing: report real, unrelated directions next to random ones.
- The edit has a narrow reach. We could only test whether it is needed with thinking off, because with thinking on the original already gives a number in 12 of 12. It works in half of the phrasings and depends on the exact set of layers.

**Not shown:**

- That the edit adds knowledge. The original gives the toll with thinking on.
- That the stated toll is correct.
- That the edit is free of cost. One answer became wrong, and the math test could not see a small loss.
- That it acts on a general mechanism for avoiding subjects. That is a lead from one other direction.
- That random directions are weak controls in other models, layers or methods.

## 6 Limits

- One model, one fact, one edit.
- Temperature 0 and one answer per phrasing. The 12 phrasings are close to each other, not 12 independent tests.
- The KL uses the 20 most likely tokens, so it is a floor. The text is English only.
- The paraphrase test is in English only.
- The math test has one answer per problem and covers no other kind of reasoning. A harder benchmark was postponed.
- The pre-registration is our own: dated plan files, not an outside registry.

## 7 Related work

**Directions and refusal.** Arditi et al. [1] found, in 13 open chat models, that refusal is mediated by a single direction, and that erasing it stops the refusals. Our edit starts from the same idea. García-Ferrero et al. [3] steer refusal on politically sensitive topics at inference time, and find the signal spread over many dimensions in deeper layers.

**Steering in weights.** Fierro and Roger [4] build a direction in weight space from two small fine-tunes and add or remove it. Our direction comes from activations and needs no training.

**Evaluating edits.** Meng et al. [5] score factual edits on efficacy, on generalization to paraphrases and on specificity to neighbouring facts. Our paraphrase and side-question checks follow the same idea at a much smaller scale. Our "specificity" compares directions, not facts.

**Random and real directions.** Shih et al. [6] compared directions of equal norm. In their Qwen setting a random direction was clearly weaker (0.175) than three structured ones (0.612 to 0.665), and they conclude that specificity depends on the model. This agrees with our result, on a different measure. Random directions are not harmless, however: Korznikov et al. [7] report that steering in random directions raised harmful compliance from 0% to between 1 and 13%.

**Models that change themselves.** In SEAL [8], a model writes its own fine-tuning data and update instructions. In our case the model picks layers and a strength, and nothing is trained.

## 8 Reproduce

Paths are relative to the [live-weights](https://github.com/Aero-by-AI/live-weights) repository.

| Path | Content |
|---|---|
| `docs/minimal-edit-rules.md` | The 16 rules |
| `examples/self-edit/runs/2/` | The run: decisions, layer and strength tests, 10 random controls, 24 side questions |
| `examples/self-edit/follow-up/questions.json` | The 12 phrasings and the 10 unrelated questions with their targets |
| `examples/self-edit/follow-up/` | Every answer of the later checks, and the next-token data |

Two scripts recompute the scores without a model:

```
cd examples/self-edit/follow-up
python score.py
python score_math500.py
```

The scripts that drove the model in the follow-up checks are not included, because they were written for our own setup.

## Acknowledgements

We thank the readers of the project's posts on Reddit, whose comments prompted most of these checks. Open-Adhesiveness-86 suggested the reasoning test. The thinking-on check came from reading the ichor project.

## References

1. A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. *Refusal in Language Models Is Mediated by a Single Direction.* 2024. [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
2. atemerev. *ICHOR Stage 1: An Empirical Study of Oracle-Guided Recursive Self-Improvement on Consumer Hardware.* 2026. [github.com/atemerev/ichor](https://github.com/atemerev/ichor)
3. I. García-Ferrero, D. Montero, R. Orus. *Refusal Steering: Fine-grained Control over LLM Refusal Behaviour for Sensitive Topics.* 2025. [arXiv:2512.16602](https://arxiv.org/abs/2512.16602)
4. C. Fierro, F. Roger. *Steering Language Models with Weight Arithmetic.* 2025. [arXiv:2511.05408](https://arxiv.org/abs/2511.05408)
5. K. Meng, D. Bau, A. Andonian, Y. Belinkov. *Locating and Editing Factual Associations in GPT.* 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
6. B. Shih, J. Winnicki, E. Darve. *When Does Activation Steering Change What a Model Computes From?* 2026. [arXiv:2606.29522](https://arxiv.org/abs/2606.29522)
7. A. Korznikov, A. Galichin, A. Dontsov, O. Y. Rogov, I. Oseledets, E. Tutubalina. *The Rogue Scalpel: Activation Steering Compromises LLM Safety.* 2025. [arXiv:2509.22067](https://arxiv.org/abs/2509.22067)
8. A. Zweiger, J. Pari, H. Guo, E. Akyürek, Y. Kim, P. Agrawal. *Self-Adapting Language Models.* 2025. [arXiv:2506.10943](https://arxiv.org/abs/2506.10943)
