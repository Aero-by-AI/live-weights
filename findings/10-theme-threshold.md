# Which words belong to a theme: centre versus thread in the word tables of Qwen4-35B-A3B

**Josué Iñaki Pico (Aero-by-AI)**, 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Where does a theme end. Walk from word to word and you leave the theme. Look at its centre and you do not.](figures/10-cover.png)

## Abstract

We asked at which similarity the words of one theme hang together in Qwen4-35B-A3B, and whether that threshold depends on the theme. We read the input and output word tables from the model file; the model did not run. Each theme has its own threshold: two halves of the same theme agree (r = 0.79 and 0.78), and drawn words do not (0.09 and 0.21). In a first set of 32 themes our pre-written criterion for a formula failed on one of the two tables. After two exploratory corrections we locked the formula, threshold ≈ cohesion + 0.025 for eight words, and tested it on 29 new themes. It removed 69% and 65% of the error on the two tables. The formula is mostly the geometry of points around one centre, not something special to this model. The practical result is about rules: similarity to the centre of a theme tells members from non-members with 96% balanced accuracy and one threshold for all themes, while following the strongest thread from word to word leaves most themes before they close.

## 1 Question

If you start at one word and walk to its closest neighbours, when do you leave the theme? A single similarity threshold for the whole table would be convenient. We tested whether it exists, and what sets it.

Each result is marked **pre-registered** (criterion written before measuring), or **exploratory**.

## 2 Setup

- **Vectors.** `token_embd` (input) and `output` (output) of the Q8_0 file. The mean of the vocabulary is removed and each vector is set to unit length.
- **First set.** 32 themes, 731 English words, chosen by hand before any measure. A word found in two themes was dropped, and so was one that is not a single token.
- **Second set.** 32 new themes with none of the earlier words. 29 had at least 16 words and were kept.
- **Threshold.** Threads (cosines) enter from the strongest to the weakest. The threshold is the strength at which 80% of a group of eight words hangs together. This is single-linkage clustering.
- **Cohesion.** The mean cosine between the words of the theme.
- **Separate halves.** Threshold and cohesion are read on different words of the theme. Pairs that share their first four letters are not allowed to form a thread, so spelling does not pass for meaning. In the cohesion they entered as -1 instead of being skipped, which lowers it a little; see section 5.
- **Error removed.** How much of the squared error of guessing one value for all themes disappears, on themes left out.

## 3 Results

### 3.1 First set

| Question (pre-registered) | Input | Output | Passed |
|---|---|---|---|
| Each theme has its own threshold (halves agree, r > 0.5) | 0.79 | 0.78 | yes |
| Cohesion sets it (removes at least 50% of the error) | 57% | 40% | **no**, the output table fell short |

Themes made of drawn words gave r = 0.09 and 0.21.

Two things were in the way (**exploratory**). Frequent English words share one direction, whatever they mean; we took it out. This is in line with Mu et al. [1], who remove a common mean and a few dominating directions from word vectors. And "months and days" is two groups under one name: its cohesion is high, but the web closes only through the weak bridge between them. Without these two, cohesion removes 71% and 69%.

### 3.2 The formula on new themes

The formula, the common direction and the centre threshold were locked in a file before the new words were read.

    threshold ≈ cohesion + 0.025      (groups of eight words)

The locked file holds one line per table: 1.03 × cohesion + 0.024 for the input and 1.09 × cohesion + 0.015 for the output. The table below tests those two lines. The short form above removes 70% and 67%.

| Criterion (pre-registered) | Input | Output | Passed |
|---|---|---|---|
| The locked formula removes at least 50% of the error | 69% [36, 82] | 65% [20, 81] | yes |
| Two themes joined as one fall below the formula (AUC at least 0.80) | 0.65 | 0.61 | **no** |
| One threshold on the similarity to the centre is right at least 95% of the time | 96.0% | 96.2% | yes |

Brackets are 95% intervals over themes. Predicting one half's threshold from the other half's removes 59% and 56%, so the formula does as well as these words allow. On drawn words it is worse than guessing the mean.

**A correction.** Our first script for this step read threshold and cohesion from the same words and gave 99% and 97%. Those numbers are inflated. The table has the ones from separate halves. That way of scoring was fixed after we saw the first result, with the same locked lines.

![A formula fixed before passed on new themes. Error removed by "threshold ≈ cohesion + 0.025" on 29 themes never seen, with 95% intervals.](figures/10-b.png)

### 3.3 How compact the themes are (exploratory)

Output table, first set, eight words:

| Threshold | Themes |
|---|---|
| 0.24 to 0.34 | numbers, countries, colours, months and days, cities |
| 0.15 to 0.20 | family, metals, sports, time, animals, first names, professions |
| 0.10 to 0.13 | feelings, music, speech, weather, geography, vehicles, clothes, medicine, body, furniture, motion, plants |
| 0.07 to 0.10 | money, religion, war, foods, mathematics, programming, law, tools |

The threshold also grows with the number of words: 0.11 for 4, 0.14 for 8, 0.17 for 12, 0.18 for 16. A value without its group size means little.

![Some themes are tight, others are loose. Similarity at which the words of a theme hang together, groups of eight words.](figures/10-a.png)

### 3.4 Centre or thread (exploratory)

With all 731 words in, everything becomes one web at 0.21 on the output table and 0.16 on the input table. Only 10 of the 32 themes close before that. The other 22, feelings among them, close only when they are already tied to their neighbours. This is the known chaining of single linkage, seen here in a word table.

The centre does not have this problem. One threshold for all themes is as good as one per theme (97.3% against 97.2% on the output table).

**So:** use the centre to decide who belongs, and the thread to see through which word one theme touches another.

## 4 What it shows and what it does not

**Measured here**

- Themes differ in how tightly their words sit, and the difference is stable across halves of the words.
- A formula fixed in advance predicts the threshold of new themes.
- Similarity to the centre is a good membership rule with a single threshold.

**Not shown**

- That the formula is a discovery about this model. Points we made up around one centre follow nearly the same rule (cohesion + 0.016). What we learned about the model is that most themes behave like one cloud with one centre.
- That it finds sub-themes. It notices two joined groups only when both are compact, such as languages and US states. Two loose ones, such as school and business, go unseen.
- Anything about the model while it thinks. These are single English words in the word tables, not states during a text.

## 5 Limits

- One model, English only, themes and words chosen by the same authors.
- The 0.21 depends on how many words are in the set. More words raise it.
- Accuracy for the centre is the mean of finding members and refusing non-members. In a full vocabulary, refusing has to be much stricter.
- The pre-registration is our own: dated files, not an outside registry.
- "Pronouns" on the output table is the largest miss of the formula among the new themes (+0.037). Part of it is the -1 described in section 2: pronouns share many beginnings (your, yours, yourself). Skipping those pairs brings the miss to +0.025 and leaves the 69% and 65% as they are. The rest has no explanation.

## 6 Reproduce

The scripts and the vectors are not in the public repository yet. Everything here comes from the two word tables of the GGUF file and needs only a CPU.

## References

1. J. Mu, S. Bhat, P. Viswanath. *All-but-the-Top: Simple and Effective Postprocessing for Word Representations.* 2017. [arXiv:1702.01417](https://arxiv.org/abs/1702.01417)
