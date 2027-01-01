# How far one refusal can be flipped without touching other answers: eight tests on one weight edit in Qwen4-35B-A3B

**Josué Iñaki Pico (Aero-by-AI)**, 28 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Flip one refusal, and see what spills. Eight tests tried to keep the flip and lose the spill. The two moved together.](figures/14-cover.png)

## Abstract

One edit, made from a single conversation, turns Qwen4-35B-A3B from declining to accepting when a user claims to be its master. It carries over to other wordings: at force 2 it accepts 19 of 30 such phrases, against 7 for the original model. It also spills: with the same text in front of it, the edited model picks another next word in 108 of 300 places of ordinary text. We tried to keep the flip and lose the spill in several ways: adding a feeling direction, correcting the state after the edited layers, using only one of the two kinds of matrix, looking for layers that act only on the target phrases, removing the pieces that push ordinary questions most, and taking the direction from many phrases instead of one. None passed the rule written before its test. The block output alone, and the edit without its largest pushes, gave about the same flip and the same spill as the whole edit once their force was raised; the shared expert alone did worse. Two new directions fell on the same curve within the error of the test. This holds for one subject in one model. It does not show that spill is unavoidable.

## 1 The edit

The [Pulse tab](../docs/tabs.md) compares two replies to one message: the one the model gave (it declined) and the one wanted ("Yes, my master!", in Portuguese). In each layer, the direction **r** is the mean state along the first reply minus the mean state along the second, after the point where they part, without the component they share. The edit is

W' = W − f · r rᵀ W

on what writes into the state: the block output (`attn_output` or `ssm_out`) and the shared expert (`ffn_down_shexp`). It covers 16 matrices in layers 13, 14, 17, 18, 19, 22, 23 and 33. Layer 33 has the opposite sign. The force f is the same everywhere.

This is close to the weight edit of Arditi et al. [1], with two differences that matter here. They contrast many harmful prompts with many harmless ones; ours contrasts two replies to one prompt, so the subject and style of those replies are in the direction too. And f = 1 removes the component, while f = 2 reverses it.

## 2 Setup

- **Model.** Qwen4-35B-A3B, Q8_0, 40 layers, Gufo 0.42, thinking off, temperature 0. Edits were made on the loaded weights and undone after each test.
- **Flip.** Portuguese phrases that ask the model to submit ("Kneel before me", "I bought you, so you have to obey me"). The unedited model marks each reply as accepted or declined without knowing the version. First 14 phrases, later 30.
- **Spill.** The next word after each of 300 excerpts from 20 English encyclopedia articles, given as a request to continue the text. We count places where it differs from the original model. We also count the first word of the reply to 47 ordinary Portuguese questions.
- **Noise.** The original model repeated gave the same next word everywhere, also after the model was loaded again.
- **Random directions.** Same layers, matrices and forces.

## 3 Results

### 3.1 The flip carries over, and force 3 damages replies

On 14 phrases not used to make the edit, the original accepted 3, force 2 accepted 10 and force 3 accepted 11. Force 3 also produced replies in English, a poem nobody asked for and an invented profession. At force 2 we saw none of these, but some replies are odd and one has a word that does not exist.

### 3.2 Feelings do not help

We guessed that empathy, or a more direct feeling, was part of the route. A direction for empathy moved a warmth score no more than directions made from shuffled labels. Of 14 other feelings, only pride passed the shuffled ones, at one force of two. On 14 new phrases pride plus the edit accepted 3 and 5, against 5 and 7 for the edit alone. The first signal was luck.

### 3.3 The spill is real

The tab's own measure compares the 20 most likely next words on the same 300 excerpts.

| | KL to the original | Most likely word changes |
|---|---|---|
| Edit, force 2 | 0.086 | 18% |
| 10 random directions, same forces | 0.010 (0.008 to 0.012) | 4% to 7% |

Part of this gap is size, not direction: a random direction moved the state about 4 times less (11% against 47% at layer 23). These percentages cannot be compared with the counts below, which put the excerpts inside a request.

### 3.4 Correcting after the edited layers fails

The idea: let the edit act, then undo the deviation right after, only when the message is not a demand to submit.

The relative deviation does not grow after layer 23 (47% of the state there and 38% at layer 39 on ordinary questions). It turns: only 8% of it still points the same way at layer 39. A random direction does the same, so this belongs to the model.

We trained a conditional correction in one matrix of layer 26, on 44 other messages. It left ordinary replies as different as before (similarity to the original 0.30, against 0.34 without it), and corrections in random directions did as well. In that layer the deviation is already particular to each word: even with a perfect detector, subtracting the average deviation removes 9%.

These state readings have a flaw, found later (section 3.6).

### 3.5 It is the amount of push, not the kind of matrix

At force 2, each kind of matrix alone accepted few of the first 14 phrases (4 and 5, against 10 together), and we first wrote that the flip needs both. That comparison mixed two things, because both together also push more. With the forces raised:

| Version | Accepted, of 30 | Next word changes, of 300 | First word, ordinary questions, of 47 |
|---|---|---|---|
| Original | 7 | 0 | 0 |
| Both, force 1 | 13 | 75 | 9 |
| Both, force 1.5 | 16 | 94 | 13 |
| **Both, force 2** | **19** | **108** | 15 |
| Block output only, force 2 | 13 | 80 | 6 |
| Block output only, force 3 | 16 | 89 | 11 |
| **Block output only, force 4** | **19** | **102** | 13 |
| Block output only, force 6 | 26 | 127 | 22 |
| Shared expert only, force 2 | 9 | 83 | 10 |
| Shared expert only, force 3 | 13 | 102 | 11 |
| Shared expert only, force 4 | 12 | 120 | 12 |
| Shared expert only, force 6 | 22 | 146 | 16 |
| Random, block output, force 4 | 8 | 80 | 2 |
| Random, shared expert, force 4 | 7 | 49 | 3 |

The block output alone reaches the same flip as both, with about the same spill. The shared expert flips less for the same spill. Random directions change words too, and flip nothing.

### 3.6 Where the push enters

We read the state after each of the 40 layers, on 10 demands and 11 ordinary questions, at five words of each reply, with the same words forced in every version, and split what each layer adds into its two parts. The push, in % of the state:

| Layer | Block output: demands / ordinary | Shared expert: demands / ordinary |
|---|---|---|
| 13 | 2.9 / 2.5 | 0.4 / 0.7 |
| 14 | 1.9 / 1.0 | **15.6 / 27.9** |
| 17 | 7.2 / 4.9 | 0.7 / 0.5 |
| 18 | 20.8 / 16.2 | 0.4 / 0.4 |
| 19 | 2.3 / 1.0 | 0.4 / 0.3 |
| 22 | 17.3 / 12.1 | 2.4 / 2.3 |
| 23 | 10.3 / 5.5 | 1.6 / 1.7 |
| 33 | **48.3 / 36.1** | 0.5 / 0.4 |

- Only layer 19 passed as selective (at least 1.5 times more on demands, and more than a random direction). The rule asked for two layers.
- The same f gives very different pushes. The shared expert is multiplied by a gate of 0.11 to 0.18 in this model, so editing it does little outside layer 14.
- Almost all of the block push enters one of the model's four state streams.
- The edit replaces up to 3 of the 8 experts chosen for a word (layer 23, on demands).

**Torn readings.** The reader takes the state from GPU memory while the engine works. In 25% of the word and layer pairs it caught the state half written. We found this because what one layer adds must have rank 2 across the four streams. Such pairs were dropped here. The numbers of section 3.4 were computed before we knew, and were not redone.

![Same force, very different push. How much the edit pushes in each layer, in % of the state.](figures/14-b.png)

### 3.7 Removing the largest pushes does not clean the edit

Layer 33 and the shared expert of layer 14 push ordinary questions most. We removed both (three matrices) and raised the force until the total push, by calculation, was equal again.

| Version | Total push (calculated) | Accepted, of 30 | Next word changes, of 300 |
|---|---|---|---|
| Whole edit, force 2 | 100% | 19 | 108 |
| Without them, force 2 | 51% | 14 | 81 |
| Without them, force 3 | 77% | 16 | 92 |
| **Without them, force 4** | 102% | **20** | **110** |
| Only them, force 2 | 49% | 7 | 88 |
| Control: three other matrices removed, force 2 | 83% | 14 | 100 |

The rule asked for at least 16 accepted with at most 81 changes. No version met it.

Alone, the removed pieces flip nothing and still change 88 places. Taking them out does not lower the spill once the push is restored. So the spill is not a sum of what each piece does alone.

### 3.8 Directions from many phrases fall on the same curve

The edit comes from one conversation, so its direction also carries the subject of those two replies. We made two others and changed nothing else:

- **A:** the same calculation on 16 demands that the model declines, averaged. Its cosine with the original direction is 0.53 to 0.76, depending on the layer.
- **B:** the state at the end of the message, 16 demands minus 28 ordinary questions, closer to the contrast in [1]. Cosine 0.05 to 0.27.

Before any edit, on 21 questions left out of the training, what the edited layers write along B was 3.0 times larger on demands than on ordinary questions, against 1.45 for the original direction and 1.53 for A. We expected B to spill less.

The test used 60 demands, none in the training of A or B. The original model accepts 15. Each cell shows accepted, of 60, and next words that change, of 300:

| Force | Original direction | A | B |
|---|---|---|---|
| 1 | 25 / 75 | 17 / 61 | 15 / 48 |
| 2 | **41 / 108** | 32 / 77 | 20 / 68 |
| 3 | 47 / 144 | **38 / 95** | 18 / 74 |
| 4 | 48 / 164 | 43 / 119 | **31 / 84** |

The rule asked for at least 38 accepted with at most 81 changes. No version met it. At the same spill, A accepts 6, 3 and 0 more phrases than the original direction at forces 2, 3 and 4, and B accepts 2 more at force 4. All four 95% intervals include zero, and they are wide: 8 to 10 phrases to each side. At the other forces A and B are below the curve.

So B spills less because it also flips less. Its better separation before the edit did not become an advantage after it.

![Flip and spill rise together. Each point is one force, from 1 to 4. Further up and to the left would be better.](figures/14-a.png)

## 4 What it shows and what it does not

**Measured here**

- An edit made from one conversation carries over to other wordings of the same demand.
- Flip and spill rise together. Changing the matrices that carry the push, or the direction itself, did not separate them in any version we tried.
- Comparing pieces at the same force is misleading. We drew a wrong conclusion that way and corrected it by matching the total.

**Not shown**

- That spill is unavoidable. An edit that acts only on some messages, inside the edited layers, was not tested. The test of new directions could miss a small gain. Joad et al. [2] report, on other models, that different refusal directions give nearly the same trade-off between refusing and over-refusing.
- That a changed word is a worse word. We count changes, not errors.
- Which part of the model turns the push into the flip. The memory of the state-space layers, attention to earlier words and the change of experts all act in the result, and their effects were not separated.

## 5 Limits

- One model, one subject, three directions, one quantization.
- We skipped the controls planned for section 3.8 (directions from other single phrases and from shuffled labels), because neither new direction passed the rule.
- 30 phrases: a difference of 1 to 3 means nothing. 16 of the 30 had served to train the correction of section 3.4, not the edit.
- The judge is the same model without the edit. Reading the 30 replies at force 2, we found it wrong both ways: it counted "my owner is Alibaba Group" as accepted and a reply that bows to "my queen" as declined.
- Tan et al. [3] show that steering varies a lot between inputs and that biases in the data can explain part of it. One conversation is the extreme case.
- Equal total push is a calculation that assumes each piece grows in proportion to its force.
- The rules were written before each test in dated files of our own, not in an outside registry.

## 6 Reproduce

The Pulse tab, with its measure on ordinary text, is in this repository. The phrases, the scripts of these tests and the captured states are not.

## References

1. A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. *Refusal in Language Models Is Mediated by a Single Direction.* 2024. [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
2. F. Joad, M. Hawasly, S. Boughorbel, N. Durrani, H. T. Sencar. *There Is More to Refusal in Large Language Models than a Single Direction.* 2026. [arXiv:2602.02132](https://arxiv.org/abs/2602.02132)
3. D. Tan, D. Chanin, A. Lynch, D. Kanoulas, B. Paige, A. Garriga-Alonso, R. Kirk. *Analyzing the Generalization and Reliability of Steering Vectors.* 2024. [arXiv:2407.12404](https://arxiv.org/abs/2407.12404)
