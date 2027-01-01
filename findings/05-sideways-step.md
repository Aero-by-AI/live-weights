# Shuffling rows of one matrix in a running model: the answers move both ways before the model gets worse

Josué Iñaki Pico (Aero-by-AI), 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Different before it is worse. We shuffled rows of one matrix while the model ran, and watched the next word.](figures/05-cover.png)

## Abstract

We shuffled rows of one weight matrix of a language model while it ran, and read how the chance of the real next word changed at 448 places in ordinary text. With 16 to 512 of the 2,048 rows shuffled, about 9 in 10 places moved, as many up as down, and the model was not worse on the whole: the mean loss stayed within its error at every one of those four sizes. With 1,024 and all 2,048 rows shuffled, the model did get worse, by 0.33 and 0.64 in log chance, which is 4.4 and 6.5 times the error. How far a place moves grew in step with the size of the edit. The mean loss did not: it was absent up to 512 rows and present from 1,024 on. The loss hit narrative, feelings and dialogue, and hardly touched facts and code. The rule that reads these curves was written before the run. This is one matrix, one random order of its rows, one model and one machine. The idea that a trained model loses nothing at first order is old [1, 2], and it is known that compressed models change many answers while the score stays the same [3, 4]. What we add is the measurement on a live quantized model, place by place.

## 1. Context

live-weights is a public tool that attaches from outside to an inference engine that is already running. It reads and changes the quantized weights in GPU memory. The file on disk is not touched.

We were building a test bench for edits: damage a matrix in secret, then let a search find the repair by looking only at scores. The bench could not start, because the damage did not show. Shuffling up to 1,024 rows of a matrix in four different layers left the mean score within its error. So we asked a simpler question first: does a random edit make the model worse, or only different?

All tests ran on one machine:

- AMD Strix Halo with Radeon 8050S integrated graphics and unified memory
- Ubuntu 26.04.1 LTS, Gufo 0.42 (HIP/ROCm)
- Qwen4-35B-A3B in Q8_0, 40 layers

## 2. The hypothesis, and the rule written before the run

**Hypothesis ("a step sideways").** A trained model sits at a balance. For each word an edit helps or hurts, and over all words it adds up to nothing. Real harm only comes at second order.

This is the assumption behind second-order pruning: after training the first-order term of the loss change is taken as zero, and what remains is quadratic [1, 2]. It is not our idea. We wanted to see it, or see it fail, on a model that is running.

The rule below is in the header of the script, written before the first reading.

- **It predicts:** with small edits the places move while the mean stays within its error; about as many places get better as worse; the mean loss grows about twice as fast as the movement, in log-log slope.
- **It falls if:** the mean loss is already firm (3 errors or more) at the small sizes where the places move, and it grows at the same pace as the movement.
- **Verdict "sideways":** at least two sizes where the places move and the mean stays under 3 errors, with 40% to 60% of the moved places getting better there.

## 3. Method

**The edit.** The matrix is `blk.5.ssm_out.weight`, the output matrix of the recurrent block of layer 5, with 2,048 rows. One random order of the rows is drawn once. For a size k, the first k rows of that order are shuffled among themselves, and every one of them ends in a new place. Raw bytes move; nothing is quantized again. The sizes are 16, 64, 256, 512, 1,024 and 2,048 rows. They are nested: each size contains the rows of the smaller ones.

**The size of the edit.** We report it as a distance between weights: the root of the sum of squared differences, on the decoded numbers. It was 9.2, 18.4, 36.8, 52.1, 73.5 and 104.3. The squared distance per shuffled row was the same at every size (5.2 to 5.3), so the distance grows with the square root of the number of rows.

These are not small edits. If the rows were unrelated to each other, a full shuffle would be at 1.41 times the norm of the matrix, which puts that norm near 74. By that estimate the smallest edit is about 12% of the matrix and the largest about 141%. We did not measure the norm of the matrix itself.

**The ruler.** 56 passages of ordinary text, 7 of each of 8 kinds: narrative, dialogue, facts, code, feelings, step-by-step instructions, reasoning, and text in English. The code has comments in English; the other six kinds are in Portuguese. The passages were written for this test with an AI assistant. Each passage is cut at 8 places, which gives 448 places.

At each place the model receives the text up to the cut, with no chat frame, and returns one token with the 20 most likely tokens and their log chances. The score of the place is the log of the summed chance of the offered tokens that begin the real continuation. If none of the 20 does, the score is the lowest offered log chance minus 1. Sampling penalties are off and the prompt cache is off.

**The two curves.** For each size:

- **Movement** is the median, over the 448 places, of the absolute change in score.
- **Net** is the mean of clean score minus edited score. Above zero means the model got worse.

**The error.** Eight places come from the same passage, so they are not independent. The error of the net in this note is taken over the 56 passage means. The script's own rule took it over the 448 places, which gives slightly smaller errors (it read 4.8 and 7.3 where this note says 4.4 and 6.5). The verdict is the same either way.

**Order of work.** The clean model is read. Then, for each size: edit, read the 448 places, put the weights back, rest 20 seconds. Readings are 0.15 seconds apart. At the end the clean model is read again and GPU memory is compared with the file.

A first attempt, with no pauses, ended when the machine reset during the first size. The cause was not established. Nothing from that attempt is used here.

## 4. Results

**Checks.** After the run the weights were back and GPU memory matched the file. The second clean reading gave the same score at every one of the 448 places (difference 0.0), so the readings repeat and the movement below is not reading noise. No reading was refused. The clean score was −2.259 on average, and the real next word was among the 20 offered at 89.7% of the places.

| Rows shuffled | Size of the edit | Movement (median) | Got better | Got worse | Net | Error | Net in errors |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 9.2 | 0.075 | 46% | 45% | +0.008 | 0.016 | 0.5 |
| 64 | 18.4 | 0.087 | 45% | 46% | +0.010 | 0.019 | 0.5 |
| 256 | 36.8 | 0.169 | 45% | 50% | +0.024 | 0.036 | 0.7 |
| 512 | 52.1 | 0.183 | 44% | 52% | +0.016 | 0.047 | 0.3 |
| 1,024 | 73.5 | 0.460 | 38% | 59% | +0.327 | 0.074 | 4.4 |
| 2,048 | 104.3 | 0.904 | 32% | 65% | +0.639 | 0.098 | 6.5 |

Scores are natural logs. A movement of 0.075 multiplies or divides the chance of the real word by about 1.08, and 0.90 by about 2.5. The places that did not move at all were 8%, 9%, 6%, 4%, 3% and 2% of the 448.

**Verdict by the rule: sideways.** In 4 of the 6 sizes the places move and the net stays within its error, and there 48% of the places that moved got better.

**Measured:**

- Up to 512 rows, the edit changes almost every place and the model is not worse on the whole. The largest net in that range is 0.024 with an error of 0.036.
- The movement grows in step with the size of the edit: the log-log slope is 0.99.
- From 1,024 rows on, the model is worse. A net of 0.33 multiplies the chance of the real word by about 0.72 on average, and 0.64 by about 0.53.
- As the net appears, the balance breaks: the share that got worse goes from about half to 59% and 65%. The real word is also among the 20 offered less often (at 86.4% and 81.7% of the places, against 90% to 91% at the smaller sizes).

**The pace of the net.** The rule could not fit it, because it needs three firm sizes and there are two. Computed after the run from those two: the net grows with slope 1.92 against the size of the edit, close to the 2 the hypothesis predicts. That is the same as saying the net doubled when the number of rows doubled.

But the smaller sizes do not sit on that line. Carried down from the largest size, it predicts 0.08 at 256 rows and 0.16 at 512. We measured 0.024 and 0.016, which is 1.5 and 3.0 errors below. So in this run the harm is not a smooth quadratic. It is absent up to 512 rows and present from 1,024 on.

**Hypothesis:** the rows that entered between 512 and 1,024 in this order matter more than the earlier ones. The sizes are nested, so this run cannot separate "more rows" from "these rows".

**Where the harm falls.** With all 2,048 rows shuffled, by kind of text (7 passages each, so the errors are wide):

| Kind of text | Clean score | Net | Error | Movement (median) |
|---|---:|---:|---:|---:|
| Narrative | −2.65 | +1.20 | 0.33 | 1.66 |
| Feelings | −2.59 | +1.07 | 0.28 | 1.12 |
| Dialogue | −2.56 | +0.79 | 0.16 | 0.93 |
| Reasoning | −2.63 | +0.67 | 0.39 | 0.86 |
| Instructions | −1.65 | +0.65 | 0.27 | 1.06 |
| English | −2.06 | +0.48 | 0.22 | 0.79 |
| Facts | −1.29 | +0.18 | 0.08 | 0.30 |
| Code | −2.64 | +0.06 | 0.16 | 0.49 |

Narrative, feelings and dialogue are firm (3.7, 3.8 and 4.9 errors). Code is within its error, and its clean score is as low as that of narrative, so it was not spared for being easy. With 1,024 rows the order is similar: narrative +0.66, feelings +0.62, reasoning +0.53, instructions +0.46, dialogue +0.38, and facts and code at or below zero.

![It moves first, and only later gets worse. Rows of one matrix shuffled while the model runs. Change in the log chance of the real next word, 448 places.](figures/05-a.png)

![The loss does not hit every text alike. All 2,048 rows shuffled. Loss in log chance, with one standard error.](figures/05-b.png)

## 5. What this does not show

- **One matrix, one order.** An earlier screen on 128 places shuffled another draw of 1,024 rows of the same matrix and got a net of 0.04 with an error of 0.08. Here 1,024 rows gave 0.33. The two differ by 2.7 errors. Which rows are shuffled seems to matter, and we have not measured how much.
- **Other matrices.** The same screen covered the same kind of matrix in layers 10, 21 and 34, up to 1,024 rows, with no net beyond the error. That is 128 places each, too few to see a small net.
- **Small edits in the strict sense.** The smallest edit here is about a tenth of the matrix. The result says nothing about edits a thousand times smaller, where the first-order argument is cleanest.
- **Other kinds of edit.** A row shuffle keeps every number and changes where it sits. A direction edit, a pruned weight or a rounding error may behave differently.
- **The pace of the harm.** Two firm sizes cannot fix a slope.
- **The ruler.** It looks one word ahead and sees only the 20 most likely tokens. When the real word is not offered the score is a floor, so large losses are cut short. This grows with the edit (10% of the places clean, 18% at the largest size). It does not measure whole answers.
- **The texts.** They were written with an AI assistant, 7 passages of each kind. The differences between kinds rest on 7 passages each.
- **Novelty.** Two quick searches found no measurement like this on a language model. That is not a claim that none exists.

## 6. What it changes for testing an edit

1. **Changed answers are not harm.** Up to 512 rows, 9 in 10 places moved and the model was not worse. Counting how many answers changed says how different the model is, as in [3], not whether it is worse.
2. **Judge by the paired net with its error.** Read the same places before and after, take the mean difference, and take the error over independent texts, not over places of the same text.
3. **Use more than one kind of text.** In this run a ruler made only of facts or of code would have reported almost no harm from an edit that cut the chance of the real word in narrative to less than a third. This agrees with [4], where the top-line score hid which examples were hit.
4. **An edit with no net cannot be found by score.** A search that climbs a mean score has nothing to climb while the model is only moving sideways. A bench that tests such a search needs damage with a firm net first.

## 7. Reproduce

The script, the texts and the raw readings are not in the public repository yet. They are kept with our records, under `pesos/_rascunho/blind_recovery/`:

- `sideways.py`: the edit, the readings, the rule and the verdict
- `blind_recovery.py`: the ruler (`next_tokens`, `chance`) and the row moves
- `texts.json`: the 56 passages
- `strix/out/sideways.json`: every score at every size, and the clean readings

Warning: the test writes to the memory of a live process as root. Run it only on a model you can reload.

## References

1. Y. LeCun, J. S. Denker, S. A. Solla, "Optimal Brain Damage", Advances in Neural Information Processing Systems 2, 1989. https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html
2. B. Hassibi, D. G. Stork, "Second order derivatives for network pruning: Optimal Brain Surgeon", Advances in Neural Information Processing Systems 5, 1992. https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html
3. A. Dutta, S. Krishnan, N. Kwatra, R. Ramjee, "Accuracy is Not All You Need", 2024. https://arxiv.org/abs/2407.09141
4. S. Hooker, A. Courville, G. Clark, Y. Dauphin, A. Frome, "What Do Compressed Deep Neural Networks Forget?", 2019. https://arxiv.org/abs/1911.05248
