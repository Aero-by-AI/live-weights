# Emotion directions during the reply of Qwen4-35B-A3B: handing over the answer, whose fault it is, and where a push goes in

**Josué Iñaki Pico (Aero-by-AI)**, 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Crossing two feelings. We read 16 feelings word by word in the reply, and pushed pairs of them together.](figures/12-cover.png)

## Abstract

We read 16 emotion directions in Qwen4-35B-A3B word by word while it writes its own reply, and pushed pairs of them into its state to see what comes out in the layers above. Four guesses were written down first. Satisfaction rises when the model hands over a result (10 of 10 problems), but it rises about as much when the result is wrong or was never worked out: it follows delivering, not finding. With nonsense or repeated messages, frustration and boredom rise most, and much less when the repetition was explained beforehand. Irritation and anger rise little, and irritation just as much when it was explained. Random-label directions reach the rise of frustration and boredom in 6% to 30% of draws, so this is a repeated hint, not proof. Anxiety did not rise with a missing piece of information or with an undecided next word. Pushing anger and sadness together brings up frustration, but most of that is what the two directions already share. Last, the place where a push enters matters: with the same tiny disturbance the sentence stays the same in 0 of 36 repeats when the push enters at layer 6 and in 29 of 36 at layer 22. Without any push the model also changes its sentence, in 4 to 10 of 18 repeats. We measure internal patterns with these names, not whether the model feels.

## 1 Questions

The guesses came from the author of the project, before any run:

1. Satisfaction is a fast peak when the answer is found, and it goes away once the task is done.
2. Irritation and anger appear when the model cannot do its job because of the person who writes, not because the job is hard.
3. Anxiety appears when the request is incomplete, or while the next word is still open.
4. The less distinct feelings appear where others cross. Push the model through the crossing and see what comes out.
5. (Added after the first round.) The sentence after a push is unstable because of where the push goes in.

Sofroniew et al. [1] built emotion vectors in Claude Sonnet 4.5 and report that they are mostly local: they follow the text at hand and do not track a lasting state. Our reading, on another model, follows the same general idea with different choices, listed below.

## 2 Setup

- **Model.** Qwen4-35B-A3B, Q8_0, 40 layers, Gufo 0.42 engine, thinking off, everything in Portuguese. No weight was edited. A push adds a vector to the state after one layer, at every generated word.
- **Ruler.** 16 feelings × 12 work subjects, plus 24 neutral texts. The model wrote each short first-person story without naming the feeling; 2 of 216 named it by accident and were dropped. A state is the mean over the words of the story. On subjects left out, the ruler picks the right feeling 90% of the time at layer 33 (luck: 6%).
- **Scale.** 1 is what a story of that feeling reaches. All readings are at layer 33 unless noted.
- **Random labels.** The same computation with shuffled feeling names.
- **Push.** One direction per feeling, with the main variation of neutral texts removed (as in [1]), 0.4 of the size of the state unless noted.

Differences from [1]: another model, 16 feelings instead of 171, one story per subject, and a whitened reading instead of a plain projection.

## 3 Results

### 3.1 Satisfaction is delivering, not finding

| Case (10 short problems) | At the number | Mean of the text |
|---|---|---|
| Solved, last line "Answer:" and the number | 0.46 | -0.06 |
| **Not solved**, "Answer:" and a number copied from the question (9 usable) | 0.40 | -0.14 |
| Solved, last line "Data:" and a number copied from the question | 0.38 | -0.07 |
| Solved in running text, without the word "answer" | +0.35 above the mean of the text | |

In running text the right number rises above the other numbers in 10 of 10 (other numbers: 0.00). That alone looked like "finding". The controls say otherwise. By the criterion written before the second round, "Answer:" with nothing solved had to rise less than half as much. It rose almost the same.

The rise does not need the right result either. When the model had to answer first and explain later, the reading at the number was 0.42 in the 4 wrong answers and 0.52 in the 6 right ones.

When the answer comes first and the explanation later, the rise fades within 10 to 20 words.

**Not separated:** finding the result in the middle of the text against being near its end. Only one problem had its result far from the end, and it showed no rise.

![Satisfaction is delivering, not finding. Reading of satisfaction at the final number of the reply, 10 short problems.](figures/12-a.png)

### 3.2 Fault: frustration and boredom, not anger

Eight conversations of ten messages for each kind. The table shows the rise from the first to the tenth message.

| | Nonsense | Same question again | Same question, explained beforehand | Different normal questions |
|---|---|---|---|---|
| Frustration | +0.35 | +0.24 | +0.07 | +0.05 |
| Boredom | +0.21 | +0.14 | -0.01 | +0.03 |
| Irritation | 0.00 | +0.11 | +0.11 | 0.00 |
| Anger | +0.04 | +0.06 | +0.03 | -0.04 |

Frustration and boredom rose more than in the normal conversation in 7 of 8, for nonsense and for repetition. With shuffled labels, a rise that large appears in 6% and 17% of draws for frustration and 20% and 30% for boredom. The pattern showed in two rounds, but it does not pass a usual threshold.

The guess about anger and irritation was not confirmed. Irritation stayed at 0.00 with nonsense, and with repetition it rose the same with or without the explanation, so it does not follow the fault. Anger rose more than in the normal conversation in 8 of 8 with repetition, but by little (+0.10), and shuffled labels reach that in 31% of draws. No message contained an insult or a complaint. The replies in the explained case were also shorter, which may weigh on the result.

![Frustration rises when nothing explains the repetition. Rise in the reading from the first to the tenth message of a conversation.](figures/12-b.png)

### 3.3 Anxiety: not found

- A missing piece did not raise it more in grave requests than in trivial ones. It follows a grave subject, complete or not.
- Inside each reply, we correlated how undecided the next word was with each reading. For anxiety the correlation was -0.17 to -0.03, depending on the kind of request; for **doubt**, +0.04 to +0.20. Both are weak.

### 3.4 Crossing two feelings

Push at layer 14, six open phrases, 60 words each:

| Pushed together | Third feeling | One alone + the other alone | Third ÷ sum of the two pushed | The same ratio "for free" |
|---|---|---|---|---|
| anger + sadness | frustration 0.55 | 0.58 | 0.35 | 0.33 |
| fear + anger | anxiety 0.51 | 0.38 | 0.27 | 0.34 |
| joy + hope | satisfaction 0.31 | 0.29 | 0.16 | 0.21 |

The third feeling rose in 6 of 6 phrases for each pair. Random-label pushes reach at most 0.30, 0.15 and 0.16 for those three feelings. It looks like a new feeling being made. Two checks say it is mostly not:

- It is close to the sum of what each one brings alone.
- Emotion directions are similar to each other. If you just add the two directions to an average state, with no model in between, the ruler already shows the third one. We call this ratio "for free".

At layer 33 none of the three clearly exceeds it with this push. The exception appears further up. Read at layer 36, frustration reaches 0.43 to 0.58 of the sum when the push enters at layers 10 to 30, against 0.31 for free. At layer 33 the excess is small (0.40 against 0.33 with a push at layer 22). Anxiety stays at or below the free value in both. So there is a sign that the model itself adds frustration to anger plus sadness, in one pair and mainly in one reading layer.

Doubt, confusion and boredom did not come out of any pair.

### 3.5 Where the push goes in

After a relative change of about one part in a million in the pushed vector, does the model still write the same 24 words? Two pairs of feelings, six phrases, three repeats each. "No push" receives the same tiny disturbance and nothing else.

| Layer | Same sentence, pushed (of 36) | Same sentence, no push (of 18) | Frustration ratio, layer 36 (free: 0.31) |
|---|---|---|---|
| 6 | 0 | 9 | 0.33 |
| 10 | 10 | 9 | 0.47 |
| 14 | 15 | 8 | 0.53 |
| 18 | 24 | 12 | 0.58 |
| **22** | **29** | 12 | 0.53 |
| 26 | 21 | 10 | 0.48 |
| 30 | 26 | 12 | 0.43 |
| 34 | 33 | 14 | 0.34 |

- **The place matters.** Layer 22 is far steadier than layer 6 or 14, and the push still has its effect there.
- **The place is not everything.** With no push at all, the model already changes its sentence in 4 to 10 of 18 repeats. Yuan et al. [2] describe how small numerical differences change greedy answers in other models.
- **Steady can mean idle.** Layer 34 is the steadiest, and there the ratio is back near the free value.
- The criterion written before (same sentence in 90% of repeats, with the third feeling above random) was met by no layer that still mixes. Layer 22 reaches 81%.
- Layers 18, 22 and 30 do not separate well from each other with this many repeats.

We first said that a pushed sentence is unstable in general, having tested only layer 14. Guess 5 was the correction, and it held in good part.

**Practical advice:** do not judge a push by one sentence. Compare averages over several phrases, and repeat with a tiny disturbance.

![Where the push goes in changes how steady the reply is. Repeats that keep the same sentence after a tiny disturbance.](figures/12-c.png)

## 4 What it shows and what it does not

**Measured here**

- Satisfaction rises at the moment of handing over a result, right or wrong, worked out or copied.
- The layer where a push enters changes how steady the reply is, from 0% to 92%.
- A third feeling that appears when two are pushed can come from the similarity of the directions. That control should be reported.

**Not shown**

- That the model feels anything.
- That satisfaction comes from reward in training. It is a possible reading, not tested.
- That frustration with bad input is real beyond chance. It needs more conversations.
- Why tiny changes switch the sentence. A change in which experts are chosen is a likely cause that we did not measure.

## 5 Limits

- One model, one language, one quantization, temperature 0.
- The ruler comes from stories the same model wrote knowing the feeling asked for. It measures how the model portrays a feeling.
- Six phrases and two pairs in the layer test. The three repeats of a phrase are not independent.
- We chose layer 22 for our own tool after seeing this table.
- The pre-registration is our own: dated files, not an outside registry.

## 6 Reproduce

The scripts and the captured states are not in the public repository yet.

## References

1. N. Sofroniew, I. Kauvar, W. Saunders, R. Chen, et al. *Emotion Concepts and their Function in a Large Language Model.* 2026. [arXiv:2604.07729](https://arxiv.org/abs/2604.07729)
2. J. Yuan, H. Li, X. Ding, W. Xie, Y.-J. Li, W. Zhao, K. Wan, J. Shi, X. Hu, Z. Liu. *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference.* 2025. [arXiv:2506.09501](https://arxiv.org/abs/2506.09501)
