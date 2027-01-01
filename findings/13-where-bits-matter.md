# Where extra bits matter in a 3-bit model, and why single-matrix costs fail as a map for 2 bits

**Josué Iñaki Pico (Aero-by-AI)** · December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Three matrices that are worth more. Where a few extra bits help a 3-bit model, and where the map fails.](figures/13-cover.png)

## Abstract

We quantized Qwen2.5-1.5B to 3 bits and asked where a few extra bits help most. The scale below puts the 3-bit model at 0% and the 4-bit model at 100%. Moving three matrices from 3 to 4 bits, for 0.53% more bytes, recovered 18.7% of that gap; three random matrices of the same kind recovered 2.7%. Half a bit more per weight recovered 74.1% when placed by measured sensitivity and 53.2% when placed at random. We then tried to pay for the extra bits by lowering other matrices to 2 bits, at the same total size. It gained nothing. The costs measured one matrix at a time predicted a clear gain. For raising matrices to 4 bits, the real effect was 0.68 to 0.87 of the predicted sum. For lowering them to 2 bits, the real damage was 3.1 to 6.1 times the predicted sum. Two cheap substitutes for measuring did not replace it. This is one small model and one kind of text.

## 1. Question

Quantization stores each weight in fewer bits. The damage is not the same everywhere, so a common idea is to give more bits to the matrices that need them. We asked:

1. How much does a small number of extra bits buy, if placed well?
2. Can the same size be kept, by taking bits from some matrices and giving them to others?
3. Can a cheap estimate replace measuring each matrix?

Mixed precision guided by sensitivity is not our idea [1]. We wanted the numbers, with random controls, on a setup we could check.

This study was done offline, with PyTorch. It does not use the live editor of this repository.

## 2. Setup

- **Model:** Qwen2.5-1.5B, original weights in BF16. We quantize its 196 projections: 7 in each of 28 layers. Layers are counted from zero.
- **Format:** groups of 128 weights, with a scale and a zero point per group.
- **Quantizer:** our own short version of AWQ [2], without clipping.
- **Test:** 128 pages of C4 web text, 64 predicted tokens per page.
- **Calibration:** three separate draws of 128 windows of 512 tokens, from pages that are not in the test. Each result is the mean of the three draws.
- **Machines:** the first runs used an NVIDIA card and the later ones an AMD one. The 3-bit and 4-bit anchors were measured again on the second machine and differed by less than 0.004 nats.

**Damage** D is the mean loss (negative log-likelihood per token) of the quantized model minus that of the original.

**Recovered** Q = 100 × (D of 3 bits − D of the test case) / (D of 3 bits − D of 4 bits).

| | Bytes | D (nats per token) | Q |
|---|---|---|---|
| All 3 bits | 982.7 million | 0.388 | 0% |
| All 4 bits | 1,147.7 million | 0.067 | 100% |

The intervals below are 95% bootstrap intervals over the 128 pages. They cover the choice of pages, not the choice of model.

**Sensitivity.** For each matrix we round only that one, with plain rounding, and leave the rest of the model original. The rise in loss on 16 or 32 calibration windows is its cost at that number of bits. The test pages are not used. To place bits, we take the matrices with the best gain per byte until the budget ends.

Every plan had its predictions written before the run.

## 3. Results

### 3.1 Three matrices

An earlier test had shown that, in three matrices, the first token of the window accounts for more than half of the squared input. They are the `down_proj` of layers 1, 2 and 26. This looks like the massive activations [3] and "super weights" [4] described by others. We raised only these three.

| Raised to 4 bits | Extra bytes | Q [95%] | Q per draw |
|---|---|---|---|
| **Those three** | 0.53% | **18.7%** [15.9; 21.6] | 17.8, 24.9, 13.4 |
| The three most sensitive in each draw | 0.53% | 15.6% [13.5; 17.8] | 15.7, 21.3, 9.6 |
| Three random `down_proj`, mean of 3 picks | 0.53% | 2.7% [1.3; 4.2] | 2.9, 2.6, 2.6 |

More bits in the same three add little: 21.5% at 8 bits and 22.6% with the original weights.

![Three matrices out of 196. Part of the gap between 3 and 4 bits recovered with 0.53% more bytes, with 95% intervals.](figures/13-a.png)

### 3.2 The budget curve

| Extra bits per weight | Extra bytes | Q [95%] |
|---|---|---|
| 0.125 | 2.1% | 43.8% [39.9; 47.7] |
| 0.25 | 4.2% | 51.5% [47.1; 55.7] |
| **0.5** | 8.4% | **74.1%** [70.6; 77.4] |
| 0.75 | 12.6% | 86.7% [84.3; 89.2] |
| 0.5, matrices picked at random | 8.4% | 53.2% |

The random row matters. At half a bit, more than half of the gap comes back with no choice at all. Choosing adds 0.065 nats [0.051; 0.080]. The random row, and one of the three draws of the chosen row, were run on the first machine; the random one is scored against that machine's anchors.

The 0.5 row ranked the matrices by their cost at 3 bits alone, and the other rows by the difference between 3 and 4 bits. We repeated the 0.5 point with the second rule and got the same 74.1%.

![How much each extra bit buys. Part of the gap to 4 bits recovered, by extra bits per weight.](figures/13-b.png)

### 3.3 Same size: nothing gained

We let each matrix be 2, 3 or 4 bits, with the total bytes of the 3-bit model. Depending on the draw, 15 to 25 matrices went down to 2 bits and 48 to 67 went up to 4.

- **Predicted by the sum of the single costs:** 0.119 to 0.159 nats better than plain 3 bits.
- **Measured:** 0.002 nats better [−0.018; 0.022]. That is no difference.

We then ran each half alone, with everything else at 3 bits.

| Draw | Raised to 4 bits: real gain / predicted | Lowered to 2 bits: real damage / predicted |
|---|---|---|
| 1 | 0.68 [0.56; 0.80] | 3.14 [2.56; 3.75] |
| 2 | 0.87 [0.75; 0.99] | 6.06 [5.21; 6.94] |
| 3 | 0.77 [0.64; 0.91] | 5.35 [4.60; 6.10] |

The map made one matrix at a time was usable for giving bits. For taking them away it was far too optimistic.

**What this ratio is not.** It is not a clean measure of how matrices interact. The single costs and the combined runs differ in four ways: the rest of the model (original against 3-bit), the rounding (plain against AWQ), the text (calibration against test), and the choice itself. We picked the matrices whose cost looked lowest, and some of those costs were low by luck. We did not separate these causes.

![The map fails when bits are taken away. Real effect divided by the effect predicted from single matrices. 1 means the prediction was right.](figures/13-c.png)

### 3.4 Cheap estimates

We compared each estimate with the measured gain of going from 3 to 4 bits. For the local error the comparison is with the measured cost at 3 bits. Everything is divided by the bytes the change costs. The number is the rank correlation: 1 is the same order, 0 is no relation.

| Estimate | Draw 1 | Draw 2 | Draw 3 |
|---|---|---|---|
| Error in the matrix's own output | 0.16 | 0.03 | 0.23 |
| Gradient, first order | 0.67 | 0.47 | 0.50 |
| Squared gradient (Fisher) | 0.63 | 0.45 | 0.37 |

Placing half a bit by the local error gave 56.4%, close to the random 53.2%. The gradient does better, but it did not reach the 0.6 we had asked for in two of three draws, so we did not build a model from it.

Measuring each matrix with the rest at 3 bits, instead of original, did not help either: 44.1% against 43.8% at 0.125 bit, 53.6% against 51.5% at 0.25 and 69.6% against 74.1% at 0.5.

## 4. Predictions that failed

- We expected the same-size mix to gain more than 10% of the damage. It gained nothing.
- We expected the local error to rank the matrices (0.6 or more). It did not.
- We expected 55% or more at 0.25 bit. It was 51.5%.
- We expected that ignoring the first token would not matter for AWQ. It made it worse, by 0.025 nats [0.014; 0.037]. In our GPTQ [5] version it helped a lot. That version was tuned on the test pages, so we give no number for it.
- We expected measuring in the 3-bit context to win by 5 points. It did not.

**One correction.** The first report of the ratios in 3.3 divided by the wrong sum: the full cost of each matrix, not the difference from its cost at 3 bits. The measured losses were right. The table uses the corrected sum.

## 5. Limits

- One model of 1.5 billion parameters, not a mixture of experts. Nothing here was tested on a large model.
- Plain scalar groups of 128. Trellis or K-quant formats may behave differently.
- Loss on English web text only. No code, chat, long context or benchmark questions.
- The same 128 test pages were used in every step. No choice of matrices used them, but we saw results on them before planning the next step. There is no final set that stayed closed.
- Three calibration draws. The ratios for 2 bits vary by a factor of two between them.
- Bytes are counted from the format (weights, scales and zero points of the 196 projections), not from a file on disk.
- The 2-bit test had no random control, so we cannot say how much of the damage comes from which matrices were picked.

## 6. What we take from it

- With very few bytes to spare, look first for matrices ruled by a single token. Here three of them were worth 18.7% of the gap.
- Always show the random placement next to the chosen one.
- Do not trust a sum of single costs when going down to 2 bits. Measure the combination.

## 7. Related work

These are third-party works, cited for the ideas. We did not reproduce their numbers.

1. Z. Dong, Z. Yao, A. Gholami, M. Mahoney and others. *HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision.* 2019. https://arxiv.org/abs/1905.03696
2. J. Lin, J. Tang, H. Tang, S. Yang and others. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* 2023. https://arxiv.org/abs/2306.00978
3. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. *Massive Activations in Large Language Models.* 2024. https://arxiv.org/abs/2402.17762
4. M. Yu, D. Wang, Q. Shan, C. Reed and others. *The Super Weight in Large Language Models.* 2024. https://arxiv.org/abs/2411.07191
5. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* 2022. https://arxiv.org/abs/2210.17323

## 8. Reproduce

The scripts, the plans and the loss of every page are not in the public repository yet.
