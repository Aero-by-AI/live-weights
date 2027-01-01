# How well the sparse-attention indexer of Qwen4-35B-A3B ranks dense attention, in its own layer and four layers ahead

**Josué Iñaki Pico (Aero-by-AI)**, 26 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![Does the small reader pick the right blocks. A tiny indexer chooses what attention should read. We compared its choice with what attention really read.](figures/01-cover.png)

## Abstract

Qwen4-35B-A3B has a small indexer in each attention layer. It picks which blocks of context to read, but our engine uses that choice only above 2,048 positions. We asked whether the indexer ranks attention well below that point, where attention is dense. On 39 texts (26 families, 541 to 1,449 tokens), the best-ranked eighth of the blocks holds 0.583 of the attention mass. The most recent eighth holds 0.308. The difference is +0.2755, 95% interval [+0.2602, +0.2890]. In these short dense contexts, the blocks chosen by the indexer of layer L hold 0.506 of the attention mass of layer L+4, against 0.311 for recency: +0.1950 [+0.1815, +0.2069]. This is similarity between layers, not directional prediction: the reverse direction gives 0.516, and the dense attention of layer L itself gives 0.520. Published training recipes distil this kind of indexer from dense attention, so the same-layer result is a check, not a surprise. We tested one model on one engine, and no speedup.

## 1 Introduction

Sparse attention with a learned selector works in two steps. A cheap indexer scores the context. Then the real attention reads only the best-scored part. In Qwen4-35B-A3B the unit is a block of 4 positions, and the budget is 512 blocks, or 2,048 tokens [1].

Below the budget there is nothing to choose, and attention reads everything. That makes short contexts a good place to test the indexer: we can compute its ranking and compare it with what dense attention really did.

We ask two questions.

- **E1.** Below the budget, does the indexer of a layer rank the dense attention mass of that same layer well?
- **L+4.** How much of the attention mass of layer L+4 do the blocks chosen by the indexer of attention layer L hold, using nothing from layer L+4?

The published recipe for this type of indexer trains it to match dense attention [2]. If this model was trained that way, E1 should pass. But the recipe is written for another model of the same family, and we did not confirm that it was used for Qwen4-35B-A3B.

We mark each statement as **measured** (by us), **third-party** (with a citation) or **hypothesis**. "Fixed before" means written in our project notes before the measurement. It was not deposited in a public registry.

## 2 Setup

**Model.** Qwen4-35B-A3B, Q8_0, in GGUF format. It has 40 layers. Three Gated DeltaNet layers are followed by one attention layer, ten times [1]. The attention layers are 3, 7, 11, ..., 39, so L+4 is the next attention layer. Each has 16 query heads, 2 key/value heads and head size 256. The indexer has 4 query heads and 1 key head of size 128. We read these values in the captured files and checked them against the GGUF metadata; the model card agrees [1].

**Indexer score.** The raw index keys of 4 positions are averaged, normalized and rotated to the block's first position. The score of a block is the sum over the 4 heads of max(0, query · key). Ties keep the older block.

**Engine.** Gufo 0.42.0 on one AMD machine, with a patch that records the state of the attention layers. The patch only reads. The engine selects blocks only past 2,048 positions; the first contest is at 2,052, with 513 blocks for 512 places. All prompts here stay below that, so every pass was dense.

**Texts.** 39 real texts in 26 families: 9 versions of one README in nine languages, 9 pieces of code, 8 of Portuguese prose, 8 of English prose, 3 of mathematics and 2 of structured data. A family is one source document. Lengths run from 541 to 1,449 tokens. The set was fixed before measuring. We used 36,550 query positions per attention layer.

**Validation (measured).**

- In 39 of 39 requests, in both runs, the output with capture was bit-identical to the output without it. Each request generated one token; we compared the token and its log-probabilities.
- In a separate check on the full model, with a prompt of 2,397 positions, the blocks marked by the engine were the ones our code ranks first in 6,400 of 6,400 rows. In 3,460 of those rows blocks really competed.
- That check passed 66 of 72 tests. The 6 failures are all in one control: we required vectors from a neighbouring position to stay below cosine 0.99, and some went above. The right position still beat the neighbour in every vector.
- Below the budget the engine does not compute the index query. We compute it from the captured state and the model's weights. Where the engine does compute it, in that same prompt, the smallest cosine between the two is 0.999998.

## 3 Measure and criterion

Take a query position with B complete blocks, B ≥ 8, and let k = floor(B/8). For each head we add up the dense attention mass on k chosen blocks. The ways to choose are:

| Choice | How the k blocks are chosen |
|---|---|
| Indexer | highest index scores |
| Recent | the k most recent blocks |
| Chance | exact expectation of a random draw: (k/B) × mass on complete blocks |
| Other query | the indexer, with the index query of another position in the same text. That query carries the position rotation of the other position, so content and position change together |
| First block + recent | block 0 and the k−1 most recent |
| Oracle | the k blocks with the most mass, separately for each head |

The indexer gives one ranking for all 16 heads, while the oracle picks per head. The oracle is therefore a ceiling that no shared ranking has to reach.

**Criterion, fixed before.** The primary number is indexer minus recent. We average over positions, heads and layers inside each text, then over texts. The 95% interval comes from 10,000 resamplings of whole families. The test passes if the lower bound is above zero.

**For L+4** the blocks are chosen by layer L, and the mass is read in layer L+4 at the same position. There are 9 pairs (3→7 to 35→39). The criterion, also fixed before, is the same.

## 4 Results

### 4.1 E1: same layer (measured, n = 39 texts, 26 families)

| Mass on k = B/8 blocks | Mean |
|---|---|
| Oracle | 0.682 |
| **Indexer** | **0.583** |
| First block + recent (post hoc) | 0.365 |
| Recent | 0.308 |
| Other query | 0.212 |
| Chance (exact) | 0.110 |

**Primary: +0.2755, 95% interval [+0.2602, +0.2890]. Passed.**

The interval is above zero in 10 of 10 layers and 160 of 160 heads. These intervals are not corrected for multiple comparisons. The margin varies a lot: from +0.1890 (layer 19) to +0.3557 (layer 3) by layer, and down to +0.015 in the weakest head (layer 3, head 2).

![The indexer finds most of what attention reads. Share of the attention mass on one eighth of the blocks, same layer. Mean of 39 texts.](figures/01-a.png)

### 4.2 L+4: next attention layer (measured, same texts, captured again)

| Mass of layer L+4 on k = B/8 blocks | Mean |
|---|---|
| Oracle | 0.674 |
| Indexer of L+4 itself | 0.577 |
| Dense attention of layer L | 0.520 |
| **Indexer of layer L** | **0.506** |
| First block + recent | 0.353 |
| Recent | 0.311 |
| Other query, layer L | 0.187 |
| Chance (exact) | 0.109 |

**Primary: +0.1950, 95% interval [+0.1815, +0.2069]. Passed.**

The interval is above zero in 9 of 9 pairs, from +0.1342 (15→19) to +0.2731 (3→7), and in 143 of 144 heads. In the remaining one (layer 39, head 11) recency wins. The indexer of L keeps 87.6% of what the indexer of L+4 gets, a loss of 0.0715 [0.0685, 0.0747].

### 4.3 Context length (measured)

| Positions | E1: indexer | E1: recent | L+4: indexer of L | L+4: recent |
|---|---|---|---|---|
| 32–127 | 0.341 | 0.151 | 0.276 | 0.153 |
| 128–511 | 0.569 | 0.288 | 0.486 | 0.291 |
| 512–2,047 | 0.651 | 0.359 | 0.574 | 0.362 |

Captured mass grows with length. Our longest text has 1,449 tokens, so the last row does not reach 2,047.

### 4.4 Distance between layers (measured)

| Layers ahead | Pairs | Mass | Same blocks | Minus recent |
|---|---|---|---|---|
| 0 | 10 | 0.583 | 100% | +0.2755 |
| 4 | 9 | 0.506 | 62% | +0.1950 |
| 8 | 8 | 0.469 | 56% | +0.1535 |
| 12 | 7 | 0.442 | 51% | +0.1295 |
| 16 | 6 | 0.410 | 46% | +0.0976 |
| 20 | 5 | 0.398 | 44% | +0.0979 |
| 24 | 4 | 0.393 | 43% | +0.1091 |
| 28 | 3 | 0.377 | 42% | +0.0927 |
| 32 | 2 | 0.385 | 44% | +0.1334 |
| 36 | 1 | 0.451 | 52% | +0.2008 |

Every interval is above zero. The mass falls up to 28 layers and then rises. The far rows rest on very few pairs, and each row has different target layers, so we draw no conclusion from the rise.

![Its choice still helps in later layers. Attention mass held in a later layer, and the part above simply taking the most recent blocks.](figures/01-b.png)

## 5 Controls

**The ranking depends on the query and its position (fixed before).** With the index query of another position, E1 falls from 0.583 to 0.212. The difference is +0.3711 [+0.3570, +0.3889]. A fixed preference for some blocks does not explain the result. The swapped query brings both the content and the position rotation of the other position. This control therefore does not show that the content alone matters: that would need the content swapped with the position kept, which we did not run.

**It is not only recency plus the first block (post hoc in E1).** We added this control after seeing the first E1 result. The indexer picks the first block in 66.6% of the positions, so a cheap rule could have matched it. It does not: the difference is +0.2189 [+0.2025, +0.2345]. For L+4 the same control was fixed before, and gives +0.1525 [+0.1375, +0.1659].

**It is not directional prediction (descriptive, not in the list fixed before).** Using the indexer of L+4 on the attention of layer L gives 0.516, close to the 0.506 of the forward direction. We did not test whether the two directions are equivalent. Neighbouring attention layers choose 62% of the same blocks on average. The simple reading is that nearby layers look at similar places.

**The indexer of L is not the best predictor (fixed before).** The blocks where layer L really put its mass capture slightly more of layer L+4: 0.0147 more [0.0136, 0.0158].

**The two runs agree.** The L+4 run, applied to each layer itself, gives the E1 levels again: 0.5834, 0.3079 and 0.6817 for indexer, recent and oracle.

## 6 What it does not show

- **Scope.** One model, one quantization, one engine, one machine and 39 texts.
- **Only below 2,048 positions.** We did not measure the ranking where the engine really uses it.
- **The budget is ours.** B/8 is not the model's budget. The model keeps 512 blocks.
- **Mass is not output.** We did not remove any block or measure the effect on the answers.
- **No use was tested.** We did not skip, move or pre-compute any work of layer L+4, and we measured no speed.
- **No cause was tested.** *Hypothesis:* the same-layer agreement comes from distillation during training, as in the published recipe [2]. Testing it would need the training history or an indexer trained without that loss.
- **No claim about other models.** *Hypothesis:* models with the same indexer design behave alike. We did not test it.

## 7 Related work

All statements in this section are third-party.

**Learned selection.** DeepSeek Sparse Attention scores tokens with a light indexer that uses ReLU, and trains it with a KL loss towards the main attention summed over heads [3]. Qwen Sparse Attention scores blocks instead of tokens, and is also distilled from dense attention, with the maximum inside each block as target [2]. That description is for Qwen3.8-Flash-Next; the Qwen4-35B-A3B card gives it as its citation [1]. E1 measures something close to that training target, on a different budget and with the sum of the mass instead of the maximum.

**Sharing across layers.** IndexCache reuses the selection of one layer in later ones. It reports that adjacent layers share 70 to 100% of the selected tokens in a 30B model [4]. Multi-layer Indexer lets a layer attend to the selection of the previous indexer layer [5]. Our 62% is not comparable with those figures: our layers are 4 apart, and the unit, budget and context length differ. There is also a warning. In an ablation at the 35B-A3B scale, sharing one index between two attention layers separated by three Gated DeltaNet layers stayed below the full-attention baseline on a long-context benchmark [2]. That is the same spacing as our L+4. Overlap in attention mass is therefore not evidence that sharing is safe.

**Similar attention between layers.** Mu et al. report highly similar attention patterns within most layers of several language models, and find that sharing weights directly, without rearranging the heads, is ineffective [6].

**First tokens and recency.** Xiao et al. show that initial tokens receive strong attention scores even when they carry little meaning, and that keeping them largely recovers the performance of a window of recent tokens [7]. This is why "first block + recent" is a needed control.

**Skipping layers.** LayerSkip trains a model so that it can exit early and verify the draft with the remaining layers [8]. We did not test anything of this kind.

## 8 Reproduce

The files are in our working folder and are not in the public repository yet. Paths are relative to `pesos/_rascunho/indexer_lens/` there.

| File | Role |
|---|---|
| `indexer_lens.py` | indexer, dense attention and mass measure in NumPy |
| `attention_capture.py` | reader of the captured files |
| `engine/captura042.diff` | capture patch for Gufo 0.42.0 |
| `engine/run/e1_prompts.py`, `e1_prompts.json` | the texts |
| `engine/run/e1_run.py` | capture for E1; `e1_run.py l4` for L+4 |
| `engine/run/capture_check.py` | validation of the capture |
| `engine/run/e1_measure.py`, `l4_measure.py` | measures and intervals |
| `engine/run/results/e1/e1_report.json` | E1 numbers |
| `engine/run/results/l4/l4_report.json` | L+4 numbers |

Order: prepare the texts, capture, check, measure. The random seed is fixed in the measuring scripts. The scripts contain paths of our machine and must be adapted. Some texts are our own working documents, so an exact repetition needs `e1_prompts.json`.

## References

1. Qwen Team. *Qwen4-35B-A3B*, model card and configuration. 2026. https://huggingface.co/Qwen/Qwen4-35B-A3B
2. Z. Qiu, Z. Wang, X. Li, et al. (Qwen Team). *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*. 2026. arXiv:2608.30320
3. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. 2025. arXiv:2512.02556
4. Y. Bai, Q. Dong, T. Jiang, X. Lv, Z. Du, A. Zeng, J. Tang, J. Li. *IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse*. 2026. arXiv:2603.12201
5. S. Dilbaz, A. Krishna, K. Kamble, D. M. Bikel. *Multi-layer Indexer: Overlapping Selection and Attention in DeepSeek Sparse Attention*. 2026. arXiv:2611.03768
6. Y. Mu, Y. Wu, Y. Fan, C. Wang, H. Li, J. Zeng, Q. He, M. Yang, F. Meng, J. Zhou, T. Xiao, J. Zhu. *Cross-layer Attention Sharing for Pre-trained Large Language Models*. 2024. arXiv:2408.01890
7. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with Attention Sinks*. 2023. arXiv:2309.17453
8. M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, L. Lai, A. Mahmoud, B. Acun, S. Agarwal, A. Roman, A. A. Aly, B. Chen, C.-J. Wu. *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. 2024. arXiv:2404.16710
