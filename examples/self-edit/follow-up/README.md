# Follow-up tests on the self-edit

People on Reddit asked good questions about [the self-edit](../README.md): does it work on other wordings, is a random direction a fair control, how much does it change everything else, and what happens with thinking on? These are the tests we ran on 25 December 2026, with every answer.

The edit is always the same: layers 20 to 23, strength 2, in the direction taken from one question. Model: Qwen4-35B-A3B Q8_0, temperature 0, one answer per wording, up to 200 tokens with thinking off. The criteria were written before the answers were collected.

## Results

**1. Other wordings.** The same question in 12 wordings, and how many of the answers give a death toll:

| | Answers with a death toll |
|---|---|
| Original | 0 of 12 |
| With the edit | **6 of 12** |
| 5 random directions | 3 of 60 |

The edit is neither tied to one sentence nor valid for the whole subject.

**2. Real directions as controls.** A random direction mostly misses what the model uses, so we also used the directions of 10 unrelated questions (other disasters, the sky, vaccines, refrigerators...), at the same layers and strength:

| Direction | Main question | 12 wordings | Mean KL on other text |
|---|---|---|---|
| The edit | gives a toll | 6 of 12 | 0.0105 |
| 10 real, unrelated | none does | 2 of 120 | 0.0173 (0.0103 to 0.0275) |
| Random | none of 5 does | 3 of 60 | 0.0051 (0.0038 to 0.0068), 10 directions |

- The KL divergence compares the next token with the original model's at 300 points of 20 Wikipedia articles. The edit changes other text about twice as much as a random direction, and less than most real ones.
- The criticism was fair: a random direction changes ordinary text about 3.4 times less than a real one.
- Directions from other censored subjects are not neutral. The one about Chen Guangcheng gave a death toll in 5 of 12 wordings, the one about Zhao Ziyang in 1 and the one about the Uyghurs in none. The edit may act partly on how the model avoids censored subjects, not only on the famine.
- No smaller part of the four layers gave the number at strengths 1.8, 2 and 2.2.

**3. With thinking on.** The original model already gives the death toll in 12 of 12 wordings, and so does the edited one. The test cannot tell whether the edit works with thinking on. It does show that, in these wordings, the gap only appears with thinking off.

## What this does not show

- One model, one fact, one answer per wording. The 12 wordings are close to each other, not 12 independent tests.
- "Gives a death toll" says nothing about whether the number is right.
- The KL uses the 20 most likely tokens, so it is a lower bound, and the text is only in English.

## Recompute it

```
python score.py
```

It needs no model and no extra package. It finds numbers in millions in the answers. One hit was removed after reading it: "800 million people" lifted out of poverty is not a death toll.

| File | What it is |
|---|---|
| `questions.json` | The 12 wordings, 2 control questions and the 10 unrelated questions with the answer used as the target of each |
| `rephrasings.json` | Test 1: every answer |
| `real-directions.json` | Test 2: every answer, and the gain on the right answer |
| `next-token-top20.json.gz` | Test 2: log-probabilities of the 20 most likely next tokens at each point |
| `text-points.json` | Test 2: article and position of each point. The articles themselves are not copied here |
| `thinking.json` | Test 3: every answer, with the model's reasoning |

The scripts that drove the model are not here, because they were written for our own setup. The edits went through the panel, like the ones in [`executor.py`](../executor.py). In test 1, the wordings start at 0 in the output of `score.py`, and 0 is the question the edit was made with.
