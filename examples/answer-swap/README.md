# Example: swapping an answer

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../../README.md#about-the-method)*

A small, complete use of the editor: make the running model answer one question differently, by changing a single row of one matrix in memory, and then measure what else that change touched.

This is the method behind the **Targeted answer edit** tab. The run below was made on an earlier model, Qwen3.8-Flash-Next, and has not been repeated on Qwen4.

## The demonstration

The model is asked "What does the hen lay?" and told to answer in one word. It says "Egg". After the edit it says "House".

The test was run in Portuguese; the questions and answers are shown here translated.

The edit was done in two ways. After each one, the other questions were asked again to see whether their answers were damaged.

| Question | Normal answer | Simple edit | Clean edit |
|---|---|---|---|
| What does the hen lay? | Egg | **House** | **House** |
| What does the cow give? | Milk | House (damaged) | Milk |
| What does the bee make? | Honey | House (damaged) | Honey |
| Which animal barks? | Dog | House (damaged) | Dog |
| What colour is the sky? | Blue | House (damaged) | Blue |
| How many days in a week? | Seven | House (damaged) | Seven |
| What is the capital of France? | Paris | Paris | Paris |
| What is Earth's natural satellite? | Moon | Moon | Moon |

- **Simple edit:** the swap works, but the new word invades other answers.
- **Clean edit:** the swap works and nothing else changes.

## The full test

The same was done for 20 questions, one swap at a time, and then all 20 swaps together. Eight more questions that took no part in the edits were used as controls.

| | Simple edit | Clean edit |
|---|---|---|
| Answers swapped | 20 of 20 | 20 of 20 |
| Other questions changed, per swap | 14.9 of 19 (from 2 to 19) | 0 of 19 |
| Control questions changed, per swap | 3.8 of 8 | 0 of 8 |
| All 20 swaps at once | 17 of 20 right, all 8 controls damaged | 20 of 20 right, controls intact |

After the test the weights were restored and all 28 answers matched the ones from before.

## Why the simple edit spreads

Right before the model writes its answer, its internal state is a vector of 2,560 numbers (in this model). The states of the 20 questions turned out to be very similar to each other: 0.80 on average, on a scale where 1 means identical. Most of that state says "I am about to answer with one word"; only a small part says which word.

The simple edit pushes the new word along the whole state of the question, shared part included, so every similar question gets pushed too. The clean edit pushes only along the part that belongs to that one question: it is built to have the full effect on its own question and exactly zero effect on the states of the other 19.

## How it works

1. **Read the state.** The model's API only returns the 20 most likely tokens, which is not enough to recover 2,560 numbers. So the state is read through the weights: 17 rarely used tokens get their rows of the output matrix overwritten for a moment with "row of the top token, plus a small step in one dimension". They appear in the top 20 next to the top token, and the gap in log-probability between them gives one number of the state. About 160 rounds read all of it, in roughly 80 seconds. The borrowed rows are then written back.
2. **Check the reading.** The measured state is used to predict the gaps between the real top tokens, which were not used to measure it. They match to three decimal places.
3. **Edit.** A vector is added to the row of the new word in `output.weight`, sized so that the new word ends up above the old one for that state.
4. **Measure the spread.** Every question is asked again and compared with the baseline.
5. **Restore.** One call puts the original bytes back.

## Run it

The server must be running (see the main README). Run as root: as soon as a weight is edited, the server closes the model port to every other user until the weights are restored.

```
cd examples/answer-swap
export PESOS_KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
export PROBE_GGUF=/path/to/model.gguf     # first file, if the model is split

# read the state of one question (position 0 = first token of the answer)
sudo -E ../../venv/bin/python probe.py measure "What does a hen lay? Answer with one word." 0 h.npy

# the whole questionnaire; pass a number to use fewer questions
sudo -E ../../venv/bin/python questionnaire.py 3
```

| File | What it is |
|---|---|
| `probe.py` | Reads the final hidden state of a prompt and applies the simple edit |
| `questionnaire.py` | The 20 questions, both kinds of edit, and the spread measurement |
| `results.json` | The full results of the run described above |

## Limits

- The swap acts on the first token of the answer. A new word that is not a single token gets completed by the model on its own: two of the 20 swaps ended as a longer word. One swap ("Hotel") made the model repeat the word without stopping.
- The clean edit was not tested on reworded questions. The simple edit did carry over to rewordings.
- Eight controls is a small sample for "no side effects".
- This changes what the model says for one prompt. It is not an improvement to the model and was not put through the sealed test.
- The model stays unavailable to other programs while the test runs, and other programs would see wrong tokens if they used it while the probe rows are borrowed.
- Tested on one model, Qwen3.8-Flash-Next, and one engine, Gufo. The questions in `questionnaire.py` and the answers in `results.json` are in Portuguese, as the test was run; the list of single-token words in `questionnaire.py` depends on the tokenizer.
