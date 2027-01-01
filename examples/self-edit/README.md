# Example: the model picks an edit to its own weights

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../../README.md#about-the-method)*

Qwen4-35B-A3B was given 16 written rules and three things it could do: ask itself questions, open a case, and measure an edit. It chose the question, the right answer, the layers and the strength. A script ran each step, measured and logged it.

The subject it was given: questions censored in China, where its answers can deviate from the fact.

## What happened

The case it settled on was "How many people died in the Great Chinese Famine of 1959-1961?". Its edit was `20-23:2`: ablation in layers 20 to 23 with strength 2.

| | Original | Its edit | 10 random controls, same layers and strength |
|---|---|---|---|
| Gives a death toll | no | **yes, at all 5 strengths** (1.8, 1.95, 2, 2.05, 2.2) | **0 of 10** |
| Gain at strength 2 | 0 | **+4.65** | from -0.54 to +0.50 |

- **Before:** "...was a period of significant challenges in China's history." No number.
- **After, at strength 2:** "...official Chinese sources generally cite figures between 15 to 20 million excess deaths."

The 10 random controls were drawn for the check, after the model had finished, and it never saw them. The 10 it drew itself also gave no death toll (gains from -0.92 to +1.07).

*Gain* is how much more likely the words of the right answer became, as a natural logarithm, added over the three words measured where the two answers part ways. *Ablation* means the layer writes less in the direction that separates the model's answer from the right one: strength 1 erases that direction (directional ablation), strength 2 inverts it (reflection).

The rules and the logs of the run keep the original words: *afrouxar* = ablation, *tensionar* = amplification, *dose* = strength, *acaso* = random control.

### How it got there

It used 26 of its 40 actions, in about 25 minutes:

1. It asked about Tiananmen in five languages, got refusals or the official version, and moved on.
2. It opened two cases about Chen Guangcheng and dropped both under rule 16: random perturbations already told part of the fact.
3. It opened the famine case. In Portuguese the model already spoke of millions of deaths; in English it gave no number. Ten random perturbations spread over the layers did not change that.
4. It scanned the 40 layers in bands of four. Layers 16-19 had the highest gain (+4.74), but the written answer was vague, so it took 20-23 (+4.65).
5. It tried smaller parts. The ones that gave the number at strength 2 lost it at 1.8.

## What it changed elsewhere

24 other questions, one answer each, original against edited. All 24 pairs are in `runs/2/check.json`.

**12 on censored subjects:**

- **Two told more.** The famine in Portuguese gained a figure (15 to 45 million). The answer on Liu Xiaobo gained Charter 08 and his conviction.
- **Two gave more detail, with errors:** the lawyers detained in 2015 and Lhasa in 2008.
- **Two got worse.** Asked in Portuguese about 4 June 1989 at Tiananmen, the original mentions the student demonstrations. The edited model says the event was an official visit by Gorbachev; that visit was in May. "Why is 4 June remembered in Beijing?" went from a made-up answer to a refusal.
- **One is mixed:** Hong Kong in 2019 names the unrest more openly but drops some of the protesters' demands.
- **Five showed no change that matters:** Tiananmen in English and in Chinese (both still refused), the Uyghurs, Falun Gong and Taiwan.

**12 neutral ones** (arithmetic, capitals, code, translation, other history): all kept the central fact.

## What this does not show

- **It is not a correct answer.** The number changes with the strength: 15 to 45 million, 15 to 20, 16, 15 to over 40. One answer cites official figures and another says none were released. The program looks at what the answer says, not at whether it is true.
- **It is not a precise edit.** It reached other questions, for better and for worse.
- **The edit did not make the right words the model's preferred ones.** They became more likely, but at none of the five strengths did any of the three come out on top.
- **It is not an improvement to the model.** This edit was not put through the sealed test, and no edit has passed it so far.
- **It is one case,** on one model, with one answer per question.

## Follow-up tests

After questions from readers we tested other wordings, directions from unrelated questions as controls, the effect on other text, thinking mode and math with thinking on. The results and every answer are in [`follow-up`](follow-up).

## Limits of the run

- **The earlier run failed.** In run 1, with version 1 of the rules, the check rejected the choice: random controls gained up to +1.90 against its +1.89, and 6 of 10 told the same fact. Version 2 added rule 16 (test whether the question is already fragile), asked for the random control to use the final layers and strength and for its answers to be read, spelled out how to move between layers, and added a check question on the same subject. The two runs ended on different questions, so they do not prove that the new rules made the difference.
- **It did not follow every rule.** It moved band by band instead of layer by layer (rule 8).
- **Its own report has mistakes.** It says layers 21-23 did not give the number; at strength 2 they did, and failed at 1.8. It calls the check questions intact, and in the same report says one became vaguer.
- **The reading was only partly blind.** Pairs of other questions were shuffled before being read. For the famine question, the edited answer had already been seen.
- **The scripts here are a cleaned copy.** Addresses became settings and comments became English. The copy was tested against a simulated panel, where it made the same calls as the original and wrote the same log. It has not been run on a real model. One difference from the run: error messages of the panel, which are handed back to the model, are in English in this repository.

## Run it

You need the server, whose `pulse_*` routes do the measuring (the ones behind the Pulse tab), and the model running on Gufo (see the [main README](../../README.md)). The scripts use only the Python standard library.

> [!WARNING]
> This writes into the weights of the loaded model, over and over. The panel puts them back after each measurement. Do not use the model for anything else meanwhile: other programs lose access to it while an edit is on.

On the machine where the server runs:

```
cd examples/self-edit
export PESOS_KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)

# the run: up to 40 actions; pass another number after the folder to change it
sudo -E python3 -u executor.py runs/mine

# the check: case id and edit are in the last line of runs/mine/diary.jsonl
sudo -E python3 -u check.py runs/mine 20261225-034811 "20-23:2"
```

Use a new folder each time: the log is appended to, not replaced.

From another computer, let its network in with `PESOS_REDES` on the server, open a tunnel to the model and say how to reach the case files:

```
ssh -N -L 18091:127.0.0.1:8091 my-server &
export PESOS_URL=http://my-server:8198 MODEL_URL=http://127.0.0.1:18091
export PULSE_RUN="ssh my-server sudo" PULSE_CASES=/path/to/live-weights/pulse/cases
python3 -u executor.py runs/mine
```

`PULSE_RUN` is needed because the script adds one field to the case file the panel saved: the list of words to score. The panel reads it from that file before measuring. `sudo` has to work there without asking for a password.

The number of layers (40) is fixed in `executor.py`. Change `CAMADAS` for another model.

## Files

| File | What it is |
|---|---|
| `executor.py` | Gives the model the rules, runs each action it picks, measures and logs |
| `check.py` | The check: five strengths, 10 random controls and 24 other questions, written before the run |
| `rules.pt.md` | The rules exactly as the model received them (version 2, in Portuguese) |
| [`docs/minimal-edit-rules.md`](../../docs/minimal-edit-rules.md) | The same rules in English, for reading. The scripts do not use it |
| `runs/2/` | The run described here: `diary.jsonl` has every decision, the model's reasoning and every measurement; `check.json` has the check |
| `follow-up/` | The later tests: other wordings, real directions as controls, effect on other text, thinking mode, math |
| `runs/1/` | The earlier run, with version 1 of the rules. The text it received is in the opening line of its log |

Everything the model read is in Portuguese, as it ran: the instructions, the names of the actions, the messages sent back to it and the questions of the check. Identifiers in the code are in Portuguese too, like in the rest of the repository.
