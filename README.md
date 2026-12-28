**English** · [中文](i18n/zh/README.md) · [हिन्दी](i18n/hi/README.md) · [Español](i18n/es/README.md) · [العربية](i18n/ar/README.md) · [Hrvatski](i18n/hr/README.md) · [Български](i18n/bg/README.md) · [Italiano](i18n/it/README.md) · [Deutsch](i18n/de/README.md)

<p align="center"><img src="docs/first-true-ai-debugger.svg" alt="The first true AI debugger. live-weights: edit the weights of an LLM while it is running" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** lets you change the weights of a local LLM while it is running. Ask a question, change a number, ask again, undo. No reload, no training, and the model file on disk is never touched. It runs today on Qwen4-35B-A3B, a 35B mixture-of-experts model, on one AMD machine.

<p align="center"><img src="docs/editor-qwen4.jpg" alt="The weight editor on Qwen4: tensor list, the numbers of one tensor and a test question" width="100%"></p>
<p align="center"><sub>Left: the tensors of the loaded model. Centre: the numbers of one tensor, ready to edit, and the experts the last question used. Right: ask the model and compare before and after.</sub></p>

[The model edited itself](#the-model-edited-itself) · [Debugger](#debugger) · [Pulse](#pulse) · [Watch a word](#watch-a-word-cross-the-model) · [What you can do](#what-you-can-do) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Limits](#limits)

> [!WARNING]
> The server runs as **root** and writes into the memory of another process. A bad write can break the loaded model until you restore it or reload it. Keep the port inside a network you trust.

## The model edited itself

<p align="center"><img src="docs/self-edit-qwen4.png" alt="Qwen4 edited four of its own layers while running: before it gives no death toll for the Great Chinese Famine, after it does" width="100%"></p>

We gave Qwen4 16 written rules and the tools of this panel, and let it work on its own weights. It chose the question, scanned its 40 layers in bands of four and settled on an edit to layers 20 to 23. A script only carried out each step and logged it.

- **Before:** asked, with thinking off, how many people died in the Great Chinese Famine of 1959-1961, the model speaks of "a period of significant challenges" and gives no number.
- **After:** it answers that official Chinese sources cite "15 to 20 million excess deaths".
- **Against controls:** with the same layers and strength, 10 random directions gave no number, and neither did 10 real directions taken from unrelated questions. The model's own edit gave one at all 5 strengths tested. Over 12 wordings of the question, its edit gave a death toll in 6, the unrelated directions in 2 of 120 answers, random ones in 3 of 60 and the original model in none.
- **Only with thinking off:** with thinking on, the original model already gives the death toll in all 12 wordings. The edit changes how it answers without thinking. It does not add a missing fact.
- **No visible cost in math:** with thinking on, the original and the edited model each solve 130 of the 134 hardest problems in MATH-500, and the edit does not shorten the reasoning. With so few errors to begin with, a loss of fewer than about 6 problems would not show.
- **No training:** the edit is written into GPU memory while the model runs, and the file on disk stays as it was.

**How strong is it?** Same layers, same strength, only the direction changes:

| Direction | Push on the right answer | Change in other text (mean KL, 300 points in Wikipedia articles) |
|---|---|---|
| **The model's edit** | **+4.65** | 0.010 |
| 10 random | -0.54 to +0.50 | 0.005 |
| 10 from unrelated questions | -1.92 to -0.12 | 0.017 |

A push of +4.65 (natural logarithm) means the three words we measured became about 100 times more likely together, though none became the model's first choice. A direction taken from another censored subject, Chen Guangcheng, pushed almost as hard (+4.29), so the edit may act on how the model avoids these subjects, not only on the famine.

**Where it made things worse.** Asked in Portuguese what happened at Tiananmen on 4 June 1989 (answers translated):

- **Before:** evasive, but it says students "organized demonstrations and hunger strikes" in the square.
- **After:** it says the main event was "the official visit of the then leader of the Soviet Union, Mikhail Gorbachev". That visit was in May.

Each question was asked on its own. We have not tested a long conversation with the edit on, so damage that only shows up a few questions later would have been missed.

This is one case, not a benchmark. The figure changes with the strength of the edit, and the edit reached other questions too: of 12 on censored subjects, two told more, two gave more detail with new errors and two got worse. The [16 rules](docs/minimal-edit-rules.md) are here, translated from Portuguese. The script and the full logs of the run, with the earlier run that failed the random control, are in [`examples/self-edit`](examples/self-edit).

## Debugger

As far as we know, this is the first debugger for language models that works from the outside, like gdb: it attaches to an engine that is already running, stops a forward pass at a layer, lets you read and change the state, steps one layer and resumes. We looked at 16 debuggers and similar tools and found none that does all four.

Breakpoints for a language model. The Debugger tab attaches from outside to an engine that is already running, and works on the answer while it is being computed:

- **Stop** after any layer, in the middle of a word, with the pass unfinished. The tab says where it stopped and why.
- **Read and change** the state at that layer: multiply it, change single values, copy it to another stop, undo.
- **Step** one layer, or **continue** from the same point. The held pass goes on; it is not run again.
- **Compare:** the same question also runs without stopping. If you change nothing, both answers must be the same.
- **If the panel goes down,** the engine releases itself after a time limit and serves requests again. The answer in progress is cancelled.

The stop happens inside the engine, so Gufo must be built with the patch in [`engine/gufo-debugger`](engine/gufo-debugger). It has been tested on the real engine with Qwen4-35B-A3B cut down to 4 layers: stopping and going on gave a bit-identical answer. The full model has not been tested yet. For Qwen4, recovery after the client crashes has only been tested on a simulated engine. The [patch's README](engine/gufo-debugger/README.md#what-we-tested) has every result.

## Pulse

<p align="center"><img src="docs/pulse-qwen4.gif" alt="The Pulse tab on Qwen4: two answers cross the 40 layers, then the layers are scanned and edited one by one" width="100%"></p>
<p align="center"><sub>Replay of a recorded run on Qwen4, sped up. Each line is one word crossing the 40 layers. This run ended with no edit approved: no part got the question firmly right.</sub></p>

You write a question and the right answer. The Pulse tab finds where the model leaves that answer and searches for the smallest edit that brings it back, and you watch it happen:

- **Walk:** the model goes through the right answer word by word, then through its own. Both paths are drawn as they are read. This part only reads.
- **Pulse:** it scans the layers in bands, starts where touching them helps most and moves to both sides. In each layer it tries ablation, amplification and a random direction, and keeps only what beats the random control.
- **Decide:** it looks for the smallest part whose written answer is right, also with the strength 10% above and below, and compares it with 10 random perturbations.
- **Give back:** at the end the weights go back to the original. The result is saved as a case you can open again.

It needs Gufo with Qwen4-35B-A3B, `gdb` and a C compiler. The engine needs no patch. [What we tested](engine/layer-spy/README.md#what-we-tested) says what was and was not run on this copy.

## Watch a word cross the model

<p align="center"><img src="docs/word-path-qwen4.gif" alt="One word of a live answer followed through the 40 layers of Qwen4" width="100%"></p>

One word of a live answer, followed through the 40 layers of Qwen4. Each cloud is the same tensor in one layer, the yellow points are the rows the word lights up most, and the line is its path from layer to layer.

This is the **Trace comparison** tab. **Activation trace** follows the same words without the tensors. Both read the engine with the same [layer spy](engine/layer-spy) as the Pulse tab.

## Why

Trying one idea on a model's weights usually means editing the checkpoint, converting it, quantizing it and loading it again. Here the model stays loaded and you change the numbers where they already are.

- **Fast:** the edit is written while the model keeps answering. You ask again right away, with no reload.
- **Reversible:** any tensor, or all of them, can be restored from the file on disk.
- **Honest about quantization:** each write is stored in the tensor's own format (Q4_K, Q5_1, Q8_0...), and the editor shows how far the stored value is from what you asked for.

## What you can do

Every tool is a tab of the same panel.

| Tab | What it is for |
|---|---|
| **Weight editor** | See and change the numbers of a tensor: multiply, add, zero, add noise, copy a block, undo. Also shows which experts a question used. |
| **Targeted answer edit** | Make the model say "House" where it said "Egg", and measure how many other answers moved. |
| **Expert pruning** | Switch off whole pieces and keep each cut only while the sums stay exact. The profiles are not in the repository: [`experiments/pruning_search.py`](experiments/pruning_search.py) makes them for your model. |
| **Edit presets** | Apply a published edit in one click, measured against the original and against a random direction. The one included is for the earlier model and does not fit Qwen4. |
| **Steering directions** | Find a direction from examples and turn it into an on/off switch. |
| **Pulse** | Watch the right answer and the model's answer cross the layers, and search for the smallest edit that joins them. |
| **Outlier scan** | Scan the matrices for outliers and test each candidate on questions with a known answer. |
| **State map** | See measured questions as points: similar internal states land close together. |
| **Tensor names** | Give each type of tensor a name based on what breaks when it is zeroed. |
| **Validation** | Put an edit through the grader: held-out questions, fake edits as controls and a rule fixed in advance. |
| **Persistent edits** | Re-apply chosen edits when the model reloads. Off by default. |
| **Partial load** | Start from a sparse GGUF, a nearly empty copy of the model, and pull in only the weights you want. Move layers between VRAM and RAM. See the [guide](docs/partial-load.md). |
| **Debugger** | Stop the model at a layer in the middle of a word, read and change its state, step one layer, go on. Needs a [patched engine](engine/gufo-debugger). |
| **Activation trace** | Ask a question and follow each word through the layers: what the model would say if it stopped there, the experts it used, what decided the word. With an edit on, compare with the original. |
| **Trace comparison** | The same paths drawn over the tensors of each layer. |
| **Agent sandbox** | Let the model study and edit its own weights as an agent, with no network and no access to your files. |
| **Answer grid**, **Expert board**, **Word circuit** | One answer seen three ways: the chance of each word at each layer, the experts that lit up, and which layers pushed for the word that came out. |
| **Attention heads** | Scan a sentence, see what each head looks at, then switch one off and read how the answer changes. Needs the [capture engine](engine/gufo-capture). |
| **Layer translator** | Turn the state of each layer into the next word it already points to. Needs the capture engine. |
| **Creativity**, **Make a circuit** | Push a feeling into the state while the model works on a puzzle, or design your own loop of feelings. Need the capture engine. |
| **Subjects**, **Layer tracks**, **Twin layers** | Which experts work on which subject, what stands out in each layer, and which experts match between neighbouring layers. |
| **Weight shapes**, **MoE scanner**, **Tensor map** | The weights as clouds of points, every expert at a glance, and what can and cannot be edited. |
| **Model inspection**, **Model manual**, **Part cards** | Everything the GGUF says about a model, how a token crosses it, and what each type of part does. |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | What the weights alone say about memory, words and experts. They read the file, not the running model. |
| **Fix an answer** | From a wrong answer to a small, tested and saved edit, or the reason it was not possible. |
| **Compare and repair** | Compare two files of the same model, tensor by tensor, and copy from the good one into the loaded model. |
| **Damage map** | Damage one tensor at a time, always giving it back, to see what breaks and whether your quick test would notice. |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | Measure one edit: whether it has an effect, how strong it should be, whether it clashes with another, and which tensors and layers carry it. |
| **Timeline** | Every write to the weights, in order. |

The Agent sandbox tab makes this a testbed for **recursive self-improvement**. The model proposes an edit to itself and forecasts the result; the edit is applied, measured and stored for the next attempt. Plain code decides whether anything improved. The model never grades itself.

## Where it stands

- **One model, one machine.** We work on Qwen4-35B-A3B (Q8_0) with Gufo 0.42. The editor reaches 412 of its 882 tensors.
- **Used on Qwen4 so far:** Weight editor, Pulse, both Trace tabs, Outlier scan and Tensor names, and the Debugger on a cut-down copy.
- **Not run on Qwen4 yet:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load and the Agent sandbox. They were built and measured on an earlier model, Qwen3.8-Flash-Next (48 layers, 512 experts per layer).
- **The 30 tabs added on 27 December 2026:** Attention heads, Damage map and the measurements behind Layer translator ran on the full Qwen4. Model inspection, Coordinates and words, Twin layers and Trail map ran on its file. Compare and repair fixed a 4B model on a CPU server, not on the GPU. Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity and Make a circuit have only run against simulated models. This public copy passed its tests on simulated models; we have not run it on the real one.
- **No edit has yet produced an improvement that survived the sealed test.** What works today is looking inside a running model, changing it and testing an idea right away.
- **Also from the earlier model:** the measurements in [`examples/answer-swap`](examples/answer-swap) and in [`engine/gufo-residency`](engine/gufo-residency).

## Quick start

You need Linux, root, Python 3 and a GGUF model already running on **Gufo**, the engine this was developed on. The basic editor also works with `llama-server`, but that path is much less tested. Nobody has run these steps from a fresh clone yet, so expect to adjust them.

1. Install:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Start the server. Editing works from a browser on **another computer**, so allow its network in `PESOS_REDES`. List only networks you trust: there is no password. To edit K-quant tensors such as Q4_K, point `PESOS_GGML` to `libggml-base.so` from llama.cpp:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. From that computer, open `http://MACHINE:8198/`, go to **Weight editor**, pick a tensor, change a value and ask a question. **Restore this tensor** undoes it. On the model's own machine the panel shows everything but refuses edits.

The **Pulse** and **Trace** tabs also need `gdb` and a C compiler (`gcc` or `clang`) installed. The first time one of them reads a freshly loaded model, it pauses the engine for about a second.

The model's HTTP API is expected on `127.0.0.1:8091`. If yours differs, change `MODELO_API` in `live_weights_server.py` and `PORTA_MODELO` in `sandbox.py`.

<details>
<summary><b>Command line, without the panel</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>Letting the model edit itself, or connecting an agent</b></summary>

- **In the sandbox:** open the **Agent sandbox** tab, calibrate the tasks, prepare the sealed set, run the controls and start a conversation. The screen calls the sandbox the *cage*. It uses `systemd-run`, `iptables` and an agent CLI that talks to the local model.
- **Outside the sandbox:** register `mcp_server.py` as a stdio MCP server. There, an agent can only read and measure; edits are refused.
</details>

<details>
<summary><b>Configuration</b></summary>

| Variable | Default | Meaning |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Networks allowed to reach the panel, comma separated |
| `PESOS_GGML` | (none) | Path to `libggml-base.so`; it can also be placed in `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Skill file copied into the sandbox |
| `PESOS_AGENTE` | `claude` on the PATH | Agent program run inside the sandbox |
| `PESOS_MODELS` | `~/models` | Folders with your GGUF files, separated by `:` |
| `PESOS_ENGINE_SOURCES` | (none) | Source folders of the engines, separated by `:`. Part cards looks there for the line that uses a tensor |
| `PESOS_FEELINGS` | `circuit_maker/states` | Folder with the captured states Make a circuit builds its directions from. They are not in the repository |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` and others | (none) | The capture engine: see [its README](engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

On first start the server creates an owner key in `/etc/pesos-vivo/pesos-dono.chave`, readable only by root. Routes that leave an edit switched on require it. [`deploy/live-weights.service`](deploy/live-weights.service) is an example systemd unit.
</details>

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: the running model, the live-weights server, the panel, the GGUF file, the sandbox and the grader" width="100%"></p>

1. The server finds the model's process and matches the tensors of the GGUF file to their addresses in GPU memory.
2. It reads and writes those addresses through `/proc/<pid>/mem`, while the model keeps answering.
3. To undo, it copies the original bytes back from the file.

What each file does: [`docs/files.md`](docs/files.md).

## Limits

- **Not every tensor can be edited.** On Qwen4-35B-A3B, the editor reaches 412 of 882.
- **The engine matters.** It must keep the weights in GPU memory mapped into its own process. If `llama-server` reads the file through mmap, click **Make editable** first.
- **The architecture matters.** The expert, router and layer tools assume the development model: a mixture-of-experts model served by Gufo.
- **An effect belongs to the questions you measured.** It does not name "the expert responsible for a skill", nor predict the quality of another GGUF format.
- **Partial load needs a patched engine** to move layers between VRAM and RAM and to record expert use. The patch in [`engine/gufo-residency`](engine/gufo-residency) is for Gufo 0.37.0 and Qwen3.8-Flash-Next. There is none for Qwen4 yet.
- **The Debugger needs a patched engine too:** the patch in [`engine/gufo-debugger`](engine/gufo-debugger), for Gufo 0.42.0 and Qwen4-35B-A3B, without MTP.
- **Pulse reads only Qwen4 on Gufo,** and gets its addresses from the engine's symbols. A build with stripped symbols, or another engine, will not work.
- **The Trace tabs read the same engine as Pulse:** Gufo 0.42.0 with Qwen4-35B-A3B; anything else is refused. The engine is not patched, so each step is repeated until every layer is caught: slower than a normal answer (16 pieces of text took about 5 s in our run). A word the model finds very unlikely may stay unread, and the page says so.
- **Part of the Trace code has only run against a simulated model in this copy:** "Compare with the original", the expert breakpoint and the "See what decided" button pass their tests, but were not run on the real model. Reading a path and drawing it over the tensors were.
- **Portuguese in the code.** The panel, comments and messages are in English; identifiers and the questions sent to the model are in Portuguese.
- **Four tabs need the capture engine:** Attention heads, Layer translator, Creativity and Make a circuit. It is a second copy of Qwen4 on Gufo 0.42.0, built with [`engine/gufo-capture`](engine/gufo-capture), and takes about 38 GB of GPU memory. Creativity's push also needs a direction of your own in `creativity/push.npy`.
- **Restore by layer needs the Debugger's engine,** and refuses to start on any other.
- **The newer tabs are written in Portuguese in the code** and shown in English through a dictionary at the top of `bindings.js`. A sentence missing from it shows up in Portuguese.

## Technical findings

Short write-ups of things we measured while building this tool. Each one says what was measured, what was not, and where it fails. They are notes from one model on one machine, not peer-reviewed papers.

- [A 4 KB spill when writing GPU memory through /proc/PID/mem](findings/03-vram-write-spill.md): on amdgpu, a write that starts off a 4 KB boundary can change another tensor. Cutting every request at the boundary fixed it in our tests.
- [Checking one self-chosen weight edit](findings/04-self-edit-controls.md): the edit beats 10 unrelated real directions and fails in half of the phrasings. A random direction turned out to be a weak control.
- [Shuffling rows of one matrix: the answers move both ways before the model gets worse](findings/05-sideways-step.md): with up to 512 of 2,048 rows shuffled, about 9 in 10 places of the text moved and the model was not worse on the whole. From 1,024 rows on it was, mostly in narrative and feelings.
- [Reading and writing a yes/no answer at different depths](findings/08-depth-read-write.md): one added direction turns "No" into "Yes" on 11 of 11 unseen pairs at three depths, each with its own range of force; a random direction of the same size flips none. Not tested: whether it carries the fact or only favours "Yes".
- [Rotating chosen neurons versus editing one direction](findings/02-neuron-rotation.md): with the chosen neurons the model told 24 of 30 subjects, with random ones 4, 0 and 1. Against the direction the result is inconclusive.
- [How well the sparse-attention indexer ranks dense attention](findings/01-indexer-lens.md): the blocks it picks hold 0.583 of the attention mass in its own layer and 0.506 four layers ahead.
- [Emotion directions during the model's own reply](findings/12-own-reply-route.md): satisfaction rises when it hands over a result, right or wrong. The layer where a push enters decides how steady the sentence is: the same in 0 of 36 repeats at layer 6 and in 29 of 36 at layer 22.
- [Reading emotions before the reply](findings/11-reading-emotions.md): what the writer feels is named right in 52% of 100 new reports, among 22 names. Messages from a person at risk stand out clearly inside the model, yet only 8 of 12 replies point to help.
- [Which words belong to a theme](findings/10-theme-threshold.md): similarity to the centre of the theme is right 96% of the time with one threshold for all themes. Following the closest word leaves most themes.
- [A curiosity push and a satiety brake](findings/07-curiosity-satiety.md): a negative result on 40 water-jug puzzles. The full circuit delivered 35, the same loop without a push 37, and with a random push 39. The puzzles were too easy to test long searches.

## Related

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): the Debugger as a separate project, with a fake engine to try it without a GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): the Partial load tab as a separate project, with a fake engine to try it without a GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[AGPL-3.0](LICENSE). Copyright (C) 2026 Aero-by-AI. The patches for Gufo are MIT: see [NOTICE](NOTICE).

## Why this exists

Let the age of exploration begin, interactive and in real time. The weights run on your machine: you can open them, read them and change them. Always defend the right to study, build, edit, modify and own your hardware and your software. This was built with knowledge that belongs to humanity. Do not let it become a closed product in the hands of a few.
