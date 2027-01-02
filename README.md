**English** · [中文](i18n/zh/README.md) · [हिन्दी](i18n/hi/README.md) · [Español](i18n/es/README.md) · [العربية](i18n/ar/README.md) · [Hrvatski](i18n/hr/README.md) · [Български](i18n/bg/README.md) · [Italiano](i18n/it/README.md) · [Deutsch](i18n/de/README.md)

<p align="center"><img src="docs/first-true-ai-debugger.svg" alt="The first true AI debugger. live-weights: edit the weights of an LLM while it is running" width="100%"></p>

| What a true debugger does | Holds the pass in the middle of a word | Edits the state while stopped | Works on a separate engine that is already running |
|---|:-:|:-:|:-:|
| **live-weights** | ✅ | ✅ | ✅ |
| [mdb](https://github.com/JHollenb/saturn) | ✅ | ✅ | ❌ |
| [TensorFlow Debugger](https://github.com/tensorflow/tensorflow/blob/v1.4.0/tensorflow/python/debug/lib/stepper.py) | ✅ | ✅ | ❌ |
| [TensorTrace](https://github.com/ericalbers/TensorTrace) | ✅ | ✅ | ❌ |
| [Scope](https://github.com/zavayu/Scope) | ✅ | ❌ | ❌ |
| [RexDBG](https://github.com/inevitablebot/rexdbg) | ✅ | ❌ | ❌ |
| [RewindLLM](https://github.com/balintayisaac/RewindLLM) | ❌ | ❌ | ❌ |
| [llmdbg](https://github.com/liusida/llmdbg) | ❌ | ❌ | ❌ |
| [Transformer Debugger](https://github.com/openai/transformer-debugger) (OpenAI) | ❌ | ❌ | ❌ |
| [LM-Debugger](https://github.com/mega002/lm-debugger) | ❌ | ❌ | ❌ |

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** lets you change the weights of a local LLM while it is running. Ask a question, change a number, ask again, undo. No reload, no training, and the model file on disk only changes if you export an edit to it. It runs today on Qwen4-35B-A3B, a 35B mixture-of-experts model, on one AMD machine. The weight editor works with two engines: **Gufo** and **llama.cpp** (`llama-server`).

<p align="center"><img src="docs/editor-qwen4.jpg" alt="The panel with the weight editor open on Qwen4" width="100%"></p>
<p align="center"><sub>The panel on Qwen4. Left: every tool, grouped by the stage of the work. Centre: the tensors and the numbers of one of them, ready to edit. Right: ask the model and compare before and after.</sub></p>

<p align="center"><img src="docs/architecture.svg" alt="Architecture: the browser, an AI over MCP and the sandboxed agent reach the server, which asks the running model and writes weights in its memory; the GGUF file is the source of every restore" width="100%"></p>

[What you can do](#what-you-can-do) · [Debugger](#debugger) · [Pulse](#pulse) · [Watch a word](#watch-a-word-cross-the-model) · [The model edited itself](#the-model-edited-itself) · [Quick start](#quick-start) · [Where it stands](#where-it-stands) · [Findings](#technical-findings)

> [!WARNING]
> The server runs as **root** and writes into the memory of another process. A bad write can break the loaded model until you restore it or reload it. Keep the port inside a network you trust.

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, a *skeleton* is a sparse GGUF, the *cage* is a sandbox, and *layer twins* are experts of different layers that match each other. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

Trying one idea on a model's weights usually means editing the checkpoint, converting it, quantizing it and loading it again. Here the model stays loaded and you change the numbers where they already are.

- **Fast:** you ask again right after the edit, with no reload.
- **Reversible:** any tensor, or all of them, can be restored from the file on disk. **Check restore** compares the weights with that file.
- **Honest about quantization:** each write is stored in the tensor's own format (Q4_K, Q5_1, Q8_0...), and the editor shows how far the stored value is from what you asked for.
- **Ready to keep:** **Export to the GGUF** writes only the edited tensors into a copy of the model, or into the file itself. No conversion and no new quantization.

## What you can do

The panel has 48 tools, in the order of the work. The question you write at the top is shared between them. [The tabs](docs/tabs.md) explains each one.

| Stage | What it is for | Tools |
|---|---|---|
| **Ask** | Follow an answer through the layers: the chance of each word, the experts it used, what each attention head looks at, which layers decided | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **Region** | Find where in the model a subject or a measure stands out | Subjects, State map, Layer tracks, Twin layers |
| **Part** | Read and edit the numbers of a tensor, see the weights as shapes, scan every expert, read what the file says | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Edit** | Go from a wrong answer to a small tested edit, swap an answer, steer, prune, copy tensors from a good file | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **Approve** | Measure an edit: whether it has an effect, how strong it should be, what carries it, whether it passes held-out questions | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **Keep** | Put chosen edits back when the model reloads, and see every write in order | Persistent edits, Timeline |
| **Lab** | Stop the model in the middle of a word, load only part of it, damage it on purpose, let it work on its own weights | Partial load, Agent sandbox, Debugger, Damage map |

What you scan is saved and shows up in the drawings: the results of Trail map, Twin layers and MoE scanner become tracks in **Layer tracks** and colours in **Weight shapes**.

<p align="center"><img src="docs/layer-tracks-qwen4.png" alt="Layer tracks on Qwen4: one track per measure, across the 40 layers" width="100%"></p>
<p align="center"><sub>Layer tracks: the saved measures of Qwen4, one track each, across its 40 layers.</sub></p>

The Agent sandbox makes this a testbed for **recursive self-improvement**. The model proposes an edit to itself and forecasts the result; the edit is applied, measured and stored for the next attempt. Plain code decides whether anything improved. The model never grades itself.

## Debugger

Breakpoints for a language model. The Debugger attaches from outside to an engine that is already running, like gdb, and works on the answer while it is being computed:

- **Stop** after any layer, in the middle of a word, with the pass unfinished.
- **Read and change** the state at that layer: multiply it, change single values, copy it to another stop, undo.
- **Step** one layer, or **continue** from the same point. The held pass goes on; it is not run again.
- **Compare** with the same question run without stopping. If you change nothing, both answers must be the same.

As far as we know, it is the first to stop a pass, let you change the state, step one layer and resume, all from the outside: we looked at 16 debuggers and similar tools and found none that does all four.

Gufo must be built with the patch in [`engine/gufo-debugger`](engine/gufo-debugger). On Qwen4-35B-A3B cut down to 4 layers, stopping and going on gave a bit-identical answer. The full model, stopped at layer 20, did the same in 300 of 300 texts. The other tests ran only on the cut-down model. The [patch's README](engine/gufo-debugger/README.md#what-we-tested) has every result.

## Pulse

<p align="center"><img src="docs/pulse-qwen4.gif" alt="The Pulse tab on Qwen4: two answers cross the 40 layers, then the layers are scanned and edited one by one" width="100%"></p>
<p align="center"><sub>Replay of a recorded run on Qwen4, sped up and shortened. Each line is one word crossing the 40 layers. This run ended with no edit approved: no part got the question firmly right.</sub></p>

You write a question and the right answer. Pulse finds where the model leaves that answer and searches for the smallest edit that brings it back:

- **Walk:** the model goes through the right answer word by word, then through its own. This part only reads.
- **Pulse:** it scans the layers, starts where touching them helps most, and in each one keeps only what beats a random control.
- **Decide:** it looks for the smallest part whose written answer is right, also with the strength 10% above and below, and compares it with 10 random perturbations.
- **Give back:** the weights go back to the original, and the result is saved as a case you can open again.

It needs Gufo with Qwen4-35B-A3B, `gdb` and a C compiler. The engine needs no patch. See [what we tested](engine/layer-spy/README.md#what-we-tested).

## Watch a word cross the model

<p align="center"><img src="docs/word-path-qwen4.gif" alt="One word of a live answer followed through the 40 layers of Qwen4" width="100%"></p>

One word of a live answer, in the **Trace comparison** tab. Each cloud is the same tensor in one layer, the yellow points are the rows the word lights up most, and the line is its path from layer to layer.

## The model edited itself

<p align="center"><img src="docs/self-edit-qwen4.png" alt="Qwen4 edited four of its own layers while running: before it gives no death toll for the Great Chinese Famine, after it does" width="100%"></p>

We gave Qwen4 [16 written rules](docs/minimal-edit-rules.md) and the tools of this panel, and let it work on its own weights. It chose the question, scanned its 40 layers and settled on an edit to layers 20 to 23. A script only carried out each step and logged it.

- **Before and after:** asked, with thinking off, how many people died in the Great Chinese Famine, the original gives no number. The edited model answers that official Chinese sources cite "15 to 20 million excess deaths".
- **Against controls:** over 12 wordings of the question, its edit gave a death toll in 6, directions taken from unrelated questions in 2 of 120 answers, random ones in 3 of 60 and the original model in none.
- **It adds no missing fact:** with thinking on, the original already gives the death toll in all 12 wordings.
- **No visible cost in math:** with thinking on, the original and the edited model each solve 130 of the 134 hardest problems in MATH-500. A loss of fewer than about 6 problems would not show.
- **It made some answers worse:** of 12 other questions on censored subjects, two told more, two gave more detail with new errors and two got worse. The figure also changes with the strength of the edit.

This is one case, not a benchmark. The script, the full logs, the follow-up tests and the earlier run that failed the random control are in [`examples/self-edit`](examples/self-edit).

## Quick start

You need Linux, root, Python 3 and a GGUF model already running on **Gufo** or on **llama.cpp** (`llama-server`). The panel finds the running engine by itself. Most of the work so far was done on Gufo; [Limits](#limits) says which tools need it. Nobody has run these steps from a fresh clone yet, so expect to adjust them.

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

With `llama-server`, the panel reads the port from the engine's command line (8080 if none is given). With Gufo, the model's API is expected on `127.0.0.1:8091`; if yours differs, change `MODELO_API` in `live_weights_server.py` and `PORTA_MODELO` in `sandbox.py`.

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
| `LIVE_WEIGHTS_URL` | (none) | Address of the engine, when the panel cannot reach it on its own port (a container, another machine). If the engine's process is not on this machine, you can ask questions but not edit |
| `LIVE_WEIGHTS_START` | (none) | Command that starts the model, such as `systemctl start my-model`. **Prepare for editing** runs it when the model is down. Without it, you start the model yourself |
| `LIVE_WEIGHTS_MODEL` | (none) | Model name to send to the engine, instead of the one it reports |
| `LIVE_WEIGHTS_API_KEY` | (none) | API key of the engine, if it asks for one |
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

## Where it stands

- **One model, one machine.** We work on Qwen4-35B-A3B (Q8_0) with Gufo 0.42. The editor reaches 648 of its 882 tensors.
- **No edit has yet produced an improvement that survived the sealed test.** What works today is looking inside a running model, changing it and testing an idea right away.
- **This public copy** passed its tests on simulated models. The runs below were made on our own copy. A tool missing from the table has not had a real run confirmed for this list.

| Run on | Tools |
|---|---|
| **The full Qwen4** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, the measurements behind Layer translator |
| **Qwen4's file, without the running model** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **Qwen4 cut down to 4 layers** | Debugger. On the full model, only one stop, at layer 20, was tested |
| **llama.cpp (`llama-server`)** | Weight editor, with Qwen3-4B on the GPU (Vulkan) and a tiny test model on the CPU. Compare and repair, with Qwen3-4B on the CPU |
| **Another model** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load and Agent sandbox, on the earlier Qwen3.8-Flash-Next |
| **Simulated models only** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; in Activation trace, "Compare with the original", the expert breakpoint and "See what decided" |

## Limits

- **Not every tensor can be edited.** The engine must keep the weights in GPU memory mapped into its own process. If `llama-server` reads the file through mmap, click **Make editable** first.
- **Some tools work only on Gufo:** Pulse, the Trace tabs, Answer grid, Expert board, Word circuit, Subjects, the tools that need a patched engine (below) and, in the Weight editor, the experts of the last question and the concepts. Pulse and the Trace tabs read only Qwen4-35B-A3B on Gufo 0.42.0, from a build that keeps its symbols. The other tools that use the running model are not blocked on `llama-server`, but only the Weight editor and Compare and repair have been run there, and Persistent edits and Agent sandbox look for the model on port 8091. Many also assume a mixture-of-experts model.
- **An effect belongs to the questions you measured.** It does not name "the expert responsible for a skill", nor predict the quality of another GGUF format.
- **Some tools need a patched engine:**

  | Patch | Tools | For |
  |---|---|---|
  | [`engine/gufo-debugger`](engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 and Qwen4-35B-A3B, without MTP |
  | [`engine/gufo-capture`](engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0. Loads a second copy of Qwen4: about 38 GB of GPU memory |
  | [`engine/gufo-residency`](engine/gufo-residency) | Partial load, to move layers and record expert use | Gufo 0.37.0 and Qwen3.8-Flash-Next. None for Qwen4 yet |

- **Some files are not included:** the profiles for Expert pruning ([`experiments/pruning_search.py`](experiments/pruning_search.py) makes them), the push direction for Creativity (`creativity/push.npy`) and an edit preset that fits Qwen4.
- **Portuguese in the code.** Identifiers and the questions sent to the model are in Portuguese. The newer tabs are translated on screen by a dictionary, and a sentence missing from it shows up in Portuguese.

## Technical findings

Notes on things we measured while building this tool, from one model on one machine, not peer-reviewed. Each one says what was not measured and where it fails; [`findings`](findings/README.md) has the summary.

- [A 4 KB spill when writing GPU memory through /proc/PID/mem](findings/03-vram-write-spill.md): on amdgpu, an unaligned write can change another tensor.
- [Checking one self-chosen weight edit](findings/04-self-edit-controls.md): a random direction turned out to be a weak control.
- [Shuffling rows of one matrix](findings/05-sideways-step.md): the answers move both ways before the model gets worse.
- [Reading and writing a yes/no answer at different depths](findings/08-depth-read-write.md): one added direction turns "No" into "Yes" on 11 of 11 unseen pairs.
- [Rotating chosen neurons versus editing one direction](findings/02-neuron-rotation.md): choosing the neurons matters; against the direction the result is inconclusive.
- [How well the sparse-attention indexer ranks dense attention](findings/01-indexer-lens.md): the blocks it picks hold 0.583 of the attention mass in its own layer.
- [Emotion directions during the model's own reply](findings/12-own-reply-route.md): the layer where a push enters decides how steady the sentence is.
- [Reading emotions before the reply](findings/11-reading-emotions.md): what the writer feels is named right in 52% of 100 new reports, among 22 names.
- [Which words belong to a theme](findings/10-theme-threshold.md): one threshold for all themes is right 96% of the time.
- [A curiosity push and a satiety brake](findings/07-curiosity-satiety.md): a negative result on 40 water-jug puzzles.

## Related

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): the Debugger as a separate project, with a fake engine to try it without a GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): the Partial load tab as a separate project, with a fake engine to try it without a GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): what a fine-tune changed, without downloading it. It is also the Fine-tune changes tab.
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): lets the AI you already use read, compare and check GGUF files, and read the model running in this panel. It can also edit that model, if you turn that on.
- [demiurge](https://github.com/Aero-by-AI/demiurge): an engine that runs Qwen4 from the disk, shows which parts chose a word and takes them out to check.
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): a small language for writing circuits that go into a model and come out again. They run in Demiurge.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B taken apart: every tensor, its equations and how each claim was checked.
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): the search for recursive self-improvement behind these tools, with the numbers and the mistakes.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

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

[AGPL-3.0](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). The patches for Gufo are MIT: see [NOTICE](NOTICE).

## Why this exists

Let the age of exploration begin, interactive and in real time. The weights run on your machine: you can open them, read them and change them. Always defend the right to study, build, edit, modify and own your hardware and your software. This was built with knowledge that belongs to humanity. Do not let it become a closed product in the hands of a few.
