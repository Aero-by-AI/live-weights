<p align="center"><img src="docs/banner.svg" alt="live-weights: edit the weights of an LLM while it is running" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
</p>

**live-weights** lets you change the weights of a local LLM while it is running. Ask a question, change a number, ask again, undo. No reload, no training, and the model file on disk is never touched.

<p align="center"><img src="docs/editor.jpg" alt="The weight editor: tensor list, the numbers of one tensor, active experts and a test question" width="100%"></p>
<p align="center"><sub>Left: the tensors of the loaded model. Centre: the numbers of one tensor, ready to edit, and the experts the last question used. Right: ask the model and compare before and after.</sub></p>

[What you can do](#what-you-can-do) · [Results](#results-so-far) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Limits](#limits)

> [!WARNING]
> The server runs as **root** and writes into the memory of another process. A bad write can break the loaded model until you restore it or reload it. Keep the port inside a network you trust.

## Why

Trying one idea on a model's weights usually means editing the checkpoint, converting it, quantizing it and loading it again. Here the model stays loaded and you change the numbers where they already are.

- **Fast:** zeroing a whole tensor of one layer takes about 12 seconds, and putting it back takes under 4.
- **Reversible:** any tensor, or all of them, can be restored from the file on disk.
- **Honest about quantization:** each write is stored in the tensor's own format (Q4_K, Q5_1, Q8_0...), and the editor shows how far the stored value is from what you asked for.

## Watch a word cross the model

A question asked live. Each word is a line crossing the layers from input to output, blue for the question and orange for the answer. The panel on the right shows what the model would say if it stopped at that layer.

https://github.com/user-attachments/assets/0799de86-6397-42c7-9b30-a9b12965ed1c

The same question drawn over the weights. Each cloud is the same tensor in one of the 48 layers, and the yellow points are the rows the word lights up most.

https://github.com/user-attachments/assets/80ef3900-feac-4701-8b8f-252557e79a7f

These two views are not in this repository yet.

## What you can do

Every tool is a tab of the same panel.

| Tab | What it is for |
|---|---|
| **Weight editor** | See and change the numbers of a tensor: multiply, add, zero, add noise, copy a block, undo. Also shows which experts a question used. |
| **Targeted answer edit** | Make the model say "House" where it said "Egg", and measure how many other answers moved. |
| **Expert pruning** | Switch off whole pieces and keep each cut only while the sums stay exact. |
| **Edit presets** | Apply published edits in one click, always measured against a random edit of the same size. |
| **Steering directions** | Find a direction from examples and turn it into an on/off switch. |
| **Outlier scan** | Scan the matrices for outliers and test edits on graded questions. |
| **State map** | See measured questions as points: similar internal states land close together. |
| **Tensor names** | Give each type of tensor a name based on what breaks when it is zeroed. |
| **Validation** | Put an edit through the judge: hidden questions, controls and a rule fixed in advance. |
| **Persistent edits** | Re-apply chosen edits when the model reloads. Off by default. |
| **Partial load** | Start from a nearly empty copy of the model and pull in only the weights you want. See the [guide](docs/partial-load.md). |
| **Debugger** | Stop the model at a layer in the middle of a word, read and change its state, step one layer, go on. Needs a [patched engine](engine/gufo-debugger). |
| **Agent sandbox** | Let the model study and edit its own weights, in a cage with no network and no files. |

The Agent sandbox tab makes this a testbed for **recursive self-improvement**. The model proposes an edit to itself and forecasts the result; the edit is applied, measured and stored for the next attempt. Plain code decides whether anything improved. The model never grades itself.

## Debugger

As far as we know, this is the first debugger for language models that works from the outside, like gdb: it attaches to an engine that is already running, stops a forward pass at a layer, lets you read and change the state, steps one layer and resumes. We looked at 16 debuggers and similar tools and found none that does all four.

Breakpoints for a language model. The Debugger tab attaches from outside to an engine that is already running, and works on the answer while it is being computed:

- **Stop** after any layer, in the middle of a word, with the pass unfinished. The tab says where it stopped and why.
- **Read and change** the state at that layer: multiply it, change single values, copy it to another stop, undo.
- **Step** one layer, or **continue** from the same point. The held pass goes on; it is not run again.
- **Compare:** the same question also runs without stopping. If you change nothing, both answers must be the same.
- **If the panel goes down,** the engine releases itself after a time limit and serves requests again. The answer in progress is cancelled.

The stop happens inside the engine, so Gufo must be built with the patch in [`engine/gufo-debugger`](engine/gufo-debugger). It has been tested on the real engine with Qwen4-35B-A3B cut down to 4 layers: stopping and going on gave a bit-identical answer. The full model has not been tested yet. For Qwen4, recovery after the client crashes has only been tested on a simulated engine. The [patch's README](engine/gufo-debugger/README.md#what-we-tested) has every result.

## Results so far

**No edit has yet produced an improvement that survived the sealed test.** What works today is looking inside a running model and testing ideas in seconds.

All numbers below come from one model on one machine, with small question sets. Treat them as a first look, not a benchmark.

### Swapping an answer

Asked "What does the hen lay?", the model says "Egg". After one row of the output matrix is edited in memory, it says "House". The same was done for 20 questions, in two ways:

| | Simple edit | Clean edit |
|---|---|---|
| Answers swapped | 20 of 20 | 20 of 20 |
| Other questions changed, per swap | 14.9 of 19 | 0 of 19 |
| Control questions changed, per swap | 3.8 of 8 | 0 of 8 |

Scripts, full results and explanation: [`examples/answer-swap`](examples/answer-swap).

### Pruning arithmetic

The search switches off one tensor of one layer at a time, 240 pieces in total, and keeps the cut only if a set of sums still comes out exact. The chart shows sums the search never saw.

<p align="center"><img src="docs/pruning-chart.svg" alt="Bar chart: exact answers on unseen sums for light, medium and heavy pruning across five difficulty levels" width="100%"></p>

- With 97 of the 240 pieces off, small sums still mostly work (17 of 20), but large ones fail (0 of 20) and general knowledge drops to 3 of 10.
- With 36 pieces off, large sums hold (18 of 20) and general knowledge stays at 10 of 10.
- Another search order removed a different set of pieces, so there is more than one minimal path.
- A zeroed tensor is still computed: nothing gets faster or smaller.

The search script is [`experiments/pruning_search.py`](experiments/pruning_search.py).

### What did not work

- **Edits proposed by the model:** none has passed the sealed test.
- **A "mathematics area" among the experts:** some experts light up when reading sums, but switching them off or amplifying them four times did not change the answers.
- **A published recipe for "thinking less":** it used 10% fewer tokens on six easy questions, against 1% for a random control. The set is too small to conclude anything.

## Quick start

You need Linux, root, Python 3 and a GGUF model already running on **Gufo**, the engine this was developed on. The basic editor also works with `llama-server`, but that path is much less tested. Nobody has run these steps from a fresh clone yet, so expect to adjust them.

1. Install:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Start the server. To edit K-quant tensors such as Q4_K, point `PESOS_GGML` to `libggml-base.so` from llama.cpp:
   ```
   sudo PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. Open `http://127.0.0.1:8198/`, go to **Weight editor**, pick a tensor, change a value and ask a question. **Restore this tensor** undoes it.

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

- **In the cage:** open the **Agent sandbox** tab, calibrate the tasks, prepare the sealed set, run the controls and start a session. The cage uses `systemd-run`, `iptables` and an agent CLI that talks to the local model.
- **Outside the cage:** register `mcp_server.py` as a stdio MCP server. There, an agent can only read and measure; edits are refused.
</details>

<details>
<summary><b>Configuration</b></summary>

| Variable | Default | Meaning |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Networks allowed to reach the panel, comma separated |
| `PESOS_GGML` | (none) | Path to `libggml-base.so`; it can also be placed in `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Skill file copied into the cage |
| `PESOS_AGENTE` | `claude` on the PATH | Agent program run inside the cage |

On first start the server creates an owner key in `/etc/pesos-vivo/pesos-dono.chave`, readable only by root. Routes that leave an edit switched on require it. [`deploy/live-weights.service`](deploy/live-weights.service) is an example systemd unit.
</details>

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: the running model, the live-weights server, the panel, the GGUF file, the cage and the judge" width="100%"></p>

1. The server finds the model's process and matches the tensors of the GGUF file to their addresses in GPU memory.
2. It reads and writes those addresses through `/proc/<pid>/mem`, while the model keeps answering.
3. To undo, it copies the original bytes back from the file.

What each file does: [`docs/files.md`](docs/files.md).

## Limits

- **Not every tensor can be edited.** On the development model, the editor reaches 618 of 1224.
- **The engine matters.** It must keep the weights in GPU memory mapped into its own process. If `llama-server` reads the file through mmap, click **Make editable** first.
- **The architecture matters.** The expert, router and layer tools assume the development model: hybrid SSM/attention with mixture-of-experts.
- **An effect belongs to the questions you measured.** It does not name "the expert responsible for a skill", nor predict the quality of another GGUF format.
- **Partial load needs a patched engine** to move layers between VRAM and RAM and to record expert use. The patch is in [`engine/gufo-residency`](engine/gufo-residency).
- **The Debugger needs a patched engine too:** the patch in [`engine/gufo-debugger`](engine/gufo-debugger), for Gufo 0.42.0 and Qwen4-35B-A3B, without MTP.
- **Portuguese in the code.** The panel, comments and messages are in English; identifiers and the questions sent to the model are in Portuguese.

## Related

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.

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

Not chosen yet.

## Why this exists

Let the age of exploration begin, interactive and in real time. The weights run on your machine: you can open them, read them and change them. Always defend the right to study, build, edit, modify and own your hardware and your software. This was built with knowledge that belongs to humanity. Do not let it become a closed product in the hands of a few.
