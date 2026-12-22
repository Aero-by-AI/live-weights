<p align="center"><img src="docs/banner.svg" alt="live-weights: edit the weights of an LLM while it is running" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
</p>

**live-weights** opens a local LLM that is already running, finds every tensor in GPU memory and lets you read and rewrite the numbers while the model keeps answering. Ask a question, change a weight, ask again, undo. Nothing on disk changes.

On top of the editor there is a harness that lets the model study and edit its own weights, with a judge written in plain code deciding whether anything improved. That makes it **a testbed for recursive self-improvement experiments**: the model proposes an edit to itself, the edit is applied and measured, and the result feeds the next attempt.

<p align="center"><img src="docs/surgeon.jpg" alt="Illustration: a surgeon lifting one glowing cube out of a brain made of cubes" width="100%"></p>

<p align="center"><img src="docs/editor.jpg" alt="The weight editor: tensor list, weight image, expert activation map and a test question" width="100%"></p>
<p align="center"><sub>The weight editor. Left: the tensors of the loaded model. Centre: one tensor as an image, and the map of which of the 512 experts each layer used for the last question. Right: ask the model, compare before and after.</sub></p>

## Why it is useful

**The loop is seconds, not a rebuild.** Normally, trying one idea on a model's weights means editing the checkpoint, converting it, quantizing it again and reloading it. Here the model stays loaded: you change the numbers where they already are and ask the next question straight away.

- **Zero a whole tensor of one layer in about 12 seconds, put it back in under 4.** A search that switched 240 pieces off and on, re-testing the model after each one, ran in about an hour on one desktop GPU.
- **See quantization as it happens.** Every write lands in the tensor's own format (Q4_K, Q5_1, Q8_0...) and the editor shows how far the stored result is from what you asked for, tensor by tensor.
- **Before and after, same question, same session.** No second copy of the model, no second process, no waiting for a reload to compare.
- **Undo is always there.** The file on disk is never written, so any tensor, or all of them, can be restored from it with one click.
- **Other people's edits become one click.** A published direction or recipe can be applied, measured against a random edit of the same size, and removed, without producing a new model file.
- **Ablation without tooling.** "What breaks if this piece is gone?" is a click and a question, for any tensor loaded on the GPU.
- **Edits survive a reload when you want them to.** Injection re-applies the ones you ticked the next time the model loads.
- **No training, no gradients, no dataset.** It runs next to the model you already use, on the GPU it is already on.

> **Status: experimental.** The tooling works and the measurements are careful. So far **no edit has produced an improvement that survived the sealed confirmation test.** What it has produced is a way to look inside a running model and test ideas in seconds instead of training runs.

## What you can do with it

| | |
|---|---|
| **Edit weights live** | Pick any tensor, see it as an image or as numbers, multiply, add, zero, add noise, copy a block, undo. Quantized tensors (Q4_K, Q5_1, Q8_0...) are re-quantized on write, and the editor reports how far the result is from what you asked for. |
| **See what a question uses** | Ask something and see which of the experts each layer routed to. |
| **Swap an answer** | Make the model answer "House" where it said "Egg", by editing one row, and measure how many other answers moved. |
| **Prune like a tree** | Switch off whole pieces one at a time and keep the cut only while the sums stay exact. Save the result as a profile and toggle it with one click. |
| **Map behaviour** | Every measured question becomes a point; similar internal states land close together, and the map fills in as you test. |
| **Run a recipe** | Ready-made edits from other people's work, one click each, always measured against a same-size random control. |
| **Keep edits across reloads** | Edits live in memory and vanish when the model reloads. Injection re-applies the ones you chose, off by default. |
| **Let the model do it** | The model runs as an agent inside a cage with no network and no files, with tools to read and edit only its own weights. It must forecast before each edit; code scores the forecast. |

## Where else it helps

The live loop pays off most when the next edit depends on the result of the last one.

**Works today**

- **Check whether an expert matters for an answer.** Find questions that route to it, turn its weights down in steps and compare the change in logprob against control questions and control experts. This separates "it lit up" from "changing it changed the answer".
- **Test your health checks.** Inject a known degradation into the loaded model and see whether the service's own tests raise the alarm, then restore.
- **Teach quantization hands-on.** Apply growing deltas and show when re-quantization erases them, when they survive and when they start to change an answer.

**Within reach** (the pieces exist, the workflow is not built yet)

- **Locate a fine-tune or merge regression.** Put the base weights back group by group until the broken case passes again. Needs base-minus-variant deltas and an automated search.
- **Decide which tensors deserve more bits in a mixed quantization.** Simulate the precision loss one tensor at a time and measure where real tasks suffer. A triage only: the chosen profile still has to be built and tested as a real GGUF.
- **Find where two runtimes diverge.** Apply the same small perturbation in both and compare logits layer by layer. Needs a comparator.
- **Pick an adapter's strength before merging.** Sweep the coefficient of the delta and watch the trade-off between the target task and control tasks.

What it does not do: predict the exact quality of another GGUF format, or name "the expert responsible for a skill". An effect measured on specific questions is a fact about those questions.

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: the running model, the live-weights server, the panel, the GGUF file, the cage and the judge" width="100%"></p>

1. The model is already running. A small server finds its process and maps every tensor of the GGUF file to where it sits in GPU memory.
2. Through that map, any weight can be read or rewritten while the model keeps answering. Nothing on disk changes, and one call restores the original.
3. The model itself can run as an agent in a sandbox with no network and no files. Its only tools are the ones that read and edit its own weights.
4. Before each edit it must state a hypothesis and a numeric forecast. The harness applies the edit, asks the same questions to the original and the edited model, compares, and restores.
5. A judge written in plain code decides if anything improved: hidden questions, controls, and a pass rule fixed in advance. The model never grades itself.
6. Every attempt is stored, with the forecast and the result, so the next session starts from what was already tried.

## Results so far

### Swapping an answer

Asked "What does the hen lay?" the model says "Egg". One row of the output matrix is edited in memory and it says "House" instead. The same was done for 20 questions, in two ways, checking each time whether the other answers changed too.

| | Simple edit | Clean edit |
|---|---|---|
| Answers swapped | 20 of 20 | 20 of 20 |
| Other questions changed, per swap | 14.9 of 19 | 0 of 19 |
| Control questions changed, per swap | 3.8 of 8 | 0 of 8 |

The scripts, the full results and the explanation are in [`examples/answer-swap`](examples/answer-swap).

### Neural pruning of arithmetic

Like pruning a tree: switch off whole pieces of the model (one tensor of one layer at a time, 240 pieces in total), keep the cut only if a set of sums still comes out exact, and move on. Then check with sums the search never saw.

<p align="center"><img src="docs/pruning-chart.svg" alt="Bar chart: exact answers on unseen sums for light, medium and heavy pruning across five difficulty levels" width="100%"></p>

| Profile | Pieces off (of 240) | Small sums | Subtraction, times table | Three digits | Two-digit multiplication, division | Large and mixed | General knowledge |
|---|---|---|---|---|---|---|---|
| Light | 36 | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 | 18 of 20 | 10 of 10 |
| Medium | 74 | 20 of 20 | 20 of 20 | 16 of 20 | 12 of 20 | 8 of 20 | 9 of 10 |
| Heavy | 97 | 17 of 20 | 19 of 20 | 2 of 20 | 5 of 20 | 0 of 20 | 3 of 10 |

- Small sums still mostly work with 40% of the pieces switched off (17 and 19 of 20). Large sums only hold with 15% off.
- Running the search in a different order removed a different set of pieces: there is more than one minimal path.
- A zeroed tensor is still computed, so nothing gets faster or smaller yet.
- One model, one run, small question sets. Treat it as a first look, not a benchmark.

<p align="center"><img src="docs/pruning.jpg" alt="The Neural pruning tab: results per difficulty level and a grid of which pieces were removed in each layer" width="100%"></p>
<p align="center"><sub>The Neural pruning tab. Each column of the grid is one of the 48 layers; dashed cells are the pieces switched off.</sub></p>

The search script is [`exp_area/corte2.py`](exp_area/corte2.py). Profiles are specific to a model, so the tab is empty until you run the search on yours.

### The map

<p align="center"><img src="docs/map.jpg" alt="The Map tab: measured questions as points, grouped by how similar the model's internal state is" width="100%"></p>
<p align="center"><sub>Each point is a question the model answered (the label is its answer). Points sit close when the model's final internal state is similar. Related questions fall into separate clusters.</sub></p>

### What did not work

- No edit proposed by the model has passed the sealed test.
- A search for a "mathematics area" among the experts found experts that light up when reading sums, but switching them off or amplifying them four times did not change the answers. Lighting up is not the same as doing the work.
- A published recipe for "thinking less" reproduced its edit exactly. On six easy questions it used 10% fewer tokens, against 1% for a random control of the same size: too small a set to call.

## Warning

- The server runs as **root** and reads and writes the memory of another process through `/proc/<pid>/mem`.
- A bad write can corrupt the loaded model until it is restored from disk or reloaded. It does not touch the model file on disk.
- It was written for one machine and one setup. Expect to adapt it. Do not expose the port outside a network you trust.
- Linux only.

## How to use

These steps describe the setup it was developed on. Nobody has run it from a fresh clone yet, so expect to adjust.

1. Start your model as usual (the runtime must keep the weights in GPU memory mapped into its process). The code expects the model's HTTP API on `127.0.0.1:8091`; change `MODELO_API` in `pesos_servidor.py` and `PORTA_MODELO` in `gaiola.py` if yours differs.
2. Install the dependencies:
   ```
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
3. Start the server as root:
   ```
   sudo venv/bin/python -u pesos_servidor.py
   ```
   On first start it creates the owner key in `/etc/pesos-vivo/pesos-dono.chave` (root only). `deploy/pesos-vivo.service` is an example systemd unit.
4. Open `http://127.0.0.1:8198/` for the panel. Every tool is a tab: Triage, Map, Weight editor, Answer swap, Areas, Approval, Neural pruning, Recipes, Injection, Tensor names, Environment. In the Weight editor tab: pick a tensor, read its values, change them, compare with disk, restore.
5. Open the Environment tab for the measuring side: calibrate the tasks, prepare the sealed set, run the controls, and start a session of the model inside the cage.
6. Without the UI, the same core works from the command line:
   ```
   sudo venv/bin/python pesos_vivo.py mapa            # list tensors and where they are
   sudo venv/bin/python pesos_vivo.py ler <tensor>    # read values
   sudo venv/bin/python pesos_vivo.py diff            # what differs from disk
   sudo venv/bin/python pesos_vivo.py restaurar <tensor>
   ```
7. To give the tools to an agent outside the cage, register `pesos_mcp.py` as a stdio MCP server. Outside the cage it can only read and measure; edits are refused.

## What is in here

| File | What it does |
|---|---|
| `pesos_vivo.py` | Finds the model process, maps each tensor of the GGUF file to its block in GPU-mapped memory, reads, writes, re-quantizes and restores |
| `pesos_servidor.py`, `pesos_tela.html` | Web UI on port 8198: tensor list, value table, scans, saved edits, directions, activation colouring of routed experts |
| `conhecer.py` | Tools for the model to inspect itself: summaries, spectra, router, concept search |
| `caminho.py` | Path experiments: skip a layer, reduce the rank of a matrix, measured against the original on the same questions |
| `entorno.py`, `entorno.html` | The measuring environment: generated tasks with known answers, calibration, triage, a log written only by code |
| `medida.py` | Paired comparison (McNemar) and a continuous score from token log-probabilities |
| `juiz.py` | The judge, in plain code: sealed question set, controls, forecasts scored with Brier, memory of every attempt, promotion rule fixed in advance |
| `gaiola.py`, `gaiola_dentro.py` | The cage: the model works on itself as an agent with no network and no file access, through a gate that enforces budgets and requires a hypothesis and a forecast before each edit |
| `pesos_mcp.py` | MCP server (stdio) exposing the tools to the agent |
| `skill/SKILL.md` | The procedure the agent follows |
| `longos.py`, `delta_sinal.py`, `sonda_ativ.py` | One-off measurement scripts |
| `painel.html`, `tema.css` | The single panel: one tab per tool, shared theme |
| `triagem.py`, `triagem.html` | Triage: baseline on a graded question set, how much reasoning happens after the answer is already known, a scan of every 2D matrix for outliers, and edit tests against same-size random controls |
| `mapa.py`, `mapa.html` | Map: where each measured question lands, built up as tests are run |
| `troca.py`, `troca.html` | Answer swap as a tool: create, switch, and measure swaps |
| `areas.py`, `areas.html` | Areas: a direction found from examples, turned into an on/off switch |
| `prova.py`, `prova.html` | Approval: the judge applied to an edit, with the result shown |
| `receitas.py`, `receitas.html` | Recipes: ready-made edits from other people's work, one click each, measured against a random control |
| `poda.py`, `poda.html`, `exp_area/corte2.py` | Neural pruning: the search for pieces arithmetic does not use, and saved profiles that switch on and off |
| `injecao.py`, `injecao.html` | Injection: edits live in the loaded model's memory, so this re-applies the chosen ones when the model reloads (off by default) |
| `nomes.py`, `nomes.html` | Tensor names: the model proposes a plain name for each tensor; names without a test behind them are guesses |
| `examples/answer-swap/` | Worked example: read the final hidden state of a question and swap its answer |

## What it depends on

- A GGUF model served by a runtime that keeps the weights in GPU memory mapped into its own process. It was developed against a ROCm runtime serving a hybrid SSM/attention model with a mixture-of-experts FFN; several tools (router, experts, layer map) assume that architecture.
- `llama-server` is detected and the basic editor works with it, but that path is much less tested.
- Re-quantizing K-quant tensors needs `libggml-base.so` from llama.cpp, in `lib/` or pointed to by `PESOS_GGML`.
- The cage uses `systemd-run`, `iptables` and an agent CLI (`PESOS_AGENTE`, defaults to `claude` on the PATH) talking to the local model.
- Python 3 with `numpy` and `gguf`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Networks allowed to reach the UI, comma separated |
| `PESOS_GGML` | (none) | Path to `libggml-base.so` |
| `PESOS_SKILL` | `skill/SKILL.md` | Skill file copied into the cage |
| `PESOS_AGENTE` | `claude` on the PATH | Agent binary run inside the cage |

The owner key is read from `/etc/pesos-vivo/pesos-dono.chave` (created on first start, root only). Routes that leave an edit switched on require it.

## Language

Code comments, tool messages and the UI are in Portuguese. Translations are welcome.

## License

Not chosen yet.

## Why this exists

Let the age of exploration begin, interactive and in real time. The weights run on your machine: you can open them, read them and change them. Always defend the right to study, build, edit, modify and own your hardware and your software. This was built with knowledge that belongs to humanity. Do not let it become a closed product in the hands of a few.
