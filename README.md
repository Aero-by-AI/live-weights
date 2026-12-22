# live-weights

A live weight editor for a local LLM that is already running, plus a harness that lets the model study and edit its own weights. No training, no gradients.

Think of Cheat Engine, but the target is the tensors of a model loaded on the GPU.

> **Status: experimental.** The tooling works and the measurements are solid. So far **no edit has produced an improvement that survived the sealed confirmation test.**

## Warning

- The server runs as **root** and reads and writes the memory of another process through `/proc/<pid>/mem`.
- A bad write can corrupt the loaded model until it is restored from disk or reloaded. It does not touch the model file on disk.
- It was written for one machine and one setup. Expect to adapt it. Do not expose the port outside a network you trust.
- Linux only.

## How it works

1. The model is already running. A small server finds its process and maps every tensor of the GGUF file to where it sits in GPU memory.
2. Through that map, any weight can be read or rewritten while the model keeps answering. Nothing on disk changes, and one call restores the original.
3. The model itself runs as an agent in a sandbox with no network and no files. Its only tools are the ones that read and edit its own weights.
4. Before each edit it must state a hypothesis and a numeric forecast. The harness applies the edit, asks the same questions to the original and the edited model, compares, and restores.
5. A judge written in plain code decides if anything improved: hidden questions, controls, and a pass rule fixed in advance. The model never grades itself.
6. Every attempt is stored, with the forecast and the result, so the next session starts from what was already tried.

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

## Example: swapping an answer

Asked "What does the hen lay?" the model says "Egg". One row of the output matrix is edited in memory and it says "House" instead. The same was done for 20 questions, in two ways, checking each time whether the other answers changed too.

| | Simple edit | Clean edit |
|---|---|---|
| Answers swapped | 20 of 20 | 20 of 20 |
| Other questions changed, per swap | 14.9 of 19 | 0 of 19 |
| Control questions changed, per swap | 3.8 of 8 | 0 of 8 |

The scripts, the full results and the explanation are in [`examples/answer-swap`](examples/answer-swap).

## Example: neural pruning of arithmetic

Like pruning a tree: switch off whole pieces of the model (one tensor of one layer at a time, 240 pieces in total), keep the cut only if a set of sums still comes out exact, and move on. Then check with sums the search never saw.

| Profile | Pieces switched off (of 240) | Small sums | Subtraction, times table | Three digits | Two-digit multiplication, division | Large and mixed | General knowledge |
|---|---|---|---|---|---|---|---|
| Light | 36 | 20 of 20 | 20 of 20 | 20 of 20 | 20 of 20 | 18 of 20 | 10 of 10 |
| Medium | 74 | 20 of 20 | 20 of 20 | 16 of 20 | 12 of 20 | 8 of 20 | 9 of 10 |
| Strong | 97 | 17 of 20 | 19 of 20 | 2 of 20 | 5 of 20 | 0 of 20 | 3 of 10 |

What it shows so far: the harder the sum, the more of the model it needs, and the result depends on the order of the search (there is more than one minimal path). What it does not do: a zeroed tensor is still computed, so nothing gets faster or smaller yet. One model, one run, small question sets.

The search script is `exp_area/corte2.py`; the Neural pruning tab switches a saved profile on and off, and the Injection tab can re-apply chosen edits after the model reloads.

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
