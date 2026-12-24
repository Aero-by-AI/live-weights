# What each file does

Back to the [README](../README.md).

| File | What it does |
|---|---|
| `pesos_vivo.py` | Finds the model process, maps each tensor of the GGUF file to its block in GPU-mapped memory, reads, writes, re-quantizes and restores |
| `pesos_servidor.py`, `pesos_tela.html` | Web UI on port 8198: tensor list, value table, scans, saved edits, directions, the experts the last question used |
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
| `trabalho.py` | A single reservation of the weights for the whole panel: one job at a time, and a refusal says who is using them and since when |
| `posse.py` | Records which tab edited which tensor and which rows, so one tab does not overwrite or undo another's edit |
| `correcao.py` | The answer checker and the statistics (McNemar, Holm, intervals) shared by the whole panel |
| `regras.py`, `teste_regras.py` | Tensor names by rule: zeroes each type of tensor, compares the answers with the original on paired questions, confirms on new ones, and derives the description from the result; with its tests |
| `carga.py`, `carga.html`, `expert_usage.py` | Partial load: layers between VRAM and RAM, expert use recordings and their analysis, and skeletons |
| `teste_unificacao.py`, `teste_carga.py` | Tests of the shared parts and of Partial load. They need Linux, but no model, GPU or root: `venv/bin/python teste_unificacao.py`, `venv/bin/python teste_carga.py`, and the same for `teste_regras.py` |
| `engine/gufo-residency/` | The Gufo patch for moving layers and recording expert use, with its own README, a sample workload and the analysis as a command |
| `troca.py`, `troca.html` | Answer swap as a tool: create, switch, and measure swaps |
| `areas.py`, `areas.html` | Areas: a direction found from examples, turned into an on/off switch |
| `prova.py`, `prova.html` | Approval: the judge applied to an edit, with the result shown |
| `receitas.py`, `receitas.html` | Recipes: ready-made edits from other people's work, one click each, measured against a random control |
| `poda.py`, `poda.html`, `exp_area/corte2.py` | Neural pruning: the search for pieces arithmetic does not use, and saved profiles that switch on and off |
| `injecao.py`, `injecao.html` | Injection: edits live in the loaded model's memory, so this re-applies the chosen ones when the model reloads (off by default) |
| `nomes.py`, `nomes.html` | Tensor names: each type of tensor gets its name from a measurement (see `regras.py`), not from a guess |
| `examples/answer-swap/` | Worked example: read the final hidden state of a question and swap its answer |
