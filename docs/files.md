# What each file does

Back to the [README](../README.md).

The panel used to be one file per tool. It is now a few larger files. Inside each one, every former file is a section under a header such as `# ===== troca (was troca.py) =====`, so a tool is still easy to find. Names that existed in more than one tool got the tool's name in front (`troca_ligar`, `areas_ligar`).

| File | What it does |
|---|---|
| `pesos_vivo.py` | The core. Finds the model process, maps each tensor of the GGUF file to its block in GPU-mapped memory, reads, writes, re-quantizes and restores. Also the parts every tool shares: the answer checker and the statistics (McNemar, Holm, intervals), the single reservation of the weights (one job at a time, and a refusal says who is using them and since when), and the record of which tab edited which tensor and which rows |
| `pesos_servidor.py` | Web server on port 8198 and the editor's own routes: tensor list, value table, scans, saved edits, directions, the experts the last question used |
| `painel.html` | Every page in one file: the panel with its tabs first, then one section per tab under `<!-- ===== TAB name (was name.html) ===== -->`. The server cuts out the section a tab asks for; an edit to the file is live on the next request |
| `tema.css` | The shared theme |
| `medidas.py` | Measuring. `entorno`: generated tasks with known answers, calibration, triage, a log written only by code. `medida`: paired comparison and a continuous score from token log-probabilities. `conhecer`: tools for the model to inspect itself (summaries, spectra, router, concept search). `caminho`: skip a layer or reduce the rank of a matrix, measured against the original on the same questions. `juiz`: the judge, in plain code (sealed question set, controls, forecasts scored with Brier, memory of every attempt, promotion rule fixed in advance). `regras`: tensor names by rule |
| `abas.py` | The tabs. `troca`: answer swap. `areas`: a direction found from examples, turned into an on/off switch. `mapa`: where each measured question lands. `nomes`: tensor names from a measurement, not from a guess. `prova`: the judge applied to an edit. `receitas`: ready-made edits from other people's work, each measured against a random control. `triagem`: baseline, reasoning spent after the answer is known, a scan of every 2D matrix for outliers. `poda`: neural pruning profiles that switch on and off. `injecao`: re-applies the chosen edits when the model reloads (off by default). `carga` and `expert_usage`: layers between VRAM and RAM, expert use recordings and their analysis, skeletons |
| `gaiola.py`, `gaiola_dentro.py` | The cage: the model works on itself as an agent with no network and no file access, through a gate that enforces budgets and requires a hypothesis and a forecast before any edit. `gaiola_dentro.py` stays separate because it is the only file that runs inside the cage |
| `pesos_mcp.py` | MCP server (stdio) exposing the tools to the agent |
| `skill/SKILL.md` | The procedure the agent follows |
| `ferramentas_cli.py` | One-off measurement scripts, as subcommands: `ferramentas_cli.py longos`, `delta_sinal`, `sonda_ativ` |
| `testes.py` | All the tests. They need Linux, but no model, GPU or root. `venv/bin/python testes.py` runs every group; `testes.py unificacao`, `testes.py carga` or `testes.py regras` runs one |
| `exp_area/corte2.py` | The search for the pruning profiles: the pieces arithmetic does not use |
| `engine/gufo-residency/` | The Gufo patch for moving layers and recording expert use, with its own README, a sample workload and the analysis as a command |
| `examples/answer-swap/` | Worked example: read the final hidden state of a question and swap its answer |
