# What each file does

Back to the [README](../README.md).

The panel used to be one file per tool. It is now a few larger files. Inside each one, every former file is a section under a header such as `# ===== answer_edit (was troca.py) =====`, so a tool is still easy to find. Names that existed in more than one tool got the tool's name in front (`answer_edit_ligar`, `steering_ligar`).

| File | What it does |
|---|---|
| `live_weights.py` | The core. Finds the model process, maps each tensor of the GGUF file to its block in GPU-mapped memory, reads, writes, re-quantizes and restores. Also the parts every tool shares: the answer checker and the statistics (McNemar, Holm, intervals), the single reservation of the weights (one job at a time, and a refusal says who is using them and since when), and the record of which tab edited which tensor and which rows |
| `live_weights_server.py` | Web server on port 8198 and the editor's own routes: tensor list, value table, scans, saved edits, directions, the experts the last question used |
| `panel.html` | Every page in one file: the panel with its tabs first, then one section per tab under `<!-- ===== TAB name (was name.html) ===== -->`. The server cuts out the section a tab asks for; an edit to the file is live on the next request |
| `panel.css` | The shared theme |
| `measurements.py` | Measuring. `agent_sandbox`: generated tasks with known answers, calibration, triage, a log written only by code. `medida`: paired comparison and a continuous score from token log-probabilities. `conhecer`: tools for the model to inspect itself (summaries, spectra, router, concept search). `caminho`: skip a layer or reduce the rank of a matrix, measured against the original on the same questions. `grader`: the judge, in plain code (sealed question set, controls, forecasts scored with Brier, memory of every attempt, promotion rule fixed in advance). `regras`: tensor names by rule |
| `tabs.py` | The tabs. `answer_edit`: answer swap. `steering`: a direction found from examples, turned into an on/off switch. `state_map`: where each measured question lands. `tensor_names`: tensor names from a measurement, not from a guess. `validation`: the judge applied to an edit. `presets`: ready-made edits from other people's work, each measured against a random control. `outlier_scan`: baseline, reasoning spent after the answer is known, a scan of every 2D matrix for outliers. `expert_pruning`: neural pruning profiles that switch on and off. `persistent_edits`: re-applies the chosen edits when the model reloads (off by default). `partial_load` and `expert_usage`: layers between VRAM and RAM, expert use recordings and their analysis, skeletons. `pulse`: walks the right answer and the model's own through the layers, then searches for the smallest edit that brings the right one. `debugger`: stops the model at a layer through the patched engine, shows and changes its state, steps, continues, and keeps a log. `trace`: the path of each word through the layers and over the tensors, the comparison of an edit with the original, the expert breakpoint, what decided a word |
| `layer_reader.py` | The reader behind the Pulse tab, in a process of its own with a memory limit: the chance of each word, the state of every layer, the direction between two answers and the drawing of both paths. Read only |
| `trace/trabalhador.py` | The process behind the Trace tabs: asks the question one token at a time and sends the state of each layer. Reads the engine through `layer_reader.py` |
| `trace/leitor.py` | `layer_reader.py` plus what the Trace tabs need from a ready answer: the experts of each layer, the whole state, what each layer added to a word |
| `trace/toque.py` | Where a word touches each tensor, through the model's own arithmetic |
| `trace/preparar.py` | Draws the tensors as clouds of points, in the background, for Trace comparison |
| `sandbox.py`, `sandbox_worker.py` | The cage: the model works on itself as an agent with no network and no file access, through a gate that enforces budgets and requires a hypothesis and a forecast before any edit. `sandbox_worker.py` stays separate because it is the only file that runs inside the cage |
| `mcp_server.py` | MCP server (stdio) exposing the tools to the agent |
| `skill/SKILL.md` | The procedure the agent follows |
| `cli.py` | One-off measurement scripts, as subcommands: `cli.py longos`, `delta_sinal`, `sonda_ativ` |
| `tests.py` | All the tests. They need Linux, but no model, GPU or root. `venv/bin/python tests.py` runs every group; `tests.py unificacao`, `tests.py partial_load`, `tests.py debugger`, `tests.py pulse`, `tests.py trace` or `tests.py regras` runs one |
| `experiments/pruning_search.py` | The search for the pruning profiles: the pieces arithmetic does not use |
| `engine/gufo-residency/` | The Gufo patch for moving layers and recording expert use, with its own README, a sample workload and the analysis as a command |
| `engine/gufo-debugger/` | The Gufo patch for layer breakpoints, with its own README, the protocol, the acceptance tests, a script that cuts a test model and a simulated engine |
| `engine/layer-spy/` | A small C program that copies the state of each layer out of the running engine. Read only, no patch. Built on first use |
| `docs/minimal-edit-rules.md` | The 16 rules Qwen4 received before editing its own weights |
| `examples/self-edit/` | The run in which the model picked an edit to its own weights: the script, the rules as the model received them, the check and the full logs of two runs |
| `examples/answer-swap/` | Worked example: read the final hidden state of a question and swap its answer |
