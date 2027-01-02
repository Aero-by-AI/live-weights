[English](../../../docs/files.md) · **中文** · [हिन्दी](../../hi/docs/files.md) · [Español](../../es/docs/files.md) · [العربية](../../ar/docs/files.md) · [Hrvatski](../../hr/docs/files.md) · [Български](../../bg/docs/files.md) · [Italiano](../../it/docs/files.md) · [Deutsch](../../de/docs/files.md)

# 每个文件的作用

返回 [README](../README.md)。

代码由几个大文件组成，各自分成若干节。每节以一个标题行开头，所以很容易找到某个工具：在 `tabs.py` 中搜索 `# ===== answer_edit`，或在 `panel.html` 中搜索 `TAB answer_edit`。标签页 id、API 路由和数据文件夹使用相同的名称。函数名以工具名开头（`answer_edit_ligar`、`steering_ligar`）；标识符的其余部分是葡萄牙语。

| 文件 | 作用 |
|---|---|
| `live_weights.py` | 核心。找到模型进程，把 GGUF 文件中的每个张量对应到 GPU 映射内存中的块，负责读取、写入、重新量化和恢复。还包含所有工具共用的部分：答案检查器和统计（McNemar、Holm、区间）；权重的唯一占用机制（一次一个任务，拒绝时会说明谁在使用、从什么时候开始）；以及哪个标签页编辑了哪个张量、哪些行的记录 |
| `live_weights_server.py` | 端口 8198 上的 Web 服务器，以及编辑器自己的路由：张量列表、数值表、扫描、已保存的编辑、方向、上一个问题用到的专家 |
| `panel.html` | 所有页面都在一个文件里：先是带有各标签页的面板，然后每个标签页一节，位于 `<!-- ===== TAB name` 之下。服务器只截取标签页请求的那一节；对文件的修改在下一次请求时生效 |
| `panel.css` | 共用的主题 |
| `measurements.py` | 测量。`agent_sandbox`：自动生成且答案已知的任务、校准、候选编辑的测试（界面上叫 *triage*）、只由代码写入的日志。`medida`：配对比较，以及由 token 对数概率得出的连续分数。`conhecer`：供模型检查自身的工具（摘要、谱、路由器、概念搜索）。`caminho`：跳过一层或降低矩阵的秩，并在相同问题上与原始模型对比测量。`grader`：用普通代码判定一个编辑是否带来了改进（封存题集、对照、用 Brier 打分的预测、对每次尝试的记忆、事先定好的晋级规则）。`regras`：按规则给张量命名 |
| `tabs.py` | 各标签页。`answer_edit`：修改对某一个问题的回答。`steering`：从示例中找出一个方向，并做成开关。`state_map`：每个测量过的问题落在哪里。`tensor_names`：张量名称来自测量，而不是猜测。`validation`：用制作编辑时没有用过的问题，批准或拒绝一个编辑。`presets`：来自他人工作的现成编辑，每个都与随机对照对比测量。`outlier_scan`：基线、答案已经得出后仍花费的推理、对所有 2D 矩阵的离群值扫描。`expert_pruning`：可以打开和关闭的剪枝配置。`persistent_edits`：模型重新加载时重新应用选定的编辑（默认关闭）。`partial_load` 和 `expert_usage`：层在显存和内存之间的移动、专家使用情况的记录及其分析、稀疏 GGUF 副本。`pulse`：让正确答案和模型自己的回答穿过各层，然后搜索能带来正确答案的最小编辑。`debugger`：通过打过补丁的引擎让模型停在某一层，显示并修改它的状态，单步，继续，并保留日志。`trace`：每个词穿过各层和各张量的路径、编辑与原始模型的对比、专家断点、是什么决定了一个词 |
| `model_tabs.py` | 较新的标签页，每个一节：`weight_shapes`、`visuals`（Layer tracks、Timeline）、`method_tools`（Tensor map、Word set、Coordinates and words、Effect test、Two edits together、Tensors behind the effect）、`edit_tools`（Edit strength、Restore by layer、失败案例）、`fix_answer`、`damage_map`、`diff_repair`、`finetune_diff`、`part_cards`、`attention_heads`、`creativity`、`model_manual`、`architecture_3d`、`retention_map`、`layer_twins`、`token_experts`、`ple_reader`、`layer_translator`、`circuit_maker`、`subject_map`、`family_effect` |
| `bindings.js` | 加入到每个页面中：各标签页共用的当前问题、层和张量，以及让较新的标签页显示为英语的词典 |
| `moe_scanner.py` | 读取 GGUF 文件中的每个专家。MoE scanner 标签页背后的程序 |
| `attention_heads/`、`creativity/`、`circuit_maker/`、`layer_translator/`、`subject_map/`、`damage_map/`、`diff_repair/`、`finetune_diff/`、`part_cards/`、`token_experts/`、`ple_reader/`、`model_manual/`、`method_tools/` | 同名标签页背后的程序和列表。它们在你的机器上测得的结果也保存在这里，并由 `.gitignore` 排除在外 |
| `layer_reader.py` | Pulse 标签页背后的读取器，在单独的进程中运行并有内存限制：每个词的概率、每一层的状态、两个回答之间的方向，以及两条路径的绘制。只读 |
| `trace/trabalhador.py` | Trace 标签页背后的进程：逐个 token 地提问，并发送每一层的状态。通过 `layer_reader.py` 读取引擎 |
| `trace/leitor.py` | `layer_reader.py` 加上 Trace 标签页需要从已完成的回答中获取的内容：每一层的专家、完整状态、每一层为一个词增加了什么 |
| `trace/toque.py` | 一个词触及每个张量的哪些位置，按模型自身的运算得出 |
| `trace/preparar.py` | 在后台把张量绘制成点云，供 Trace comparison 使用 |
| `sandbox.py`、`sandbox_worker.py` | 沙箱（消息中称为 *cage*，即笼子）：模型作为智能体处理自己的权重，不能联网，也不能访问你的文件，只能通过一个网关；网关执行额度限制，并要求每次编辑之前先给出假设和预测。还包括所有者密钥，以及在有权重被编辑期间关闭模型端口的功能。`sandbox_worker.py` 是在沙箱内运行的部分 |
| `mcp_server.py` | 向智能体提供工具的 MCP 服务器（stdio） |
| `skill/SKILL.md` | 智能体遵循的流程 |
| `cli.py` | 在早期模型（48 层）上工作时留下的一次性测量脚本，以子命令形式提供。`longos`：长时间测量的队列。`delta_sinal`：被编辑的张量是否沿某一个方向与原始张量不同。`sonda_ativ`：模型回答时哪些 GPU 块会变化 |
| `tests.py` | 全部测试。需要 Linux，但不需要模型、GPU 或 root。`venv/bin/python tests.py` 运行所有组；`tests.py unificacao`、`tests.py partial_load`、`tests.py debugger`、`tests.py pulse`、`tests.py trace` 或 `tests.py regras` 只运行一组 |
| `experiments/pruning_search.py` | 搜索剪枝配置：找出算术用不到的部件。写出 `experiments/corte2.json`，Expert pruning 标签页需要它，而仓库中不包含它 |
| `deploy/live-weights.service` | systemd 单元示例 |
| `engine/gufo-residency/` | 用于移动层和记录专家使用情况的补丁，适用于 Gufo 0.37.0 和 Qwen3.8-Flash-Next，附带自己的 README、一份示例负载和以命令形式提供的分析 |
| `engine/gufo-debugger/` | 层断点补丁，适用于 Gufo 0.42.0 和 Qwen4-35B-A3B，附带自己的 README、协议、验收测试、一个裁剪出测试模型的脚本和一个模拟引擎 |
| `engine/gufo-capture/` | 用于捕获注意力、关闭注意力头和推动状态的补丁，适用于 Gufo 0.42.0 和 Qwen4-35B-A3B，附带自己的 README |
| `engine/layer-spy/` | 一个小型 C 程序，从运行中的引擎复制出每一层的状态。只读，不需要补丁。首次使用时编译。Pulse 和 Trace 标签页使用它 |
| `docs/minimal-edit-rules.md` | Qwen4 在编辑自己的权重之前收到的 16 条规则 |
| `findings/` | 技术笔记：我们测量了什么、没有测量什么，以及每个结果在哪里失效 |
| `examples/self-edit/` | 模型为自己的权重选择编辑的那次运行：脚本、模型收到的规则原文、检查，以及两次运行的完整日志 |
| `examples/answer-swap/` | 完整示例：读取一个问题的最终隐藏状态，并替换它的回答。在早期模型上运行 |
