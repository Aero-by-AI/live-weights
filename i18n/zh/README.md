[English](../../README.md) · **中文** · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="live-weights：在 LLM 运行时编辑它的权重" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** 让你在本地 LLM 运行时修改它的权重。问一个问题，改一个数，再问一遍，然后撤销。不用重新加载，不用训练，磁盘上的模型文件只有在你把编辑导出到其中时才会改变。目前它在一台 AMD 机器上运行，模型是 Qwen4-35B-A3B，一个 35B 的混合专家模型。权重编辑器支持两种引擎：**Gufo** 和 **llama.cpp**（`llama-server`）。

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="在 Qwen4 上打开权重编辑器的面板" width="100%"></p>
<p align="center"><sub>Qwen4 上的面板。左：全部工具，按工作阶段分组。中：张量列表和其中一个张量的数值，可直接编辑。右：向模型提问，比较编辑前后的回答。</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="架构图：浏览器、通过 MCP 接入的 AI 和沙箱中的智能体连接到服务器；服务器向运行中的模型提问，并在其内存中写入权重；每次恢复都来自 GGUF 文件" width="100%"></p>

[能做什么](#能做什么) · [Debugger](#debugger) · [Pulse](#pulse) · [跟踪一个词](#跟踪一个词穿过模型) · [模型编辑了自己](#模型编辑了自己) · [快速开始](#快速开始) · [现状](#现状) · [技术发现](#技术发现)

> [!WARNING]
> 服务器以 **root** 身份运行，并写入另一个进程的内存。一次错误的写入就可能弄坏已加载的模型，直到你恢复权重或重新加载模型为止。请只在你信任的网络内开放这个端口。

<a id="about-the-method"></a>

## 关于方法：探索性实验

本仓库中的研究和测试采用*探索性实验*：从一个最初的概念出发，而不是从现成的理论出发，并跟随实验所显示的结果。如果手里的手册已经写明了道路是什么样、如何运作，就不可能到达一个全新的地方。

因此，您会在科学内容中看到富有想象力的名称和类比，有时它们所指的事物已有技术名称。例如，在这里，*skeleton*（骨架）是稀疏的 GGUF 文件，*cage*（笼子）是沙箱，*layer twins*（层间孪生）是不同层中彼此匹配的专家。名称体现的是这个想法的探索过程。支撑每个结果的，是写在它旁边的测量、对照和局限。

## 为什么做这个

想在模型权重上试一个想法，通常要编辑检查点、转换、量化，再重新加载。在这里，模型一直处于加载状态，你直接在数值所在的位置修改它们。

- **快：** 编辑完马上就能再问，不用重新加载。
- **可逆：** 任何一个张量，或者全部张量，都可以从磁盘上的文件恢复。**Check restore** 会把权重与该文件进行比较。
- **如实显示量化误差：** 每次写入都按张量自己的格式存储（Q4_K、Q5_1、Q8_0……），编辑器会显示实际存储的值与你要求的值相差多少。
- **可以留存：** **Export to the GGUF** 只把编辑过的张量写入模型的副本，或写入模型文件本身。无需转换，也无需重新量化。

## 能做什么

面板有 48 个工具，按工作的先后顺序排列。你在顶部写下的问题由它们共用。[标签页说明](docs/tabs.md)逐一介绍了每个工具。

| 阶段 | 用途 | 工具 |
|---|---|---|
| **提问（Ask）** | 跟踪一个回答穿过各层：每个词的概率、用到的专家、每个注意力头在看什么、由哪些层决定 | Activation trace、Answer grid、Expert board、Word circuit、Attention heads、Layer translator、Creativity、Make a circuit、Trace comparison |
| **区域（Region）** | 找出某个主题或某项测量值在模型的哪个位置最突出 | Subjects、State map、Layer tracks、Twin layers |
| **部件（Part）** | 读取和编辑张量的数值，把权重看成形状，扫描每个专家，查看文件里写了什么 | Weight editor、Outlier scan、Weight shapes、MoE scanner、Trail map、Tensor names、Part cards、Model manual、Model inspection、3D architecture、Fine-tune changes、Tensor map、Word set、Extra input (PLE)、Coordinates and words、Words and experts |
| **编辑（Edit）** | 从一个错误回答得到一个经过测试的小编辑，替换回答，引导，剪枝，从好文件中复制张量 | Fix an answer、Compare and repair、Targeted answer edit、Steering directions、Expert pruning、Edit presets、Pulse |
| **审核（Approve）** | 测量一个编辑：有没有效果，强度应该多大，效果由什么承载，能否通过留出题 | Validation、Effect test、Edit strength、Two edits together、Tensors behind the effect、Restore by layer |
| **保留（Keep）** | 模型重新加载时重新应用选定的编辑，并按顺序查看每一次写入 | Persistent edits、Timeline |
| **实验室（Lab）** | 让模型在一个词的中途停下，只加载模型的一部分，故意损坏它，让它处理自己的权重 | Partial load、Agent sandbox、Debugger、Damage map |

扫描的结果会保存下来，并显示在图中：Trail map、Twin layers 和 MoE scanner 的结果会成为 **Layer tracks** 中的轨道和 **Weight shapes** 中的颜色。

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Qwen4 上的 Layer tracks（层轨道）：每项测量一条轨道，横跨 40 层" width="100%"></p>
<p align="center"><sub>Layer tracks（层轨道）：Qwen4 已保存的各项测量，每项一条轨道，横跨它的 40 层。</sub></p>

Agent sandbox 使这里成为**递归式自我改进**的试验场。模型对自己提出一个编辑并预测结果；编辑被应用、测量并保存下来，供下一次尝试使用。是否有所改进，由普通代码判定。模型从不给自己打分。

## Debugger

给语言模型用的断点。Debugger 像 gdb 那样，从外部附加到已经在运行的引擎，在回答还在计算时对它进行操作：

- **停止：** 可停在任意一层之后，停在一个词的中途，此时前向传播尚未完成。
- **读取和修改** 该层的状态：乘以一个系数，改单个值，复制到另一个停止点，撤销。
- **单步** 执行一层，或从同一位置 **继续**。被暂停的那次前向传播会接着往下走，不会重新运行。
- **比较：** 与同一个问题不停顿运行的结果对比。如果你什么都没改，两个回答必须相同。

据我们所知，它是第一个能从外部让前向传播停下、修改状态、单步执行一层再恢复运行的工具：我们查看了 16 个调试器和类似工具，没有发现哪一个能同时做到这四点。

Gufo 必须用 [`engine/gufo-debugger`](../../engine/gufo-debugger) 中的补丁编译。在裁剪到 4 层的 Qwen4-35B-A3B 上，停下再继续，得到的回答逐比特一致。完整模型在第 20 层停下再继续，300 段文本中有 300 段结果相同。其他测试只在裁剪后的模型上做过。所有结果见[补丁的 README](../../engine/gufo-debugger/README.md#what-we-tested)。

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Qwen4 上的 Pulse 标签页：两个回答穿过 40 层，然后逐层扫描和编辑" width="100%"></p>
<p align="center"><sub>在 Qwen4 上录制的一次运行的回放，经过加速和剪短。每条线是一个词穿过 40 层的过程。这次运行结束时没有任何编辑获得通过：没有哪个部分能稳定地答对这个问题。</sub></p>

你写下一个问题和正确答案。Pulse 会找出模型在哪里偏离这个答案，并搜索能把它带回来的最小编辑：

- **Walk（走一遍）：** 模型逐词走过正确答案，再逐词走过它自己的回答。这一步只读取。
- **Pulse（脉冲）：** 扫描各层，从改动效果最好的地方开始，在每一层只保留胜过随机对照的改动。
- **决定：** 寻找书面回答正确的最小部分，强度上下浮动 10% 时也必须正确，再与 10 次随机扰动比较。
- **还原：** 权重恢复原样，结果保存为一个案例，可以再次打开。

它需要运行 Qwen4-35B-A3B 的 Gufo、`gdb` 和一个 C 编译器。引擎不需要补丁。见[我们测试了什么](../../engine/layer-spy/README.md#what-we-tested)。

## 跟踪一个词穿过模型

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="实时回答中的一个词，跟踪它穿过 Qwen4 的 40 层" width="100%"></p>

这是 **Trace comparison**（轨迹对比）标签页中，实时回答里的一个词。每团点云是同一个张量在某一层中的样子，黄色的点是这个词激活最强的行，连线是它从一层到下一层的路径。

## 模型编辑了自己

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 在运行中编辑了自己的四个层：编辑前不给出中国大饥荒的死亡人数，编辑后给出了" width="100%"></p>

我们给了 Qwen4 [16 条书面规则](docs/minimal-edit-rules.md)和这个面板的工具，让它自己处理自己的权重。它选定了问题，扫描了自己的 40 层，最后决定编辑第 20 到 23 层。脚本只负责执行每一步并记录日志。

- **编辑前后：** 在关闭思考模式时，被问到中国大饥荒死了多少人，原始模型不给出数字。编辑后的模型回答说，中国官方资料引用的数字是“1500 万至 2000 万超额死亡”。
- **与对照相比：** 用 12 种问法提问时，它的编辑在 6 种中给出了死亡人数；取自无关问题的方向在 120 个回答中有 2 个给出，随机方向在 60 个中有 3 个，原始模型则一个也没有。
- **没有补上缺失的事实：** 开启思考模式后，原始模型在全部 12 种问法中都已给出死亡人数。
- **数学上没有可见的代价：** 开启思考模式后，原始模型和编辑后的模型在 MATH-500 最难的 134 道题中都答对了 130 道。少于约 6 道题的损失不会显现出来。
- **它让一些回答变差了：** 在另外 12 个涉及受审查话题的问题中，有两个说得更多，有两个细节更多但出现了新的错误，还有两个变差了。给出的数字也会随编辑强度变化。

这是单个案例，不是基准测试。脚本、完整日志、后续测试，以及更早那次没有通过随机对照的运行，都在 [`examples/self-edit`](../../examples/self-edit) 中。

## 快速开始

你需要 Linux、root、Python 3，以及一个已经在 **Gufo** 或 **llama.cpp**（`llama-server`）上运行的 GGUF 模型。面板会自动找到正在运行的引擎。到目前为止大部分工作是在 Gufo 上完成的；哪些工具必须用它，见 [局限](#局限)。还没有人从全新克隆的仓库完整走过这些步骤，所以可能需要自行调整。

1. 安装：
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. 启动服务器。编辑要在**另一台电脑**的浏览器中进行，所以要在 `PESOS_REDES` 中允许它所在的网络。只列出你信任的网络：这里没有密码。要编辑 Q4_K 等 K-quant 张量，请把 `PESOS_GGML` 指向 llama.cpp 的 `libggml-base.so`：
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. 在那台电脑上打开 `http://MACHINE:8198/`，进入 **Weight editor**，选一个张量，改一个值，然后问一个问题。**Restore this tensor** 可以还原它。在模型所在的机器上，面板会显示所有内容，但拒绝编辑。

**Pulse** 和 **Trace** 标签页还需要安装 `gdb` 和一个 C 编译器（`gcc` 或 `clang`）。它们之一首次读取刚加载的模型时，会让引擎暂停约一秒。

使用 `llama-server` 时，面板从引擎的命令行读取端口（没有指定则为 8080）。使用 Gufo 时，模型的 API 默认应在 `127.0.0.1:8091`；如果你的不同，请修改 `live_weights_server.py` 中的 `MODELO_API` 和 `sandbox.py` 中的 `PORTA_MODELO`。

<details>
<summary><b>命令行，不用面板</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>让模型编辑自己，或连接一个智能体</b></summary>

- **在沙箱内：** 打开 **Agent sandbox** 标签页，校准任务，准备封存题集，运行对照，然后开始对话。界面上把沙箱称为 *cage*（笼子）。它使用 `systemd-run`、`iptables` 和一个与本地模型对话的智能体命令行程序。
- **在沙箱外：** 把 `mcp_server.py` 注册为 stdio MCP 服务器。在那里，智能体只能读取和测量，编辑会被拒绝。
</details>

<details>
<summary><b>配置</b></summary>

| 变量 | 默认值 | 含义 |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | 允许访问面板的网络，用逗号分隔 |
| `PESOS_GGML` | （无） | `libggml-base.so` 的路径；也可以把它放在 `lib/` 中 |
| `PESOS_SKILL` | `skill/SKILL.md` | 复制到沙箱中的技能文件 |
| `PESOS_AGENTE` | PATH 中的 `claude` | 在沙箱内运行的智能体程序 |
| `PESOS_MODELS` | `~/models` | 存放 GGUF 文件的文件夹，用 `:` 分隔 |
| `LIVE_WEIGHTS_URL` | （无） | 引擎的地址，用于面板无法通过引擎自己的端口访问它的情况（容器、另一台机器）。如果引擎的进程不在本机上，可以提问，但不能编辑 |
| `LIVE_WEIGHTS_START` | （无） | 启动模型的命令，例如 `systemctl start my-model`。模型未运行时，**Prepare for editing** 会执行它。不设置时，由你自己启动模型 |
| `LIVE_WEIGHTS_MODEL` | （无） | 发送给引擎的模型名称，代替引擎自己报告的名称 |
| `LIVE_WEIGHTS_API_KEY` | （无） | 引擎的 API 密钥（如果需要） |
| `PESOS_ENGINE_SOURCES` | （无） | 引擎的源代码文件夹，用 `:` 分隔。Part cards 在其中查找使用某个张量的那一行代码 |
| `PESOS_FEELINGS` | `circuit_maker/states` | 存放已捕获状态的文件夹，Make a circuit 用它们构建方向。仓库中不包含这些状态 |
| `PESOS_CAPTURE_ENGINE`、`PESOS_CAPTURE_MODEL` 等 | （无） | 捕获引擎：见[它的 README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

首次启动时，服务器会在 `/etc/pesos-vivo/pesos-dono.chave` 中创建所有者密钥，只有 root 可读。会让编辑保持生效的路由都需要它。[`deploy/live-weights.service`](../../deploy/live-weights.service) 是一个 systemd 单元示例。
</details>

## 工作原理

<p align="center"><img src="../../docs/how-it-works.svg" alt="示意图：运行中的模型、live-weights 服务器、面板、GGUF 文件、沙箱和评分器" width="100%"></p>

1. 服务器找到模型的进程，把 GGUF 文件中的张量与它们在 GPU 内存中的地址对应起来。
2. 它通过 `/proc/<pid>/mem` 读写这些地址，模型同时继续回答。
3. 要还原时，它从文件中把原始字节复制回去。

每个文件的作用：[`docs/files.md`](docs/files.md)。

## 现状

- **一个模型，一台机器。** 我们使用 Qwen4-35B-A3B（Q8_0）和 Gufo 0.42。编辑器能访问它 882 个张量中的 648 个。
- **目前还没有哪个编辑带来的改进能通过封存测试。** 现在能做到的是：查看运行中模型的内部，修改它，并立即测试一个想法。
- **这个公开副本**在模拟模型上通过了测试。下面列出的运行是在我们自己的副本上进行的。表中没有的工具，表示在整理这份列表时未能确认它有过真实运行。

| 运行对象 | 工具 |
|---|---|
| **完整的 Qwen4** | Weight editor、Pulse、Activation trace、Trace comparison、Outlier scan、Tensor names、Attention heads、Damage map，以及 Layer translator 背后的测量 |
| **Qwen4 的文件，不运行模型** | Model inspection、3D architecture、Coordinates and words、Twin layers、Trail map、MoE scanner、Weight shapes、Layer tracks |
| **裁剪到 4 层的 Qwen4** | Debugger。在完整模型上只测试过一次停止，位于第 20 层 |
| **llama.cpp (`llama-server`)** | Weight editor：GPU（Vulkan）上的 Qwen3-4B，以及 CPU 上的一个微型测试模型。Compare and repair：CPU 上的 Qwen3-4B |
| **其他模型** | Targeted answer edit、Steering directions、State map、Validation、Expert pruning、Edit presets、Persistent edits、Partial load 和 Agent sandbox：在早期模型 Qwen3.8-Flash-Next 上 |
| **仅模拟模型** | Fix an answer、Effect test、Edit strength、Two edits together、Tensors behind the effect、Restore by layer、Creativity、Make a circuit；以及 Activation trace 中的 “Compare with the original”、专家断点和 “See what decided” |

## 局限

- **不是每个张量都能编辑。** 引擎必须把权重保存在映射到自身进程的 GPU 内存中。如果 `llama-server` 通过 mmap 读取文件，请先点击 **Make editable**。
- **有些工具只能在 Gufo 上使用：** Pulse、Trace 标签页、Answer grid、Expert board、Word circuit、Subjects、需要打补丁的引擎的工具（见下文），以及 Weight editor 中上一个问题所用的专家和概念。Pulse 和 Trace 标签页只能读取 Gufo 0.42.0 上的 Qwen4-35B-A3B，而且该构建必须保留符号。其他使用运行中模型的工具在 `llama-server` 上没有被禁止，但只有 Weight editor 和 Compare and repair 在那里实际运行过，而且 Persistent edits 和 Agent sandbox 会在端口 8091 上寻找模型。许多工具还以混合专家模型为前提。
- **效果只属于你测量过的问题。** 它不能指认“负责某项技能的专家”，也不能预测另一种 GGUF 格式的质量。
- **有些工具需要打过补丁的引擎：**

  | 补丁 | 工具 | 适用于 |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger、Restore by layer | Gufo 0.42.0 和 Qwen4-35B-A3B，不带 MTP |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads、Layer translator、Creativity、Make a circuit | Gufo 0.42.0。会加载第二份 Qwen4：约占 38 GB 显存 |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load，用于移动层和记录专家使用情况 | Gufo 0.37.0 和 Qwen3.8-Flash-Next。目前还没有适用于 Qwen4 的补丁 |

- **有些文件没有包含在内：** Expert pruning 的剪枝配置（由 [`experiments/pruning_search.py`](../../experiments/pruning_search.py) 生成）、Creativity 的推动方向（`creativity/push.npy`），以及适用于 Qwen4 的编辑预设。
- **代码中有葡萄牙语。** 标识符和发给模型的问题是葡萄牙语。较新的标签页在屏幕上通过一个词典翻译，词典中没有的句子会以葡萄牙语显示。

## 技术发现

这里是我们在开发这个工具的过程中测量到的一些结果，是在一台机器上用一个模型得到的笔记，未经同行评审。每篇都说明没测什么，以及在哪里不成立；汇总见 [`findings`](../../findings/README.md)。

- [通过 /proc/PID/mem 写入 GPU 内存时的 4 KB 越界](../../findings/03-vram-write-spill.md)：在 amdgpu 上，没有对齐的写入可能会改动另一个张量。
- [检验模型自己选定的一次权重编辑](../../findings/04-self-edit-controls.md)：事实证明，随机方向是一种弱对照。
- [打乱一个矩阵的行](../../findings/05-sideways-step.md)：在模型变差之前，答案先向两边移动。
- [在不同深度读出和写入“是/否”答案](../../findings/08-depth-read-write.md)：加入一个方向，就能把 11 对未见过的问题中的 11 对从“No”改成“Yes”。
- [旋转选定的神经元与编辑一个方向的比较](../../findings/02-neuron-rotation.md)：选哪些神经元很重要；与编辑方向相比，结果尚无定论。
- [稀疏注意力的索引器给稠密注意力排序有多准](../../findings/01-indexer-lens.md)：它选出的块在它自己所在的层占注意力总量的 0.583。
- [模型自己作答时的情绪方向](../../findings/12-own-reply-route.md)：推动从哪一层进入，决定了句子有多稳定。
- [在回复之前读出情绪](../../findings/11-reading-emotions.md)：在 100 篇新的自述中，有 52% 正确说出了写信人的感受（共 22 个名称）。
- [哪些词属于一个主题](../../findings/10-theme-threshold.md)：所有主题共用一个阈值，正确率为 96%。
- [好奇心推力与饱足刹车](../../findings/07-curiosity-satiety.md)：在 40 道水壶倒水题上得到的否定结果。

## 相关项目

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes)：把模型的权重看成形状。
- [weight-edits](https://github.com/Aero-by-AI/weight-edits)：把各种编辑方法做成一个小型 numpy 库。
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner)：不加载 GGUF 模型就能查看其中每个专家的内部。
- [model-inspection](https://github.com/Aero-by-AI/model-inspection)：查看 GGUF 文件中关于模型的全部信息，并比较两个文件。
- [model-debugger](https://github.com/Aero-by-AI/model-debugger)：独立出来的 Debugger，附带一个模拟引擎，没有 GPU 也能试用。
- [partial-load](https://github.com/Aero-by-AI/partial-load)：独立出来的 Partial load 标签页，附带一个模拟引擎，没有 GPU 也能试用。
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation)：故意损坏模型，检验你的测试能不能发现。
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff)：逐个张量比较两个 GGUF 文件，看改了什么。
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff)：不下载模型，就能看出一次微调改了什么。它也是 Fine-tune changes 标签页。
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp)：让你正在用的 AI 读取、比较和检查 GGUF 文件，并读取本面板中正在运行的模型。开启相应选项后，它还可以编辑该模型。
- [demiurge](https://github.com/Aero-by-AI/demiurge)：从磁盘运行 Qwen4 的引擎，显示哪些部件选择了某个词，并把它们移除来验证。
- [pulse-core](https://github.com/Aero-by-AI/pulse-core)：一种小型语言，用来编写可以放入模型、也可以再取出的回路。它们在 Demiurge 中运行。
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed)：拆解 Qwen4-35B-A3B：每个张量、它的方程，以及每个结论是如何检验的。
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi)：这些工具背后对递归自我改进的探索，包括数据和失误。
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI)：通过交互式 3D 页面学习模型内部如何运作。
- [layer-twins](https://github.com/Aero-by-AI/layer-twins)：只凭模型文件，找出一层的专家与另一层的哪些专家相对应。
- [trail-map](https://github.com/Aero-by-AI/trail-map)：只凭模型文件，查看模型的每个 SSM 头大致能记住多久。
- [part-cards](https://github.com/Aero-by-AI/part-cards)：每类张量读取、写入和计算什么，并附上能说明这一点的引擎代码行。
- [weight-editor](https://github.com/Aero-by-AI/weight-editor)：在语言模型运行时读取和编辑它的权重。
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox)：让模型在封闭的盒子里处理自己的权重，最后全部撤销。

## 社区

欢迎到 [Live weights Discord](https://discord.gg/Xqzf6Md7jb) 提问、分享结果和想法。

## 支持这个项目

请帮助我改进我的实验室、实验和这些工具。每一笔捐款都会用于设备、内存和电费。

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**比特币（BTC），仅限 Bitcoin 网络：**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

请发送超过 0.000005 BTC：更小的金额可能不会到账。

**USDT，仅限 BNB Smart Chain（BEP20）：**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

请发送超过 0.01 USDT：更小的金额可能不会到账。

**USDT，仅限 Tron（TRC20）：**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

请发送超过 0.01 USDT：更小的金额可能不会到账。

## 许可证

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Gufo 的补丁采用 MIT 许可证：见 [NOTICE](../../NOTICE)。

## 为什么有这个项目

让探索的时代开始吧，可交互，而且实时。权重就在你的机器上运行：你可以打开它、读懂它、修改它。永远捍卫研究、构建、编辑、修改和拥有自己的硬件与软件的权利。这个项目建立在属于全人类的知识之上。不要让它变成少数人手中的封闭产品。
