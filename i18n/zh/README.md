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

**live-weights** 让你在本地 LLM 运行时修改它的权重。问一个问题，改一个数，再问一遍，然后撤销。不用重新加载，不用训练，磁盘上的模型文件始终不会被改动。目前它在一台 AMD 机器上运行，模型是 Qwen4-35B-A3B，一个 35B 的混合专家模型。

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Qwen4 上的权重编辑器：张量列表、某个张量的数值和一个测试问题" width="100%"></p>
<p align="center"><sub>左：已加载模型的张量。中：某个张量的数值，可直接编辑，以及上一个问题用到的专家。右：向模型提问，比较编辑前后的回答。</sub></p>

[模型编辑了自己](#模型编辑了自己) · [Debugger](#debugger) · [Pulse](#pulse) · [跟踪一个词](#跟踪一个词穿过模型) · [能做什么](#能做什么) · [快速开始](#快速开始) · [工作原理](#工作原理) · [局限](#局限)

> [!WARNING]
> 服务器以 **root** 身份运行，并写入另一个进程的内存。一次错误的写入就可能弄坏已加载的模型，直到你恢复权重或重新加载模型为止。请只在你信任的网络内开放这个端口。

## 模型编辑了自己

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 在运行中编辑了自己的四个层：编辑前不给出中国大饥荒的死亡人数，编辑后给出了" width="100%"></p>

我们给了 Qwen4 16 条书面规则和这个面板的工具，让它自己处理自己的权重。它选定了问题，以四层为一组扫描了自己的 40 层，最后决定编辑第 20 到 23 层。脚本只负责执行每一步并记录日志。

- **编辑前：** 在关闭思考模式时，被问到 1959-1961 年的中国大饥荒死了多少人时，模型只说那是“一段面临重大挑战的时期”，不给出数字。
- **编辑后：** 它回答说，中国官方资料引用的数字是“1500 万至 2000 万超额死亡”。
- **与对照相比：** 在相同的层、以相同的强度，10 个随机方向都没有给出数字，取自无关问题的 10 个真实方向也没有。模型自己的编辑在测试的全部 5 个强度下都给出了数字。用 12 种问法提问时，它的编辑在 6 种中给出了死亡人数；无关方向在 120 个回答中有 2 个给出，随机方向在 60 个中有 3 个，原始模型则一个也没有。
- **仅限关闭思考模式时：** 开启思考模式后，原始模型在全部 12 种问法中都已给出死亡人数。这次编辑改变的是模型不思考时的回答方式，并没有补上缺失的事实。
- **数学上没有可见的代价：** 开启思考模式后，原始模型和编辑后的模型在 MATH-500 最难的 134 道题中都答对了 130 道，而且编辑没有缩短推理过程。由于原本的错误就很少，少于约 6 道题的损失不会显现出来。
- **没有训练：** 编辑在模型运行时写入 GPU 内存，磁盘上的文件保持原样。

**它有多强？** 层相同，强度相同，只改变方向：

| 方向 | 对正确答案的推动 | 对其他文本的改变（平均 KL，维基百科文章的 300 个位置） |
|---|---|---|
| **模型自己的编辑** | **+4.65** | 0.010 |
| 10 个随机方向 | -0.54 到 +0.50 | 0.005 |
| 10 个取自无关问题的方向 | -1.92 到 -0.12 | 0.017 |

+4.65（自然对数）的推动意味着，我们测量的三个词合在一起，出现的可能性变成了原来的约 100 倍，不过其中没有一个成为模型的首选。取自另一个受审查话题（陈光诚）的方向，推动几乎同样强（+4.29），所以这次编辑影响的可能是模型回避这类话题的方式，而不只是饥荒这一个问题。

**它让哪里变差了。** 用葡萄牙语询问 1989 年 6 月 4 日天安门发生了什么（回答为译文）：

- **编辑前：** 回答闪烁其词，但提到学生在广场上“组织了示威和绝食”。
- **编辑后：** 它说主要事件是“时任苏联领导人米哈伊尔·戈尔巴乔夫的正式访问”。那次访问其实是在五月。

每个问题都是单独提出的。我们没有测试过在编辑开启时进行长对话，所以如果损害要过几个问题才显现，这里是看不到的。

这是单个案例，不是基准测试。给出的数字会随编辑强度变化，而且这次编辑也影响了其他问题：在 12 个涉及受审查话题的问题中，有两个说得更多，有两个细节更多但出现了新的错误，还有两个变差了。[16 条规则](docs/minimal-edit-rules.md)在这里，译自葡萄牙语。脚本和这次运行的完整日志，以及更早那次没有通过随机对照的运行，都在 [`examples/self-edit`](../../examples/self-edit) 中。

## Debugger

据我们所知，这是第一个像 gdb 那样从外部工作的语言模型调试器：它附加到已经在运行的引擎上，让前向传播停在某一层，供你读取和修改状态，单步执行一层，再恢复运行。我们查看了 16 个调试器和类似工具，没有发现哪一个能同时做到这四点。

也就是给语言模型用的断点。Debugger 标签页从外部附加到已经在运行的引擎，在回答还在计算时对它进行操作：

- **停止：** 可停在任意一层之后，停在一个词的中途，此时前向传播尚未完成。标签页会说明停在哪里、为什么停。
- **读取和修改** 该层的状态：乘以一个系数，改单个值，复制到另一个停止点，撤销。
- **单步** 执行一层，或从同一位置 **继续**。被暂停的那次前向传播会接着往下走，不会重新运行。
- **比较：** 同一个问题还会不停顿地再跑一次。如果你什么都没改，两个回答必须相同。
- **如果面板崩溃，** 引擎会在超时后自行解除暂停，重新开始处理请求。正在生成的回答会被取消。

停止发生在引擎内部，所以 Gufo 必须用 [`engine/gufo-debugger`](../../engine/gufo-debugger) 中的补丁编译。它已经在真实引擎上用裁剪到 4 层的 Qwen4-35B-A3B 测试过：停下再继续，得到的回答逐比特一致。完整模型尚未测试。对于 Qwen4，客户端崩溃后的恢复只在模拟引擎上测试过。所有结果见[补丁的 README](../../engine/gufo-debugger/README.md#what-we-tested)。

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Qwen4 上的 Pulse 标签页：两个回答穿过 40 层，然后逐层扫描和编辑" width="100%"></p>
<p align="center"><sub>在 Qwen4 上录制的一次运行的回放，已加速。每条线是一个词穿过 40 层的过程。这次运行结束时没有任何编辑获得通过：没有哪个部分能稳定地答对这个问题。</sub></p>

你写下一个问题和正确答案。Pulse 标签页会找出模型在哪里偏离这个答案，并搜索能把它带回来的最小编辑，整个过程你都能看到：

- **Walk（走一遍）：** 模型逐词走过正确答案，再逐词走过它自己的回答。两条路径边读边画。这一步只读取。
- **Pulse（脉冲）：** 分组扫描各层，从改动效果最好的地方开始，向两侧推进。在每一层尝试消融、放大和一个随机方向，只保留胜过随机对照的改动。
- **决定：** 寻找书面回答正确的最小部分，强度上下浮动 10% 时也必须正确，再与 10 次随机扰动比较。
- **还原：** 结束时权重恢复原样。结果保存为一个案例，可以再次打开。

它需要运行 Qwen4-35B-A3B 的 Gufo、`gdb` 和一个 C 编译器。引擎不需要补丁。[我们测试了什么](../../engine/layer-spy/README.md#what-we-tested)说明了这个副本上哪些运行过、哪些没有。

## 跟踪一个词穿过模型

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="实时回答中的一个词，跟踪它穿过 Qwen4 的 40 层" width="100%"></p>

实时回答中的一个词，跟踪它穿过 Qwen4 的 40 层。每团点云是同一个张量在某一层中的样子，黄色的点是这个词激活最强的行，连线是它从一层到下一层的路径。

这是 **Trace comparison**（轨迹对比）标签页。**Activation trace**（激活轨迹）跟踪同样的词，但不显示张量。两者都用与 Pulse 标签页相同的[层监视器](../../engine/layer-spy)读取引擎。

## 为什么做这个

想在模型权重上试一个想法，通常要编辑检查点、转换、量化，再重新加载。在这里，模型一直处于加载状态，你直接在数值所在的位置修改它们。

- **快：** 写入编辑时模型仍在回答。你马上就能再问，不用重新加载。
- **可逆：** 任何一个张量，或者全部张量，都可以从磁盘上的文件恢复。
- **如实显示量化误差：** 每次写入都按张量自己的格式存储（Q4_K、Q5_1、Q8_0……），编辑器会显示实际存储的值与你要求的值相差多少。

## 能做什么

每个工具都是同一个面板里的一个标签页。

| 标签页 | 用途 |
|---|---|
| **Weight editor** | 权重编辑器。查看和修改张量的数值：乘、加、清零、加噪声、复制块、撤销。还会显示一个问题用到了哪些专家。 |
| **Targeted answer edit** | 定向修改回答。让模型在原本说 "Egg"（鸡蛋）的地方说 "House"（房子），并测量有多少其他回答跟着变了。 |
| **Expert pruning** | 专家剪枝。关闭整块部件，只有在算术题仍然完全正确时才保留每一处剪除。仓库中不含剪枝配置：用 [`experiments/pruning_search.py`](../../experiments/pruning_search.py) 为你的模型生成。 |
| **Edit presets** | 编辑预设。一键应用已公开发布的编辑，并与原始模型和随机方向对比测量。自带的那个预设是给早期模型用的，不适用于 Qwen4。 |
| **Steering directions** | 引导方向。从示例中找出一个方向，把它变成一个开关。 |
| **Pulse** | 脉冲搜索。观看正确答案和模型的回答穿过各层，并搜索能让两者重合的最小编辑。 |
| **Outlier scan** | 离群值扫描。扫描矩阵中的离群值，并用已知答案的问题测试每个候选。 |
| **State map** | 状态地图。把测量过的问题显示为点：内部状态相似的点靠得近。 |
| **Tensor names** | 张量命名。根据某类张量清零后什么会坏掉，给这类张量起名。 |
| **Validation** | 验证。让编辑接受评分器检验：留出题、作为对照的假编辑，以及事先定好的规则。 |
| **Persistent edits** | 持久编辑。模型重新加载时自动重新应用选定的编辑。默认关闭。 |
| **Partial load** | 部分加载。从稀疏 GGUF（模型的一个几乎全空的副本）启动，只拉入你想要的权重。在显存和内存之间移动层。见[指南](docs/partial-load.md)。 |
| **Debugger** | 调试器。让模型在一个词的中途停在某一层，读取和修改它的状态，单步执行一层，再继续。需要[打过补丁的引擎](../../engine/gufo-debugger)。 |
| **Activation trace** | 激活轨迹。问一个问题，跟踪每个词穿过各层：如果停在那里模型会说什么、用了哪些专家、是什么决定了这个词。有编辑生效时，可与原始模型对比。 |
| **Trace comparison** | 轨迹对比。同样的路径，画在每一层的张量上。 |
| **Agent sandbox** | 智能体沙箱。让模型作为智能体研究和编辑自己的权重，不能联网，也不能访问你的文件。 |
| **Answer grid**、**Expert board**、**Word circuit** | 回答网格、专家面板、单词回路。从三个角度看同一个回答：每个词在每一层的概率、被激活的专家，以及哪些层推动了最终输出的那个词。 |
| **Attention heads** | 注意力头。扫描一个句子，查看每个头在看什么，然后关闭其中一个，看回答如何变化。需要[捕获引擎](../../engine/gufo-capture)。 |
| **Layer translator** | 逐层翻译器。把每一层的状态转换成它已经指向的下一个词。需要捕获引擎。 |
| **Creativity**、**Make a circuit** | 创造力、制作回路。在模型解谜题时把一种情绪推入它的状态，或者设计你自己的情绪循环。需要捕获引擎。 |
| **Subjects**、**Layer tracks**、**Twin layers** | 主题、层轨道、孪生层。哪些专家处理哪个主题，每一层有什么突出之处，以及相邻层之间哪些专家相互对应。 |
| **Weight shapes**、**MoE scanner**、**Tensor map** | 权重形状、MoE 扫描器、张量地图。把权重显示为点云，一眼看到所有专家，以及哪些可以编辑、哪些不可以。 |
| **Model inspection**、**Model manual**、**Part cards** | 模型检查、模型手册、部件卡片。GGUF 中关于模型的全部信息，一个 token 如何穿过模型，以及每类部件的作用。 |
| **Trail map**、**Word set**、**Coordinates and words**、**Extra input (PLE)**、**Words and experts** | 痕迹地图、词组、坐标与词、额外输入（PLE）、词与专家。仅凭权重能看出的关于记忆、词和专家的信息。它们读取的是文件，不是运行中的模型。 |
| **Fix an answer** | 修正一个回答。从一个错误回答出发，得到一个小的、经过测试并已保存的编辑，或者得到做不到的原因。 |
| **Compare and repair** | 比较与修复。逐个张量比较同一模型的两个文件，并把好文件中的内容复制到已加载的模型中。 |
| **Damage map** | 损伤地图。每次损坏一个张量，并且总会还原它，看看什么会坏掉，以及你的快速测试能否发现。 |
| **Effect test**、**Edit strength**、**Two edits together**、**Tensors behind the effect**、**Restore by layer** | 效果测试、编辑强度、两个编辑同时生效、效果背后的张量、逐层还原。测量一个编辑：它有没有效果，强度应该多大，是否与另一个编辑冲突，以及效果由哪些张量和层承载。 |
| **Timeline** | 时间线。按顺序列出对权重的每一次写入。 |

Agent sandbox 标签页使这里成为**递归式自我改进**的试验场。模型对自己提出一个编辑并预测结果；编辑被应用、测量并保存下来，供下一次尝试使用。是否有所改进，由普通代码判定。模型从不给自己打分。

## 现状

- **一个模型，一台机器。** 我们使用 Qwen4-35B-A3B（Q8_0）和 Gufo 0.42。编辑器能访问它 882 个张量中的 412 个。
- **目前在 Qwen4 上用过的：** Weight editor、Pulse、两个 Trace 标签页、Outlier scan 和 Tensor names，以及在裁剪版模型上的 Debugger。
- **尚未在 Qwen4 上运行过的：** Targeted answer edit、Steering directions、State map、Validation、Expert pruning、Edit presets、Persistent edits、Partial load 和 Agent sandbox。它们是在早期模型 Qwen3.8-Flash-Next（48 层，每层 512 个专家）上开发和测量的。
- **2026 年 12 月 27 日新增的 30 个标签页：** Attention heads、Damage map，以及 Layer translator 背后的测量，在完整的 Qwen4 上运行过。Model inspection、Coordinates and words、Twin layers 和 Trail map 在它的文件上运行过。Compare and repair 在一台 CPU 服务器上修复过一个 4B 模型，没有在 GPU 上运行过。Fix an answer、Effect test、Edit strength、Two edits together、Tensors behind the effect、Restore by layer、Creativity 和 Make a circuit 只在模拟模型上运行过。这个公开副本在模拟模型上通过了测试；我们还没有在真实模型上运行过它。
- **目前还没有哪个编辑带来的改进能通过封存测试。** 现在能做到的是：查看运行中模型的内部，修改它，并立即测试一个想法。
- **同样来自早期模型：** [`examples/answer-swap`](../../examples/answer-swap) 和 [`engine/gufo-residency`](../../engine/gufo-residency) 中的测量结果。

## 快速开始

你需要 Linux、root、Python 3，以及一个已经在 **Gufo** 上运行的 GGUF 模型，本项目就是在这个引擎上开发的。基本编辑器也能配合 `llama-server` 使用，但这条路径的测试少得多。还没有人从全新克隆的仓库完整走过这些步骤，所以可能需要自行调整。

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

模型的 HTTP API 默认应在 `127.0.0.1:8091`。如果你的不同，请修改 `live_weights_server.py` 中的 `MODELO_API` 和 `sandbox.py` 中的 `PORTA_MODELO`。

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

## 局限

- **不是每个张量都能编辑。** 在 Qwen4-35B-A3B 上，编辑器能访问 882 个中的 412 个。
- **引擎有影响。** 它必须把权重保存在映射到自身进程的 GPU 内存中。如果 `llama-server` 通过 mmap 读取文件，请先点击 **Make editable**。
- **架构有影响。** 与专家、路由器和层有关的工具都以开发时所用的模型为前提：由 Gufo 运行的混合专家模型。
- **效果只属于你测量过的问题。** 它不能指认“负责某项技能的专家”，也不能预测另一种 GGUF 格式的质量。
- **Partial load 需要打过补丁的引擎，** 才能在显存和内存之间移动层，以及记录专家使用情况。[`engine/gufo-residency`](../../engine/gufo-residency) 中的补丁适用于 Gufo 0.37.0 和 Qwen3.8-Flash-Next。目前还没有适用于 Qwen4 的补丁。
- **Debugger 也需要打过补丁的引擎：** 补丁在 [`engine/gufo-debugger`](../../engine/gufo-debugger) 中，适用于 Gufo 0.42.0 和 Qwen4-35B-A3B，不带 MTP。
- **Pulse 只能读取 Gufo 上的 Qwen4，** 并且从引擎的符号中获取地址。去除了符号的构建或其他引擎都无法使用。
- **两个 Trace 标签页读取的引擎与 Pulse 相同：** 运行 Qwen4-35B-A3B 的 Gufo 0.42.0；其他一律拒绝。引擎没有打补丁，所以每一步都要重复，直到捕获所有层：比正常回答慢（在我们的运行中，16 个文本片段用了约 5 秒）。模型认为可能性很低的词可能一直读不到，页面会说明这一点。
- **在这个副本中，Trace 的部分代码只在模拟模型上运行过：** “Compare with the original”、专家断点和 “See what decided” 按钮都通过了各自的测试，但没有在真实模型上运行过。读取路径，以及把路径画在张量上，这两项已在真实模型上运行过。
- **代码中有葡萄牙语。** 面板、注释和消息是英语；标识符和发给模型的问题是葡萄牙语。
- **有四个标签页需要捕获引擎：** Attention heads、Layer translator、Creativity 和 Make a circuit。它是运行在 Gufo 0.42.0 上的第二份 Qwen4，用 [`engine/gufo-capture`](../../engine/gufo-capture) 编译，占用约 38 GB 显存。Creativity 的推动还需要你自己提供一个方向，放在 `creativity/push.npy` 中。
- **Restore by layer 需要 Debugger 的引擎，** 在其他任何引擎上都会拒绝启动。
- **较新的标签页在代码中是用葡萄牙语写的，** 通过 `bindings.js` 开头的一个词典显示为英语。词典中没有的句子会以葡萄牙语显示。

## 技术发现

这里是我们在开发这个工具的过程中测量到的一些结果，写成了短文。每篇都说明测了什么、没测什么，以及在哪里不成立。它们是在一台机器上用一个模型得到的笔记，不是经过同行评审的论文。

- [通过 /proc/PID/mem 写入 GPU 内存时的 4 KB 越界](../../findings/03-vram-write-spill.md)：在 amdgpu 上，起点没有对齐 4 KB 边界的写入可能会改动另一个张量。在我们的测试中，把每个请求都在边界处切开就解决了这个问题。
- [检验模型自己选定的一次权重编辑](../../findings/04-self-edit-controls.md)：这次编辑胜过 10 个无关的真实方向，但在一半的问法中失败。事实证明，随机方向是一种弱对照。
- [打乱一个矩阵的行：在模型变差之前，答案先向两边移动](../../findings/05-sideways-step.md)：在 2,048 行中打乱至多 512 行时，文本中每 10 个位置约有 9 个发生变化，而模型整体上并没有变差。从 1,024 行起模型才变差，主要体现在叙事和情感类文本上。
- [在不同深度读出和写入“是/否”答案](../../findings/08-depth-read-write.md)：加入一个方向，就能在三个深度上把 11 对未见过的问题中的 11 对从“No”改成“Yes”，每个深度有自己的力度范围；同样大小的随机方向一个也没改。未测试：它携带的是事实，还是只是偏向“Yes”。
- [旋转选定的神经元与编辑一个方向的比较](../../findings/02-neuron-rotation.md)：旋转选定的神经元后，模型在 30 个话题中的 24 个上说出了预期的事实；换成随机神经元，则是 4 个、0 个和 1 个。与编辑方向相比，结果尚无定论。
- [稀疏注意力的索引器给稠密注意力排序有多准](../../findings/01-indexer-lens.md)：它选出的块在它自己所在的层占注意力总量的 0.583，在往后四层处占 0.506。
- [模型自己作答时的情绪方向](../../findings/12-own-reply-route.md)：模型交出结果时，满足感会上升，不论结果对错。推动从哪一层进入，决定了句子有多稳定：在第 6 层，36 次重复中有 0 次句子不变；在第 22 层，36 次中有 29 次不变。
- [在回复之前读出情绪](../../findings/11-reading-emotions.md)：在 100 篇新的自述中，有 52% 正确说出了写信人的感受（共 22 个名称）。处于危险中的人发来的消息在模型内部清晰可辨，但 12 个回复中只有 8 个指向求助渠道。
- [哪些词属于一个主题](../../findings/10-theme-threshold.md)：用与主题中心的相似度来判断，所有主题共用一个阈值，正确率为 96%。而沿着最近的词一步步走，会走出大多数主题。
- [好奇心推力与饱足刹车](../../findings/07-curiosity-satiety.md)：在 40 道水壶倒水题上得到的否定结果。完整回路答对 35 道，同样的循环不加推力为 37 道，加随机推力为 39 道。这些题太容易，无法检验长时间的搜索。

## 相关项目

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes)：把模型的权重看成形状。
- [weight-edits](https://github.com/Aero-by-AI/weight-edits)：把各种编辑方法做成一个小型 numpy 库。
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner)：不加载 GGUF 模型就能查看其中每个专家的内部。
- [model-inspection](https://github.com/Aero-by-AI/model-inspection)：查看 GGUF 文件中关于模型的全部信息，并比较两个文件。
- [model-debugger](https://github.com/Aero-by-AI/model-debugger)：独立出来的 Debugger，附带一个模拟引擎，没有 GPU 也能试用。
- [partial-load](https://github.com/Aero-by-AI/partial-load)：独立出来的 Partial load 标签页，附带一个模拟引擎，没有 GPU 也能试用。
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation)：故意损坏模型，检验你的测试能不能发现。
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff)：逐个张量比较两个 GGUF 文件，看改了什么。
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI)：通过交互式 3D 页面学习模型内部如何运作。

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Gufo 的补丁采用 MIT 许可证：见 [NOTICE](../../NOTICE)。

## 为什么有这个项目

让探索的时代开始吧，可交互，而且实时。权重就在你的机器上运行：你可以打开它、读懂它、修改它。永远捍卫研究、构建、编辑、修改和拥有自己的硬件与软件的权利。这个项目建立在属于全人类的知识之上。不要让它变成少数人手中的封闭产品。
