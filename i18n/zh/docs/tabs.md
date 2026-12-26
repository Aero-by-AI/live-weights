[English](../../../docs/tabs.md) · **中文** · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · [Deutsch](../../de/docs/tabs.md)

# 各标签页

返回[文档](README.md)。要进行编辑，请先阅读[谁可以编辑](getting-started.md#谁可以编辑)。

整个面板中，同一时间只能有一个任务使用权重。如果已有任务在运行，拒绝消息会说明是哪一个、从什么时候开始。

| 标签页 | 会改变权重吗？ | 结束后仍然生效吗？ |
|---|---|---|
| [Weight editor](#weight-editor) | 会 | 会，直到你撤销 |
| [Targeted answer edit](#targeted-answer-edit) | 会 | 开关打开期间 |
| [Steering directions](#steering-directions) | 会 | 开关打开期间 |
| [Expert pruning](#expert-pruning) | 会 | 开关打开期间 |
| [Edit presets](#edit-presets) | 会 | 开关打开期间 |
| [Persistent edits](#persistent-edits) | 重新加载之后 | 会 |
| [Pulse](#pulse) | 搜索期间 | 不会 |
| [Validation](#validation) | 评判期间 | 不会 |
| [Outlier scan](#outlier-scan) | 测试期间 | 不会 |
| [State map](#state-map) | 测量期间 | 不会 |
| [Tensor names](#tensor-names) | 测量期间 | 不会 |
| [Partial load](#partial-load) | 填充或清空骨架 | 会 |
| [Debugger](#debugger) | 不会，它改变的是单个回答的状态 | 不会 |
| [Activation trace](#activation-trace) | 仅在把编辑与原始模型对比时 | 你的编辑会放回去 |
| [Trace comparison](#trace-comparison) | 不会 | 不会 |
| [Agent sandbox](#agent-sandbox) | 测试期间 | 不会 |

并非所有标签页都在 Qwen4 上运行过：Targeted answer edit、Steering directions、State map、Validation、Expert pruning、Edit presets、Persistent edits、Partial load 和 Agent sandbox 是在早期模型上开发和测量的。见[局限](../README.md#局限)。

部分内置问题是葡萄牙语，因为测量结果取决于它们的确切措辞。你可以用任何语言写自己的问题。

## Weight editor

权重编辑器：查看和修改面板能访问的任何张量的数值。

1. 按名称筛选列表，选一个张量。**Image** 显示整个矩阵，**Numbers** 显示一行。
2. 选择一种操作（乘以、设为、加、噪声）和作用范围：行、块、整个张量或搜索命中项。
3. 点击 **Apply**，然后在 **Test on the model** 下问一个问题。

这里还有：

- **Search：** 按大小或范围查找数值，用 **Next search** 缩小范围。**Changed** 找出与文件不同的部分。
- **Turn off this expert** 和 **Copy another one here**（关闭这个专家、把另一个专家复制到这里），用于专家张量。
- **Activation of the last question：** 该问题用到的专家，每层一行。
- **Concepts：** 给出关于某个主题的句子和关于其他内容的句子。它会找出只有该主题才用到的专家，并让你按比例缩放它们。
- **Save current edit：** 保存与文件的差异，供以后加载。编辑只能加载到制作它时所用的模型上。

## Targeted answer edit

定向修改回答：让模型对某一个问题给出另一个回答。

1. 写下问题和新的回答，点击 **Swap**。回答只有一个词时效果最好，新词的每个片段大约需要一分半钟。
2. 用 **On** 开关打开或关闭它。
3. **Ask** 对比任意问题在有替换和没有替换时的回答。
4. 对照集会显示还有哪些回答变了。

它编辑的是输出矩阵的行。见[完整示例](../../../examples/answer-swap/README.md)。

## Steering directions

引导方向：只在某一类情形下推动一个词，例如“要求用英语回答时”。

1. 给区域命名。写一个能让问题落入该区域的短语，再写一个让它留在区域外的短语。
2. 给出要推动的词。它必须是单个 token。
3. 至少给出 4 个问题；8 个效果不错。每个问题的测量大约需要 3 分钟。
4. 点击 **Map area**，然后使用它的开关，并用新的问题测试。

替换和区域不能同时打开。

## Pulse

脉冲搜索：找到能让模型给出指定答案的最小编辑，并观看搜索过程。

1. **Question** 和 **Right answer**（问题和正确答案）。开头沿用模型目前的用词，只在它出错的地方改动。
2. **Right when it says** 和 **Wrong when it says**（出现即为正确、出现即为错误）：几个词，用逗号分隔。一个就够。如果不填，就没有任何东西检查书面回答。
3. **Also check**（同时检查）：最多 14 个不能被破坏的问题，每行一个。`|` 之后写正确回答中的词，再一个 `|` 之后写错误回答中的词：
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** 只读取。它显示每个词的概率，以及模型在哪里离开这条路径。
5. **Pulse** 进行搜索，把结果与随机对照比较，然后还原权重。

结果保存为一个案例。**Start from** 在已保存的案例之上开始新的搜索。如何选一个好问题，见 [16 条规则](minimal-edit-rules.md)。

仅支持 Gufo 上的 Qwen4。

## Validation

验证：编辑由作者以外的一方来评判，也就是普通代码。

1. 选择一个替换或一个区域。
2. 填写三个列表：必须改变的问题、不能改变的相似问题，以及不能改变的一般问题。
3. 设定限值。默认至少 90% 的目标必须改变，其他两个列表各自最多允许 5% 改变。
4. 点击 **Judge**。

每 10 个问题中有三个作为留出题。只有其他问题通过后才会运行它们，而且只运行一次。要再次评判，请写新的问题。

## Edit presets

编辑预设：一键应用已公开发布的编辑，每个都与原始模型和随机方向对比测量。

自带的唯一一个预设是为一个 48 层的早期模型制作的。它编辑第 44 和 45 层，所以不适用于只有 40 层的 Qwen4-35B-A3B。你可以把自己的预设加到 `tabs.py` 的 `RECEITAS` 中。

## Expert pruning

专家剪枝：关闭模型的整块部件，只有在算术题仍然正确时才保留剪除。

没有自带剪枝配置。[`experiments/pruning_search.py`](../../../experiments/pruning_search.py) 会在你的模型上搜索，并写出 `experiments/corte2.json` 供该标签页读取。它需要所有者密钥，运行时间很长。

## Persistent edits

持久编辑：模型重新加载后，编辑就会消失。在这里勾选替换、区域、预设或剪枝配置并打开开关，面板就会在每次加载后把它们放回去。默认关闭。在 Weight editor 中手工做的编辑不在列表里：请自行保存和加载。

## Outlier scan

离群值扫描：寻找值得编辑的矩阵。

1. **Measure the intact model** 用这些问题测量未改动的模型，让你知道它在哪里出错。
2. **Scan the weights** 扫描权重。它读取的是文件，不是模型，会标出有某个方向特别突出的矩阵。
3. **Test** 测试一个候选。它移除那个方向，并与一个随机方向比较。
4. 根据测得的效果给它命名。

自己的问题按 `[group] question => correct number` 的格式写。

## State map

状态地图：每个测量过的问题是一个点。相近的点表示它们让模型处于相似的状态。点击一个点可以查看它的邻居，或替换它的回答。随着你使用 Targeted answer edit 和 Steering directions，地图会逐渐填满。

## Tensor names

张量命名：根据清零后什么会坏掉，给每类张量起一个易读的名字。**Measure and name by the rules** 使用固定规则；**Let the model name the missing ones** 则让模型给还没有名字的张量起名。你自己输入的名字永远不会被替换。运行期间，其他程序无法访问模型。

## Partial load

部分加载：选择模型有多少留在显存中，查看它使用哪些专家，或者从一个几乎全空的副本启动，只拉入部分权重。它有[单独的指南](partial-load.md)。

## Debugger

调试器：让模型在一个词的中途停在某一层。

1. 写一个问题，点击要停下的层。回答过程中可以增减。
2. 点击 **Run**。停下时会显示该层的状态。
3. 乘以一个系数，清零，改一个值，或者从一个停止点复制状态、粘贴到另一个停止点。**Undo** 还原原始状态。
4. **Next layer** 再运行一层。**Continue** 继续到下一个停止点。

结束时，有停顿的回答与没有停顿的回答会并排显示。它需要[打过补丁的引擎](../../../engine/gufo-debugger/README.md)，不带 MTP。

## Activation trace

激活轨迹：问一个问题，跟踪每个词穿过各层。

1. 写下问题，点击 **Ask**。模型回答时，每个词变成一条从第一层到最后一层的线。
2. 点击一个词并移动层滑块，或按 ▶。你会看到如果停在该层模型会说什么、最终的词在何时出现，以及用了哪些专家。
3. **See what decided** 测量每一层为一个词增加了什么。
4. 有编辑生效时，**Compare with the original** 显示它改变了哪些层，**Run until the change** 则停在专家首次出现差异的词和层。两者都会暂时取下编辑，再放回去。

仅支持 Gufo 上的 Qwen4。它需要 `gdb`、一个 C 编译器和 `systemd`。每一步都会重复，直到捕获所有层，所以比正常回答慢。第 3 步和第 4 步中的按钮在模拟模型上通过了测试，但这个副本还没有在真实模型上运行过它们。

## Trace comparison

轨迹对比：同样的词，画在张量上。每团点云是某一层中的一个张量，每个点是一行；选择路由器时，每个点是一个专家。

1. 选一种张量类型。第一次使用时，点云会在后台根据 GGUF 文件绘制。
2. 点击 **Ask** 问一个问题。连线显示一个词从一层到下一层的路径，黄色的点是它激活最强的行。
3. **Open in the editor** 跳转到该张量。

## Agent sandbox

智能体沙箱：让模型对自己提出编辑，由普通代码测量和决定。

1. **Calibrate** 找出每项任务中模型大约能答对一半的难度。**Measure the original** 确定基线。
2. **Prepare sealed set** 和 **Run controls**（准备封存题集、运行对照）。封存题永远不会给智能体看。
3. **Start conversation** 在笼子里打开一个有时间限制的会话。智能体不能联网，也不能访问你的文件，只有一个通往模型和权重的网关。
4. 每次编辑之前都必须先给出假设和预测。代码应用编辑，进行测量，还原权重，并给预测打分。
5. **Confirm on sealed set** 对一个编辑给出最终结论。

你也可以用 **Triage** 测试自己的编辑，或运行盲搜。**Try to break out of the cage** 检查你的机器上的隔离是否有效。目前还没有编辑通过封存测试。
