[English](../../../docs/tabs.md) · **中文** · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · [Deutsch](../../de/docs/tabs.md)

# 各标签页

返回[文档](README.md)。要进行编辑，请先阅读[谁可以编辑](getting-started.md#谁可以编辑)。

整个面板中，同一时间只能有一个任务使用权重。如果已有任务在运行，拒绝消息会说明是哪一个、从什么时候开始。

面板顶部的 **Prepare for editing** 依次检查五件事：权重空闲、模型已启动、张量已在 GPU 上、权重已恢复原样、端口已对其他程序开放。遇到第一个失败的步骤就停下，并说明原因。它会撤销当前生效的所有编辑。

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
| [Attention heads](#查看一个回答)、[Layer translator](#查看一个回答)、[Creativity](#查看一个回答)、[Make a circuit](#查看一个回答) | 不会，它们使用模型的第二份副本 | 不会 |
| [Answer grid](#查看一个回答)、[Expert board](#查看一个回答)、[Word circuit](#查看一个回答)、[Subjects](#解读模型) | 不会 | 不会 |
| [读取文件的标签页](#解读模型) | 不会 | 不会 |
| [Fix an answer](#进行编辑) | 搜索期间 | 仅当你加载它保存的编辑时 |
| [Compare and repair](#进行编辑) | 复制时 | 会，直到你撤销 |
| [Damage map](#测量编辑)、[Effect test](#测量编辑)、[Edit strength](#测量编辑)、[Two edits together](#测量编辑)、[Tensors behind the effect](#测量编辑)、[Restore by layer](#测量编辑) | 测量期间 | 不会 |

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
- **Export to the GGUF：** 把编辑写入模型文件，只写在每个被编辑张量所在的位置。可以选择新建副本、更新以前导出的副本，或写入当前加载的文件本身。选择最后一种时，文件原来的内容会保留为一个已保存的编辑，方便你恢复。新副本占用的磁盘空间与模型一样大。加载导出的文件之前，请先关闭 **Persistent edits**，否则编辑会被应用两次。在 Qwen4 上只试过新建副本：用 Gufo 打开后，它给出的回答与内存中编辑过的模型相同。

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

结果下方的 **Save edit** 把这次编辑存入 Weight editor 的列表，强度可以沿用搜索时的值，也可以另选 0.25 到 8 之间的值。它不触碰已加载的模型。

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

## 查看一个回答

你在面板顶部写的问题由这些标签页共用。

- **Answer grid：** 回答网格。每一列是回答中的一个词，每一行是一层。颜色表示最终输出的那个词的概率。
- **Expert board：** 专家面板。逐层显示每个词激活的专家。点击一个专家，可以看到它还在哪些词上工作过。
- **Word circuit：** 单词回路。对某一个词，显示哪些层推动了它，哪些层推动了第二选项。
- **Attention heads：** 注意力头。写一个句子，点击 **Scan**。选一个头查看它读取什么，然后测量没有它时的回答。它的数值只有与同一层的其他头相比才有意义，那些头也会一并测量。
- **Layer translator：** 逐层翻译器。先在 **Prepare** 卡片中训练一次翻译器，然后写一个句子，查看每一层指向的下一个词。
- **Creativity：** 创造力。模型解一道水壶倒水题，一次有推动，一次没有；推动会随着它得到满足而减弱。
- **Make a circuit：** 制作回路。选择起驱动、刹车和伴随作用的情绪，以及每个事件带来什么。运行之前，图表就会显示这个循环能持续多久。现成的配方是葡萄牙语的。

后四个标签页使用[捕获引擎](../../../engine/gufo-capture/README.md)上的模型第二份副本。

## 解读模型

- **Subjects：** 主题。哪些专家处理哪个主题。模型要写 300 段短文，所以会忙碌约 44 分钟。
- **Layer tracks：** 层轨道。你已有的测量结果，每层一条轨道。
- **Twin layers：** 孪生层。相邻层中相互对应的专家。
- **Weight shapes：** 权重形状。每个张量显示为一团点云。整个模型的地图由 `cli.py weight_shapes_calcular` 绘制。
- **MoE scanner：** MoE 扫描器。扫描文件中的每个专家，并指出异常的专家。
- **Tensor map：** 张量地图。哪些可以编辑，哪些已被编辑，以及其余的为什么不能编辑。**Check against the file** 会比较字节。
- **Model inspection：** 模型检查。任意 GGUF 的词表、元数据和张量，以及两个 GGUF 之间的差异。
- **3D architecture：** 三维结构。把模型的每个部件画在它所在的层里：专家、注意力头、路由器、记忆。它只读取文件头。颜色表示其他标签页在同一个文件上已经测量过什么，点击部件可查看数值。
- **Fine-tune changes：** 微调改动。Hugging Face 上的一个微调模型相对其基础模型改了什么，按部件、按层显示，两个模型都无需下载。它从互联网读取，不触碰已加载的模型。同一个程序也单独发布：[finetune-diff](https://github.com/Aero-by-AI/finetune-diff)。
- **Model manual：** 模型手册。一个 token 穿过模型的路径，按引擎计算的顺序排列。
- **Part cards：** 部件卡片。每类张量的作用。由模型撰写的卡片在你批准之前一直是草稿。
- **Trail map：** 痕迹地图。每个状态头倾向于记住多久，仅根据权重得出。这是一种倾向，不是测量出的时长。
- **Word set：** 词组。一组词对模型来说是否构成一个主题。
- **Coordinates and words：** 坐标与词。状态的每个坐标代表哪些词。只有胜过随机抽取的才算数。
- **Extra input (PLE)：** 额外输入。在带有额外输入表的模型上，这张表给一个词带来什么。
- **Words and experts：** 词与专家。从一个词找到它的专家，也可以反过来查。请先运行 MoE scanner。

除 Subjects、Tensor map 和 Fine-tune changes 之外，这些标签页都读取磁盘上的文件，不触碰运行中的模型。

## 进行编辑

- **Fix an answer：** 修正一个回答。写下模型答错的问题和正确答案、同一问题的其他问法，以及哪些方面不能变差。它会搜索、缩小并测试编辑，然后保存。如果没有任何编辑通过，它会说明原因。模型中不会留下任何生效的编辑。
- **Compare and repair：** 比较与修复。选择好的文件和被修改过的文件。比较时只读取磁盘。然后把你想要的张量复制到已加载的模型中，进行测量，如果没有帮助就撤销。

## 测量编辑

这里的每个标签页都从原始权重开始，结束时再把它们放回去。

- **Damage map：** 损伤地图。每次破坏一个张量，并提出一组问题。它显示模型在哪里会坏掉，以及你的快速测试能否发现。**Stop** 和 **Continue** 会保留已经测量的结果。
- **Effect test：** 效果测试。按比例缩放最多 6 个张量，与随机选取的同类张量比较，并找出你的引擎会响应哪些类型的张量。
- **Edit strength：** 编辑强度。能达到目的的最小强度。一半问题用来选出它，另一半用来确认它。
- **Two edits together：** 两个编辑同时生效。先分别单独测试，再按两种顺序同时测试。
- **Tensors behind the effect：** 效果背后的张量。反复关闭编辑的一半，直到只剩下产生效果所必需的部分。它还可以缩短失败案例的问题。
- **Restore by layer：** 逐层还原。在编辑生效的情况下，每次把一层的状态恢复为原始状态，查看效果经过哪里。只测量回答的第一个词，并且需要 [Debugger 的引擎](../../../engine/gufo-debugger/README.md)。
- **Timeline：** 时间线。按顺序列出对权重的每一次写入。

**哪些已在真实模型上运行过，** 见[现状](../README.md#现状)。
