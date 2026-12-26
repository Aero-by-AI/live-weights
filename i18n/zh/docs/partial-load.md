[English](../../../docs/partial-load.md) · **中文** · [हिन्दी](../../hi/docs/partial-load.md) · [Español](../../es/docs/partial-load.md) · [العربية](../../ar/docs/partial-load.md) · [Hrvatski](../../hr/docs/partial-load.md) · [Български](../../bg/docs/partial-load.md) · [Italiano](../../it/docs/partial-load.md) · [Deutsch](../../de/docs/partial-load.md)

# Partial load

如何使用 **Partial load**（部分加载）标签页。返回 [README](../README.md)。

该标签页有三个区块。前两个的主要功能需要打过补丁的引擎；第三个 **Skeleton**（骨架）不需要。骨架就是一个稀疏 GGUF。

> [!NOTE]
> 补丁只适用于 Gufo 0.37.0 和 Qwen3.8-Flash-Next，这个标签页就是在该模型上开发的。我们还没有在 Qwen4 上用过这个标签页。

在一台机器的真实引擎上运行过的有：“VRAM and RAM” 区块（移出八层，释放了 12.8 GiB 显存，每次测量的文本都相同）；专家使用情况的记录和分析（包括两个对话同时进行）；以及创建骨架，其结果与更早一次独立运行得到的骨架完全相同，那次运行中拉入所有层后得到了完整模型的回答。通过标签页进行的拉入和清空，目前只在测试中针对模拟引擎运行过。

**VRAM and RAM（显存和内存）。** 设置 **Layers in VRAM** 并点击 **Apply**：最后的若干层会移到内存，或者移回来，模型始终保持加载。**Measure** 用一个固定问题生成 200 个 token，并在表格中增加一行，包含显存、空闲内存、速度，以及文本是否与该模型第一行的相同。Measure 适用于面板能访问的任何引擎；移动层则需要用 [`engine/gufo-residency`](../../../engine/gufo-residency) 中的补丁编译、并以 `GUFO_RESIDENCY_DIR` 启动的 Gufo 0.37.0。标签页会从运行中的进程找到该文件夹，所以不需要配置。`GUFO_RESIDENCY_MOVABLE` 设置最后多少层可以移动。面板看不到可移动层的权重：标签页会说明有多少层，而在该控制打开期间，其他标签页无法读取或编辑它们。

如果想为内存控制添加 **Turn on** / **Turn off** 按钮，请创建 `partial_load/motor.json`，写入你自己的命令，分别在启用和不启用它的情况下重启引擎：

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` 是打开，`desligar` 是关闭，`aviso` 是你确认之前显示的文字。每条命令都是一个参数列表，以 root 身份运行，不经过 shell，并且必须在重启开始后立即返回。这个文件是可选的。

**Expert use（专家使用情况）。** 它显示在你向模型提出的请求中，是否由少数专家完成了大部分工作。记录功能需要同一个打过补丁的引擎。

1. 点击 **Record**，照常使用模型，然后点击 **Stop**。如果只想记录，请用 `GUFO_RESIDENCY_MOVABLE=0` 启动引擎。
2. 给记录起个名字，点击 **Save**。它会保存到 `partial_load/rastros/` 并立即分析。**Analyze** 用其他缓存大小重新分析，不需要打过补丁的引擎。
3. 按标记阅读数字：
   - **measured**（实测）：每层中使用最多的专家完成了多少工作，每层用到了多少个不同的专家，以及按请求统计的同样数据。“Chosen beforehand” 用前一半请求挑选专家，再用后一半检验。
   - **estimated**（估算）：一个模拟，每层只在内存中保留 N 个专家，其余从磁盘读取。它给出每个 token 的未命中次数、释放的显存和每个 token 的读取时间。实际上没有移动任何东西。要得到读取时间，请填写 **Disk read per expert**，或点击 **Measure the disk**。

**Skeleton（骨架，稀疏 GGUF）。** GGUF 的一个副本，其中大的量化张量留空：表面大小相同，占用的磁盘很少。引擎能很快加载它，每个空张量都按零计算，直到你拉入它的权重。

1. 在完整模型运行时，打开 **Create a skeleton** 并点击 **Find the ones the engine converts**。有些引擎会在加载时转换某些张量，所以原始字节从不出现在 GPU 上，之后再填充也不会有效果。这些张量会进入 **Stay real** 列表，并被完整复制。
2. 填写 **Real model** 和 **Destination folder**，点击 **Create skeleton**。这一步只读写磁盘。1 MB 及以上的量化张量会留空；你可以更改这个阈值。真实模型要留在原处：拉入和恢复都从它读取。
3. 用平常的命令启动你的引擎，但指向骨架文件而不是模型。面板不会替你做这件事。如果有多个引擎在运行，请在 **Weight editor** 的进程选择器中选中这一个。
4. 点击 **Pull everything**，或者选择层和张量类型后点击 **Pull**。**Empty** 的作用相反。网格显示哪些部分已填充。拉入或清空你编辑过的部分会丢弃该编辑，标签页会先询问。

局限：

- 清空一个部分会关闭它的作用，但不会释放显存：引擎在加载时就预留了全部空间。
- 引擎按需从文件读取的张量，会直接填充到骨架文件本身，所以会占用磁盘空间，并在重新加载后保持填充状态。所有拉入 GPU 的内容在引擎重新加载后都会再次变空。
- 如果你在引擎正使用某个骨架时重新创建它，请先重启该引擎再拉入。
