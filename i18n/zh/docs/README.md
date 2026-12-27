[English](../../../docs/README.md) · **中文** · [हिन्दी](../../hi/docs/README.md) · [Español](../../es/docs/README.md) · [العربية](../../ar/docs/README.md) · [Hrvatski](../../hr/docs/README.md) · [Български](../../bg/docs/README.md) · [Italiano](../../it/docs/README.md) · [Deutsch](../../de/docs/README.md)

# 文档

如果你想使用 live-weights、为它写脚本或修改它，请从这里开始。项目本身的介绍见[主 README](../README.md)。

| 指南 | 读它可以 |
|---|---|
| [入门](getting-started.md) | 安装，打开面板，做第一次编辑并撤销 |
| [各标签页](tabs.md) | 逐步了解每个标签页做什么，以及它会让什么保持生效 |
| [工作原理](internals.md) | 了解如何找到运行中的模型、编辑它并还原 |
| [HTTP API、命令行和 MCP](api.md) | 用脚本驱动它，或连接一个智能体 |
| [故障排除](troubleshooting.md) | 查找错误消息 |
| [修改代码](development.md) | 添加标签页，运行测试 |
| [每个文件的作用](files.md) | 熟悉仓库结构 |

关于单个工具：

- [Partial load（部分加载）](partial-load.md)
- [最小编辑的 16 条规则](minimal-edit-rules.md)
- [Gufo 的层断点](../../../engine/gufo-debugger/README.md)及[其协议](../../../engine/gufo-debugger/PROTOCOL.md)
- [Gufo 的注意力捕获、关闭注意力头和状态推动](../../../engine/gufo-capture/README.md)
- [移动层和记录专家使用情况](../../../engine/gufo-residency/README.md)
- [层监视器](../../../engine/layer-spy/README.md)
- [示例：替换一个回答](../../../examples/answer-swap/README.md)
- [示例：模型为自己的权重选择编辑](../../../examples/self-edit/README.md)

## 本文档用词

| 词 | 含义 |
|---|---|
| 张量 | 一块有名字的权重，例如 `blk.20.ffn_down_shexp.weight`。`blk.20` 是第 20 层 |
| 行、列、块 | 张量内的位置。在专家张量中，每个块就是一个专家 |
| 专家 | 混合专家模型的层中的一个小网络。路由器为每个词挑选其中几个 |
| 方向 | 一串数字，模型状态的每个维度对应一个。移除一个方向，就是让该层不再沿这个方向写入 |
| 强度 | 编辑沿某个方向走多远。0 是不变，1 是消融，2 是反射 |
| 消融 | 从一层写入的内容中移除某个方向。强度为 2 时，该方向改为被反转，即反射 |
| 放大 | 与消融相反：该层沿这个方向写入更多 |
| 随机对照 | 用随机方向或随机数做同样的编辑。对照也有的效果就不算效果 |
| 恢复 | 从 GGUF 文件中把原始字节复制回去 |
