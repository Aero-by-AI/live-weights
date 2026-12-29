[English](../../../docs/THANKS.md) · **中文** · [हिन्दी](../../hi/docs/THANKS.md) · [Español](../../es/docs/THANKS.md) · [العربية](../../ar/docs/THANKS.md) · [Hrvatski](../../hr/docs/THANKS.md) · [Български](../../bg/docs/THANKS.md) · [Italiano](../../it/docs/THANKS.md) · [Deutsch](../../de/docs/THANKS.md)

# 致谢

live-weights 由 [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI) 开发。它建立在其他人的工作之上，这一页献给他们。

## 研究

- **Andy Arditi、Oscar Obeso、Aaquib Syed、Daniel Paleka、Nina Panickssery、Wes Gurnee 和 Neel Nanda，** 感谢他们的 [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)。从权重中移除一个方向，正是 Pulse 和 Outlier scan 所围绕的那种编辑。
- **Pratyusha Sharma、Jordan T. Ash 和 Dipendra Misra，** 感谢他们的 [LASER](https://arxiv.org/abs/2312.13558)，降低矩阵秩的那个工具的思路就来自它。

## 项目

- **[Gufo](https://github.com/gufo-org/gufo)，** 我们编辑模型时运行该模型的引擎。
- **[llama.cpp 和 ggml](https://github.com/ggml-org/llama.cpp)，** 感谢 GGUF 格式、量化器，以及编辑器支持的另一个引擎 `llama-server`。
- **[Calmer](https://huggingface.co/Xananthium/Calmer-Qwen3.8-Flash-Next)，作者 Xananthium，** 感谢其让模型少思考的编辑。它是第一个预设。
- **[weights-lab](https://github.com/oumi-ai/weights-lab)，作者 Oumi，** 感谢其由提议者、评判者和留出题组成的循环，Validation 用的就是它。
- **[Heretic](https://github.com/p-e-w/heretic)，作者 Philipp Emanuel Weidmann，** 感谢这个工具：我们在已加载的模型上运行它，寻找情绪之类的区域。这项实验还没有放进本仓库。
- **Qwen 团队，** 感谢他们的开放模型，这里的一切都是在这些模型上测试的。

## 人

- **每一位看过结果并提出质疑的人。** 更强的对照、KL，以及同一问题的其他问法，这些测试都来自大家的评论。

我们的 numpy 库中的编辑方法有[单独的致谢](https://github.com/Aero-by-AI/weight-edits#credits)。

我们用了你的成果却漏掉了你？请提交 [issue](https://github.com/Aero-by-AI/live-weights/issues)，我们会补上。
