[English](../../../docs/getting-started.md) · **中文** · [हिन्दी](../../hi/docs/getting-started.md) · [Español](../../es/docs/getting-started.md) · [العربية](../../ar/docs/getting-started.md) · [Hrvatski](../../hr/docs/getting-started.md) · [Български](../../bg/docs/getting-started.md) · [Italiano](../../it/docs/getting-started.md) · [Deutsch](../../de/docs/getting-started.md)

# 入门

返回[文档](README.md)。

## 你需要什么

- Linux 和 root。服务器要读写另一个进程的内存。
- 带 `venv` 的 Python 3。
- 一个已加载的 GGUF 模型：由 [Gufo](https://github.com/gufo-org/gufo) 加载到 GPU 上，或由 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `llama-server` 加载到 GPU（用 Vulkan 测试过）或 CPU 上。大部分工作是用 Gufo 0.42 和 Qwen4-35B-A3B Q8_0 完成的；[有些工具只能在那里使用](../README.md#局限)。在 CPU 上，请用 `--no-repack` 启动 `llama-server`；**Make editable** 按钮需要 `gdb`。
- `iptables` 和 `ss`。编辑模型期间，服务器用它们阻止其他程序访问模型。

仅部分工具需要：

| 工具 | 还需要 |
|---|---|
| 编辑 K-quant（Q4_K、Q5_K……）以及 Q4_0 到 Q5_1 | llama.cpp 的 `libggml-base.so` |
| 在 Weight editor 中查看一个问题用到了哪些专家 | `gdb` |
| Pulse 和两个 Trace 标签页 | `gdb` 和一个 C 编译器（`gcc` 或 `clang`） |
| Debugger | 用[这个补丁](../../../engine/gufo-debugger)编译的 Gufo |
| Partial load：移动层、记录专家 | 用[这个补丁](../../../engine/gufo-residency)编译的 Gufo |
| Trace 标签页、Agent sandbox | `systemd` |
| Agent sandbox | 一个智能体程序 |

## 安装

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## 启动

先加载你的模型。然后：

```sh
sudo venv/bin/python -u live_weights_server.py
```

面板在端口 8198 上。使用 `llama-server` 时，面板从引擎的命令行读取端口（没有指定则为 8080）。使用 Gufo 时，模型的 API 默认应在 `127.0.0.1:8091`；如果你的不同，请修改 `live_weights_server.py` 中的 `MODELO_API` 和 `sandbox.py` 中的 `PORTA_MODELO`。

## 谁可以编辑

这一点常常出人意料。**与模型在同一台机器上的浏览器只能看，不能编辑**。模型本身可能正作为智能体在那台机器上运行，所以服务器不会把本地请求当作来自你的请求。SSH 隧道也算本地。

有两种方式可以编辑：

1. **从另一台电脑。** 启动服务器时允许它所在的网络，然后在那台电脑上打开 `http://MACHINE:8198/`：
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   你列出的网络中，其他每一台电脑都可以编辑，不需要密码。只列出你信任的网络，或者只列一个地址，例如 `192.168.1.20/32`。
2. **从同一台机器上的脚本，** 使用所有者密钥。见 [API 指南](api.md#谁可以调用什么)。

默认只有本机可以连接，所以全新安装后你可以随意查看，不会改动任何东西。

## 你的第一次编辑

1. 从另一台电脑打开面板。页头显示模型、可编辑的张量数量以及当前已编辑的内容。
2. 在 **Weight editor** 中，在 **Test on the model** 下写一个问题并提问。记住这个回答。
3. 在筛选框中输入 `ffn_down_shexp`，选一个位于模型中部的层。
4. 选择 **multiply by**、`0.5`，范围选 **whole tensor**，然后点击 **Apply**。
5. 再问同一个问题。不需要重新加载。
6. 点击 **Undo** 或 **Restore this tensor**。页头应显示已编辑的张量为 0 个。

只要有任何权重与文件不同，机器上的其他程序就无法访问模型。全部恢复后，端口稍后会重新打开。

## 随时可以还原

| 你想 | 使用 |
|---|---|
| 退回一步 | **Undo**。它保留最近 40 次操作，每次最多 256 MB |
| 还原一个张量 | **Restore this tensor** |
| 还原全部 | **Restore all** |
| 检查是否全部还原 | Weight editor 中的 **Check restore**。分别报告权重、模型回答和面板的已保存状态。若要检查回答，请在编辑前点击一次 **Save reference** |
| 不管发生了什么，从头再来 | 重新加载模型。编辑只存在于它的内存中 |

只有使用 **Export to the GGUF** 时才会写入 GGUF 文件。

## 让它持续运行

[`deploy/live-weights.service`](../../../deploy/live-weights.service) 是一个 systemd 单元示例。调整其中的路径和 `PESOS_REDES`，复制到 `/etc/systemd/system/` 并启用它。

## 设置

| 变量 | 默认值 | 含义 |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | 允许打开面板的网络，用逗号分隔 |
| `PESOS_GGML` | 无 | `libggml-base.so` 的路径。也可以把它放在 `lib/` 中 |
| `PESOS_SKILL` | `skill/SKILL.md` | 给沙箱中智能体的说明 |
| `PESOS_AGENTE` | PATH 中的 `claude` | 在沙箱中运行的智能体程序 |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | `mcp_server.py` 在哪里找到面板 |
| `PESOS_EXPORTS` | `exports/` | 导出的模型副本存放的位置 |
| `LIVE_WEIGHTS_URL` | 无 | 引擎的地址，用于面板无法通过引擎自己的端口访问它的情况（容器、另一台机器）。如果引擎的进程不在本机上，可以提问，但不能编辑 |
| `LIVE_WEIGHTS_START` | 无 | 启动模型的命令，例如 `systemctl start my-model`。模型未运行时，**Prepare for editing** 会执行它。不设置时，由你自己启动模型 |
| `LIVE_WEIGHTS_MODEL` | 无 | 发送给引擎的模型名称，代替引擎自己报告的名称 |
| `LIVE_WEIGHTS_API_KEY` | 无 | 引擎的 API 密钥（如果需要） |
| `HF_TOKEN` | 无 | Hugging Face 令牌，用于 **Fine-tune changes** 中需要授权的模型。只会发送到 huggingface.co |

下一步：[每个标签页做什么](tabs.md)。
