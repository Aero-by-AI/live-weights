[English](../../../docs/troubleshooting.md) · **中文** · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# 故障排除

返回[文档](README.md)。

## 启动和连接

| 你看到 | 原因 | 处理方法 |
|---|---|---|
| `Run with sudo.` | 读取另一个进程需要 root | 用 `sudo` 启动 |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | 没有找到正在运行且权重可以访问的 `gufo serve` 或 `llama-server` | 先加载模型。在命令行中，`--pid N` 可指定进程 |
| `Process N has no --model on its command line` | 模型的路径是从那里读取的 | 用 `--model PATH` 启动引擎 |
| `local network only` | 你的地址不在 `PESOS_REDES` 中 | 加入你的网络并重启服务器 |
| `This operation is owner-only` | 你在模型所在的机器上，或在连到它的 SSH 隧道中 | [从另一台电脑](getting-started.md#谁可以编辑)打开面板，或发送[所有者密钥](api.md#谁可以调用什么) |
| 刚加载完时张量比预期少 | 模型还在加载 | 等一会儿，点击 **Refresh** |

## 编辑

| 你看到 | 原因 | 处理方法 |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | 引擎没有在 GPU 上保留该张量的原样副本 | 它无法编辑。换一个 |
| `Type X cannot be read as numbers here yet` | 该格式需要 llama.cpp 的量化器 | 把 `PESOS_GGML` 设为 `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | 在那里写入可能会改动文件 | 点击 **Make editable** |
| `Part X is already edited by Y` | 那些行归另一个标签页所有 | 按消息说的做，通常是在那个标签页中把它关掉 |
| `The model is answering another client` | 有请求在 90 秒内没有完成，所以什么都没有写入 | 停止另一个程序，或稍后再试 |
| `Could not close the model port (iptables)` | `iptables` 缺失或没有权限 | 安装它。什么都没有写入 |
| `"X" touched more than 256 MB and keeps no undo` | 操作太大，无法保留副本 | 使用 **Restore** |
| `This edit belongs to model X` | 保存的编辑只适用于制作它时所用的模型 | 加载那个模型 |
| 回答没有变化 | 编辑可能太小，或者引擎用的是它自己的该张量副本 | 在 **Numbers** 中检查数值。如果是在 CPU 上使用 `llama-server`，请用 `--no-repack` 启动 |

## 其他程序无法访问模型

只要有任何权重与文件不同，端口就是关闭的。

1. 查看页头中已编辑张量的数量。点击 **Restore all**。
2. 如果某个标签页中有开关打开着，把它关掉。
3. 如果服务器停止时端口仍处于关闭状态，请重新启动服务器并打开面板：权重与文件一致后，端口就会打开。
4. 如果服务器无法启动，用 `sudo iptables -S OUTPUT | grep pesos-janela` 查看规则。先重新加载模型，确保没有残留的编辑，再删除该规则。

## 模型胡言乱语

编辑太强，或者改在了敏感的位置。**Restore all** 可以让它恢复正常。如果面板没有响应，请重新加载模型。

## 读取层和专家

| 你看到 | 原因 | 处理方法 |
|---|---|---|
| `install gdb` 或 `gdb could not attach to the engine` | `gdb` 负责查找地址，每次加载查找一次 | 安装它。检查是否已有其他调试器附加 |
| `install a C compiler` | 层监视器在首次使用时编译 | 安装 `gcc` 或 `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse 和 Trace 标签页只认识 Gufo 上的 Qwen4 | 使用该模型，以及带符号的 Gufo 构建 |
| `another program keeps using the model` | 只有独占模型时的读取才算数 | 停止另一个程序 |
| `Before any edit the answer already has "X"` | 你写的某个正确词出现在了原始回答中 | 选择只有正确回答才会有的词 |
| `The reader could not read the layers in this answer; try another question.` | 必须在引擎工作时捕获一个词的所有层，而这一次没有做到 | 换一个问题 |
| `This tensor has not been drawn yet.` | Trace comparison 在后台绘制 | 等一会儿再看 |
| `No tensor is edited now` | 没有可以与原始模型对比的内容 | 先做一个编辑 |
| `The running model cannot stop at a layer` | Debugger 需要打过补丁的引擎 | 见[其 README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | 不带 MTP 启动引擎 |

遇到其他问题？请提交 [issue](https://github.com/Aero-by-AI/live-weights/issues)，附上消息、引擎版本和模型文件名。
