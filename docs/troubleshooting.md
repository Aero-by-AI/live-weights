**English** · [中文](../i18n/zh/docs/troubleshooting.md) · [हिन्दी](../i18n/hi/docs/troubleshooting.md) · [Español](../i18n/es/docs/troubleshooting.md) · [العربية](../i18n/ar/docs/troubleshooting.md) · [Hrvatski](../i18n/hr/docs/troubleshooting.md) · [Български](../i18n/bg/docs/troubleshooting.md) · [Italiano](../i18n/it/docs/troubleshooting.md) · [Deutsch](../i18n/de/docs/troubleshooting.md)

# Troubleshooting

Back to the [documentation](README.md).

## Starting and connecting

| You see | Why | Do this |
|---|---|---|
| `Run with sudo.` | Reading another process needs root | Start it with `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | No running `gufo serve` or `llama-server` was found with its weights in reach | Load the model first. On the command line, `--pid N` points at a process |
| `Process N has no --model on its command line` | The model's path is read from there | Start the engine with `--model PATH` |
| `local network only` | Your address is not in `PESOS_REDES` | Add your network and restart the server |
| `This operation is owner-only` | You are on the model's own machine, or in an SSH tunnel to it | Open the panel [from another computer](getting-started.md#who-can-edit), or send the [owner key](api.md#who-may-call-what) |
| Fewer tensors than expected right after a load | The model was still loading | Wait and click **Refresh** |

## Editing

| You see | Why | Do this |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | The engine keeps no plain copy of that tensor on the GPU | It cannot be edited. Pick another |
| `Type X cannot be read as numbers here yet` | That format needs the llama.cpp quantizer | Set `PESOS_GGML` to `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Writing there could change the file | Click **Make editable** |
| `Part X is already edited by Y` | Another tab owns those rows | Do what the message says, usually switch it off in that tab |
| `The model is answering another client` | A request did not finish in 90 seconds, so nothing was written | Stop the other program or try again later |
| `Could not close the model port (iptables)` | `iptables` is missing or not allowed | Install it. Nothing was written |
| `"X" touched more than 256 MB and keeps no undo` | The operation was too large to keep a copy | Use **Restore** |
| `This edit belongs to model X` | Saved edits only fit the model they were made on | Load that model |
| The answer does not change | The edit may be too small, or the engine uses its own copy of that tensor | Check the value in **Numbers**. With `llama-server` on the CPU, start it with `--no-repack` |

## Other programs cannot reach the model

The port is closed while any weight differs from the file.

1. Look at the number of edited tensors in the header. Click **Restore all**.
2. If a switch is on in some tab, turn it off.
3. If the server stopped with the port closed, start it again and open the panel: the port opens once the weights match the file.
4. If the server will not start, see the rule with `sudo iptables -S OUTPUT | grep pesos-janela`. Reload the model first, so no edit is left, and remove that rule.

## The model answers nonsense

The edit was too strong or in a sensitive place. **Restore all** brings it back. If the panel does not respond, reload the model.

## Reading layers and experts

| You see | Why | Do this |
|---|---|---|
| `install gdb` or `gdb could not attach to the engine` | `gdb` finds the addresses, once per load | Install it. Check that no other debugger is attached |
| `install a C compiler` | The layer spy is built on first use | Install `gcc` or `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse and the Trace tabs know only Qwen4 on Gufo | Use that model, and a Gufo build with its symbols |
| `another program keeps using the model` | A reading only counts if it was alone | Stop the other program |
| `Before any edit the answer already has "X"` | One of your right words shows up in the original answer | Choose words that only a right answer has |
| `The reader could not read the layers in this answer; try another question.` | Every layer of a word has to be caught while the engine works, and this time they were not | Try another question |
| `This tensor has not been drawn yet.` | Trace comparison draws in the background | Wait and look again |
| `No tensor is edited now` | There is nothing to compare with the original | Make an edit first |
| `The running model cannot stop at a layer` | The Debugger needs the patched engine | See [its README](../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Start the engine without MTP |

Something else? Open an [issue](https://github.com/Aero-by-AI/live-weights/issues) with the message, the engine version and the model file name.
