**English** · [中文](../i18n/zh/docs/getting-started.md) · [हिन्दी](../i18n/hi/docs/getting-started.md) · [Español](../i18n/es/docs/getting-started.md) · [العربية](../i18n/ar/docs/getting-started.md) · [Hrvatski](../i18n/hr/docs/getting-started.md) · [Български](../i18n/bg/docs/getting-started.md) · [Italiano](../i18n/it/docs/getting-started.md) · [Deutsch](../i18n/de/docs/getting-started.md)

# Getting started

Back to the [documentation](README.md).

## What you need

- Linux and root. The server reads and writes the memory of another process.
- Python 3 with `venv`.
- A GGUF model already loaded by [Gufo](https://github.com/gufo-org/gufo) on the GPU, or by `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) on the GPU (tested with Vulkan) or the CPU. Most of the work was done with Gufo 0.42 and Qwen4-35B-A3B Q8_0; [some tools work only there](../README.md#limits). On the CPU, start `llama-server` with `--no-repack`; the **Make editable** button needs `gdb`.
- `iptables` and `ss`. The server uses them to keep other programs away from the model while it is edited.

Only for some tools:

| Tool | Also needs |
|---|---|
| Editing K-quants (Q4_K, Q5_K...) and Q4_0 to Q5_1 | `libggml-base.so` from llama.cpp |
| Seeing which experts a question used, in the Weight editor | `gdb` |
| Pulse and the two Trace tabs | `gdb` and a C compiler (`gcc` or `clang`) |
| Debugger | Gufo built with [this patch](../engine/gufo-debugger) |
| Partial load: moving layers, recording experts | Gufo built with [this patch](../engine/gufo-residency) |
| Trace tabs, Agent sandbox | `systemd` |
| Agent sandbox | An agent program |

## Install

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Start

Load your model first. Then:

```sh
sudo venv/bin/python -u live_weights_server.py
```

The panel is on port 8198. With `llama-server`, the panel reads the port from the engine's command line (8080 if none is given). With Gufo, the model's API is expected on `127.0.0.1:8091`; if yours differs, change `MODELO_API` in `live_weights_server.py` and `PORTA_MODELO` in `sandbox.py`.

## Who can edit

This is the part that surprises people. A browser **on the same machine as the model can look but not edit**. The model itself may be running as an agent there, so the server does not take local requests as coming from you. An SSH tunnel counts as local too.

There are two ways to edit:

1. **From another computer.** Allow its network when you start the server, then open `http://MACHINE:8198/` from there:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   Every other computer in the networks you list can edit, with no password. List only networks you trust, or a single address such as `192.168.1.20/32`.
2. **From a script on the same machine,** with the owner key. See the [API guide](api.md#who-may-call-what).

By default only the machine itself can connect, so a fresh install lets you look around and changes nothing.

## Your first edit

1. Open the panel from the other computer. The header shows the model, how many tensors can be edited and what is edited now.
2. In **Weight editor**, write a question under **Test on the model** and ask it. Keep the answer in mind.
3. Type `ffn_down_shexp` in the filter and pick a layer in the middle of the model.
4. Choose **multiply by**, `0.5`, on **whole tensor**, and click **Apply**.
5. Ask the same question again. No reload is needed.
6. Click **Undo**, or **Restore this tensor**. The header should show 0 tensors edited.

While any weight differs from the file, other programs on the machine cannot reach the model. The port opens again a moment after everything is restored.

## Undoing, always

| You want to | Use |
|---|---|
| Go back one step | **Undo**. It keeps the last 40 operations, up to 256 MB each |
| Put one tensor back | **Restore this tensor** |
| Put everything back | **Restore all** |
| Check that everything went back | **Check restore**, in the Weight editor. It reports the weights, the model's answers and the saved panel state separately. For the answers, click **Save reference** once, before editing |
| Start over, whatever happened | Reload the model. Edits live only in its memory |

The GGUF file is only written if you use **Export to the GGUF**.

## Keep it running

[`deploy/live-weights.service`](../deploy/live-weights.service) is an example systemd unit. Adjust the paths and `PESOS_REDES`, copy it to `/etc/systemd/system/` and enable it.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Networks allowed to open the panel, comma separated |
| `PESOS_GGML` | none | Path to `libggml-base.so`. It can also be placed in `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Instructions given to the agent in the sandbox |
| `PESOS_AGENTE` | `claude` on the PATH | Agent program run in the sandbox |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | Where `mcp_server.py` finds the panel |
| `PESOS_EXPORTS` | `exports/` | Where exported copies of the model go |
| `LIVE_WEIGHTS_URL` | none | Address of the engine, when the panel cannot reach it on its own port (a container, another machine). If the engine's process is not on this machine, you can ask questions but not edit |
| `LIVE_WEIGHTS_START` | none | Command that starts the model, such as `systemctl start my-model`. **Prepare for editing** runs it when the model is down. Without it, you start the model yourself |
| `LIVE_WEIGHTS_MODEL` | none | Model name to send to the engine, instead of the one it reports |
| `LIVE_WEIGHTS_API_KEY` | none | API key of the engine, if it asks for one |
| `HF_TOKEN` | none | Hugging Face token, for gated models in **Fine-tune changes**. It is sent only to huggingface.co |

Next: [what each tab does](tabs.md).
