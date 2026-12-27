# Reading and nudging Qwen4 from inside Gufo

A patch for [Gufo](https://github.com/gufo-org/gufo) 0.42.0 (commit `4c07096`), for Qwen4-35B-A3B on AMD ROCm. It holds everything in
[`gufo-debugger`](../gufo-debugger/README.md), plus three things the panel needs in order to look inside one answer:

- **attention capture:** what each attention layer is about to read, and the keys it reads against;
- **heads off:** closes the output of the attention heads you name, without touching any weight;
- **state capture and push:** stores the state after every layer, and can add a vector to it.

Four tabs use it: **Attention heads**, **Layer translator**, **Creativity** and **Make a circuit**. They start this engine by themselves, in
its own container, next to the main one, and take it down when it is idle. Without `GUFO_TAP_DIR` the server behaves as before.

Apply this patch **or** `gufo-debugger.patch`, not both: they change the same files.

## Build

```sh
git clone https://github.com/gufo-org/gufo && cd gufo
git checkout v0.42.0
git apply /path/to/gufo-capture.patch
cmake --preset release
cmake --build --preset release --parallel 4
```

Build it with the toolchain inside the `gufo-runtime:0.42.0` image. A binary built with your distribution's ROCm may not start there.

## Tell the panel where it is

| Variable | Meaning |
| --- | --- |
| `PESOS_CAPTURE_ENGINE` | The binary you built. Unset: `attention_heads/run/gufo`. |
| `PESOS_CAPTURE_MODEL` | The first file of your Qwen4-35B-A3B GGUF. Needed. |
| `PESOS_CAPTURE_IMAGE` | The container image. Unset: `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.42.0`, which must already be on the machine. |
| `PESOS_CAPTURE_PORT` | Its port on `127.0.0.1`. Unset: 8206. |
| `PESOS_CAPTURE_CARD` | The GPU. Unset: `/dev/dri/renderD128`. |
| `PESOS_ENGINE_UNIT` | The systemd unit of your main engine. When set, a request there in the last minute keeps this one down. |

The panel needs access to Docker. The engine takes about 38 GB of GPU memory for the Q8_0 model, and the panel asks for 42 GB free before
starting it.

## The control file

One `key value` per line, replaced atomically; a new `seq` applies it. The breakpoint keys are in
[`PROTOCOL.md`](../gufo-debugger/PROTOCOL.md). The new ones:

| Key | What it does |
| --- | --- |
| `attention 1` | Stores in `attention.bin` what each attention layer is about to read. `2` adds the keys. |
| `attention_rows N` | Keeps the last `N` rows of the pass. |
| `attention_layers 3,7` | Keeps only these layers. |
| `heads_off 27:0,27:5` | Closes these heads, as layer:head, until the control changes. |

The layout of `attention.bin` is described at the top of `attention_file.hpp`, inside the patch.

## Limits

- Only Qwen4-35B-A3B on ROCm, on one machine: an AMD APU (`gfx1151`).
- No MTP. One conversation at a time.
- It reads a second copy of the model. An edit you made on the main model is not in it.
