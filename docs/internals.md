**English** · [中文](../i18n/zh/docs/internals.md) · [हिन्दी](../i18n/hi/docs/internals.md) · [Español](../i18n/es/docs/internals.md) · [العربية](../i18n/ar/docs/internals.md) · [Hrvatski](../i18n/hr/docs/internals.md) · [Български](../i18n/bg/docs/internals.md) · [Italiano](../i18n/it/docs/internals.md) · [Deutsch](../i18n/de/docs/internals.md)

# How it works

Back to the [documentation](README.md).

## Finding the weights

1. The server looks for a running `gufo serve` or `llama-server` that has GPU memory mapped or, on the CPU, the GGUF file itself, and reads the model's path from its command line.
2. It reads the header of the GGUF file: the name, type, shape and position of each tensor.
3. It compares the start of each block of GPU memory in `/proc/PID/maps` with the start of each tensor in the file. A match is accepted only if the beginning, middle and end are the same.
4. The addresses are kept in `/var/tmp/pesos_vivo/PID.json` until the model reloads.

A tensor without a match cannot be read or edited. That happens when the engine converts it while loading, keeps it on the CPU or stores it together with others. On Qwen4-35B-A3B Q8_0 with Gufo, 648 of 882 are found: 34.4 GB, among them the expert, attention and state-space matrices.

With `llama-server` the search also covers tensors packed inside a larger block, and models running from the file on the CPU. In that last case the memory is the file itself, so editing is refused until you click **Make editable**, which swaps it for a private copy inside the process.

## Changing a number

Weights are stored in compressed blocks. To change one value, the server reads the block, turns it into numbers, applies the change, compresses it again in the same format and writes it through `/proc/PID/mem`. The next word the model computes already uses it.

The stored value can differ a little from the one you asked for, because a block has few bits. The editor shows both. F32, F16, BF16 and Q8_0 are written directly; the other types need `libggml-base.so`.

## Putting it back

The original is always the GGUF file. **Restore** copies its bytes over the memory. **Undo** keeps the bytes from before each operation in the server's own memory, so it is lost when the server restarts. Restore is not.

## Keeping edits apart

- **One job at a time.** A job that writes, or measures with, the weights takes a reservation for its whole duration. Nobody waits in line: a second job is refused.
- **Each row has an owner.** The panel records which tab edited which rows. A tab cannot write over another tab's rows, and turning it off gives back only its own.
- **The model's port closes during edits.** The first write adds an `iptables` rule that blocks other local programs from port 8091. The server first waits up to 90 seconds for requests in progress; if they do not finish, nothing is written. The port opens again when every weight matches the file. Only root's own processes get through, and the rule covers local connections only. It is only for port 8091: with an engine on another port, other programs can still reach the model during an edit.

## Reading the model while it thinks

| What | How | Used by |
|---|---|---|
| Experts chosen by the router | `gdb` finds the address once per load; then memory is read during the request | Weight editor |
| State at the end of each layer | [`engine/layer-spy`](../engine/layer-spy/README.md), with addresses found the same way | Pulse, Activation trace, Trace comparison |
| Stop and change the state | A [patch in the engine](../engine/gufo-debugger/README.md) | Debugger |

The first two pause the engine for about a second, once per load.

## Measuring an edit

- **The same questions, before and after,** at temperature 0 with a fixed seed.
- **A random control:** the same change with a random direction or random experts. If it does the same, the direction was not the cause.
- **Held-out questions** in Validation and in the Agent sandbox. They were not used to make the edit, and run once.
- **Statistics:** exact McNemar for paired answers, Holm for many tests. The code decides, not the model.

## The cage

An agent session runs with `systemd-run` as a temporary user, with no network, no home folder and a read-only system. One socket leads to a gate that forwards requests to the model and a short list of panel operations. The gate counts the edits, requires a hypothesis and a forecast, and logs everything in `/var/lib/pesos-gaiola`.

## Where things are kept

| Place | Content |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | The owner key, readable by root |
| `/var/tmp/pesos_vivo/` | Addresses and list of edits for each load of the model |
| `diario.jsonl` | Log of edits and measurements |
| `edicoes/` | Edits saved in the Weight editor |
| `exports/` | Copies of the model made by **Export to the GGUF**, one folder each |
| `trace/nuvens/`, `trace/cache/` | The drawings of the tensors and other files the Trace tabs can make again |
| One folder per tab, such as `answer_edit/` or `pulse/` | What that tab saved |
| `/var/lib/pesos-gaiola/` | Logs of agent sessions |

All of the project's own folders in this list are in `.gitignore`.
