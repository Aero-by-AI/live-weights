# Layer breakpoints for Gufo

A patch for [Gufo](https://github.com/gufo-org/gufo) 0.42.0 (commit `4c07096`), for Qwen4-35B-A3B on AMD ROCm. With it, a client outside the
engine can:

- stop the model after any layer, in the middle of a word, with the pass unfinished;
- read the state going through that layer, and change it;
- run one layer more, or go on from the same point.

The **Debugger** tab of the panel is one such client. Everything goes through small files in one directory, described in
[`PROTOCOL.md`](PROTOCOL.md). Without `GUFO_TAP_DIR` the server behaves as before.

| File | What it is |
| --- | --- |
| `gufo-debugger.patch` | The engine changes |
| `PROTOCOL.md` | The files the engine and its client exchange |
| `breakpoint_test.py` | Acceptance tests against a running engine |
| `make_test_model.py` | Cuts the model down to 4 layers, for those tests |
| `fake_engine.py` | A stand-in with the same files and routes, to try the tab or your own client without a GPU |

## Build

```sh
git clone https://github.com/gufo-org/gufo && cd gufo
git checkout v0.42.0
git apply /path/to/gufo-debugger.patch
cmake --preset release
cmake --build --preset release --parallel 4
```

Gufo's `docs/install.md` lists the dependencies. We built it with the toolchain inside the `gufo-runtime:0.42.0` image. A binary built with
your distribution's ROCm may not start in that image.

## Start the server

Create the control directory, writable by the user the server runs as, and start without MTP:

```sh
mkdir -p control
GUFO_TAP_DIR=$PWD/control GUFO serve --port 8091 llm --model MODEL.gguf
```

`GUFO` is the binary you built. In a container, run that binary in place of the image's own:

```sh
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --device /dev/kfd --device /dev/dri --ulimit memlock=-1 \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  -p 127.0.0.1:8091:8091 \
  -v "$PWD/models:/models:ro" -v "$PWD/control:/control" \
  -v "/path/to/built/gufo:/patched-gufo:ro" --entrypoint /patched-gufo \
  -e GUFO_TAP_DIR=/control \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:0.42.0 \
  serve --host 0.0.0.0 --port 8091 llm --model /models/MODEL.gguf
```

| Variable | Meaning |
| --- | --- |
| `GUFO_TAP_DIR` | The control directory. Unset: everything here is off. |
| `GUFO_QWEN4EXP_REDUCED` | For testing the engine: accepts a cut-down model with fewer layers (a multiple of 4) and 16 experts or more. |

## Use it from the panel

Open the **Debugger** tab. It finds the engine by itself, through its process. Click the layers to stop at, write a question and press
**Run**. The tab first asks the question without stopping, then again with the breakpoints, and compares the two answers.

- **Next layer** runs one layer; **Continue** goes to the next breakpoint; **Pause** stops an answer that is already running.
- While stopped, you can multiply the state or one of its streams, change single values, copy a state and paste it at another stop, or undo.
- **Proven in this session** marks what really happened in this run: each mark needs an event from the engine or a number read back.
- **Log** keeps every event and every request, with its time. **Download** saves it.

While a question runs on the panel's own model, its port is closed to other programs: their requests would stop too.

## Use it from a script

```sh
printf 'seq 1\nop off\nstop 20\nwait 60\n' > control/control.tmp && mv control/control.tmp control/control
# ask the model something; it stops after layer 20
cat control/event                                   # id 1, kind stop, layer 20 ...
printf 'id 1\ndo step\n' > control/command.tmp && mv control/command.tmp control/command
cat control/event                                   # id 3, kind stop, layer 21
```

`seq` must be a new number each time, and `id` is the one in `event`.

## Try it without a GPU

```sh
GUFO_TAP_DIR=$PWD/control python3 fake_engine.py serve --port 8193 &
python3 breakpoint_test.py --url http://127.0.0.1:8193 --control control
```

The fake engine needs numpy. Its words mean nothing: it checks the protocol and the client, not the engine. The Debugger tab finds it too.

## Test the engine

```sh
python3 make_test_model.py test.gguf Qwen4-35B-A3B*.gguf
mkdir -p control
GUFO_QWEN4EXP_REDUCED=1 GUFO_TAP_DIR=$PWD/control \
  GUFO serve --port 8193 llm --model test.gguf --context 8192 --cache-ram-bytes off
python3 breakpoint_test.py --url http://127.0.0.1:8193 --control control
```

Start the engine again before repeating the tests with another build. Run one test engine at a time: four at once, next to a loaded model,
made our GPU reset.

## What we tested

One machine, an AMD APU (`gfx1151`), with the real engine and **Qwen4-35B-A3B cut down to 4 layers and 32 experts**, except for the row on
the full model. "Same answer" means bit-identical: the same tokens and the same log-probabilities.

| Test | Result |
| --- | --- |
| Built with the patch, variable unset, against the original 0.42.0 | same answer in 27 of 27 prompts |
| Stop after layer 2 in every pass, continue | 13 stops; the state is the reference one, layer 3 had not run; same answer |
| **Full 40-layer model:** stop once at layer 20, continue | same answer in 300 of 300 texts, two tokens each |
| Step layer by layer into the next word | every layer in order; same answer |
| Edit while stopped, against the same edit made by the engine without stopping | 12 of 12 bit-identical |
| Edit, look, undo, continue | state back byte by byte; same answer |
| Wrong command, or a command for an old stop | refused or ignored; the state does not change |
| No command | released itself after its 2 s wait; same answer |
| Stop inside a prompt of 301 tokens | same answer |
| All breakpoint tests | 13 of 13 |
| State tap: capture and edit without stopping | 80 of 80 |
| Speed with the tap idle, against the original | 224.7 and 224.2 tok/s |

Not tested yet:

- **The other checks on the full 40-layer model.** Only stopping once and going on, in the table above, was compared there.
- **`events.log` and `alive` on Qwen4.** They were added after the runs above. That build compiles; tests B9 to B11, which cover the event
  history, the renewed wait and a client that dies while the engine is held, have only passed against `fake_engine.py`.
- **The scripts in this folder against the real engine.** The results above come from the scripts they were made from.
- **The current Debugger tab against the real engine.** It passed its tests against simulated engines. An earlier version of the tab passed
  26 of 26 checks on the cut-down model.

## Limits

- Only Qwen4-35B-A3B on ROCm, with its weights resident on the GPU.
- No MTP: with it on, the tap reports an error in `status` and does nothing.
- One conversation at a time. With several engines sharing the GPU, a few of the bit-identical checks failed; we have not proven why.
- Send `cache_prompt: false`. An edited state would otherwise stay in the prompt cache and reach later answers.
- Passes with breakpoints run without a recorded graph, so they are slower.
- The state is all four streams after the layer's last update, 4 x 2048 numbers. The difference between two layers includes what the streams
  carry along, not only what the layer wrote.
- The control directory is read by the server's user. Do not let others write to it.
