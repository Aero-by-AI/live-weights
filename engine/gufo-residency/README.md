# Layer placement and expert trace for Gufo

A patch for [Gufo](https://github.com/gufo-org/gufo) 0.37.0 (commit `684b716`)
and two scripts, for Qwen3.8-Flash-Next on AMD ROCm. While the server runs,
you can:

- move the weights of the last layers from VRAM to system memory and back;
- record which experts each layer picks for each token, then see how much of
  the model a workload really uses.

Both are controlled through small text files in one directory. Without
`GUFO_RESIDENCY_DIR` the server behaves as before.

The **Partial load** tab of the panel uses the same files: see its
[guide](../../docs/partial-load.md). The rest of the project has moved on to
Qwen4-35B-A3B with Gufo 0.42; this patch has not been ported there.

| File | What it is |
| --- | --- |
| `gufo-residency-trace.patch` | The engine changes |
| `expert_load.py`, `prompts.json` | A labelled workload to trace |
| `expert_usage.py` | The analysis, as a command and a Python module |

## Build

```sh
git clone https://github.com/gufo-org/gufo && cd gufo
git checkout 684b716
git apply /path/to/gufo-residency-trace.patch
cmake --preset release
cmake --build --preset release --parallel 4
```

Gufo's `docs/install.md` lists the dependencies.

## Start the server

Create the control directory, writable by the user the server runs as:

```sh
mkdir -p control
GUFO_RESIDENCY_DIR=$PWD/control GUFO_RESIDENCY_MOVABLE=6 \
  GUFO serve llm --model MODEL.gguf
```

`GUFO` is the binary you built. In a container, run that binary in place of
the image's own:

```sh
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --device /dev/kfd --device /dev/dri --ulimit memlock=-1 \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models:ro" -v "$PWD/control:/control" \
  -v "/path/to/built/gufo:/patched-gufo:ro" --entrypoint /patched-gufo \
  -e GUFO_RESIDENCY_DIR=/control -e GUFO_RESIDENCY_MOVABLE=6 \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:0.37.0 \
  serve --host 0.0.0.0 --port 8080 llm --model /models/MODEL.gguf
```

The binary must be built against the libraries in the image; one built with
your distribution's ROCm may not start there.

| Variable | Meaning |
| --- | --- |
| `GUFO_RESIDENCY_DIR` | The control directory. Unset: everything here is off. |
| `GUFO_RESIDENCY_MOVABLE` | How many of the last layers can move. Default 8. Use 0 if you only want the trace. |
| `GUFO_TRACE_MAX_BYTES` | The trace stops at this size. Default 2147483648 (2 GiB). |
| `GUFO_FLASH_NEXT_REDUCED` | For testing the engine: accepts a cut-down model with fewer layers (a multiple of 4) and 16 to 512 experts. |

## Move layers

```sh
echo 45 > control/layers   # the first 45 layers in VRAM, the others in RAM
echo 48 > control/layers   # all of them back in VRAM
cat control/status
```

The change starts within about 0.1 s, one layer at a time, also in the middle
of an answer. If `layers` exists when the server starts, it applies then.

`status` has one `key value` pair per line:

| Key | Meaning |
| --- | --- |
| `target` | Layers in VRAM you asked for |
| `applied` | Layers in VRAM now |
| `min`, `max` | The range `layers` accepts |
| `error` | Why a request could not be met; empty if all is well |
| `trace` | `on` or `off` |
| `trace_records`, `trace_bytes` | Size of the current or last trace |
| `layer I vram B ram B` | Where each movable layer's bytes are |

If memory is short, the move stops at the last layer that fits, `error` says
so, and the server tries again every 2 s. It keeps 3 GiB of system memory free.

## Record a trace

```sh
echo 1 > control/trace     # start control/trace.bin, replacing the last one
echo 0 > control/trace     # stop and close it
```

- A `1` already there when the server starts begins a trace at once.
- After a trace stops by itself, at the size limit or on a write error, write
  `1` again to start another.
- `trace.bin` is in the `GUFOXTRC` version 2 format of Gufo's
  `tools/expert_stream`. `trace.bin.passes` marks where requests begin, prompt
  and generated tokens, and draft tokens that were rejected.
- A trace takes about 2.4 KB per token on the full model. It holds expert
  numbers, not text.
- The MTP block's own experts are not recorded.

## Run a workload

```sh
python3 expert_load.py --url http://127.0.0.1:8080 --control control \
  --root /path/to/gufo
```

It starts the trace, sends the prompts of `prompts.json` one by one, stops the
trace and writes `control/labels.json`. Nothing else should use the server
meanwhile. `--root` is where the files named in the prompts are; the example
prompts use Gufo's own `docs`. To measure your own use, write your own prompts
file: `python3 expert_load.py --help` describes it.

You can also record normal use and skip this script. The analysis then goes
request by request instead of by label.

## Read the results

Needs Python 3.9 and numpy.

```sh
python3 expert_usage.py control/trace.bin --gguf MODEL.gguf --disk
```

`--disk` times random reads of one expert from the model file, bypassing the
page cache; `--read-ms X` takes your own figure instead. `--cache 32,64,128`
picks the sizes to simulate and `--json` prints everything as JSON.

The report separates two kinds of numbers:

- **Measured**: the share of routes that go to the most used experts, distinct
  experts per layer, and how much labels or requests have in common. *Chosen
  beforehand* ranks experts on the first half of the requests and scores them
  on the second. It is the fair figure for a fixed choice of experts.
- **Estimated**: a simulation that keeps N experts per layer in memory and
  reads the others from disk. `lru` drops the least recently used expert.
  `store` follows the replacement rule of Gufo's expert store, simplified to a
  fixed number of slots per layer. Read times assume one read at a time.

From Python:

```python
from expert_usage import analyze, expert_bytes_from_gguf, measure_disk

size = expert_bytes_from_gguf("MODEL.gguf")
result = analyze("control/trace.bin", cache_sizes=(64, 128),
                 expert_bytes=size,
                 read_ms_per_expert=measure_disk("MODEL.gguf", size))
```

`result["measured"]` and `result["estimated"]` list which keys are which.

## Limits

- Only Qwen3.8-Flash-Next with its weights resident on the GPU.
- Moving layers makes sense when part of the memory is set aside as VRAM in
  the BIOS. With a small VRAM setting, both sides are the same memory.
- The kernel driver charges movable layers to its system-memory limit even
  while they are in VRAM. That limit, not VRAM, caps
  `GUFO_RESIDENCY_MOVABLE`; if it is too high, the server fails to start.
- How many layers can leave VRAM depends on free system memory: each takes
  1.6 to 2.0 GiB with the `UD-Q4_K_XL` file.
- Placement and trace files are read by the server's user. Do not let others
  write to the control directory.

## What we measured

One machine only: an AMD APU with 96 GB set aside as VRAM and about 30 GB left
to the system, `Qwen3.8-Flash-Next-UD-Q4_K_XL`, one session, temperature 0. The
answers were identical in every row, the unpatched 0.37.0 included; without MTP
we compared their log-probabilities too.

| Layers in VRAM | VRAM used (MiB) | Generation (tok/s) | With MTP (tok/s) | Prompt (tok/s) |
| --- | --- | --- | --- | --- |
| 48 (unpatched) | 90,576 | 54.4 | 55.5 | 1,764 |
| 48 | 88,748 | 54.1 | 54.5 | 1,785 |
| 47 | 86,927 | 52.9 | 54.4 | 1,763 |
| 45 | 83,523 | 51.2 | 54.5 | 1,757 |
| 42 | 78,796 | 49.0 | 54.7 | 1,739 |
| 48 again | 88,749 | 52.5 | 54.8 | 1,757 |

The unpatched server ran with other cache settings, so compare its VRAM with
care. Taking six layers out in steps took 0.3 to 1.9 s per step; bringing them
back took 4.4 s. An answer during which they went out and back ran at
25.5 tok/s instead of 37.2, with the same text.

These numbers are from the version before the trace could be switched at run
time. The cost of the trace has only been measured on a cut-down model with 4
layers and 32 experts: 140.4 tok/s without it, 138.4 with it, same answers. On
the full model it has recorded seven requests, two of them at once. That is too
few to say how concentrated its routing is.
