# Layer breakpoint protocol

How the engine and its client (the panel, or your own script) talk. Everything goes through files in one directory, set with
`GUFO_TAP_DIR=/dir` when the engine starts. Write each file under a temporary name, then rename it.

Conditions: no MTP, one conversation at a time, and requests with `cache_prompt: false`. While breakpoints are armed every request on the
engine stops, so the caller must be its only client.

## Written by the client

- `control`: `key value` lines, read at the start of each pass.
  - `seq N`: must change for the request to apply; keep it growing.
  - `op off`: only breakpoints, no other intervention.
  - `stop all` or `stop 3,20`: the layers to stop after. Without this line nothing stops. It does not release a pass that is already held.
  - `wait N`: seconds without a command before the engine releases itself, 1 to 3600. Default 300.
  - `pos N` (optional): only at this token position. `phase prompt` or `phase generation` (optional): only in that phase.
- `command`: `id N`, the id of the last stop event, and `do` with one of:
  - `continue`: run to the next breakpoint.
  - `step`: run to the next layer. After the last layer it goes into the next token.
  - `detach`: run on without stopping.
  - `edit`: change the state and stay held. Takes `op replace`, `add` or `scale`; `alpha X` for add and scale; `streams M`, a bit mask
    (all streams if missing); and, for replace and add, `inject.bin`: float32, one whole state. There is no undo: keep the original state
    and send it back with `replace`.
- `alive`: an empty file. Touching it while the engine is held starts `wait` again. It is not an event and not an edit. The panel touches it
  every few seconds while its screen is open and uses a `wait` of 60.

## Written by the engine

- `event`, the last one: `id kind reason error seq layer position phase token pass session wait time_ms`, one `key value` per line.
  `time_ms` is the engine's clock, Unix milliseconds. `pass` is the same number in a stop and in its release.

  | kind | meaning | reason |
  | --- | --- | --- |
  | `stop` | held | `breakpoint`, `step`, `edited`, `refused` |
  | `run` | released | `continue`, `step`, `detach` |
  | `timeout` | no command within `wait`, released by itself | `no command` |
- `events.log`: every event since the engine started, one line each, the same fields separated by tabs. Ids have no gaps. A line is written
  before `event` changes, and it stays there if the panel goes down.
- `stop.bin`: a 104-byte header (`<8sIIQQQqIIIIiIIIIiIIfI`), then layers x hc_dim float32: the state after each layer. Layers not reached
  yet are zeros. `record()` in `breakpoint_test.py` reads it.
- `status`: `enabled`, `layers`, `streams`, `hc_dim`, `error`, `held`, `stops`, `held_edits`, and `alive 1` when the engine understands the
  `alive` file.

## Rules

- Every event has a new `id`. A command with an old `id` is ignored. An `edit` is answered by another `stop` with a new `id`.
- The held pass is the same one that goes on. It is not run again.
- If the panel goes down, the engine releases itself after `wait` seconds (`timeout`). If the client that made the request went down with it,
  that answer is cancelled, not finished, and the engine takes new requests.
- No event is written when a token comes out.

## The state tap

The same directory also captures or edits the state without stopping: `op capture`, `replace`, `add` or `scale` in `control`, with `layer`,
`pos`, `phase`, `streams`, `alpha`, `capture 1` and `log 1`. Results go to `capture.bin` and `capture.log`. The comment at the top of
`state_tap.hpp`, in the patch, describes them. `breakpoint_test.py` uses this as its reference.
