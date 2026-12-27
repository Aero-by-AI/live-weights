"""State of every layer of Qwen4 at the last position of a text, taken from the test engine that has the tap. Read only: the
control is `op capture`, no weight is touched and the main engine is not used.

Same code as layer_translator/collect.py of 27/12, without its command line: the panel starts the engine (attention_scan) and
says which blocks already exist. One block of BLOCK texts at a time, whole on the disk before the next starts.
"""
import os
import time

import numpy as np

BLOCK, REST, LONG = 50, 0.25, 20      # the pace of the first collection: 0.25 s after a text, 20 s after 50 of them


def one(e, prompt):
    """(states [layers, hc_dim], the word the engine said)"""
    g = e.control(op="capture", pos=-1, phase="prompt")
    before = e.status()
    a = e.ask(prompt, 1)
    e.executed(g, before)
    state = e.state(prompt, g)[1]
    if not np.isfinite(state).all() or not np.abs(state[-1]).max():
        raise RuntimeError("the capture is not whole")
    return state, (a["tokens"] or [None])[0]


def store(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())                                # the machine may go down at any time
    tmp.replace(path)


def half(x):
    """float16 keeps the engine's bfloat16 rows exactly, unless they are out of its range."""
    with np.errstate(over="ignore"):
        y = x.astype(np.float16)
    return y if np.isfinite(y).all() else x.astype(np.float32)


def run(e, texts, out, minutes, stop=lambda: "", rest=LONG, clock=time.time, say=print, have=(), wait=time.sleep):
    """Collects the blocks that are not in `have`. Returns why it ended."""
    out.mkdir(parents=True, exist_ok=True)
    t0, blocks = clock(), range(0, len(texts), BLOCK)
    for n, first in enumerate(blocks):
        path = out / ("block_%03d.npz" % n)
        if n in have or path.exists():
            continue
        why = stop() or ("the time is over" if clock() - t0 > minutes * 60 else "")
        if why:
            return why
        say(n)
        items, rows, words = texts[first:first + BLOCK], [], []
        for x in items:
            s, w = one(e, e.frame(x["prompt"]) if x["chat"] else x["prompt"])
            rows.append(s)
            words.append(w or "")
        s = np.stack(rows)
        store(path, index=np.arange(first, first + len(items)), states=half(s[:, :-1]), final=s[:, -1].astype(np.float32), words=np.array(words))
        wait(rest)
    return "all done"
