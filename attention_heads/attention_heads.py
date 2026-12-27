"""From which earlier tokens every attention head of Qwen4-35B-A3B read, for one
sentence. 10 attention layers x 16 query heads = 160 heads.

usage: python attention_heads.py       reads data/sentence.bin and .json, writes
                                       data/weights.json and attention-heads.html
                                       (page.html with the data inside)

The weights are RECOMPUTED here, not read out of the engine: the capture holds
the queries and the keys the engine used (after the norm and the rotation), and
weight = softmax(query . key / sqrt(256)) over the token itself and the ones
before it. Query head h reads key head h // 8. Below 2052 positions the engine
attends to everything, so nothing the head read is missing.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "indexer_lens"))
import attention_capture as ac

F32 = np.float32
LAYERS = list(range(3, 40, 4))
DIGITS = 5
SLOT = "/*DATA*/null"


def token_weights(item):
    """[token that reads, head, token that is read] of one captured layer.
    Same arithmetic as layer_arrays of l4_measure.py, kept per token."""
    n, hd = item.n_rows, item.head_dim
    if item.first_row or item.start or item.keys is None or item.keys.shape[0] < n:
        raise ValueError("needs every row of one pass, from the first token, with its keys")
    keys = item.keys[:n].astype(np.float64)
    group = item.heads // item.kv_heads
    out = np.empty((n, item.heads, n))
    future = np.triu(np.ones((n, n), bool), 1)
    for g in range(item.kv_heads):
        q = item.q[:, g * group:(g + 1) * group].reshape(-1, hd).astype(np.float64)
        s = ((q @ keys[:, g].T).astype(F32) * (F32(1.0) / np.sqrt(F32(hd)))).reshape(n, group, n)
        s[np.broadcast_to(future[:, None, :], s.shape)] = -np.inf
        e = np.exp(s - s.max(-1, keepdims=True)).astype(np.float64)
        out[:, g * group:(g + 1) * group] = e / e.sum(-1, keepdims=True)
    return out


def block_mass(weights, ratio):
    """Weights summed over every complete block of `ratio` tokens."""
    n, heads, _ = weights.shape
    blocks = n // ratio
    return weights[:, :, :blocks * ratio].reshape(n, heads, blocks, ratio).sum(-1)


def every_layer(capture):
    if capture.sparse:
        raise ValueError("sparse pass: the heads did not read every token")
    return {item.layer: token_weights(item) for item in capture.layers}


def page_data(weights, meta):
    """What the page reads: weights[layer][head][token] = values of tokens 0..token."""
    n = len(meta["tokens"])
    rows = {layer: [[[round(float(x), DIGITS) for x in w[t, h, :t + 1]] for t in range(n)] for h in range(w.shape[1])]
            for layer, w in weights.items()}
    return {"text": meta["text"], "tokens": meta["tokens"], "layers": sorted(weights), "heads": len(next(iter(rows.values()))),
            "captured": meta["captured"], "model": meta["model"], "weights": rows}


def main():
    c = ac.load(HERE / "data" / "sentence.bin")
    meta = json.loads((HERE / "data" / "sentence.json").read_text(encoding="utf-8"))
    w = every_layer(c)
    assert sorted(w) == LAYERS and c.rows == len(meta["tokens"])
    text = json.dumps(page_data(w, meta), ensure_ascii=False, separators=(",", ":"))
    (HERE / "data" / "weights.json").write_text(text, encoding="utf-8")
    page = (HERE / "page.html").read_text(encoding="utf-8")
    assert page.count(SLOT) == 1
    (HERE / "attention-heads.html").write_text(page.replace(SLOT, text.replace("<", "\\u003c")), encoding="utf-8")
    print("%d layers x %d heads x %d tokens -> attention-heads.html (%d kB of data)" % (len(w), w[3].shape[1], c.rows, len(text) // 1000))


if __name__ == "__main__":
    main()
