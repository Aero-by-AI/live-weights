"""Reader of attention.bin, the attention capture of the gufo state tap
(engine/attention_file.hpp), and the measures that come straight out of it.

What the file holds, per attention layer of one pass:
  x       the mixed rows the layer's projections take
  q       the queries, already normalized and rotated (what the attention
          kernels read)
  iq      index queries, normalized and rotated      (sparse pass only)
  mask    blocks the engine selected, one bit each   (sparse pass only)
  keys    ready keys of positions 0..position        (level 2)
  ring    raw index keys, in ring order              (level 2)
  blocks  pooled block keys                          (level 2)

With q and keys the dense attention weights need no model weight at all.
The index side needs the two index norms, and, on a dense pass, the index
query projection too (the engine does not run it there).
"""
from dataclasses import dataclass, field
import struct

import numpy as np

import indexer_lens as lens

F32 = np.float32

MAGIC = b"GUFOATT\x00"
FILE_FORMAT = "<8sIIQQQqIIIIiIIIIIIIIIffIIIIfIffffII"
FILE_FIELDS = (
    "magic version header_bytes seq pass_ session position phase run row rows "
    "token level layers layer_header_bytes hidden index_heads index_dim ratio "
    "top_k rotary_dim theta eps sparse ring_capacity blocks max_context "
    "yarn_factor yarn_enabled yarn_low yarn_high yarn_inv_factor yarn_mscale "
    "flags reserved"
).split()
LAYER_FORMAT = "<12I"
LAYER_FIELDS = (
    "layer flags heads kv_heads head_dim first_row n_rows mask_words "
    "mask_words_full key_rows ring_rows block_rows"
).split()
assert struct.calcsize(FILE_FORMAT) == 160 and len(FILE_FIELDS) == 35
assert struct.calcsize(LAYER_FORMAT) == 48 and len(LAYER_FIELDS) == 12

ROWS, INDEX_QUERY, KEYS, MASK_CUT, GRAPH = 1, 2, 4, 8, 16
KEYS_LEFT_OUT = 1
RUNS = ("eager", "recorded", "replay", "reference")


@dataclass
class Layer:
    layer: int
    flags: int
    heads: int
    kv_heads: int
    head_dim: int
    first_row: int
    start: int                 # position of the pass's first row
    mask_words_full: int = 0
    x: np.ndarray = None       # [rows, hidden] float32
    q: np.ndarray = None       # [rows, heads, head_dim] float32
    iq: np.ndarray = None      # [rows, index_heads, index_dim] float32
    mask: np.ndarray = None    # [rows, mask_words] uint32
    keys: np.ndarray = None    # [positions, kv_heads, head_dim] float16
    ring: np.ndarray = None    # [ring rows, index_dim] float32, ring order
    blocks: np.ndarray = None  # [blocks, index_dim] float16

    @property
    def n_rows(self):
        return 0 if self.q is None else self.q.shape[0]

    def position(self, r):
        """Position of captured row r."""
        return self.start + self.first_row + r

    def weights(self, r, visible=None):
        """Attention weights of every head of captured row r over `visible`
        (default: every position up to its own, the dense reading). Same
        arithmetic as indexer_lens.attention_weights after its preparation.
        Returns [heads, len(visible)]."""
        pos = self.position(r)
        if self.keys is None or self.keys.shape[0] <= pos:
            raise ValueError("the capture has no keys up to this row (level 2 "
                             "keeps them up to the tapped position)")
        if visible is None:
            visible = np.arange(pos + 1)
        k = self.keys.astype(F32)
        q = self.q[r]
        group = self.heads // self.kv_heads
        scale = F32(1.0) / np.sqrt(F32(self.head_dim))
        out = np.zeros((self.heads, len(visible)), F32)
        for h in range(self.heads):
            dots = k[visible, h // group].astype(np.float64) @ q[h].astype(np.float64)
            scores = dots.astype(F32) * scale
            e = np.exp(scores - scores.max())
            out[h] = (e / e.astype(np.float64).sum()).astype(F32)
        return out

    def selected_blocks(self, r):
        """Blocks the engine selected for captured row r (sparse pass)."""
        if self.mask is None:
            raise ValueError("dense pass: the engine selected nothing")
        bits = np.unpackbits(self.mask[r].view(np.uint8), bitorder="little")
        return np.flatnonzero(bits)

    def raw_index_keys(self, capture):
        """(first position, raw index keys [positions, index_dim]) the ring
        still holds, in position order."""
        if self.ring is None or self.ring.shape[0] == 0:
            raise ValueError("the capture has no raw index keys (level 2)")
        end = capture.start + capture.rows
        capacity = capture.ring_capacity
        first = max(0, end - capacity)
        positions = np.arange(first, end)
        return first, self.ring[positions & (capacity - 1)]


@dataclass
class Capture:
    seq: int
    pass_: int
    session: int
    position: int
    phase: str
    run: str
    row: int
    rows: int
    token: int
    level: int
    hidden: int
    index_heads: int
    index_dim: int
    ratio: int
    top_k: int
    rotary_dim: int
    theta: float
    eps: float
    sparse: bool
    ring_capacity: int
    blocks: int
    max_context: int
    yarn_factor: float
    yarn: lens.Yarn = None
    keys_left_out: bool = False
    layers: list = field(default_factory=list)

    @property
    def start(self):
        return self.position - self.row

    def geometry(self):
        return lens.Geometry(ratio=self.ratio, top_k=self.top_k,
                             rotary_dim=self.rotary_dim, theta=self.theta,
                             eps=self.eps, yarn=self.yarn)

    def layer(self, index):
        for item in self.layers:
            if item.layer == index:
                return item
        raise KeyError(f"layer {index} is not in the capture")


def load(path):
    data = memoryview(open(path, "rb").read())
    size = struct.calcsize(FILE_FORMAT)
    h = dict(zip(FILE_FIELDS, struct.unpack_from(FILE_FORMAT, data, 0)))
    if h["magic"] != MAGIC or h["version"] != 1:
        raise ValueError("not an attention capture of version 1")
    if h["header_bytes"] != size or h["layer_header_bytes"] != struct.calcsize(LAYER_FORMAT):
        raise ValueError("header sizes differ from this reader's")
    yarn = None
    if h["yarn_enabled"]:
        yarn = lens.Yarn(h["yarn_low"], h["yarn_high"], h["yarn_inv_factor"],
                         h["yarn_mscale"])
    capture = Capture(
        seq=h["seq"], pass_=h["pass_"], session=h["session"],
        position=h["position"], phase=("prompt", "generation")[h["phase"]],
        run=RUNS[h["run"]], row=h["row"], rows=h["rows"], token=h["token"],
        level=h["level"], hidden=h["hidden"], index_heads=h["index_heads"],
        index_dim=h["index_dim"], ratio=h["ratio"], top_k=h["top_k"],
        rotary_dim=h["rotary_dim"], theta=h["theta"], eps=h["eps"],
        sparse=bool(h["sparse"]), ring_capacity=h["ring_capacity"],
        blocks=h["blocks"], max_context=h["max_context"],
        yarn_factor=h["yarn_factor"], yarn=yarn,
        keys_left_out=bool(h["flags"] & KEYS_LEFT_OUT))
    at = size

    def take(dtype, *shape):
        nonlocal at
        count = int(np.prod(shape))
        nbytes = count * np.dtype(dtype).itemsize
        if at + nbytes > len(data):
            raise ValueError("the capture ends before its layers do")
        out = np.frombuffer(data, dtype, count, at).reshape(shape)
        at += nbytes
        return out

    for _ in range(h["layers"]):
        if at + struct.calcsize(LAYER_FORMAT) > len(data):
            raise ValueError("the capture ends before its layers do")
        m = dict(zip(LAYER_FIELDS, struct.unpack_from(LAYER_FORMAT, data, at)))
        at += struct.calcsize(LAYER_FORMAT)
        item = Layer(layer=m["layer"], flags=m["flags"], heads=m["heads"],
                     kv_heads=m["kv_heads"], head_dim=m["head_dim"],
                     first_row=m["first_row"], start=capture.start,
                     mask_words_full=m["mask_words_full"])
        n = m["n_rows"] if m["flags"] & ROWS else 0
        item.x = take("<f4", n, capture.hidden)
        item.q = take("<f4", n, m["heads"], m["head_dim"])
        if m["flags"] & INDEX_QUERY:
            item.iq = take("<f4", n, capture.index_heads, capture.index_dim)
            item.mask = take("<u4", n, m["mask_words"])
        if m["flags"] & KEYS:
            item.keys = take("<f2", m["key_rows"], m["kv_heads"], m["head_dim"])
            item.ring = take("<f4", m["ring_rows"], capture.index_dim)
            item.blocks = take("<f2", m["block_rows"], capture.index_dim)
        capture.layers.append(item)
    if at != len(data):
        raise ValueError("the capture has bytes after its last layer")
    return capture


def mass(capture, layer, r, order=None, k=None):
    """indexer_lens.mass_report of captured row r: the dense attention mass
    over the blocks `order` ranks first. `order` defaults to recency, so the
    report's `indexer` and `recent` agree; pass an index ranking to judge it."""
    item = capture.layer(layer)
    n = item.position(r) + 1
    if order is None:
        order = np.arange(n // capture.ratio)[::-1]
    return lens.mass_report(item.weights(r), order, n, capture.ratio, k)


def selection_check(capture, layer, r):
    """Sparse pass: ranks the captured pooled keys with the captured index
    query, as the lens does, and compares with the blocks the engine marked.
    Returns the lens's and the engine's blocks and whether they agree."""
    item = capture.layer(layer)
    if item.iq is None or item.blocks is None:
        raise ValueError("needs a sparse pass captured at level 2")
    n = item.position(r) + 1
    complete = n // capture.ratio
    keys = item.blocks[:complete].astype(F32)
    _, total = lens.block_scores(item.iq[r], keys)
    budget = capture.top_k // capture.ratio
    mine = np.sort(lens.ranking(total)[:budget])
    engine = item.selected_blocks(r)
    engine = engine[engine < complete]
    return {"lens": mine, "engine": engine,
            "equal": mine.shape == engine.shape and bool((mine == engine).all()),
            "score": total}


def describe(path):
    c = load(path)
    lines = [f"seq {c.seq} pass {c.pass_} position {c.position} ({c.phase}, "
             f"{c.run}) row {c.row} of {c.rows} token {c.token} level {c.level}"
             f"{' sparse' if c.sparse else ' dense'}"
             f"{' KEYS LEFT OUT' if c.keys_left_out else ''}"]
    for item in c.layers:
        parts = [f"layer {item.layer}: rows {item.n_rows} from row {item.first_row}",
                 f"q {item.heads}x{item.head_dim}"]
        if item.iq is not None:
            parts.append(f"index query and mask ({item.mask.shape[1]} of "
                         f"{item.mask_words_full} words)")
        if item.keys is not None:
            parts.append(f"keys {item.keys.shape[0]}, ring {item.ring.shape[0]}, "
                         f"blocks {item.blocks.shape[0]}")
        if item.flags & GRAPH:
            parts.append("graph kernel")
        lines.append("  " + "; ".join(parts))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    print(describe(sys.argv[1]))
