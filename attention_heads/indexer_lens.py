"""Indexer lens: where a Qwen4 attention layer will look, before it looks.

NumPy port of the sparse-attention indexer and of the dense attention of one
layer, from gufo v0.42.0 (ReferenceModel::Attention, qwen4exp). No engine, no
GPU. The inputs start AFTER the projections: the raw index query (heads x dim),
the raw index key of every position, and for the dense attention the raw q|gate
of the query and the raw K of every position.

What this file does not prove: that a captured state is the one the engine
consumed, and that the indexer ranks attention mass well below its budget.
Those need a capture from the engine.
"""
from dataclasses import dataclass

import numpy as np

F32 = np.float32


@dataclass(frozen=True)
class Yarn:
    low: float
    high: float
    inv_factor: float
    mscale: float


@dataclass(frozen=True)
class Geometry:
    """Qwen4 ships heads 4, dim 128, ratio 4, top_k 2048."""
    ratio: int = 4
    top_k: int = 2048
    rotary_dim: int = 64
    theta: float = 10000.0
    eps: float = 1e-6
    yarn: Yarn | None = None

    @property
    def budget(self):
        return self.top_k // self.ratio


def half(x):
    """What the engine stores in decode mode: IEEE binary16 and back."""
    return np.asarray(x, F32).astype(np.float16).astype(F32)


def rms_norm(x, weight, eps):
    """cpu::RmsNorm on the last axis: x * 1/sqrt(mean(x^2) + eps) * weight."""
    x = np.asarray(x, F32)
    mean = (x.astype(np.float64) ** 2).sum(-1, keepdims=True) / x.shape[-1]
    scale = F32(1.0) / np.sqrt(mean.astype(F32) + F32(eps))
    out = x * scale
    return out if weight is None else out * np.asarray(weight, F32)


def rope(x, pos, geo):
    """cpu::Rope: pair i rotates x[i] with x[i + rotary_dim/2] by pos * freq_i."""
    x = np.array(x, F32, copy=True)
    pairs = geo.rotary_dim // 2
    i = np.arange(pairs, dtype=F32)
    # powf, cosf and sinf of the C library round the exact value to float32;
    # going through float64 reproduces that (NumPy's float32 routines can be
    # 1 ulp off, enough to flip a binary16 rounding of a stored key).
    exponent = (F32(-2.0) * i / F32(geo.rotary_dim)).astype(F32)
    freq = np.power(np.float64(F32(geo.theta)), exponent.astype(np.float64)).astype(F32)
    scale = F32(1.0)
    if geo.yarn is not None:
        width = F32(geo.yarn.high) - F32(geo.yarn.low)
        span = width if width > F32(0.001) else F32(0.001)
        ramp = np.clip((i - F32(geo.yarn.low)) / span, F32(0.0), F32(1.0))
        freq = (freq * (F32(1.0) - ramp * (F32(1.0) - F32(geo.yarn.inv_factor)))).astype(F32)
        scale = F32(geo.yarn.mscale)
    angle = (F32(pos) * freq).astype(F32)
    c = np.cos(angle.astype(np.float64)).astype(F32) * scale
    s = np.sin(angle.astype(np.float64)).astype(F32) * scale
    a, b = x[..., :pairs].copy(), x[..., pairs:2 * pairs].copy()
    x[..., :pairs] = a * c - b * s
    x[..., pairs:2 * pairs] = a * s + b * c
    return x


def block_keys(raw_keys, k_norm, geo, decode=True):
    """Index key of every COMPLETE block: mean of `ratio` raw keys, RmsNorm,
    RoPE at the block's first position, then binary16 when `decode`."""
    raw_keys = np.asarray(raw_keys, F32)
    blocks = raw_keys.shape[0] // geo.ratio
    out = np.zeros((blocks, raw_keys.shape[1]), F32)
    for b in range(blocks):
        pooled = np.zeros(raw_keys.shape[1], F32)
        for t in range(geo.ratio):  # same order as the engine's float sum
            pooled = pooled + raw_keys[b * geo.ratio + t] / F32(geo.ratio)
        pooled = rope(rms_norm(pooled, k_norm, geo.eps), b * geo.ratio, geo)
        out[b] = half(pooled) if decode else pooled
    return out


def index_query(raw_query, q_norm, pos, geo):
    """Index query: RmsNorm per head, then RoPE at the query's position."""
    return rope(rms_norm(raw_query, q_norm, geo.eps), pos, geo)


def block_scores(query, keys):
    """score[b] = sum over heads of max(0, q_h . k_b). The max comes before
    the sum: a negative head does not cancel a positive one.
    Returns (per_head [blocks, heads], total [blocks])."""
    dots = keys.astype(np.float64) @ query.astype(np.float64).T
    per_head = np.maximum(F32(0.0), dots.astype(F32))
    total = np.zeros(keys.shape[0], F32)
    for h in range(query.shape[0]):
        total = total + per_head[:, h]
    return per_head, total


def ranking(total):
    """Blocks from best to worst. Ties keep the lower index (stable_sort)."""
    return np.argsort(-np.asarray(total, F32), kind="stable")


def visible_positions(total, n_positions, geo):
    """Positions the engine attends to. Everything while the complete blocks
    fit the budget; otherwise the `budget` best blocks plus the incomplete
    tail. The first contest is at 2052 positions (513 blocks for 512 slots)."""
    complete = n_positions // geo.ratio
    if complete <= geo.budget:
        return np.arange(n_positions, dtype=np.int64)
    keep = np.sort(ranking(total)[:geo.budget])
    inside = (keep[:, None] * geo.ratio + np.arange(geo.ratio)[None, :]).ravel()
    tail = np.arange(complete * geo.ratio, n_positions)
    return np.concatenate([inside, tail]).astype(np.int64)


def read(raw_query, raw_keys, pos, q_norm, k_norm, geo, decode=True):
    """One query at position `pos` against the keys of positions 0..pos."""
    raw_keys = np.asarray(raw_keys, F32)[:pos + 1]
    keys = block_keys(raw_keys, k_norm, geo, decode)
    query = index_query(raw_query, q_norm, pos, geo)
    per_head, total = block_scores(query, keys)
    n = pos + 1
    visible = visible_positions(total, n, geo)
    return {
        "positions": n,
        "blocks": keys.shape[0],
        "tail": n - keys.shape[0] * geo.ratio,
        "per_head": per_head,
        "score": total,
        "ranking": ranking(total),
        "visible": visible,
        "selection_ran": keys.shape[0] > geo.budget,
    }


# ---- dense attention of the same layer (the thing the ranking is judged by)

def attention_weights(raw_qg, raw_k, pos, q_norm, k_norm, geo, kv_heads, decode=True,
                      visible=None):
    """Weights of every head of one query over `visible` (default: all of
    0..pos, the dense counterfactual). raw_qg is [heads, 2*head_dim], q then
    gate; raw_k is [positions, kv_heads, head_dim] before norm.
    Returns [heads, len(visible)]."""
    raw_qg = np.asarray(raw_qg, F32)
    heads, hd = raw_qg.shape[0], raw_qg.shape[1] // 2
    q = rope(rms_norm(raw_qg[:, :hd], q_norm, geo.eps), pos, geo)
    raw_k = np.asarray(raw_k, F32)[:pos + 1]
    k = np.empty_like(raw_k)
    normed = rms_norm(raw_k, k_norm, geo.eps)
    for p in range(raw_k.shape[0]):
        k[p] = rope(normed[p], p, geo)
    if decode:
        k = half(k)
    if visible is None:
        visible = np.arange(pos + 1)
    group = heads // kv_heads
    scale = F32(1.0) / np.sqrt(F32(hd))
    out = np.zeros((heads, len(visible)), F32)
    for h in range(heads):
        dots = k[visible, h // group].astype(np.float64) @ q[h].astype(np.float64)
        scores = dots.astype(F32) * scale
        e = np.exp(scores - scores.max())
        out[h] = (e / e.astype(np.float64).sum()).astype(F32)
    return out


# ---- the measure: how much dense attention mass the ranking captures

def mass_report(weights, order, n_positions, ratio, k=None):
    """weights: dense [heads, n_positions]. order: ranking of the complete
    blocks. k defaults to floor(blocks / 8) and needs at least 8 blocks.
    Per head and mean: mass on the k best-ranked blocks, on the k most recent
    blocks, the exact expectation of k blocks drawn at random, and the tail."""
    weights = np.asarray(weights, np.float64)
    blocks = n_positions // ratio
    if k is None:
        if blocks < 8:
            raise ValueError("needs at least 8 complete blocks")
        k = blocks // 8
    if not 0 < k <= blocks:
        raise ValueError("k must be between 1 and the number of complete blocks")
    per_block = weights[:, :blocks * ratio].reshape(weights.shape[0], blocks, ratio).sum(-1)
    tail = weights[:, blocks * ratio:n_positions].sum(-1)
    picked = per_block[:, np.asarray(order)[:k]].sum(-1)
    recent = per_block[:, blocks - k:].sum(-1)
    chance = (k / blocks) * (1.0 - tail)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(weights > 0, weights * np.log(weights), 0.0).sum(-1)
    return {
        "k": int(k),
        "blocks": int(blocks),
        "indexer": picked, "recent": recent, "chance": chance, "tail": tail,
        "entropy": entropy,
        "mean": {"indexer": float(picked.mean()), "recent": float(recent.mean()),
                 "chance": float(chance.mean()), "tail": float(tail.mean())},
    }
