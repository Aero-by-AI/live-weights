#!/usr/bin/env python3
"""How concentrated a mixture-of-experts model's routing is, from a trace.

Reads a GUFOXTRC version 2 trace and, when present, the `.passes` file beside
it (request boundaries, prompt/generated tokens, rejected drafts) and
`labels.json` in the same directory ({"request index": "label"}).

    python3 expert_usage.py TRACE [--gguf MODEL] [--cache 32,64,128,256]
                                  [--read-ms X | --disk] [--json]

As a module: `analyze`, `expert_bytes_from_gguf` and `measure_disk`. Needs
Python 3.9 and numpy.
"""
import argparse
import json
import mmap
import os
from pathlib import Path
import random
import re
import struct
import sys
import time

import numpy as np

TOP_SIZES = (8, 16, 32, 64, 128, 256)
# Generated tokens after a change of request that count as "after the change".
SWITCH_TOKENS = 32
# Requests listed one by one when there are no labels.
MAX_GROUPS = 24
_POLICY = "<dIdIdII"
_PREPARE = 1 + 6 * 8 + 2 * 4  # tag, six u64, layer and tokens


class Trace:
    """Passes of a trace; the file is mapped, not loaded."""

    def __init__(self, path):
        path = Path(path)
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_size < 13:
                raise ValueError(f"{path}: not an expert trace")
            d = self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if d[:8] != b"GUFOXTRC" or struct.unpack_from("<I", d, 8)[0] != 2 or d[12:13] != b"S":
            raise ValueError(f"{path}: not a GUFOXTRC version 2 trace")
        self.layers, self.experts, self.top_k, pieces = struct.unpack_from("<4I", d, 13)
        p = 13 + 16 + 6 * 8 + struct.calcsize(_POLICY)
        p += 4 + 8 * struct.unpack_from("<I", d, p)[0]
        self.layer_bytes = []
        for _ in range(self.layers):
            self.layer_bytes.append(sum(struct.unpack_from(f"<{pieces}Q", d, p + 12)))
            p += 12 + 8 * pieces
        p += 4 + 12 * struct.unpack_from("<I", d, p)[0] + self.layers * self.experts * 16
        # One entry per pass: offset, record size, rows.
        self.passes = []
        while p + _PREPARE <= len(d):
            if d[p:p + 1] != b"P":
                raise ValueError(f"{path}: record {d[p:p + 1]!r} at byte {p}; only plain prepares are supported")
            layer, rows = struct.unpack_from("<2I", d, p + 25)
            size = _PREPARE + rows * self.top_k * 5
            if p + size * self.layers > len(d):
                break  # still being written, or cut short
            last = p + size * (self.layers - 1)
            if layer != 0 or struct.unpack_from("<2I", d, last + 25) != (self.layers - 1, rows):
                raise ValueError(f"{path}: passes do not cover every layer in order (byte {p})")
            self.passes.append((p, size, rows))
            p += size * self.layers
        n = len(self.passes)
        self.kind = ["prompt" if rows > 16 else "decode" for _, _, rows in self.passes]
        self.kept = [rows for _, _, rows in self.passes]
        self.request = [0] * n
        self.requests = 1 if n else 0
        self.has_passes = Path(f"{path}.passes").exists()
        if self.has_passes:
            self._read_passes(Path(f"{path}.passes"))

    def _read_passes(self, path):
        current = {}
        count = 0
        for line in path.read_text().splitlines():
            f = line.split()
            if len(f) == 7 and f[0] == "p":
                i, session = int(f[1]), f[2]
                if i >= len(self.passes):
                    break
                if int(f[5]) != self.passes[i][2]:
                    raise ValueError(f"{path}: pass {i} does not match the trace")
                if f[6] == "1" or session not in current:
                    current[session] = count
                    count += 1
                self.kind[i], self.request[i] = f[3], current[session]
            elif len(f) == 3 and f[0] == "k" and int(f[1]) < len(self.passes):
                self.kept[int(f[1])] = int(f[2])
        self.requests = count

    def routes(self, i):
        """[layer, row, top_k] int32 expert ids of pass i; -1 is no route."""
        p, size, rows = self.passes[i]
        raw = np.frombuffer(self.data, np.uint8, size * self.layers, p).reshape(self.layers, size)
        ids = raw[:, _PREPARE:_PREPARE + rows * self.top_k * 4].copy()
        return ids.view("<i4").reshape(self.layers, rows, self.top_k)


class _Lru:
    """Per-layer least-recently-used caches of every size at once: a cache of
    N holds the N most recently used experts."""

    def __init__(self, layers, experts):
        self.last = np.full((layers, experts), -1, np.int64)
        self.clock = 0

    def misses(self, present, last_row, rows, sizes):
        order = np.argsort(-self.last, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(rank.shape[1])[None], axis=1)
        rank[self.last < 0] = 1 << 30
        used = rank[present]
        self.last[present] = self.clock + last_row[present]
        self.clock += rows
        return [int((used >= n).sum()) for n in sizes]


class _Store:
    """The expert store's rule (frequency classes, scan-resistant admission,
    default policy), with its slots split evenly between the layers."""

    def __init__(self, layers, experts, sizes):
        self.uses = np.zeros((layers, experts))
        self.protect = np.ones((layers, experts))
        self.used_at = np.zeros((layers, experts))
        self.clock = 0.0
        self.sizes = sizes
        self.resident = [np.zeros((layers, experts), bool) for _ in sizes]

    def misses(self, present, counts, last_row, rows):
        idle = self.clock - self.used_at
        uses = self.uses * np.exp2(-idle / 2048) + np.minimum(counts, 4)
        self.uses = np.where(present, uses, self.uses)
        self.protect = np.where(present, np.exp2(np.clip(np.floor(np.log2(np.maximum(uses, 1))), 0, 7)), self.protect)
        self.used_at[present] = self.clock
        admit = present if rows <= 16 else present & ((last_row >= rows - 16) | (counts >= max(4, rows // 32)))
        age = None
        out = []
        for n, held in zip(self.sizes, self.resident):
            missing = present & ~held
            out.append(int(missing.sum()))
            free = n - held.sum(axis=1, keepdims=True)
            fill = missing & (np.cumsum(missing, axis=1) <= free)
            wanted = missing & ~fill & admit
            layers = np.nonzero(wanted.any(axis=1))[0]
            if len(layers):
                if age is None:
                    age = (self.clock - self.used_at) / self.protect
                # Victims: the oldest residents this pass did not use.
                keys = np.where(held[layers] & ~present[layers], age[layers], -1.0)
                order = np.argsort(-keys, axis=1, kind="stable")
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.arange(rank.shape[1])[None], axis=1)
                want = np.cumsum(wanted[layers], axis=1)
                room = np.minimum(want[:, -1:], (keys >= 0).sum(axis=1, keepdims=True))
                held[layers] &= rank >= room
                fill[layers] |= wanted[layers] & (want <= room)
            held |= fill
        self.clock += min(rows, 16)
        return out


def _coverage(counts, ranking=None):
    """[layer][size] share of routes to each layer's most used experts."""
    order = np.argsort(-(counts if ranking is None else ranking), axis=1, kind="stable")
    cumulative = np.cumsum(np.take_along_axis(counts, order, axis=1), axis=1)
    sizes = [k for k in TOP_SIZES if k <= counts.shape[1]]
    return sizes, cumulative[:, [k - 1 for k in sizes]]


def _shares(counts, ranking=None):
    sizes, hits = _coverage(counts, ranking)
    total = counts.sum()
    return {str(k): round(float(h / total), 4) for k, h in zip(sizes, hits.sum(axis=0))} if total else {}


def _mean(total, count, digits=3):
    return round(float(total) / count, digits) if count else None


def _labels(path, trace):
    file = Path(path).with_name("labels.json")
    if not file.exists():
        return {}
    raw = json.loads(file.read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items() if int(k) < trace.requests}


def analyze(path, cache_sizes=(32, 64, 128, 256), expert_bytes=None, read_ms_per_expert=None):
    """Statistics of the trace at `path`, as JSON-serializable data.

    `expert_bytes` (one expert's gate, up and down) replaces the sizes the
    trace records. `read_ms_per_expert` adds read-time estimates."""
    trace = Trace(path)
    if not trace.passes:
        raise ValueError(f"{path}: no complete pass yet")
    n_layer, n_expert = trace.layers, trace.experts
    sizes = sorted({int(n) for n in cache_sizes if 0 < int(n) <= n_expert})
    labels = _labels(path, trace)

    # Groups: labels, or single requests while there are few of them.
    group_of = {}
    if labels:
        group_of = {r: labels.get(r, "unlabelled") for r in range(trace.requests)}
    elif trace.requests <= MAX_GROUPS:
        group_of = {r: f"request {r}" for r in range(trace.requests)}
    shape = (n_layer, n_expert)
    groups = {name: {"counts": np.zeros(shape, np.int64), "requests": set(), "tokens": 0} for name in group_of.values()}
    halves = np.zeros((2,) + shape, np.int64)
    generated_counts = np.zeros(shape, np.int64)
    tokens = {"prompt": 0, "generated": 0, "draft_rejected": 0}

    lru = _Lru(n_layer, n_expert)
    store = _Store(n_layer, n_expert, sizes)
    rules = ("lru", "store")
    where = ("within_request", "after_request_change", "after_label_change")
    spots = {w: 0 for w in where}
    generated_misses = {rule: {w: np.zeros(len(sizes)) for w in where} for rule in rules}
    prompt_misses = {rule: np.zeros(len(sizes)) for rule in rules}
    prompt_requests = set()
    seen = {}      # request -> generated tokens so far
    previous = {}  # request -> the request that ran before it
    latest = None
    offsets = np.arange(n_layer, dtype=np.int64)[:, None, None] * n_expert

    for i, (_, _, rows) in enumerate(trace.passes):
        ids, kept, request, prompt = trace.routes(i), trace.kept[i], trace.request[i], trace.kind[i] == "prompt"
        if request not in seen:
            seen[request], previous[request] = 0, latest
        latest = request
        flat = ids + offsets
        used = flat[:, :kept][ids[:, :kept] >= 0]
        counts = np.bincount(used, minlength=n_layer * n_expert).reshape(shape)
        halves[int(2 * request >= trace.requests)] += counts
        tokens["prompt" if prompt else "generated"] += kept
        tokens["draft_rejected"] += rows - kept
        if not prompt:
            generated_counts += counts
        if group_of:
            g = groups[group_of[request]]
            g["counts"] += counts
            g["tokens"] += kept
            g["requests"].add(request)

        # A cache has to serve every row the pass ran, rejected drafts too.
        valid = ids >= 0
        read = counts if kept == rows else np.bincount(flat[valid], minlength=n_layer * n_expert).reshape(shape)
        last_row = np.full(n_layer * n_expert, -1, np.int64)
        row_of = np.broadcast_to(np.arange(rows)[None, :, None], ids.shape)
        np.maximum.at(last_row, flat[valid], row_of[valid])
        last_row = last_row.reshape(shape)
        present = read > 0
        missed = {"lru": lru.misses(present, last_row, rows, sizes), "store": store.misses(present, read, last_row, rows)}
        if prompt:
            prompt_requests.add(request)
            for rule in rules:
                prompt_misses[rule] += missed[rule]
        else:
            spot = ["within_request"]
            if previous[request] is not None and seen[request] < SWITCH_TOKENS:
                spot = ["after_request_change"]
                if labels and group_of[request] != group_of[previous[request]]:
                    spot.append("after_label_change")
            seen[request] += kept
            for w in spot:
                spots[w] += kept
                for rule in rules:
                    generated_misses[rule][w] += missed[rule]

    counts = halves.sum(axis=0)
    layer_sizes, hits = _coverage(counts)
    distinct = (counts > 0).sum(axis=1)
    concentration = {
        "total": _shares(counts),
        "generated": _shares(generated_counts),
        # Picked on the first half of the requests, scored on the second: what
        # a fixed choice of experts would really cover.
        "held_out": _shares(halves[1], halves[0]) if halves[0].any() else {},
        "uniform": {str(k): round(k / n_expert, 4) for k in layer_sizes},
        "per_layer": [{str(k): round(float(h / max(t, 1)), 4) for k, h in zip(layer_sizes, row)}
                      for row, t in zip(hits, counts.sum(axis=1))],
    }

    names = list(groups)
    result_groups = {}
    share = {}
    for name, g in groups.items():
        share[name] = g["counts"] / np.maximum(g["counts"].sum(axis=1, keepdims=True), 1)
        result_groups[name] = {
            "requests": len(g["requests"]), "tokens": g["tokens"],
            "distinct_experts_per_layer": round(float((g["counts"] > 0).sum(axis=1).mean()), 1),
            "concentration": _shares(g["counts"]),
        }
    overlap = {"groups": names, "shared_routes": [], "shared_experts": []}
    for a in names:
        routes, experts = [], []
        for b in names:
            routes.append(round(float(np.minimum(share[a], share[b]).sum(axis=1).mean()), 3))
            both = ((share[a] > 0) & (share[b] > 0)).sum(axis=1)
            either = ((share[a] > 0) | (share[b] > 0)).sum(axis=1)
            experts.append(round(float((both / np.maximum(either, 1)).mean()), 3))
        overlap["shared_routes"].append(routes)
        overlap["shared_experts"].append(experts)

    layer_bytes = [int(expert_bytes)] * n_layer if expert_bytes else trace.layer_bytes
    whole = sum(layer_bytes) * n_expert
    cache = []
    generated = tokens["generated"]
    for j, n in enumerate(sizes):
        entry = {"experts_per_layer": n, "resident_bytes": sum(layer_bytes) * n,
                 "freed_bytes": whole - sum(layer_bytes) * n, "rules": {}}
        for rule in rules:
            m = generated_misses[rule]
            total = m["within_request"][j] + m["after_request_change"][j]
            r = {"misses_per_token": _mean(total, generated),
                 "miss_rate": _mean(total, generated * n_layer * trace.top_k, 5)}
            for w in where:
                r[f"misses_per_token_{w}"] = _mean(m[w][j], spots[w])
            r["prompt_misses_per_request"] = _mean(prompt_misses[rule][j], len(prompt_requests), 1)
            if read_ms_per_expert is not None:
                for key in ("misses_per_token", "misses_per_token_within_request", "misses_per_token_after_request_change",
                            "misses_per_token_after_label_change", "prompt_misses_per_request"):
                    if r[key] is not None:
                        r[key.replace("misses", "read_ms")] = round(r[key] * read_ms_per_expert, 2)
            entry["rules"][rule] = r
        cache.append(entry)

    return {
        "layers": n_layer, "experts": n_expert, "top_k": trace.top_k, "requests": trace.requests, "tokens": tokens,
        "expert_bytes": round(sum(layer_bytes) / n_layer), "read_ms_per_expert": read_ms_per_expert,
        "request_boundaries": trace.has_passes, "labelled": bool(labels), "switch_tokens": SWITCH_TOKENS,
        "distinct_experts_per_layer": [int(x) for x in distinct],
        "concentration": concentration, "groups": result_groups, "overlap": overlap, "cache": cache,
        "measured": ["layers", "experts", "top_k", "requests", "tokens", "expert_bytes", "distinct_experts_per_layer",
                     "concentration", "groups", "overlap"]
                    + (["read_ms_per_expert"] if read_ms_per_expert is not None else []),
        "estimated": ["cache.resident_bytes", "cache.freed_bytes", "cache.rules"],
    }


_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _gguf_tensors(path):
    """(name, dims, bytes) per tensor; bytes include alignment padding."""
    with open(path, "rb") as f:
        def take(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def text():
            return f.read(take("Q")[0]).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                item, count = take("IQ")
                if item in _GGUF_SCALARS:
                    f.seek(count * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                else:
                    for _ in range(count):
                        value(item)
                return None
            return take(_GGUF_SCALARS[kind])[0]

        magic, _, n_tensor, n_meta = take("4sIQQ")
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        meta = {}
        for _ in range(n_meta):
            key = text()
            meta[key] = value(take("I")[0])
        tensors = []
        for _ in range(n_tensor):
            name = text()
            dims = take(f"{take('I')[0]}Q")
            _, offset = take("IQ")
            tensors.append((offset, name, dims))
        align = meta.get("general.alignment") or 32
        end = os.fstat(f.fileno()).st_size - (f.tell() + align - 1) // align * align
    tensors.sort()
    ends = [t[0] for t in tensors[1:]] + [end]
    return [(name, dims, stop - offset) for (offset, name, dims), stop in zip(tensors, ends)]


def gguf_parts(model_path):
    """Every file of a split model, or the file itself."""
    path = Path(model_path)
    m = re.fullmatch(r"(.*-)\d{5}(-of-\d{5}\.gguf)", path.name)
    return sorted(path.parent.glob(f"{m[1]}?????{m[2]}")) if m else [path]


def expert_bytes_from_gguf(model_path):
    """Bytes of one routed expert (down, gate and up), averaged over layers."""
    layers = {}
    for part in gguf_parts(model_path):
        for name, dims, size in _gguf_tensors(part):
            m = re.fullmatch(r"blk\.(\d+)\.ffn_\w+_exps\.weight", name)
            if m:
                layers[m[1]] = layers.get(m[1], 0) + size // dims[-1]
    if not layers:
        raise ValueError(f"{model_path}: no routed experts")
    return round(sum(layers.values()) / len(layers))


def measure_disk(path, block_bytes, n=64):
    """Median milliseconds of one random read of `block_bytes`, one at a time.

    Direct I/O, so the page cache does not answer. `path` is a large file on
    the drive to measure, such as the model; for a split model, its largest
    part is read."""
    parts = gguf_parts(path) if str(path).endswith(".gguf") else [Path(path)]
    target = max(parts, key=lambda p: p.stat().st_size)
    size = (int(block_bytes) + 4095) // 4096 * 4096
    blocks = (target.stat().st_size - size) // 4096
    if blocks < 1:
        raise ValueError(f"{target}: smaller than one block")
    if not hasattr(os, "O_DIRECT"):
        raise OSError("direct I/O is not available on this system")
    fd = os.open(target, os.O_RDONLY | os.O_DIRECT)
    buffer = mmap.mmap(-1, size)  # page aligned, as direct I/O requires
    times = []
    try:
        for _ in range(n):
            offset = random.randrange(blocks) * 4096
            start = time.perf_counter()
            if os.preadv(fd, [buffer], offset) != size:
                raise OSError(f"{target}: short read")
            times.append((time.perf_counter() - start) * 1e3)
    finally:
        os.close(fd)
        buffer.close()
    return sorted(times)[len(times) // 2]


def report(r):
    """The analysis as readable text."""
    out = []
    t = r["tokens"]
    out.append(f"{r['requests']} requests, {t['prompt']} prompt and {t['generated']} generated tokens"
               f" ({t['draft_rejected']} rejected draft tokens)")
    out.append(f"{r['layers']} layers, {r['experts']} experts each, {r['top_k']} per token,"
               f" {r['expert_bytes'] / 2**20:.2f} MiB per expert")
    if not r["request_boundaries"]:
        out.append("no .passes file: requests, kinds and rejected drafts are unknown")
    d = r["distinct_experts_per_layer"]
    out.append(f"distinct experts used per layer: {min(d)} to {max(d)}, mean {sum(d) / len(d):.0f}")

    c = r["concentration"]
    keys = list(c["uniform"])
    out.append("\nMEASURED: share of routes that go to each layer's most used experts")
    out.append(f"{'experts':>24}" + "".join(f"{k:>8}" for k in keys))
    rows = [("all tokens", c["total"]), ("generated only", c["generated"]), ("chosen beforehand*", c["held_out"]),
            ("if routing were even", c["uniform"])]
    layers = c["per_layer"]
    middle = keys[len(keys) // 2]
    low = min(range(len(layers)), key=lambda i: layers[i][middle])
    high = max(range(len(layers)), key=lambda i: layers[i][middle])
    rows += [(f"most even: layer {low}", layers[low]), (f"most skewed: layer {high}", layers[high])]
    for name, values in rows:
        if values:
            out.append(f"{name:>24}" + "".join(f"{100 * values[k]:>7.1f}%" for k in keys))
    out.append("* ranked on the first half of the requests, scored on the second")

    if r["groups"]:
        out.append("\nMEASURED: by " + ("label" if r["labelled"] else "request"))
        width = max(12, *(len(n) for n in r["groups"]))
        k = "64" if "64" in keys else middle
        out.append(f"{'':>{width}}{'requests':>10}{'tokens':>9}{'distinct':>10}{'top ' + k:>9}")
        for name, g in r["groups"].items():
            out.append(f"{name:>{width}}{g['requests']:>10}{g['tokens']:>9}{g['distinct_experts_per_layer']:>10.0f}"
                       f"{100 * g['concentration'].get(k, 0):>8.1f}%")
        names = r["overlap"]["groups"]
        if 1 < len(names) <= 12:
            out.append("shared routes (100 = the same experts equally often)")
            out.append(f"{'':>{width}}" + "".join(f"{i + 1:>5}" for i in range(len(names))))
            for i, (name, row) in enumerate(zip(names, r["overlap"]["shared_routes"])):
                out.append(f"{name:>{width}}" + "".join(f"{100 * x:>5.0f}" for x in row) + f"   {i + 1}")

    if r["cache"]:
        ms = r["read_ms_per_expert"]
        out.append("\nESTIMATED: keeping N experts per layer in memory, reading the others")
        out.append(f"reads per generated token; 'change' is a request's first {r['switch_tokens']} tokens")
        out.append(f"{'N':>5}{'rule':>7}{'resident':>11}{'freed':>11}{'reads':>8}{'within':>8}{'change':>8}{'per prompt':>12}"
                   + (f"{'ms/token':>10}{'ms/prompt':>11}" if ms is not None else ""))
        text = lambda x, f: f"{x:{f}}" if x is not None else f"{'-':>{f.split('.')[0]}}"
        for e in r["cache"]:
            for rule, x in e["rules"].items():
                line = (f"{e['experts_per_layer']:>5}{rule:>7}{e['resident_bytes'] / 2**30:>7.1f} GiB"
                        f"{e['freed_bytes'] / 2**30:>7.1f} GiB" + text(x["misses_per_token"], "8.2f")
                        + text(x["misses_per_token_within_request"], "8.2f")
                        + text(x["misses_per_token_after_request_change"], "8.2f") + text(x["prompt_misses_per_request"], "12.0f"))
                if ms is not None:
                    line += text(x.get("read_ms_per_token"), "10.1f") + text(x.get("prompt_read_ms_per_request"), "11.0f")
                out.append(line)
        if ms is not None:
            out.append(f"at {ms:.2f} ms per expert, one read at a time; parallel reads take less")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace")
    parser.add_argument("--gguf", help="model file: expert size, and the file --disk reads")
    parser.add_argument("--cache", default="32,64,128,256", help="experts per layer to simulate")
    parser.add_argument("--read-ms", type=float, help="milliseconds to read one expert")
    parser.add_argument("--disk", action="store_true", help="measure --read-ms on the --gguf file's drive")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.disk and not args.gguf:
        parser.error("--disk needs --gguf")
    try:
        size = expert_bytes_from_gguf(args.gguf) if args.gguf else None
        ms = measure_disk(args.gguf, size) if args.disk else args.read_ms
        result = analyze(args.trace, [int(n) for n in args.cache.split(",") if n], size, ms)
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    print(json.dumps(result) if args.json else report(result))


if __name__ == "__main__":
    main()
