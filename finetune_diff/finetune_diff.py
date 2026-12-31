#!/usr/bin/env python3
"""What did this fine-tune change? Compares a model on Hugging Face with its base, without downloading either.

    python finetune_diff.py OpenUncensored/Qwen4-35B-A3B-Uncensored
    python finetune_diff.py someone/some-finetune --base Qwen/Qwen4-35B-A3B --json report.json

Every tensor gets one of these answers, and they are never mixed:
    changed     a different number was read
    older base  different from the base of today, but no difference from an earlier version of it
    identical   proven: same file hash, same stored blocks, or every byte in doubt was read
    not proven  no difference in the parts that were read, but not all of it was read

Exit code: 0 = no difference found, 1 = something changed, 2 = error.
Needs Python 3.10+ and numpy. A token for gated models is taken from HF_TOKEN and sent only to huggingface.co.
"""
import argparse
import collections
import http.client
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urljoin, urlsplit

import numpy as np

VERSION = "0.1.0"
HUB = "https://huggingface.co"
WORKERS = 24
SPOT = 64 * 1024            # bytes per place read
ANCHOR = 4 * 1024           # bytes that pin a loose block run to its position
READ_ALL = 1024 * 1024      # up to this many bytes in doubt in a tensor, all of them are read
WIDE = 64 << 20             # a tensor with more than this in doubt is read in 3 places instead of 1
MORE = 3                    # no difference in those: read this many times more places before saying so
BRIDGE, BATCH = 256 * 1024, 4 << 20   # small reads closer than BRIDGE travel together, up to about BATCH
MAX_COMMITS = 30            # how far back in the history of the base to look
MAX_HEADER = 100 * 1000 * 1000   # limit of the safetensors format
FLOATS = {"BF16": 2, "F16": 2, "F32": 4}
SIZES = {**FLOATS, "F64": 8, "I64": 8, "U64": 8, "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
         "F8_E4M3": 1, "F8_E5M2": 1}
# Relative gap that converting between formats alone can explain (one unit in the last place of the coarser one)
ROUNDING = {"BF16": 2.0 ** -7, "F16": 2.0 ** -10, "F32": 2.0 ** -23}

MEANING = [  # first match wins
    (".mtp.", "draft head: guesses words ahead"),
    ("visual", "vision"), ("vision", "vision"),
    ("mlp.gate.", "router: picks the experts"), ("shared_expert", "shared expert"), ("experts", "experts"),
    ("ngram_embedding", "n-gram table"), (".ple.", "n-gram table: reading"),
    ("hyper_connection", "mixing between layers"), ("linear_attn", "linear attention: running memory"),
    ("indexer", "attention: search index"), ("self_attn", "attention"),
    ("lm_head", "output: scores for the next word"), ("embed_tokens", "input: word table"),
    ("norm", "normalization"), ("mlp", "feed-forward"),
]


class Problem(Exception):
    """An error that is explained to the user in one line."""


# ---------------------------------------------------------------- network

class Web:
    """HTTPS with one kept connection per thread and host. The proxy settings of the system are not used."""

    def __init__(self, token=None):
        self.token, self.local, self.lock = token, threading.local(), threading.Lock()
        self.bytes = self.requests = 0

    def once(self, url, headers, limit):
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise Problem(f"refusing an address that is not https: {parts.scheme}://{parts.netloc}")
        pool = self.local.__dict__.setdefault("pool", {})
        link = pool.pop(parts.netloc, None) or http.client.HTTPSConnection(parts.netloc, timeout=30)
        try:
            link.request("GET", parts.path + (f"?{parts.query}" if parts.query else ""), headers=headers)
            answer = link.getresponse()
            if "Range" in headers and answer.status == 200:
                raise Problem("the server ignored the byte range; stopped before it sent the whole file")
            body = answer.read(limit + 1)
            if len(body) > limit:
                raise Problem(f"answer larger than expected from {parts.netloc}")
            if answer.isclosed():
                pool[parts.netloc], link = link, None
        finally:
            if link:
                link.close()
        with self.lock:
            self.bytes += len(body)
            self.requests += 1
        return answer.status, answer.headers, body

    def get(self, url, headers=None, limit=64 << 20, bearer=None):
        """Returns (status, headers, body). Waits and tries again on rate limits, server errors and lost links."""
        headers = {"User-Agent": f"finetune-diff/{VERSION}", **(headers or {})}
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        elif self.token and urlsplit(url).netloc == urlsplit(HUB).netloc:
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(5):
            wait = 1.5 * 2 ** attempt
            try:
                status, got, body = self.once(url, headers, limit)
            except (OSError, http.client.HTTPException) as error:
                failure = f"{type(error).__name__}: {error}"
            else:
                if status != 429 and status < 500:
                    return status, got, body
                failure = f"HTTP {status}"
                if (got.get("Retry-After") or "").isdigit():
                    wait = max(wait, int(got["Retry-After"]))
            if attempt == 4 or wait > 90:
                raise Problem(f"{urlsplit(url).netloc} did not answer ({failure}); try again later")
            time.sleep(wait)

    def follow(self, url, **more):
        for _ in range(5):
            status, got, body = self.get(url, **more)
            if status not in (301, 302, 303, 307, 308):
                return status, got, body
            url = urljoin(url, got["Location"])
        raise Problem("too many redirects")


class Repo:
    """One model on the Hub, fixed at one commit."""

    def __init__(self, web, name):
        self.web, self.lock = web, threading.Lock()
        self.name, _, revision = clean_name(name).partition("@")
        url = f"{HUB}/api/models/{self.name}" + (f"/revision/{quote(revision, safe='')}" if revision else "")
        status, _, body = web.follow(url + "?blobs=true")
        if status in (401, 403, 404):
            raise Problem(f"{self.name}: not found, private, or gated (HTTP {status}). "
                          "For a gated model, accept its terms on the site and set HF_TOKEN")
        if status != 200:
            raise Problem(f"{self.name}: HTTP {status}")
        info = json.loads(body)
        self.commit = info["sha"]
        self.card = info.get("cardData") or {}
        self.files = {f["rfilename"]: f for f in info.get("siblings", [])}
        self.links, self.headers, self.kept = {}, {}, {}

    def url(self, file):
        return f"{HUB}/{self.name}/resolve/{self.commit}/{quote(file)}"

    def json(self, file):
        status, _, body = self.web.follow(self.url(file))
        if status != 200:
            raise Problem(f"{self.name}/{file}: HTTP {status}" + (" (accept the terms of the model on the site and "
                          "set HF_TOKEN)" if status in (401, 403) else ""))
        return json.loads(body)

    def sha256(self, file):
        return (self.files[file].get("lfs") or {}).get("sha256")

    def link(self, file, old=None):
        """The signed address of a file and its Xet id. Asked once and used again until it expires."""
        with self.lock:
            if file in self.links and self.links[file] is not old:
                return self.links[file]
        status, got, _ = self.web.get(self.url(file), {"Range": "bytes=0-0"})
        if status in (301, 302, 303, 307, 308):
            found = (urljoin(self.url(file), got["Location"]), got.get("X-Xet-Hash"))
        elif status == 206:
            found = (self.url(file), got.get("X-Xet-Hash"))
        else:
            raise Problem(f"{self.name}/{file}: HTTP {status}" + (" (accept the terms of the model on the site and "
                          "set HF_TOKEN)" if status in (401, 403) else ""))
        with self.lock:
            self.links[file] = found
        return found

    def batches(self, file, spans):
        """The few requests that cover many small spans: [(repo, file, first byte, end)]."""
        joined = []
        for start, end in merge(spans):
            if joined and start - joined[-1][1] <= BRIDGE and end - joined[-1][0] <= BATCH:
                joined[-1][1] = end
            else:
                joined.append([start, end])
        return [(self, file, start, end) for start, end in joined]

    def read(self, file, start, size):
        for first, data in self.kept.get(file, ()):
            if first <= start and start + size <= first + len(data):
                return data[start - first:start - first + size]
        return self.fetch(file, start, size)

    def fetch(self, file, start, size):
        old = None
        for _ in range(3):
            old = self.link(file, old)
            status, _, body = self.web.follow(old[0], headers={"Range": f"bytes={start}-{start + size - 1}"}, limit=size)
            if status == 206 and len(body) == size:
                return body
            if status not in (206, 401, 403):
                break
        raise Problem(f"{self.name}/{file}: asked for {size} bytes at {start}, got HTTP {status}, {len(body)} bytes")

    def header(self, file):
        """{tensor: (dtype, shape, first byte in the file, size in bytes)}"""
        with self.lock:
            if file in self.headers:
                return self.headers[file]
        total = self.files[file].get("size") or 0
        head = self.read(file, 0, min(65536, total) if total else 65536)
        size = struct.unpack("<Q", head[:8])[0]
        if size > MAX_HEADER or (total and 8 + size > total):
            raise Problem(f"{self.name}/{file}: not a valid safetensors file")
        if 8 + size > len(head):
            head += self.read(file, len(head), 8 + size - len(head))
        table = {}
        for name, item in json.loads(head[8:8 + size]).items():
            if name != "__metadata__":
                first, last = item["data_offsets"]
                if not 0 <= first <= last or (total and 8 + size + last > total):
                    raise Problem(f"{self.name}/{file}: tensor {name} points outside the file")
                table[name] = (item["dtype"], tuple(item["shape"]), 8 + size + first, last - first)
        with self.lock:
            self.headers[file] = table
        return table

    def weights(self):
        """({tensor: file}, [safetensors files that the index does not use])"""
        stored = [f for f in self.files if f.endswith(".safetensors")]
        if "model.safetensors.index.json" in self.files:
            where = self.json("model.safetensors.index.json")["weight_map"]
            missing = sorted(set(where.values()) - set(self.files))
            if missing:
                raise Problem(f"{self.name}: the index names files that are not there, such as {missing[0]}")
        elif "model.safetensors" in self.files:
            where = {name: "model.safetensors" for name in self.header("model.safetensors")}
        else:
            return {}, stored
        return where, sorted(set(stored) - set(where.values()))

    def blocks(self, file):
        """[(block group, first block, end block, first byte in the file, size)], or None without a map."""
        xet = self.link(file)[1]
        if not xet or not self.map_pass():
            return None
        answer = self.ask_map(xet)
        if not answer or answer.get("offset_into_first_range"):
            return None
        runs, at = [], 0
        for term in answer["terms"]:
            runs.append((term["hash"], term["range"]["start"], term["range"]["end"], at, term["unpacked_length"]))
            at += term["unpacked_length"]
        return runs if at == self.files[file].get("size", at) else None

    def map_pass(self):
        with self.lock:
            if not hasattr(self, "pass_"):
                status, _, body = self.web.follow(f"{HUB}/api/models/{self.name}/xet-read-token/{self.commit}")
                self.pass_ = json.loads(body) if status == 200 else None
            return self.pass_

    def ask_map(self, xet):
        for version in ("v2", "v1"):
            status, _, body = self.web.get(f"{self.pass_['casUrl']}/{version}/reconstructions/{xet}",
                                           bearer=self.pass_["accessToken"])
            if status == 200:
                return json.loads(body)
        return None


def clean_name(text):
    text = re.sub(r"^https?://(www\.)?(huggingface\.co|hf\.co)/", "", text.strip()).strip("/")
    text = re.sub(r"^([^/]+/[^/@]+)/(tree|blob|resolve)/([^/]+).*$", r"\1@\3", text)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+(@[\w./-]+)?", text):
        raise Problem(f"'{text}' does not look like a model address (expected owner/model)")
    return text


# ---------------------------------------------------------------- which bytes are the same stored blocks

class Rulers:
    """The map numbers the blocks of a group but does not give their byte positions. Every run says how many bytes
    lie between two block numbers; runs that share an end put more block numbers on the same ruler."""

    def __init__(self):
        self.up = {}   # (group, block) -> (parent, bytes from the parent to here)

    def find(self, node):
        if node not in self.up:
            self.up[node] = (node, 0)
        path, at = [], node
        while self.up[at][0] != at:
            path.append(at)
            at = self.up[at][0]
        total = 0
        for step in reversed(path):
            total += self.up[step][1]
            self.up[step] = (at, total)
        return at, (total if path else 0)

    def add(self, group, first, end, size):
        (one, a), (two, b) = self.find((group, first)), self.find((group, end))
        if one != two:
            self.up[two] = (one, a + size - b)

    def between(self, group, first, end):
        """Bytes from one block to another, or None when they are not on the same ruler."""
        (one, a), (two, b) = self.find((group, first)), self.find((group, end))
        return b - a if one == two else None


def match_runs(base_runs, tuned_runs):
    """Runs of blocks that both files use.
    fixed: (first byte in tuned, first byte in base, size). loose: the same content, but its exact place in one of the
    files is known only within a window: (tuned first, tuned last, base first, base last, size)."""
    rulers, by_group = Rulers(), collections.defaultdict(list)
    for run in base_runs:
        by_group[run[0]].append(run)
        rulers.add(run[0], run[1], run[2], run[4])
    for run in tuned_runs:
        rulers.add(run[0], run[1], run[2], run[4])
    fixed, loose = [], []
    for group, first, end, at, size in tuned_runs:
        for _, base_first, base_end, base_at, base_size in by_group.get(group, ()):
            start, stop = max(first, base_first), min(end, base_end)
            if start >= stop:
                continue
            length = rulers.between(group, start, stop)
            here, there = rulers.between(group, first, start), rulers.between(group, base_first, start)
            if None not in (length, here, there):
                fixed.append((at + here, base_at + there, length))
            elif (start, stop) == (first, end):
                loose.append((at, at, base_at, base_at + base_size - size, size))
            elif (start, stop) == (base_first, base_end):
                loose.append((at, at + size - base_size, base_at, base_at, base_size))
    return fixed, loose


def merge(spans):
    out = []
    for start, end in sorted(s for s in spans if s[0] < s[1]):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [tuple(s) for s in out]


def gaps(spans, size):
    out, at = [], 0
    for start, end in merge(spans):
        if start > at:
            out.append((at, start))
        at = max(at, end)
    return out + ([(at, size)] if at < size else [])


def pin_run(base, tuned, file_a, file_b, run, places):
    """Turns a loose run into fixed ones. The content is the same; one equal reading at the expected place pins it down.
    places: [(first byte in base, first byte in tuned, size)] of the tensors in doubt."""
    here, here_last, there, there_last, length = run
    fixed, tried = [], set()
    for at_a, at_b, size in places:
        shift = at_a - at_b
        start = here if here == here_last else there - shift   # where the run starts in the tuned file
        if (shift in tried or not (here <= start <= here_last and there <= start + shift <= there_last)
                or start >= at_b + size or start + length <= at_b):
            continue
        tried.add(shift)
        probe = min(ANCHOR, length)
        middle = start + (length - probe) // 2
        one = base.read(file_a, middle + shift, probe)
        # a constant stretch would look equal at any place, so it pins nothing
        if len(set(one)) > 32 and one == tuned.read(file_b, middle, probe):
            fixed.append((start, start + shift, length))
    return fixed


def same_places(fixed, base_at, tuned_at, size):
    """The spans of this tensor that both files take from the same blocks, at the same place."""
    return merge((max(here - tuned_at, 0), min(here - tuned_at + length, size)) for here, there, length in fixed
                 if here - tuned_at == there - base_at)


# ---------------------------------------------------------------- numbers

def numbers(raw, dtype):
    if dtype == "BF16":   # the top half of a float32
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(raw, {"F16": "<f2", "F32": "<f4"}[dtype]).astype(np.float32)


def pick_spots(spans, count, step):
    """Places spread over the spans, as (start, size), aligned to whole numbers."""
    total = sum(end - start for start, end in spans)
    if total <= SPOT * count:
        return [(at, min(SPOT, end - at)) for start, end in spans for at in range(start, end, SPOT)]
    spots = set()
    for i in range(count):
        want = int(total * (i + 0.5) / count)
        for start, end in spans:
            if want < end - start:
                at = max(start, min(start + want - SPOT // 2, end - SPOT))
                at -= at % step
                spots.add((max(at, 0), min(SPOT, end - max(at, 0))))
                break
            want -= end - start
    return sorted(spots)


class Tally:
    """Adds up what was read of one tensor on both sides."""

    def __init__(self, dtype):
        self.dtype, self.moved, self.base, self.differs, self.spans, self.places = dtype, 0.0, 0.0, False, [], []

    def add(self, at, one, two):
        self.spans.append((at, at + len(one)))
        if one != two:
            self.differs = True
        if self.dtype in FLOATS:
            step = FLOATS[self.dtype]
            cut, keep = -at % step, (len(one) - -at % step) // step * step
            if keep > 0:
                a = numbers(one[cut:cut + keep], self.dtype).astype(np.float64)
                b = numbers(two[cut:cut + keep], self.dtype).astype(np.float64)
                moved, base = float(((b - a) ** 2).sum()), float((a ** 2).sum())
                self.moved, self.base = self.moved + moved, self.base + base
                if base:
                    self.places.append((moved / base) ** 0.5)

    def change(self):
        return (self.moved / self.base) ** 0.5 if self.base else None


def compare_tensor(base, tuned, one, two, fixed, full):
    """one and two: (file, dtype, shape, first byte, size). Returns the result of this tensor."""
    file_a, dtype, shape, at_a, size = one
    file_b, dtype_b, shape_b, at_b, size_b = two
    if shape != shape_b:
        return {"result": "not compared", "why": f"shape {list(shape)} became {list(shape_b)}"}
    if dtype != dtype_b:
        return compare_formats(base, tuned, one, two)
    if size != size_b:
        return {"result": "not compared", "why": "the sizes do not match"}
    proven = same_places(fixed, at_a, at_b, size)
    tally = Tally(dtype)

    def read(at, length):
        tally.add(at, base.read(file_a, at_a + at, length), tuned.read(file_b, at_b + at, length))

    doubt = gaps(proven, size)
    in_doubt = sum(end - start for start, end in doubt)
    if full or in_doubt <= READ_ALL:
        for start, end in doubt:
            for at in range(start, end, 8 << 20):
                read(at, min(8 << 20, end - at))
    else:
        count = 3 if in_doubt > WIDE else 1
        for places in (count, count * MORE):   # an odd multiple: the first places are among the second ones
            for at, length in pick_spots(doubt, places, SIZES.get(dtype, 1)):
                if (at, at + length) not in tally.spans:
                    read(at, length)
            if tally.differs:
                break
    if tally.differs:
        out = {"result": "changed"}
        if tally.change() is not None:
            out.update(change=tally.change(), lowest=min(tally.places), highest=max(tally.places))
        return out
    left = sum(end - start for start, end in gaps(proven + tally.spans, size))
    return {"result": "not proven", "unread_bytes": left} if left else {"result": "identical"}


def compare_formats(base, tuned, one, two):
    """The same tensor stored in two float formats: is the gap larger than the conversion explains?"""
    (file_a, dtype_a, _, at_a, size_a), (file_b, dtype_b, _, at_b, _) = one, two
    if dtype_a not in FLOATS or dtype_b not in FLOATS:
        return {"result": "not compared", "why": f"stored as {dtype_b}, base is {dtype_a}"}
    step_a, step_b = FLOATS[dtype_a], FLOATS[dtype_b]
    moved = total = 0.0
    beyond = False
    count = size_a // step_a
    if not count:
        return {"result": "identical"}
    for at, length in pick_spots([(0, size_a)], 3, step_a):
        first, many = at // step_a, length // step_a
        a = numbers(base.read(file_a, at_a + first * step_a, many * step_a), dtype_a).astype(np.float64)
        b = numbers(tuned.read(file_b, at_b + first * step_b, many * step_b), dtype_b).astype(np.float64)
        room = np.abs(a) * max(ROUNDING[dtype_a], ROUNDING[dtype_b]) + 2.0 ** -24
        beyond |= bool((np.abs(a - b) > room).any())
        moved, total = moved + float(((b - a) ** 2).sum()), total + float((a ** 2).sum())
    if beyond:
        return {"result": "changed", **({"change": (moved / total) ** 0.5} if total else {})}
    return {"result": "not proven", "why": f"stored as {dtype_b}, base is {dtype_a}; the gap fits the conversion"}


# ---------------------------------------------------------------- the comparison

def short(name):
    """The same tensor under the names that different savers use."""
    return re.sub(r"^model\.", "", name.replace("language_model.", ""))


def name_table(where, repo):
    table = {}
    for name in where:
        if short(name) in table:
            raise Problem(f"{repo.name}: two tensors read as {short(name)}")
        table[short(name)] = name
    return table


def in_parallel(work, items, say=None):
    items, out = list(items), []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(work, item) for item in items]
        try:
            for n, job in enumerate(jobs, 1):
                out.append(job.result())
                if say:
                    say(n, len(jobs))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return out


def compare(base, tuned, full=False, only=None, say=lambda *_: None, names=None):
    where_a, _ = base.weights()
    where_b, unused = tuned.weights()
    if not where_a:
        raise Problem(f"{base.name}: no model.safetensors here to compare with")
    names_a, names_b = name_table(where_a, base), name_table(where_b, tuned)
    both = [n for n in names_a if n in names_b and (not only or re.search(only, n)) and (names is None or n in names)]
    if not both:
        raise Problem("no tensor to compare: the names do not match" + (" the filter" if only else "; is this the right base?"))
    results, open_ = {}, []
    for n in both:
        a, b = where_a[names_a[n]], where_b[names_b[n]]
        if base.sha256(a) and base.sha256(a) == tuned.sha256(b) and names_a[n] == names_b[n]:
            results[n] = {"result": "identical"}
        else:
            open_.append((n, a, b))
    files = {(base, a) for _, a, _ in open_} | {(tuned, b) for _, _, b in open_}
    say(f"{len(both) - len(open_)} of {len(both)} tensors sit in files with the same hash; "
        f"reading the block maps of {len(files)} files")
    maps = dict(in_parallel(lambda f: (f, (f[0].header(f[1]), f[0].blocks(f[1]))), sorted(files, key=lambda f: (f[0].name, f[1]))))
    pairs = collections.defaultdict(list)
    for n, a, b in open_:
        one, two = maps[base, a][0].get(names_a[n]), maps[tuned, b][0].get(names_b[n])
        if one and two and one[3] == two[3]:
            pairs[a, b].append((one[2], two[2], one[3]))
    matches, loose, without = {}, [], 0
    for a, b in pairs:
        runs_a, runs_b = maps[base, a][1], maps[tuned, b][1]
        without += not (runs_a and runs_b)
        matches[a, b], left = match_runs(runs_a, runs_b) if runs_a and runs_b else ([], [])
        loose += [(a, b, run) for run in left]
    for (a, b, _), pinned in zip(loose, in_parallel(lambda i: pin_run(base, tuned, *i, pairs[i[0], i[1]]), loose)):
        matches[a, b] += pinned

    # Hundreds of tensors are tiny and lie side by side: read their bytes in doubt together, before comparing
    small = collections.defaultdict(list)
    for (a, b), places in pairs.items():
        for at_a, at_b, size in places:
            doubt = gaps(same_places(matches[a, b], at_a, at_b, size), size)
            if sum(end - start for start, end in doubt) <= READ_ALL:
                small[base, a] += [(at_a + start, at_a + end) for start, end in doubt]
                small[tuned, b] += [(at_b + start, at_b + end) for start, end in doubt]
    batches = [batch for (repo, file), spans in small.items() for batch in repo.batches(file, spans)]
    for (repo, file, start, _), data in zip(batches, in_parallel(lambda b: b[0].fetch(b[1], b[2], b[3] - b[2]), batches)):
        repo.kept.setdefault(file, []).append((start, data))

    def work(item):
        n, a, b = item
        one, two = maps[base, a][0].get(names_a[n]), maps[tuned, b][0].get(names_b[n])
        if not one or not two:
            return n, {"result": "not compared", "why": "the index names it, but it is not in the file"}
        return n, compare_tensor(base, tuned, (a, *one), (b, *two), matches.get((a, b), []), full)

    results.update(in_parallel(work, open_, lambda n, total: say(f"compared {n} of {total}", True)))
    chosen = lambda names, other: sorted(n for n in names if n not in other and (not only or re.search(only, n)))
    return {"tensors": {n: results[n] for n in both}, "only_in_base": chosen(names_a, names_b),
            "only_in_tuned": chosen(names_b, names_a), "unused_files": unused,
            "without_block_map": without}


def weight_commits(base):
    """[(commit, date)] of the commits that touched a weight file, newest first. git gives this in one second without
    the weights; the history address of the Hub is the second choice, because it is often rate limited."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        git = ["git", "-c", "credential.helper=", "-c", "core.hooksPath=" + os.devnull]
        quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "timeout": 40,
                 "check": True, "env": {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}}
        try:
            subprocess.run([*git, "clone", "-q", "--bare", "--filter=blob:none", f"{HUB}/{base.name}", folder], **quiet)
            log = subprocess.run([*git, "-C", folder, "log", "--format=%H %cs", base.commit, "--", "*.safetensors"], **quiet)
            return [tuple(line.split()) for line in log.stdout.decode().splitlines()]
        except (OSError, subprocess.SubprocessError):
            pass   # no git here, or a model that needs a login
    status, _, body = base.web.follow(f"{HUB}/api/models/{base.name}/commits/{base.commit}")
    if status != 200:
        raise Problem(f"the history of {base.name} could not be read (HTTP {status})")
    return [(c["id"], c["date"][:10]) for c in json.loads(body)]


def older_versions(base):
    """Earlier versions of the base in which some weight file was different, newest first: [(Repo, date)]"""
    hashes = lambda repo: {f: repo.sha256(f) for f in repo.files if f.endswith(".safetensors")}
    commits = [c for c in weight_commits(base) if c[0] != base.commit][:MAX_COMMITS]
    seen, out = [hashes(base)], []
    for (_, date), repo in zip(commits, in_parallel(lambda c: Repo(base.web, f"{base.name}@{c[0]}"), commits)):
        if hashes(repo) and hashes(repo) not in seen:
            seen.append(hashes(repo))
            out.append((repo, date))
    return out


def blame_the_base(base, tuned, tensors, full, say):
    """A base can be updated after the fine-tune was made. What differs only because of that is not the fine-tune's."""
    for old, date in older_versions(base):
        changed = {n for n, r in tensors.items() if r["result"] == "changed"}
        where, _ = old.weights()
        now, _ = base.weights()
        table, table_now = name_table(where, old), name_table(now, base)
        suspects = {n for n in changed if n in table and old.sha256(where[table[n]]) != base.sha256(now[table_now[n]])}
        if suspects:   # of those files, only the tensors that the update really changed
            updated = compare(old, base, names=suspects)["tensors"]
            suspects = {n for n in suspects if updated[n]["result"] == "changed"}
        if not suspects:
            continue
        say(f"the base was updated later; comparing {len(suspects)} tensors with its version of {date}")
        for n, r in compare(old, tuned, full, names=suspects)["tensors"].items():
            if r["result"] in ("identical", "not proven"):
                tensors[n] = {"result": "older base", "version": old.commit, "date": date, "proven": r["result"] == "identical"}


def other_files(base, tuned):
    """Settings that change the behaviour without touching the weights."""
    wanted = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer_config.json", "tokenizer.json")
    out = {}
    for f in wanted:
        a, b = base.files.get(f), tuned.files.get(f)
        if a and b:
            out[f] = "same" if a.get("blobId") == b.get("blobId") else "differs"
        elif a or b:
            out[f] = "only in the base" if a else "only in this model"
    return out


def adapter(tuned):
    """A LoRA is a small file that is added to the base: its header already says what it touches."""
    config = tuned.json("adapter_config.json") if "adapter_config.json" in tuned.files else {}
    touched = set()
    for name in tuned.header("adapter_model.safetensors"):
        name = re.sub(r"^base_model\.model\.", "", name)
        touched.add(short(re.sub(r"\.(lora_\w+|modules_to_save|base_layer)\b.*$", "", name)))
    return {"rank": config.get("r"), "alpha": config.get("lora_alpha"), "touches": sorted(touched)}


# ---------------------------------------------------------------- the report

def ranges(values):
    out = []
    for v in sorted(set(values)):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def family(name):
    if name.startswith("mtp."):   # one small extra model; its tensors are listed one by one in the JSON
        return "mtp.*", None
    found = re.search(r"\b(?:layers|blocks|h)\.(\d+)\.", name)
    layer = int(found.group(1)) if found else None
    if found:
        name = name[:found.start()] + ("vision." if "visual" in name[:found.start()] else "") + name[found.end():]
    return re.sub(r"\d+", "N", re.sub(r"\.weight$", "", name)), layer


def meaning(name):
    return next((text for key, text in MEANING if key in f".{name}."), "")


def show_families(names, tensors, out):
    groups, totals = collections.defaultdict(list), collections.Counter(family(n)[0] for n in tensors)
    for n in names:
        groups[family(n)[0]].append(n)
    rows = []
    for key, members in groups.items():
        layers = [family(n)[1] for n in members if family(n)[1] is not None]
        known = [tensors[n] for n in members if n in tensors and "change" in tensors[n]]
        change = [t["change"] for t in known]
        moved = ""
        if change:
            show = lambda v: f"{v:.2%}" if v >= 0.0001 or not v else "<0.01%"
            low = min(t.get("lowest", t["change"]) for t in known)
            high = max(t.get("highest", t["change"]) for t in known)
            moved = show(statistics.median(change)) + (f" ({show(low)} to {show(high)})" if low < high else "")
        rows.append((key, f"layer{'s' if len(set(layers)) > 1 else ''} {ranges(layers)}" if layers else "", f"{len(members)} of {totals[key]}" if totals[key] else
                     str(len(members)), moved, meaning(key)))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    for row in rows:
        out("  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)) + (f"  {row[4]}" if row[4] else ""))


def report(result, out=print):
    out(f"\n{result['model']}  ({result['model_commit'][:8]})\nagainst its base {result['base']}  ({result['base_commit'][:8]})\n")
    if "adapter" in result:
        a = result["adapter"]
        out(f"This is a LoRA adapter: the base stays as it is, and these pieces get something added "
            f"(rank {a['rank']}, alpha {a['alpha']}).\n")
        show_families(a["touches"], {}, out)
        out("\nOnly the names were read. How strong the adapter is was not measured.")
        return
    tensors = result["tensors"]
    by = collections.defaultdict(list)
    for n, r in tensors.items():
        by[r["result"]].append(n)
    out(f"{len(by['changed'])} of {len(tensors)} tensors changed, {len(by['identical'])} are proven identical"
        + (f", {len(by['older base'])} match an earlier version of the base" if by["older base"] else "")
        + (f", {len(by['not proven'])} showed no difference but were not read in full" if by["not proven"] else "") + ".")
    if by["changed"]:
        out("\nCHANGED  (how much the numbers moved, relative to their size: the middle tensor, and the range over the places read)")
        show_families(by["changed"], tensors, out)
    for version in sorted({(tensors[n]["date"], tensors[n]["version"]) for n in by["older base"]}):
        out(f"\nSAME AS AN EARLIER VERSION OF THE BASE  ({version[1][:8]}, {version[0]}): the base was updated, this model was not")
        partly = sum(tensors[n]["version"] == version[1] and not tensors[n]["proven"] for n in by["older base"])
        if partly:
            out(f"  ({partly} of these were read only in part)")
        show_families([n for n in by["older base"] if tensors[n]["version"] == version[1]], tensors, out)
    if result.get("history_not_checked"):
        out(f"\nEarlier versions of the base were not checked, so part of the change may come from an update of the base: "
            f"{result['history_not_checked']}")
    if by["not proven"]:
        out("\nNO DIFFERENCE IN WHAT WAS READ  (not a proof; --full reads the rest)")
        show_families(by["not proven"], tensors, out)
    if by["not compared"]:
        out("\nNOT COMPARED")
        for why, count in collections.Counter(tensors[n]["why"] for n in by["not compared"]).most_common(5):
            out(f"  {count} tensors: {why}")
        show_families(by["not compared"], tensors, out)
    for key, text in (("only_in_base", "ONLY IN THE BASE"), ("only_in_tuned", "ONLY IN THIS MODEL")):
        if result[key]:
            out(f"\n{text}")
            show_families(result[key], {}, out)
    if result["other_files"]:
        out("\nSETTINGS")
        for f, state in result["other_files"].items():
            out(f"  {f.ljust(24)}{state}")
    if result["without_block_map"]:
        out(f"\n{result['without_block_map']} pairs of files had no block map: there, equal tensors can only be sampled.")
    if result["unused_files"]:
        out(f"\nIn the repository, but not used by its index: {', '.join(result['unused_files'][:5])}")


def run(args, say):
    web = Web(os.environ.get("HF_TOKEN"))
    began = time.time()
    tuned = Repo(web, args.model)
    base_name = args.base
    if not base_name:
        listed = tuned.card.get("base_model")
        listed = [listed] if isinstance(listed, str) else (listed or [])
        if not listed:
            raise Problem(f"{tuned.name} does not say which model it came from; give it with --base owner/model")
        base_name = listed[0]
        if len(listed) > 1:
            say(f"the page lists {len(listed)} base models; comparing with the first, {base_name}")
    base = Repo(web, base_name)
    result = {"tool": f"finetune-diff {VERSION}", "model": tuned.name, "model_commit": tuned.commit,
              "base": base.name, "base_commit": base.commit}
    has_model = {"model.safetensors", "model.safetensors.index.json"} & set(tuned.files)
    if not has_model and "adapter_model.safetensors" in tuned.files:
        result["adapter"] = adapter(tuned)
    elif not has_model:
        if any(f.endswith(".gguf") for f in tuned.files):
            raise Problem(f"{tuned.name} has only GGUF files. Those can be compared after the download, with gguf-diff")
        raise Problem(f"{tuned.name} has no model.safetensors")
    else:
        result.update(compare(base, tuned, args.full, args.only, say))
        result["other_files"] = other_files(base, tuned)
        if any(t["result"] == "changed" for t in result["tensors"].values()):
            try:
                blame_the_base(base, tuned, result["tensors"], args.full, say)
            except Problem as error:
                result["history_not_checked"] = str(error)
    result.update(seconds=round(time.time() - began, 1), bytes_read=web.bytes, requests=web.requests)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="What did this fine-tune change? Compares a model on Hugging Face with "
                                     "its base, without downloading either.",
                                     epilog="Exit code: 0 = no difference found, 1 = something changed, 2 = error.")
    parser.add_argument("model", help="owner/model, owner/model@revision, or the address of its page")
    parser.add_argument("--base", help="the model it came from (default: the one named on its page)")
    parser.add_argument("--only", metavar="REGEX", help="compare only the tensors whose name matches")
    parser.add_argument("--full", action="store_true", help="read every byte in doubt; this can be many gigabytes")
    parser.add_argument("--json", metavar="FILE", help="also write the result, tensor by tensor")
    parser.add_argument("--progress", action="store_true", help="print the progress as lines, for a program that calls this one")
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args(argv)
    live = sys.stderr.isatty()

    def say(text, passing=False):
        if passing and args.progress:
            n, total = map(int, re.findall(r"\d+", text))
            if n % 20 and n < total:
                return
        if live or args.progress or not passing:
            print(("\r" + text.ljust(70)) if live else text, end="" if live and passing else "\n", file=sys.stderr, flush=True)

    try:
        if args.only:
            re.compile(args.only)
        result = run(args, say)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=1)
    except (Problem, re.error, OSError) as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 2
    if live:
        print(file=sys.stderr)
    report(result)
    print(f"\nRead {result['bytes_read'] / 1e6:.0f} MB in {result['seconds']:.0f} s.")
    changed = "adapter" in result or result["only_in_base"] or result["only_in_tuned"] or any(
        r["result"] in ("changed", "older base", "not compared") for r in result["tensors"].values())
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
