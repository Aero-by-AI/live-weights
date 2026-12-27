"""repair-equation: can a damaged weight tensor be found, and repaired, WITHOUT the original file?

    python repair_equation.py MODEL.gguf [PART2.gguf ...] [--name NAME] [--budget-min 10] [--checkpoint FILE]

Reads one intact GGUF from disk (list every part of a split model). Never writes it, loads no model, uses no GPU.
Damage is made in memory, on a block of each sampled tensor; the original is used only to SCORE a repair, never to make it.

Outputs: out/NAME.json (everything), out/NAME-report.html (one self-contained page), a short printed summary.
The same command with the same --checkpoint resumes. Exit code: 0 = complete, 3 = the budget ended first, 2 = error.

    python repair_equation.py MODEL.gguf [PART2.gguf ...] --scan --out FILE.json

Only looks for damaged tensors, in every family of the file, with the same detection rule. Writes only FILE.json.

Shortcuts, all of them reported in the output:
- Tensors above --max-elements are cut to a block (same rows and columns in every layer of a family, same proportions as
  the full tensor, columns in groups of 32 so that the storage blocks stay whole). Damage, repair and detection all
  happen inside the block. Nothing is scaled back to the full tensor.
- After damage, the changed groups of 32 values pass through the tensor's own storage type (F32, F16, BF16, Q8_0), as
  they would in a damaged file. For K-quants (decoded with the `gguf` package) this step is skipped and reported.
- "Neighbours" are the previous and next layers that HAVE the same family and shape. In a hybrid model they can be
  several layers apart; the distance is reported.
- Layers are compared index by index. If two layers held the same content in another order, no equation here would see
  it; the "best match" columns of step 0 say whether that is happening.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lwkit import diff, gguf_io, report

VERSION = 2
FAMILIES = ['attn_output', 'ssm_out', 'attn_q', 'hc_attn_up']
DAMAGES = ['zero', 'noise:0.3', 'noise:1', 'noise:3', 'precision:4', 'precision:3', 'precision:2',
           'rows:0.01', 'rows:0.1', 'scale', 'direction']
GROUP = 32                      # columns per storage block
MIN_LAYERS = 5                  # fewer layers than this: no family to compare with
TOPK = 16                       # directions compared in step 0
TWIN = 0.2                      # cosine above which a far layer counts as a copy, not as an unrelated layer
FLAG = 6.0                      # detection: a tensor is flagged when its score passes this
DEAD = 0.01                     # a row is dead when its norm is under 1% of the norm its neighbours predict
COLLAPSED = 0.5                 # a direction is collapsed when its gap is under half of the smallest gap of the neighbours
WORTH, REAL, DETECT = 50.0, 10.0, 80.0

# Written before any run on a real model. The same numbers are in plan.json and the report says which ones held.
PREDICTIONS = [
    ('content', 'Content is not predictable from neighbouring layers: recovery of a zeroed tensor under 10', '<', 10),
    ('scale', 'Row-scale damage is repairable: recovery over 70', '>', 70),
    ('only_scale', 'Only scale-type damage is repairable: no other damage type reaches a real recovery of 50', '<', 50),
    ('gross', 'Gross damage (zeroed, noise of 3 deviations, scale) is found: top-1 over 80 for each of them', '>', 80),
    ('weak', 'Weak noise (0.3 deviations) is not found: top-1 under 30', '<', 30),
    ('direction_found', 'A removed direction is found: top-1 over 80', '>', 80),
    ('direction_refill', 'The content of a removed direction cannot be refilled: recovery under 10', '<', 10),
]


class RepairError(Exception):
    pass


def rng_for(seed, *what):
    return np.random.default_rng([seed, zlib.crc32('|'.join(map(str, what)).encode())])


# ---------- the file ----------

def open_model(paths):
    tensors, parts = {}, None
    for p in paths:
        g = gguf_io.read_gguf(p)
        parts = max(parts or 1, int(g['meta'].get('split.count') or 1))
        size = os.path.getsize(p)
        for name, t in g['tensors'].items():
            if name in tensors:
                raise RepairError(f'{name} is in two of the files. List each part once.')
            if t['pos'] + t['bytes'] > size:
                raise RepairError(f'{p} is shorter than its tensor table says. Is the download complete?')
            tensors[name] = t
    if parts != len(paths):
        raise RepairError(f'This model is split into {parts} files and {len(paths)} were given. List every part.')
    return tensors


def cannot_read(t):
    if not gguf_io.can_decode(t['type']):
        return f'type {t["type"]} cannot be decoded here'
    if t['type'] in gguf_io.PACKAGE:
        try:
            import gguf.quants  # noqa: F401
        except ImportError:
            return f'type {t["type"]} needs the gguf package (pip install gguf)'
    return None


def find_families(tensors, wanted):
    """{family: {layer: tensor}} of 2-D tensors of one shape, and the list of what was left out."""
    out, skipped = {}, []
    for fam in wanted:
        found = {}
        for name, t in tensors.items():
            if diff.layer_of(name) is None or diff.kind_of(name) not in (fam, fam + '.weight'):
                continue
            why = 'not a 2-D matrix' if len(t['dims']) != 2 or min(t['dims']) < 2 else cannot_read(t)
            if why:
                skipped.append({'name': name, 'why': why})
            else:
                found[diff.layer_of(name)] = dict(t, name=name)
        if not found:
            skipped.append({'name': fam, 'why': 'no tensor of this family can be used in this file'})
            continue
        shapes = [tuple(t['dims']) for t in found.values()]
        common = max(sorted(set(shapes)), key=shapes.count)
        for k in [k for k, t in found.items() if tuple(t['dims']) != common]:
            skipped.append({'name': found.pop(k)['name'], 'why': 'its shape differs from the rest of the family'})
        if len(found) < MIN_LAYERS:
            skipped.append({'name': fam, 'why': f'only {len(found)} usable layers; {MIN_LAYERS} are needed'})
            continue
        out[fam] = dict(sorted(found.items()))
    return out, skipped


def pick_block(dims, max_elements, rng):
    """Row and column indices of the block, in the same proportions as the full tensor."""
    cols, rows = dims
    if rows * cols <= max_elements:
        return np.arange(rows), np.arange(cols)
    f = math.sqrt(max_elements / (rows * cols))
    r = np.sort(rng.choice(rows, max(2, int(rows * f)), replace=False))
    if cols < 2 * GROUP:
        return r, np.arange(cols)
    groups = cols // GROUP
    g = np.sort(rng.choice(groups, max(1, round(groups * f)), replace=False))
    return r, (g[:, None] * GROUP + np.arange(GROUP)).reshape(-1)


# ---------- damage ----------

def coarser(x, bits):
    """Each row rounded to a grid of `bits` bits, per group of 32 values."""
    out = x.copy()
    for c in range(0, x.shape[1], GROUP):
        b = x[:, c:c + GROUP]
        step = np.abs(b).max(1, keepdims=True) / (2 ** (int(bits) - 1) - 1)
        out[:, c:c + GROUP] = np.round(b / np.where(step > 0, step, 1)) * step
    return out


def damage(w, what, rng):
    kind, _, level = what.partition(':')
    if kind == 'zero':
        return np.zeros_like(w)
    if kind == 'noise':
        return (w + rng.normal(0, float(level) * float(w.std()), w.shape)).astype(np.float32)
    if kind == 'precision':
        return coarser(w, int(level))
    if kind == 'rows':
        d = w.copy()
        d[rng.choice(len(w), max(1, round(float(level) * len(w))), replace=False)] = 0
        return d
    if kind == 'scale':                                       # log-uniform: halving is as likely as doubling
        return (w * 2.0 ** rng.uniform(-1, 1, (len(w), 1))).astype(np.float32)
    if kind == 'direction':
        r = rng.normal(size=len(w))
        r /= np.linalg.norm(r)
        return (w - np.outer(r, r @ w)).astype(np.float32)
    raise RepairError(f'Unknown damage {what}.')


def store(w, d, type_name):
    """The damaged values as the file would hold them. Groups the damage did not touch keep their exact values."""
    if type_name not in ('F16', 'BF16', 'Q8_0'):
        return d                                              # F32 is exact; K-quants have no encoder here (reported)
    if type_name == 'F16':
        return np.where(d == w, w, d.astype(np.float16).astype(np.float32))
    if type_name == 'BF16':
        bits = np.asarray(d, np.float32).copy().view(np.uint32)
        return np.where(d == w, w, ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32))
    a = gguf_io.to_numbers('Q8_0', gguf_io.q8_0(d)).reshape(-1, GROUP)
    before, after = w.reshape(-1, GROUP), d.reshape(-1, GROUP)
    return np.where((before == after).all(1, keepdims=True), before, a).reshape(w.shape)


# ---------- linear algebra ----------

def svd(w):
    return np.linalg.svd(w, full_matrices=False)


def svals(w):
    return np.linalg.svd(w, compute_uv=False)


def cosine(a, b):
    n = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    return float(np.vdot(a, b)) / n if n else 0.0


def row_norms(w):
    return np.sqrt(np.einsum('ij,ij->i', w, w, dtype=np.float64))


# ---------- the family in memory ----------

class Family:
    """The same block of every layer of one family. `gram` holds the inner products between intact layers."""

    def __init__(self, name, layers, seed, max_elements, broken=None):
        """broken = a list that receives the layers with NaN or infinite values, which are left out. None = refuse them."""
        self.name, self.seed = name, seed
        first = next(iter(layers.values()))
        self.dims = first['dims']
        self.types = {k: t['type'] for k, t in layers.items()}
        self.rows, self.cols = pick_block(self.dims, max_elements, rng_for(seed, name, 'block'))
        self.w = {}
        for k, t in layers.items():
            full = gguf_io.numbers(t).reshape(self.dims[1], self.dims[0])
            if not np.isfinite(full).all():
                if broken is None:
                    raise RepairError(f'{t["name"]} has NaN or infinite values: this file is not intact.')
                broken.append(k)
                continue
            self.w[k] = np.ascontiguousarray(full[np.ix_(self.rows, self.cols)])
        self.layers = list(self.w)
        if len(self.layers) < MIN_LAYERS and broken:
            raise RepairError(f'only {len(self.layers)} usable layers; {MIN_LAYERS} are needed')
        self.shape = self.w[self.layers[0]].shape
        self.wide = self.shape[0] <= self.shape[1]
        n = len(self.layers)
        self.gram = np.zeros((n, n))
        for i, a in enumerate(self.layers):
            for j in range(i, n):
                self.gram[i, j] = self.gram[j, i] = float(np.vdot(self.w[a], self.w[self.layers[j]]))
        d = np.sqrt(np.diag(self.gram))
        self.cos = self.gram / np.where(d > 0, d, 1)[:, None] / np.where(d > 0, d, 1)[None]
        self.spectra = {k: svals(self.w[k]) for k in self.layers}
        self.features = {k: features(self.w[k], self.spectra[k]) for k in self.layers}
        self.rlog = np.array([log_norms(row_norms(self.w[k])) for k in self.layers])
        self.clog = np.array([log_norms(row_norms(self.w[k].T)) for k in self.layers])

    def near(self, k):
        """Previous and next layer of the family, nearest first (the earlier one when tied)."""
        i = self.layers.index(k)
        return sorted((self.layers[j] for j in (i - 1, i + 1) if 0 <= j < len(self.layers)), key=lambda x: (abs(x - k), x))

    def far(self, k, count, rng):
        """Random layers that are not neighbours and not copies of k. Uses the intact k: this only builds a control."""
        i = self.layers.index(k)
        for gap in (3, 2):
            pool = [x for j, x in enumerate(self.layers) if abs(j - i) >= gap and abs(self.cos[i, j]) <= TWIN]
            if len(pool) >= count:
                return [int(x) for x in rng.choice(pool, count, replace=False)]
        return []


# ---------- step 0: how alike are the layers? ----------

def subspace(a, b):
    """0..1: share of the top directions of one layer that lie inside the top directions of the other."""
    return float((np.linalg.norm(a.T @ b) ** 2) / a.shape[1])


def best_match(a, b, rng, most=512):
    """Mean over sampled rows of a of the best |cosine| with ANY row of b: sees content kept in another order."""
    pick = np.sort(rng.choice(len(a), min(most, len(a)), replace=False))
    x, y = a[pick], b
    x = x / np.maximum(row_norms(x)[:, None], 1e-30)
    y = y / np.maximum(row_norms(y)[:, None], 1e-30)
    return float(np.abs(x.astype(np.float32) @ y.astype(np.float32).T).max(1).mean())


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n > 1e-12 else 0.0


def step0(f):
    rng = rng_for(f.seed, f.name, 'step0')
    n = len(f.layers)
    near = [(i, i + 1) for i in range(n - 1)]
    pool = [(i, j) for i in range(n) for j in range(i + 3, n)] or [(i, j) for i in range(n) for j in range(i + 2, n)]
    far = [pool[i] for i in sorted(rng.choice(len(pool), min(len(pool), len(near)), replace=False))]
    k = min(TOPK, min(f.shape))
    tops = {}
    for i in sorted({i for p in near + far for i in p}):
        u, _, vt = svd(f.w[f.layers[i]])
        tops[i] = (u[:, :k], vt[:k].T)

    def measure(pairs):
        rows = []
        for i, j in pairs:
            a, b = f.w[f.layers[i]], f.w[f.layers[j]]
            rows.append([f.cos[i, j], corr(np.exp(f.rlog[i]), np.exp(f.rlog[j])), corr(np.exp(f.clog[i]), np.exp(f.clog[j])),
                         subspace(tops[i][0], tops[j][0]), subspace(tops[i][1], tops[j][1]),
                         best_match(a, b, rng), best_match(a.T, b.T, rng)])
        r = np.array(rows)
        return {m: {'mean': float(r[:, c].mean()), 'sd': float(r[:, c].std())} for c, m in enumerate(STEP0)}
    # a regular copy at some distance (layer L and L+16, say) would be missed by "neighbours" and would spoil the control
    lags = []
    for d in range(1, n):
        v = np.abs(np.array([f.cos[i, i + d] for i in range(n - d)]))
        if len(v) >= 3:
            lags.append((float(np.median(v)), d))
    twins = [[f.layers[i], f.layers[j], float(f.cos[i, j])] for i in range(n) for j in range(i + 1, n) if abs(f.cos[i, j]) > TWIN]
    base = {i: f.features[i] for i in f.layers}
    scores = detect(f, base, f.rlog, f.clog)
    return {'family': f.name, 'layers': f.layers, 'dims': f.dims, 'block': list(f.shape), 'wide': f.wide,
            'types': sorted(set(f.types.values())), 'elements_used': f.shape[0] * f.shape[1] / (f.dims[0] * f.dims[1]),
            'neighbour_distance': float(np.median(np.diff(f.layers))), 'neighbours': measure(near), 'far': measure(far),
            'chance_left': k / f.shape[0], 'chance_right': k / f.shape[1],
            'best_lag': {'cosine': max(lags)[0], 'family_steps': max(lags)[1]} if lags else None, 'copies': twins,
            'intact_scores': [{'layer': i, 'score': s, 'feature': w} for i, (s, w) in zip(f.layers, scores)]}


STEP0 = ['cosine', 'row_norms', 'col_norms', 'left_subspace', 'right_subspace', 'best_match_rows', 'best_match_cols']


# ---------- repair: only the damaged tensor and OTHER intact layers ----------

class NotApplicable(Exception):
    pass


class Source:
    """What an equation may look at besides the damaged tensor: two other matrices, and the fitted share of their mean."""

    def __init__(self, mats, fit, norms=None, spectra=None):
        self.mats, self.fit = mats, fit
        self.mean = sum(mats) / len(mats)
        self.rows = norms if norms is not None else np.exp(np.mean([log_norms(row_norms(m)) for m in mats], 0))
        self.cols = np.exp(np.mean([log_norms(row_norms(m.T)) for m in mats], 0))
        self._s = spectra

    @property
    def spectra(self):
        if self._s is None:
            self._s = [svals(m) for m in self.mats]
        return self._s


def alive(d):
    if not d.any():
        raise NotApplicable('the tensor is all zeros: nothing of it is left to work with')


def neighbor_mean(d, f, s):
    return s.mean


def neighbor_copy(d, f, s):
    return s.mats[0]


def neighbor_fit(d, f, s):
    """The mean of the neighbours times the share that best predicts OTHER, intact layers. Self-adjusting: ~0 if useless."""
    return s.fit * s.mean


def _rescale(d, target):
    now = row_norms(d)
    ok = now > DEAD * np.median(target)
    return (d * np.where(ok, target / np.where(ok, now, 1), 1)[:, None]).astype(np.float32)


def scale_fix_rows(d, f, s):
    alive(d)
    return _rescale(d, s.rows)


def scale_fix_cols(d, f, s):
    alive(d)
    return _rescale(d.T, s.cols).T


def spectrum_match(d, f, s):
    alive(d)
    u, _, vt = f()
    return (u * np.mean(s.spectra, 0)) @ vt


def lowrank_denoise(d, f, s):
    """Cuts the SVD at the optimal hard threshold for unknown noise (Gavish-Donoho, approximate formula)."""
    alive(d)
    u, sv, vt = f()
    b = min(d.shape) / max(d.shape)
    keep = sv > (0.56 * b ** 3 - 0.95 * b ** 2 + 1.82 * b + 1.43) * np.median(sv)
    return (u[:, keep] * sv[keep]) @ vt[keep]


def row_fill(d, f, s):
    dead = row_norms(d) < DEAD * s.rows
    if not dead.any():
        raise NotApplicable('no dead row was found')
    out = d.copy()
    out[dead] = s.mean[dead]
    return out


def direction_refill(d, f, s):
    alive(d)
    if d.shape[0] > d.shape[1]:
        raise NotApplicable('more rows than columns: a removed output direction leaves no collapsed singular value')
    u, sv, _ = f()
    if sv[-1] >= COLLAPSED * min(x[-1] / x[-2] for x in s.spectra) * sv[-2]:
        raise NotApplicable('no collapsed direction was found')
    r = u[:, -1]
    return d + np.outer(r, r @ s.mean)


def twin_copy(d, f, s):
    raise AssertionError('handled in repair_all')


def best_volume(d, f, s):
    raise AssertionError('handled in repair_all')


def erase(d, f, s):
    return np.zeros_like(d)


def nothing(d, f, s):
    return d


# name: (function, takes something from other layers)
EQUATIONS = {'nothing': (nothing, False), 'erase': (erase, False), 'best_volume': (best_volume, False),
             'neighbor_mean': (neighbor_mean, True),
             'neighbor_copy': (neighbor_copy, True), 'neighbor_fit': (neighbor_fit, True), 'twin_copy': (twin_copy, False),
             'scale_fix_rows': (scale_fix_rows, True), 'scale_fix_cols': (scale_fix_cols, True),
             'spectrum_match': (spectrum_match, True), 'lowrank_denoise': (lowrank_denoise, False),
             'row_fill': (row_fill, True), 'direction_refill': (direction_refill, True)}


def recovery(repaired, damaged, original):
    lost = float(((damaged.astype(np.float64) - original) ** 2).sum())
    if not lost:
        raise NotApplicable('the damage changed nothing')
    return 100 * (1 - float(((np.asarray(repaired, np.float64) - original) ** 2).sum()) / lost)


def fitted_share(f, k, picks):
    """Least-squares share of the mean of layers `picks` that predicts the other layers. Never uses layer k."""
    idx = [f.layers.index(x) for x in picks]
    others = [i for i, x in enumerate(f.layers) if x != k and i not in idx]
    mean2 = f.gram[np.ix_(idx, idx)].mean()
    return float(np.mean([f.gram[i, idx].mean() for i in others]) / mean2) if others and mean2 else 0.0


def neighbour_share(f, k):
    """The same share, measured on true neighbours: every intact layer against the mean of ITS neighbours. Skips k."""
    top = bottom = 0.0
    for x in f.layers:
        nb = f.near(x)
        if x == k or k in nb:
            continue
        i, idx = f.layers.index(x), [f.layers.index(y) for y in nb]
        top += f.gram[i, idx].mean()
        bottom += f.gram[np.ix_(idx, idx)].mean()
    return top / bottom if bottom else 0.0


def sources(f, k, rng):
    """The real neighbours and the two controls of the same kind."""
    near = f.near(k)
    out = {'neighbours': Source([f.w[x] for x in near], neighbour_share(f, k), spectra=[f.spectra[x] for x in near])}
    far = f.far(k, len(near), rng)
    if far:
        out['far'] = Source([f.w[x] for x in far], fitted_share(f, k, far), spectra=[f.spectra[x] for x in far])
    fakes = []
    for x in near:
        g = rng.normal(size=f.shape).astype(np.float32)
        fakes.append((g * (row_norms(f.w[x]) / row_norms(g))[:, None]).astype(np.float32))
    mean = sum(fakes) / len(fakes)
    rest = [x for x in f.layers if x != k]
    share = float(np.mean([np.vdot(f.w[x], mean) for x in rest]) / np.vdot(mean, mean)) if mean.any() else 0.0
    out['random'] = Source(fakes, share)
    # the random matrices carry the neighbours' row norms, so for scale_fix_rows they would BE the test: shuffle the norms
    out['random_shuffled'] = Source(fakes, share, rng.permutation(out['neighbours'].rows))
    return out, near, far


def repair_all(f, k, d, src, cache=None):
    w, cache = f.w[k], [] if cache is None else cache

    def parts():
        if not cache:
            cache.append(svd(d))
        return cache[0]

    out = {}
    for name, (eq, uses) in EQUATIONS.items():
        r = {}
        try:
            if name == 'best_volume':
                # NOT a repair: the one multiplier of the damaged tensor closest to the original, chosen by looking at it.
                # It adds no content, so it is the bar: whatever does not beat it only turned the volume up or down.
                size = float(np.vdot(d, d))
                fixed = (float(np.vdot(d, w)) / size if size else 0.0) * d
            elif name == 'twin_copy':
                alive(d)
                best = max((x for x in f.layers if x != k), key=lambda x: abs(cosine(d, f.w[x])))
                if abs(cosine(d, f.w[best])) <= TWIN:
                    raise NotApplicable('no other layer looks like this one')
                fixed, r['layer'] = f.w[best], best
            else:
                fixed = eq(d, parts, src['neighbours'])
            r.update(recovery=recovery(fixed, d, w), likeness=100 * cosine(fixed, w))
        except NotApplicable as e:
            out[name] = {'not_applicable': str(e)}
            continue
        if uses:
            for c in ('far', 'random'):
                s = src.get('random_shuffled' if c == 'random' and name == 'scale_fix_rows' else c)
                try:
                    r[c] = recovery(eq(d, parts, s), d, w) if s else None
                except NotApplicable:
                    r[c] = None
        out[name] = r
    return out


# ---------- detection: which tensor was damaged? ----------
# THE RULE, fixed before any run on a real model. For every tensor of the family, nine features. For each feature, the
# distance to the family's median, divided by 1.4826 x the median distance (never less than the floor below). The score
# is the largest of the nine. The tensor with the highest score is the suspect; above 6 it is flagged.
FLOOR = {'size': 0.02, 'zeros': 0.001, 'row_profile': 0.02, 'col_profile': 0.02, 'last_gap': 0.05, 'smallest': 0.05,
         'tails': 0.02, 'strongest': 0.05, 'levels': 0.25}
FEATURES = {'size': 'log of the typical weight', 'zeros': 'share of exact zeros',
            'row_profile': 'spread of the row norms around the family median profile',
            'col_profile': 'the same for columns', 'last_gap': 'log ratio of the two smallest singular values',
            'smallest': 'log ratio of the median and the smallest singular value', 'tails': 'log kurtosis',
            'strongest': 'log energy share of the first singular value', 'levels': 'distinct values per group of 32'}


def log_norms(n):
    return np.log(np.maximum(n, 1e-20))


def features(w, s):
    x = w.astype(np.float64)
    m2 = float((x * x).mean())
    out = {'size': 0.5 * math.log(max(m2, 1e-40)), 'zeros': float((w == 0).mean())}
    if not m2:
        return out                                            # an all-zero tensor has no shape to describe
    g = np.sort(w[:, :w.shape[1] // GROUP * GROUP].reshape(-1, GROUP), 1) if w.shape[1] >= GROUP else np.sort(w, 1)
    s = np.maximum(s.astype(np.float64), 1e-7 * float(s[0]))   # under this, float32 rounding decides
    c = x - x.mean()
    v = float((c * c).mean())
    out.update(levels=float((np.diff(g, axis=1) > 0).sum(1).mean() + 1), last_gap=float(np.log(s[-2] / s[-1])),
               smallest=float(np.log(np.median(s) / s[-1])), strongest=float(np.log(s[0] ** 2 / (s * s).sum())),
               tails=math.log(float((c ** 4).mean()) / v ** 2) if v else 0.0)
    return out


def profile_spread(logs):
    dev = logs - np.median(logs, 0)
    return (dev - np.median(dev, 1, keepdims=True)).std(1)


def detect(f, feats, rlog, clog):
    """[(score, feature that gave it)] for every layer, looking only at the tensors as they are now."""
    table = {n: [feats[k].get(n) for k in f.layers] for n in FLOOR if not n.endswith('_profile')}
    table['row_profile'], table['col_profile'] = profile_spread(rlog).tolist(), profile_spread(clog).tolist()
    best = [(0.0, 'none')] * len(f.layers)
    for n, floor in FLOOR.items():
        have = np.array([v for v in table[n] if v is not None])
        mid = np.median(have)
        unit = max(1.4826 * float(np.median(np.abs(have - mid))), floor)
        for i, v in enumerate(table[n]):
            if v is not None and abs(v - mid) / unit > best[i][0]:
                best[i] = (float(abs(v - mid) / unit), n)
    return best


def rank_of(scores, i):
    """1 = most suspect. A tie counts against the rule."""
    return 1 + sum(s[0] >= scores[i][0] for j, s in enumerate(scores) if j != i)


def detect_case(f, k, d, s=None):
    i = f.layers.index(k)
    feats = dict(f.features)
    feats[k] = features(d, svals(d) if s is None else s)
    r, c = f.rlog.copy(), f.clog.copy()
    r[i], c[i] = log_norms(row_norms(d)), log_norms(row_norms(d.T))
    now, before = detect(f, feats, r, c), detect(f, f.features, f.rlog, f.clog)
    return {'rank': rank_of(now, i), 'of': len(f.layers), 'score': now[i][0], 'feature': now[i][1],
            'flagged': now[i][0] > FLAG, 'rank_intact': rank_of(before, i), 'score_intact': before[i][0]}


# ---------- the scan: the same rule on every family of one file ----------

def scan(paths, seed=1, max_elements=1_000_000, progress=None):
    """Which tensors look damaged, as one dict. progress(tensors done, tensors in all, share of the bytes done).
    A tensor with NaN or infinite values is flagged for that alone (feature 'not_finite', no score).
    Layers are compared only with layers of the same storage type: the rule was measured on families of a single type."""
    start, say = time.time(), progress or (lambda *_: None)
    tensors = open_model(paths)
    plain = lambda name: diff.kind_of(name).removesuffix('.weight')       # the names the experiment uses: they pick the block
    fams, skipped = find_families(tensors, list(dict.fromkeys(plain(n) for n in tensors if diff.layer_of(n) is not None)))
    why, out, done = {s['name']: s['why'] for s in skipped}, [], 0
    groups = []
    for name, layers in fams.items():
        for kind in dict.fromkeys(t['type'] for t in layers.values()):
            same = {k: t for k, t in layers.items() if t['type'] == kind}
            if len(same) < MIN_LAYERS:
                why.update((t['name'], f'only {len(same)} layers of type {kind} in this family; {MIN_LAYERS} are needed') for t in same.values())
            else:
                groups.append((name, kind, same))
    total = sum(t['bytes'] for _, _, ls in groups for t in ls.values()) or 1
    count = sum(len(ls) for _, _, ls in groups)
    say(0, count, 0.0)
    for name, kind, layers in groups:
        broken, scores = [], {}
        try:
            f = Family(name, layers, seed, max_elements, broken)
            scores = dict(zip(f.layers, detect(f, f.features, f.rlog, f.clog)))
            shape = list(f.shape)
            del f
        except (RepairError, np.linalg.LinAlgError) as e:                 # too few layers left, or the values are too extreme to compute
            why.update((t['name'], str(e)) for t in layers.values())
            shape = None
        rows = [{'layer': k, 'name': t['name'], 'type': t['type'], 'score': None if k in broken else scores[k][0],
                 'feature': 'not_finite' if k in broken else scores[k][1], 'flagged': k in broken or scores[k][0] > FLAG}
                for k, t in layers.items() if k in broken or k in scores]
        if rows:
            out.append({'family': name, 'type': kind, 'dims': next(iter(layers.values()))['dims'], 'block': shape, 'layers': rows})
        done += sum(t['bytes'] for t in layers.values())
        say(sum(len(x['layers']) for x in out), count, done / total)
    seen = {x['name'] for f in out for x in f['layers']}
    left = [{'name': n, 'dims': t['dims'], 'type': t['type'], 'why': why.get(n) or (
        'outside the layers: no family to compare with' if diff.layer_of(n) is None else why.get(plain(n), 'another tensor has the same family and layer'))}
        for n, t in tensors.items() if n not in seen]
    return {'app': 'repair-equation', 'mode': 'scan', 'version': VERSION, 'files': [os.path.abspath(p) for p in paths],
            'rule': {'flag_above': FLAG, 'floors': FLOOR, 'min_layers': MIN_LAYERS, 'seed': seed, 'max_elements': max_elements},
            'families': out, 'examined': len(seen), 'flagged': sum(x['flagged'] for f in out for x in f['layers']),
            'not_examined': left, 'seconds': round(time.time() - start, 1)}


def scan_text(r):
    bad = sorted((x for f in r['families'] for x in f['layers'] if x['flagged']), key=lambda x: -(x['score'] or math.inf))
    return '\n'.join([f'{r["flagged"]} suspect tensors in {r["examined"]} examined; {len(r["not_examined"])} not examined; {r["seconds"]} s'] +
                     [f'{"-" if x["score"] is None else format(x["score"], ".1f"):>8}  {x["name"]}  {FEATURES.get(x["feature"], "NaN or infinite values")}' for x in bad])


# ---------- the run ----------

def targets(layers, how_many, chosen=None):
    if chosen:
        return [k for k in layers if k in chosen]
    inner = layers[1:-1]                                      # both neighbours exist
    idx = np.linspace(0, len(inner) - 1, min(how_many, len(inner))).round().astype(int)
    return [inner[i] for i in sorted(set(idx.tolist()))]


def signature(paths, opts):
    h = hashlib.sha256(json.dumps([VERSION, opts], sort_keys=True).encode())
    for p in paths:
        with open(p, 'rb') as fh:
            h.update(f'{os.path.basename(p)}|{os.path.getsize(p)}'.encode() + fh.read(1 << 20))
    return h.hexdigest()


def load_checkpoint(path, sign):
    done = {}
    if not path or not os.path.exists(path):
        return done
    good = 0
    with open(path, 'rb') as fh:
        for n, line in enumerate(fh):
            try:
                row = json.loads(line) if line.endswith(b'\n') else None
            except ValueError:
                row = None
            if row is None:                                   # the write that was cut by the crash
                break
            if n == 0 and row.get('sign') != sign:
                raise RepairError(f'{path} belongs to another file or other options. Use another --checkpoint name.')
            if n:
                done[row['key']] = row['data']
            good += len(line)
    with open(path, 'r+b') as fh:
        fh.truncate(good)
    return done


def run(paths, families=None, layers=5, only_layers=None, damages=None, seed=1, max_elements=1_000_000, budget_min=10.0,
        checkpoint=None, progress=None, stop_after=None):
    """Everything as one dict. stop_after=N ends after N new cases (tests use it to imitate a crash)."""
    start, say = time.time(), progress or (lambda *_: None)
    families, damages = families or FAMILIES, damages or DAMAGES
    for d in damages:
        damage(np.ones((4, 32), np.float32), d, np.random.default_rng(0))
    opts = {'families': families, 'layers': layers, 'only_layers': only_layers, 'damages': damages, 'seed': seed,
            'max_elements': max_elements}
    tensors = open_model(paths)
    fams, skipped = find_families(tensors, families)
    if not fams:
        raise RepairError('No family can be used: ' + '; '.join(f'{s["name"]}: {s["why"]}' for s in skipped[:6]))
    sign = signature(paths, opts)
    done = load_checkpoint(checkpoint, sign)
    out = None
    if checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint)), exist_ok=True)
        fresh = not os.path.exists(checkpoint) or not os.path.getsize(checkpoint)
        out = open(checkpoint, 'a', encoding='utf-8', newline='\n')
        if fresh:
            out.write(json.dumps({'sign': sign}) + '\n')

    def keep(key, data):
        done[key] = data
        if out:
            out.write(json.dumps({'key': key, 'data': data}) + '\n')
            out.flush()

    plan = {n: targets(list(ls), layers, only_layers) for n, ls in fams.items()}
    # interleaved, so that a run cut by the budget still covers every family, depth and damage type
    order = [(n, ks[i], d) for i in range(max(map(len, plan.values()))) for d in damages for n, ks in plan.items() if i < len(ks)]
    late = lambda: time.time() - start > budget_min * 60
    mem, controls, new = {}, {}, 0
    try:
        for n, k, d in [(n, None, None) for n in fams] + order:
            key = f'{n}|step0' if k is None else f'{n}|{k}|{d}'
            if key in done:
                continue
            if late() or (stop_after is not None and new >= stop_after):
                break
            if n not in mem:
                say(f'reading {n} ({len(fams[n])} layers)')
                mem[n] = Family(n, fams[n], seed, max_elements)
            f = mem[n]
            if k is None:
                keep(key, step0(f))
                continue
            rng = rng_for(seed, key)
            hurt = store(f.w[k], damage(f.w[k], d, rng), f.types[k])
            if (n, k) not in controls:                        # one set of control matrices per tensor, for all its damages
                controls = {x: v for x, v in controls.items() if x[0] != n}
                controls[n, k] = sources(f, k, rng_for(seed, n, k, 'controls'))
            src, near, far = controls[n, k]
            parts = [svd(hurt)] if hurt.any() else []
            say(key)
            keep(key, {'family': n, 'layer': k, 'damage': d, 'type': f.types[k], 'wide': f.wide, 'neighbours': near, 'far': far,
                       'through_storage': f.types[k] not in gguf_io.PACKAGE,
                       'lost': 100 * float(np.linalg.norm(hurt - f.w[k])) / max(float(np.linalg.norm(f.w[k])), 1e-30),
                       'repair': repair_all(f, k, hurt, src, parts),
                       'detect': detect_case(f, k, hurt, parts[0][1] if parts else None)})
            new += 1
    finally:
        if out:
            out.close()
    r = {'app': 'repair-equation', 'version': VERSION, 'files': [os.path.abspath(p) for p in paths], 'options': opts,
         'skipped': skipped, 'targets': plan, 'step0': [done[f'{n}|step0'] for n in fams if f'{n}|step0' in done],
         'cases': [done[f'{n}|{k}|{d}'] for n, k, d in order if f'{n}|{k}|{d}' in done], 'planned': len(order)}
    r['complete'] = len(r['cases']) == len(order) and len(r['step0']) == len(fams)
    r['summary'] = summarize(r)
    r['seconds_this_session'] = round(time.time() - start, 1)
    return r


# ---------- what it means ----------

def stats(values):
    v = [x for x in values if x is not None]
    return {'mean': float(np.mean(v)), 'sd': float(np.std(v)), 'n': len(v)} if v else None


def verdict(mean, floor):
    """`floor` = recovery of best_volume: against noise, just turning the tensor down already 'recovers' a lot."""
    if mean < -REAL:
        return 'harmful'
    if mean < REAL:
        return 'nothing'
    if mean - floor < REAL:
        return 'illusory'
    return 'repairs' if mean >= WORTH else 'partial'


def summarize(r):
    repair, detection = [], []
    for d in r['options']['damages']:
        cs = [c for c in r['cases'] if c['damage'] == d]
        if not cs:
            continue
        for eq in EQUATIONS:
            got = [c for c in cs if 'recovery' in c['repair'][eq]]
            row = {'damage': d, 'equation': eq, 'n': len(got), 'not_applicable': len(cs) - len(got)}
            if got:
                row.update(recovery=stats(c['repair'][eq]['recovery'] for c in got), far=stats(c['repair'][eq].get('far') for c in got),
                           random=stats(c['repair'][eq].get('random') for c in got),
                           volume=stats(c['repair']['best_volume']['recovery'] for c in got),  # on the same tensors
                           likeness=stats(c['repair'][eq]['likeness'] for c in got),
                           likeness_before=stats(c['repair']['nothing']['likeness'] for c in got))
                m = row['recovery']['mean']
                row['verdict'] = 'reference' if eq in ('nothing', 'erase', 'best_volume') else verdict(m, row['volume']['mean'])
                if EQUATIONS[eq][1]:
                    best = [row[c]['mean'] for c in ('far', 'random') if row[c]]
                    row['neighbours_matter'] = bool(best) and m - max(best) >= REAL
            else:
                row['why'] = sorted({c['repair'][eq]['not_applicable'] for c in cs})
            repair.append(row)
        for group, xs in ((d, cs),) if d != 'direction' else (
                (d, cs), ('direction, rows <= columns', [c for c in cs if c['wide']]),
                ('direction, rows > columns', [c for c in cs if not c['wide']])):
            if xs:
                top = 100 * float(np.mean([c['detect']['rank'] == 1 for c in xs]))
                fired = [c['detect']['feature'] for c in xs if c['detect']['rank'] == 1]
                detection.append({
                    'damage': group, 'n': len(xs), 'hits': sum(c['detect']['rank'] == 1 for c in xs), 'top1': top,
                    'chance': 100 * float(np.mean([1 / c['detect']['of'] for c in xs])),
                    'top1_intact': 100 * float(np.mean([c['detect']['rank_intact'] == 1 for c in xs])),
                    'mean_rank': float(np.mean([c['detect']['rank'] for c in xs])),
                    'chance_rank': float(np.mean([(c['detect']['of'] + 1) / 2 for c in xs])),
                    'flagged': 100 * float(np.mean([c['detect']['flagged'] for c in xs])),
                    'feature': max(sorted(set(fired)), key=fired.count) if fired else None,
                    'verdict': 'found' if top >= DETECT else 'missed' if top < 30 else 'sometimes'})
    intact = [dict(x, family=s['family']) for s in r['step0'] for x in s['intact_scores']]
    alarms = [x for x in intact if x['score'] > FLAG]
    s = {'repair': repair, 'detection': detection, 'false_alarms': {'flagged': alarms, 'intact': len(intact),
         'percent': 100 * len(alarms) / len(intact) if intact else None}}
    s['predictions'] = check_predictions(s)
    s['worth_repair'] = sorted({x['damage'] for x in repair if x.get('verdict') == 'repairs'})
    s['worth_scanner'] = [x['damage'] for x in detection if x['top1'] >= DETECT]
    return s


def check_predictions(s):
    cell = {(x['damage'], x['equation']): x for x in s['repair'] if x['n']}
    top = {x['damage']: x['top1'] for x in s['detection']}

    def best(d, eqs):
        v = [cell[d, e]['recovery']['mean'] for e in eqs if (d, e) in cell]
        return max(v) if v else None

    others = [x['recovery']['mean'] for x in s['repair'] if x.get('verdict') in ('repairs', 'partial') and x['damage'] != 'scale']
    tested = any(x['damage'] != 'scale' for x in s['repair'])
    gross = [top[d] for d in ('zero', 'noise:3', 'scale') if d in top]
    got = {'content': best('zero', ('neighbor_mean', 'neighbor_copy', 'neighbor_fit')),
           'scale': best('scale', ('scale_fix_rows', 'scale_fix_cols')),
           'only_scale': max(others, default=0.0) if tested else None,
           'gross': min(gross) if len(gross) == 3 else None, 'weak': top.get('noise:0.3'),
           'direction_found': top.get('direction'), 'direction_refill': best('direction', ('direction_refill',))}
    out = []
    for key, text, sign, limit in PREDICTIONS:
        v = got[key]
        out.append({'key': key, 'text': text, 'limit': limit, 'measured': v,
                    'result': 'not measured' if v is None else 'held' if (v < limit if sign == '<' else v > limit) else 'contradicted'})
    return out


# ---------- what people read ----------

NAMES = {'zero': 'whole tensor zeroed', 'scale': 'each row times 0.5 to 2', 'direction': 'one output direction removed',
         'rows:0.01': '1% of the rows zeroed', 'rows:0.1': '10% of the rows zeroed'}
TONE = {'repairs': 'good', 'partial': 'warn', 'illusory': 'warn', 'nothing': 'plain', 'harmful': 'bad', 'reference': 'plain',
        'found': 'good', 'sometimes': 'warn', 'missed': 'bad', 'held': 'good', 'contradicted': 'bad', 'not measured': 'plain'}


def label(d):
    kind, _, level = d.partition(':')
    return NAMES.get(d) or {'noise': f'noise of {level} deviation' + 's' * (level != '1'), 'precision': f'rounded to {level} bits'}.get(kind, d)


def num(x):
    return '-' if x is None else str(round(x))


def spread(x):
    return '-' if x is None else f'{num(x["mean"])} ± {num(x["sd"])}'


def headline(r):
    s = r['summary']
    a = ('Repair without the original: worth building for ' + ', '.join(label(d) for d in s['worth_repair']) + '.' if s['worth_repair']
         else 'Repair without the original: no damage type reached a real recovery of 50. Copying from the original stays the only repair.')
    b = ('Finding the damage without the original: works for ' + '; '.join(label(d) for d in s['worth_scanner']) + '.' if s['worth_scanner']
         else 'Finding the damage without the original: no damage type reached 80.')
    fa = s['false_alarms']['percent']
    return a, b, f'On the intact file the same rule wrongly flags {num(fa)} of every 100 tensors.' if fa is not None else ''


def html(r):
    s = r['summary']
    a, b, c = headline(r)
    done = f'{len(r["cases"])} of {r["planned"]} cases'
    blocks = [('verdict', 'Repair', a, 'good' if s['worth_repair'] else 'bad'),
              ('verdict', 'Detection', f'{b} {c}', 'good' if s['worth_scanner'] else 'bad')]
    if not r['complete']:
        blocks.append(('verdict', 'Incomplete', f'{done}. The budget ended first. Run the same command again to continue.', 'warn'))
    blocks.append(('table', 'Predictions written before the run', ['Prediction', 'Measured', 'Result'],
                   [[p['text'], num(p['measured']), (p['result'], TONE[p['result']])] for p in s['predictions']]))
    pair = lambda x, m, k=100: f'{num(k * x["neighbours"][m]["mean"])} | {num(k * x["far"][m]["mean"])}'
    rows = []
    for x in r['step0']:
        gain = max(abs(x['neighbours'][m]['mean']) - abs(x['far'][m]['mean']) for m in ('cosine', 'best_match_rows', 'best_match_cols'))
        lag = x['best_lag']
        rows.append([x['family'], f'{len(x["layers"])}, {x["neighbour_distance"]:.0f} apart', pair(x, 'cosine'), pair(x, 'row_norms'),
                     pair(x, 'col_norms'), pair(x, 'left_subspace') + f' | {100 * x["chance_left"]:.0f}',
                     pair(x, 'right_subspace') + f' | {100 * x["chance_right"]:.0f}', pair(x, 'best_match_rows'), pair(x, 'best_match_cols'),
                     f'{100 * lag["cosine"]:.0f} at {lag["family_steps"]} steps; {len(x["copies"])} pairs' if lag else '-',
                     ('alike', 'good') if gain >= .5 else ('slightly', 'warn') if gain >= .1 else ('unrelated', 'plain')])
    blocks += [('table', 'Step 0: are neighbouring layers alike? (neighbours | far layers | chance, 0 to 100)',
                ['Family', 'Layers', 'Same weights', 'Row sizes', 'Column sizes', 'Top output directions', 'Top input directions',
                 'Best row match', 'Best column match', 'Copies at a distance', 'Verdict'], rows),
               ('text', 'How to read step 0', '100 means identical. The number after the bar is the same measure between layers far apart: '
                'only what passes it belongs to being neighbours. "Best match" ignores the order of rows or columns. '
                f'"Copies at a distance" gives the most similar regular distance and the pairs above {100 * TWIN:.0f}.')]
    for d in dict.fromkeys(x['damage'] for x in s['repair']):
        rows = []
        for x in (x for x in s['repair'] if x['damage'] == d):
            if not x['n']:
                rows.append([x['equation'], 'not applicable', '', '', '', '', '', '0', '; '.join(x['why'])])
                continue
            matter = {True: 'yes', False: 'no', None: '-'}[x.get('neighbours_matter')]
            rows.append([x['equation'], spread(x['recovery']), num(x['volume']['mean']), spread(x['far']), spread(x['random']),
                         f'{num(x["likeness_before"]["mean"])} to {num(x["likeness"]["mean"])}', matter, x['n'], (x['verdict'], TONE[x['verdict']])])
        blocks.append(('table', f'Recovery, {label(d)}', ['Equation', 'Recovered', 'Reference: volume only', 'Control: far layers',
                       'Control: random matrix', 'Likeness to the original', 'Do neighbours matter?', 'Tensors', 'Verdict'], rows))
    blocks += [('text', 'How to read recovery', '0 = nothing came back. 100 = equal to the original. Below 0 = the repair made it worse. '
                '"Volume only" multiplies the damaged tensor by the one number closest to the original. It returns no content, yet scores high '
                'against noise. A repair that does not beat it by 10 is "illusory". It looks at the original, so it is a bar, not a repair.'
                ' Erase throws the tensor away. Likeness is the cosine with the original, before and after.'),
               ('table', 'Detection: which tensor was damaged?', ['Damage', 'Found first', 'Chance', 'Same tensor first when intact',
                'Mean position', 'Position by chance', 'Flagged', 'Clue that worked', 'Verdict'],
                [[label(x['damage']), f'{x["top1"]:.0f} ({x["hits"]} of {x["n"]})', num(x['chance']), num(x['top1_intact']), f'{x["mean_rank"]:.1f}',
                  f'{x["chance_rank"]:.1f}', num(x['flagged']), FEATURES.get(x['feature'], '-'), (x['verdict'], TONE[x['verdict']])] for x in s['detection']])]
    fa = s['false_alarms']
    blocks.append(('table', f'False alarms: intact tensors the rule flags ({len(fa["flagged"])} of {fa["intact"]})', ['Family', 'Layer', 'Score', 'Clue'],
                   [[x['family'], x['layer'], f'{x["score"]:.1f} (limit {FLAG:.0f})', FEATURES.get(x['feature'], '-')] for x in fa['flagged']]))
    blocks += [('table', 'Tensors used', ['Family', 'Storage', 'Full size', 'Part of it used', 'Damaged layers'],
                [[x['family'], ', '.join(x['types']), f'{x["dims"][1]} x {x["dims"][0]}', f'{100 * x["elements_used"]:.0f} of 100',
                  ', '.join(map(str, r['targets'][x['family']]))] for x in r['step0']]),
               ('table', f'Left out ({len(r["skipped"])})', ['Name', 'Why'], [[x['name'], x['why']] for x in r['skipped']]),
               ('text', 'What this does not answer', 'This measures distance between weights, not what the model answers. A repair that looks good '
                'here may still not bring the behaviour back; only running the model tells. Damage happened inside a block of each tensor. '
                'Removing a direction chosen by training may differ from the random direction used here.')]
    raw = sum(not c['through_storage'] for c in r['cases'])
    if raw:
        blocks.append(('text', 'Storage step skipped', f'{raw} cases use a storage type with no encoder here: their damage was not rounded as a file would.'))
    return report.page('Can damaged weights be found and repaired without the original?',
                       f'{", ".join(os.path.basename(p) for p in r["files"])} - {done} - seed {r["options"]["seed"]}', blocks)


def text(r):
    s = r['summary']
    out = [f'{len(r["cases"])} of {r["planned"]} cases, {r["seconds_this_session"]} s in this session']
    out += list(headline(r)) + ['', f'{"damage":<34}{"best real repair":<18}{"recovered":>10}{"volume":>8}{"far":>6}   {"found first":>11}{"chance":>8}']
    top = {x['damage']: x for x in s['detection']}
    for d in dict.fromkeys(x['damage'] for x in s['repair']):
        good = [x for x in s['repair'] if x['damage'] == d and x.get('verdict') in ('repairs', 'partial')]
        x = max(good, key=lambda x: x['recovery']['mean']) if good else None
        out.append(f'{label(d):<34}{x["equation"] if x else "none":<18}{num(x and x["recovery"]["mean"]):>10}{num(x and x["volume"]["mean"]):>8}'
                   f'{num(x and x["far"] and x["far"]["mean"]):>6}   {num(top[d]["top1"]):>11}{num(top[d]["chance"]):>8}')
    out += [''] + [f'{p["result"]:<13} {p["text"]} (measured {num(p["measured"])})' for p in s['predictions']]
    if r['skipped']:
        out += ['', f'Left out: {len(r["skipped"])}. First: {r["skipped"][0]["name"]}: {r["skipped"][0]["why"]}']
    return '\n'.join(out)


def write(path, content):
    with open(path + '.tmp', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(content)
    os.replace(path + '.tmp', path)


def main(argv=None):
    p = argparse.ArgumentParser(description='Can a damaged weight tensor be found and repaired without the original file?')
    p.add_argument('model', nargs='+', help='one intact GGUF; every part when it is split')
    p.add_argument('--name', default='result', help='name of the output files')
    p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'), help='output folder')
    p.add_argument('--families', default=','.join(FAMILIES), help='tensor families, separated by commas')
    p.add_argument('--layers', type=int, default=5, help='damaged layers per family, spread over the depth')
    p.add_argument('--only-layers', help='exact layers to damage, separated by commas')
    p.add_argument('--damages', default=','.join(DAMAGES))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--max-elements', type=int, default=1_000_000, help='larger tensors are cut to a block of this size')
    p.add_argument('--budget-min', type=float, default=10.0, help='no new case starts after this many minutes')
    p.add_argument('--checkpoint', help='partial results; the same command resumes')
    p.add_argument('--scan', action='store_true', help='only look for damaged tensors, in every family; --out is then the JSON file')
    a = p.parse_args(argv)
    if a.scan and not a.out.endswith('.json'):
        p.error('--scan needs --out FILE.json')
    try:
        if a.scan:
            r = scan(a.model, a.seed, a.max_elements, lambda k, n, x: print(f'{k} of {n} tensors examined ({100 * x:.1f}% of the bytes)', file=sys.stderr, flush=True))
            write(a.out, json.dumps(r, indent=1))
            print(scan_text(r))
            return 0
        r = run(a.model, a.families.split(','), a.layers, [int(x) for x in a.only_layers.split(',')] if a.only_layers else None,
                a.damages.split(','), a.seed, a.max_elements, a.budget_min, a.checkpoint, lambda m: print(m, file=sys.stderr, flush=True))
        os.makedirs(a.out, exist_ok=True)
        write(os.path.join(a.out, a.name + '.json'), json.dumps(r, indent=1))
        write(os.path.join(a.out, a.name + '-report.html'), html(r))
    except (RepairError, gguf_io.GgufError, OSError) as e:
        print(f'Error: {e}', file=sys.stderr)
        return 2
    print(text(r))
    print(f'\n{os.path.join(a.out, a.name)}.json and -report.html')
    return 0 if r['complete'] else 3


if __name__ == '__main__':
    sys.exit(main())
