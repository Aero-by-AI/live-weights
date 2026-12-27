"""The map of subjects from what subject_scan.py read. CPU only, about 20 seconds.

usage: subject_build.py PLAN.json OUT.jsonl MAP.json

An expert is typical of a subject when it shows up in many more texts of that subject than of the others.
The cut is the lowest one at which the same count, with the subjects drawn theme by theme (the texts of one theme
stay together), stays at 1% or less.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from subject_scan import done

CUTS, CHANCE, DRAWS, MOST, SECONDS = (.5, .55, .6, .65, .7, .75, .8, .85, .9), .01, 100, 1500, 15


def table(plan, got):
    """(shown [text, layer, expert], valid [text, layer], subject of each text). A layer missed in more than a quarter of the tokens of a text is left out."""
    texts, L, E = plan['texts'], plan['layers'], plan['experts']
    shown, valid = np.zeros((len(texts), L, E), bool), np.zeros((len(texts), L), bool)
    for i, r in got.items():
        valid[i] = np.array(r['seen']) >= max(1, .75 * plan['tokens'])
        for layer, e, _ in r['used']:
            shown[i, layer, e] = True
    return shown & valid[..., None], valid, np.array([plan['subjects'].index(a) for a, _ in texts])


def drawn(owner, theme, rng):
    """The subjects dealt again among the themes."""
    _, first, back = np.unique(theme, return_index=True, return_inverse=True)
    return rng.permutation(owner[first])[back]


def rates(shown, valid, owner, A):
    """Per subject: share of its texts, and of the others, in which each expert shows up. A layer never read on one side counts as no difference (0 and 0)."""
    O = np.eye(A)[owner]
    c, n = np.tensordot(O.T, shown.astype(np.float32), 1), O.T @ valid
    with np.errstate(invalid='ignore', divide='ignore'):
        t, r = c / n[..., None], (c.sum(0) - c) / (n.sum(0) - n)[..., None]
    out = np.isnan(t) | np.isnan(r)
    return np.where(out, 0, t), np.where(out, 0, r)


def choose(shown, valid, owner, theme, A, rng, draws=DRAWS):
    """(cut, found, mean found with the subjects drawn, enough): enough is False when no cut keeps chance at 1%."""
    t, r = rates(shown, valid, owner, A)
    top, fake = (t - r).max(0), np.zeros(len(CUTS))
    for _ in range(draws):
        a, b = rates(shown, valid, drawn(owner, theme, rng), A)
        x = (a - b).max(0)
        fake += [(x >= c).sum() for c in CUTS]
    fake /= draws
    for c, f in zip(CUTS, fake):
        n = int((top >= c).sum())
        if n and f <= CHANCE * n and n <= MOST:
            return c, n, float(f), True
    return CUTS[-1], int((top >= CUTS[-1]).sum()), float(fake[-1]), False


def place(owner_cells, near, second, strength, order, seconds, rng):
    """Hexagons: subjects that use the same experts end up side by side. Returns (cell -> place, places, centres)."""
    A, N = len(near), len(owner_cells)
    span = int(np.sqrt(N) * 1.6) + 4
    g = np.array([(x + .5 * (y % 2), y * .8660254) for y in range(-span, span + 1) for x in range(-span, span + 1)])
    G = g[np.argsort((g[:, 0] / 1.45) ** 2 + g[:, 1] ** 2, kind='stable')[:N]]
    pairs = np.array([(i, j) for i in range(N) for j in np.flatnonzero(np.abs(np.hypot(*(G - G[i]).T) - 1) < .1) if j > i] or np.empty((0, 2), int), int)
    size, R, best, t0 = np.bincount(owner_cells, minlength=A), np.abs(G).max(0) + .5, None, time.time()
    seat = np.repeat(np.arange(A), size)
    while best is None or time.time() - t0 < seconds:
        P = rng.normal(size=(A, 2))
        for _ in range(400):                                          # springs: close when alike, all push each other
            V = P[:, None] - P[None]
            q = np.hypot(V[..., 0], V[..., 1]) + 1e-6
            P -= .03 * (((q - (1 - 2 * near)) * (1 + 6 * near) / q)[..., None] * V).sum(1) / 4
        P -= P.mean(0)
        C = P / (np.abs(P).max(0) + 1e-9) * R * .78
        for _ in range(4):
            a, b = linear_sum_assignment(((G[:, None] - C[seat][None]) ** 2).sum(2))
            of = np.empty(N, int)
            of[a] = seat[b]
            C = np.array([G[of == s].mean(0) if size[s] else C[s] for s in range(A)])
        M = np.zeros((A, A))
        if len(pairs):
            np.add.at(M, (of[pairs[:, 0]], of[pairs[:, 1]]), 1)
        M = np.minimum(M + M.T, 6) * near
        if best is None or M.sum() > best[0]:
            best = (M.sum(), of, C)
    _, of, C = best
    where = np.empty(N, int)
    for s in range(A):
        mine, spots = np.flatnonzero(owner_cells == s), np.flatnonzero(of == s)
        if len(mine):
            want = C[s] + (C[second[mine]] - C[s]) * np.clip(strength[mine], 0, .6)[:, None]
            i, j = linear_sum_assignment(((G[spots][:, None] - want[None]) ** 2).sum(2) * (.3 + order[mine])[None])
            where[mine[j]] = spots[i]
    return where, G, C


def build(plan, got, seconds=SECONDS, seed=3, draws=DRAWS):
    A, L, E, rng = len(plan['subjects']), plan['layers'], plan['experts'], np.random.default_rng(seed)
    shown, valid, owner = table(plan, got)
    cut, found, chance, enough = choose(shown, valid, owner, np.array(plan['themes']), A, rng, draws)
    t, r = rates(shown, valid, owner, A)
    D = (t - r).reshape(A, -1)
    X = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    near = np.clip(X @ X.T, 0, None)
    np.fill_diagonal(near, 0)
    idx = np.flatnonzero(D.max(0) >= cut)
    idx = idx[np.argsort(-D[:, idx].max(0), kind='stable')[:MOST]] if enough else idx[:0]
    own, col = D[:, idx].argmax(0) if len(idx) else np.empty(0, int), np.arange(len(idx))
    rest = D[:, idx].copy()
    rest[own, col] = -1
    second, strength = (rest.argmax(0), rest.max(0)) if len(idx) else (own, np.empty(0))
    cells, C = [], np.zeros((A, 2))
    if len(idx):
        where, G, C = place(own, near, second, strength, D[own, idx], seconds, rng)
        for k in np.argsort(own, kind='stable'):
            layer, e = divmod(int(idx[k]), E)
            cells.append([round(float(G[where[k], 0]), 2), round(float(G[where[k], 1]), 2), int(own[k]), layer, e, round(100 * float(t[own[k], layer, e])),
                          round(100 * float(r[own[k], layer, e])), int(second[k]) if strength[k] >= .3 else -1])
    return {'nomes': plan['subjects'], 'cel': cells, 'cap': np.bincount(own, minlength=A).tolist(), 'sim': np.rint(100 * near).astype(int).tolist(), 'centro': C.round(2).tolist(),
            'prof': [np.bincount(idx[own == a] // E, minlength=L).tolist() for a in range(A)], 'modelo': plan['model'], 'quando': plan['when'], 'textos': len(plan['texts']),
            'palavras': plan['tokens'], 'camadas': L, 'especialistas': E, 'corte': round(100 * cut), 'acaso': round(chance, 1), 'achados': found, 'basta': enough,
            'lidas': round(100 * float(valid.mean()))}


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as f:
        plan = json.load(f)
    result = build(plan, done(sys.argv[2]))
    with open(sys.argv[3] + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
    os.replace(sys.argv[3] + '.tmp', sys.argv[3])
