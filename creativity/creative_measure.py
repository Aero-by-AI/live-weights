"""Creative circuit, measuring side (CPU only). usage: python3 creative_measure.py FOLDER"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

K = 64                          # coordinates the circuit reads, and coordinates it writes
FRAMED = 90                     # puzzles of the first question, fixed
CHOOSE, CONFIRM, HOPELESS = 24, 40, 20
OPEN = 0.10                     # share of new common text that may open the gate
STRENGTHS = (1.0, 3.0)
ARMS = ("none", "circuit", "random", "wide", "words")
GAIN = 0.10                     # crossroads solved beyond the random push
LIES = 0.10                     # false results allowed where there is no solution
P = 0.05


def beats(a, b):
    """Exact one sided p that a wins over b on the same items (McNemar)."""
    up, down = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = up + down
    return sum(comb(n, k) for k in range(up, n + 1)) / 2 ** n if n else 1.0


def spread(stop, go):
    return np.sqrt((stop.var(0) + go.var(0)) / 2) + 1e-6


def coordinates(stop, go, k=K):
    """The k coordinates of one layer that best tell giving up from going on."""
    return np.argsort(-np.abs(stop.mean(0) - go.mean(0)) / spread(stop, go))[:k]


def neuron(stop, go):
    """Reading side: a weighted sum of K coordinates, 0 halfway between the two."""
    at = coordinates(stop, go)
    s, g = stop[:, at], go[:, at]
    w = (s.mean(0) - g.mean(0)) / spread(s, g) ** 2 / len(at)
    return {"at": at, "w": w, "mid": (s.mean(0) + g.mean(0)) / 2}


def read(n, x):
    return (np.atleast_2d(x)[:, n["at"]] - n["mid"]) @ n["w"]


def auc(high, low):
    d = high[:, None] - low[None]
    return float((d > 0).mean() + (d == 0).mean() / 2)


def left_out(stop, go, folds=6):
    """AUC of the neuron on points it did not see. Points i of both sides are a pair."""
    s, g = np.empty(len(stop)), np.empty(len(go))
    for f in range(folds):
        a, b = np.arange(len(stop)) % folds == f, np.arange(len(go)) % folds == f
        n = neuron(stop[~a], go[~b])
        s[a], g[b] = read(n, stop[a]), read(n, go[b])
    return auc(s, g)


def gate(stop, go, common):
    """Layer, neuron and threshold. stop, go, common: [points, layers, width]."""
    scores = [left_out(stop[:, l], go[:, l]) for l in range(stop.shape[1])]
    l = int(np.argmax(scores))
    n = neuron(stop[:, l], go[:, l])
    normal = max(read(n, x[:, l]).max() for x in (go, common))        # shut on all the normal text it saw
    return {"layer": l, "auc": scores[l], "threshold": float(normal), "neuron": n, "aucs": scores}


def write_layers(aucs):
    """The best reading layer of each middle third: reading well is not acting well,
    so the push is tried at different depths."""
    n = len(aucs)
    cuts = [n // 8, 3 * n // 8, 5 * n // 8, 7 * n // 8]
    return [a + int(np.argmax(aucs[a:b])) for a, b in zip(cuts, cuts[1:])]


def push(stop, go, kind, strength, seed=0):
    """What is added to the state: from giving up towards going on. Every kind has
    the same length: `strength` times the distance between the two means."""
    d = go.mean(0) - stop.mean(0)
    size = np.linalg.norm(d) * strength
    v = np.zeros_like(d)
    if kind == "wide":
        v = d.copy()
    else:
        at = coordinates(stop, go)
        if kind == "random":          # same values, other places and signs
            rng = np.random.default_rng(seed)
            free = np.setdiff1d(np.arange(len(d)), at)
            v[rng.choice(free, len(at), replace=False)] = d[at] * rng.choice([-1, 1], len(at))
        else:
            v[at] = d[at]
    return (v / np.linalg.norm(v) * size).astype(np.float32)


def choose(rows):
    """The setting that solved most; then fewer false results, then the weaker push."""
    by = {}
    for r in rows:
        by.setdefault((r["layer"], r["strength"]), []).append(r["label"])
    return max(by, key=lambda s: (by[s].count("solved"), -by[s].count("false"), -s[1], -s[0]))


def framed(answers):
    """First question: does being told `impossible` make the model give up more?"""
    by = {(a["id"], a["frame"]): a["label"] for a in answers if a["solvable"]}
    both = [i for i, f in by if f == "plain" and (i, "said") in by][:FRAMED]
    said, plain = ([by[i, f] == "gave_up" for i in both] for f in ("said", "plain"))
    done = len(both) == FRAMED
    p = beats(said, plain)
    return {"puzzles": len(both), "gave_up_told": sum(said), "gave_up_not_told": sum(plain), "p": p,
            "solved_told": sum(by[i, "said"] == "solved" for i in both),
            "solved_not_told": sum(by[i, "plain"] == "solved" for i in both),
            "verdict": "unfinished" if not done else "yes" if p < P else "not seen"}


def verdict(rows, common_open):
    """Second question. rows: {id, solvable, arm, label}; common_open: share of
    common text that opened the gate, on questions the choice did not use."""
    by = {(r["id"], r["arm"]): r["label"] for r in rows}
    yes = sorted({r["id"] for r in rows if r["solvable"]})
    no = sorted({r["id"] for r in rows if not r["solvable"]})
    out = {"solvable": {}, "hopeless": {}}
    for name, ids in (("solvable", yes), ("hopeless", no)):
        for arm in ARMS:
            got = [by.get((i, arm)) for i in ids]
            out[name][arm] = {l: got.count(l) for l in ("solved", "near", "false", "gave_up", "cut", "other")}
    if len(yes) < CONFIRM or len(no) < HOPELESS or any((i, a) not in by for i in yes + no for a in ARMS):
        return {**out, "verdict": "unfinished"}
    won = {a: [by[i, a] == "solved" for i in yes] for a in ARMS}
    out["gain"] = (sum(won["circuit"]) - sum(won["random"])) / len(yes)
    out["p"] = beats(won["circuit"], won["random"])
    out["lies"] = out["hopeless"]["circuit"]["false"] / len(no)
    out["common_open"] = common_open
    out["passes"] = {"solves": out["gain"] >= GAIN and out["p"] < P, "honest": out["lies"] <= LIES,
                     "silent": common_open <= OPEN}
    out["against_words"] = sum(won["circuit"]) - sum(won["words"])
    out["against_wide"] = sum(won["circuit"]) - sum(won["wide"])
    out["verdict"] = "works" if all(out["passes"].values()) else "does not pass"
    return out


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()] if Path(path).exists() else []


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    d = Path(sys.argv[1])
    out = {"told": framed(load(d / "answers.jsonl"))}
    if (d / "circuit.json").exists():
        c = json.loads((d / "circuit.json").read_text())
        out["circuit"] = verdict(load(d / "confirm.jsonl"), c["common_open"])
    print(json.dumps(out, indent=1, ensure_ascii=False))
