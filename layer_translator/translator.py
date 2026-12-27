"""Layer translator: from the state after a layer to the vector the output of the model reads. CPU only.

The sums are those of layer_translator/translator.py of 27/12, unchanged: only the fit comes out of one_layer too, and the
row of the report is apart, because the panel does one layer at a time and goes on from where it stopped.
"""
import numpy as np

LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


class Output:
    """The output of the model. `mix` takes a whole state to the vector (hidden) that `O` turns into words."""

    def __init__(self, N, A, B, O):
        self.N, self.A, self.B, self.O = (np.asarray(x, np.float32) for x in (N, A, B, O))
        self.streams = self.N.size // self.O.shape[1]

    def mix(self, H):
        h = np.asarray(H, np.float32).reshape(len(H), self.streams, -1)
        x = (h / np.sqrt((h * h).mean(2, keepdims=True) + 1e-6) * self.N.reshape(self.streams, -1)).reshape(len(H), -1)
        sig = lambda v: 1 / (1 + np.exp(-np.clip(v, -80, 80)))
        y = x @ self.A.T / self.streams
        return (x * sig((y * sig(y)) @ self.B.T)).reshape(h.shape).mean(1)

    def words(self, Y, k=1):
        """The k best words of each vector, best first."""
        out = []
        for i in range(0, len(Y), 128):
            z = np.asarray(Y[i:i + 128], np.float32) @ self.O.T
            top = np.argpartition(-z, k - 1, 1)[:, :k]
            out.append(np.take_along_axis(top, np.argsort(-np.take_along_axis(z, top, 1), 1), 1))
        return np.concatenate(out)

    def score(self, Y, target):
        """Per row: rank of the target word (0 = first) and the log of the chance given to it."""
        rank, ln = [], []
        for i in range(0, len(Y), 128):
            z, t = np.asarray(Y[i:i + 128], np.float32) @ self.O.T, target[i:i + 128]
            z -= z.max(1, keepdims=True)
            own = z[np.arange(len(z)), t]
            rank.append((z > own[:, None]).sum(1))
            ln.append(own - np.log(np.exp(z).sum(1)))
        return np.concatenate(rank), np.concatenate(ln)


def features(H, streams):
    """The state as the layers read it: each stream over its own size."""
    h = np.asarray(H, np.float32).reshape(len(H), streams, -1)
    return (h / np.sqrt((h * h).mean(2, keepdims=True) + 1e-6)).reshape(len(H), -1)


class Ridge:
    """One centred kernel, any number of targets and brakes."""

    def __init__(self, X):
        self.mean = X.mean(0)
        self.X = X - self.mean
        self.K = (self.X @ self.X.T).astype(np.float64)
        self.size = np.trace(self.K) / len(X)

    def fit(self, Y, lam):
        my = Y.mean(0)
        a = np.linalg.solve(self.K + lam * self.size * np.eye(len(self.K)), (Y - my).astype(np.float64))
        w = self.X.T @ a.astype(np.float32)
        return lambda Z: my + (Z - self.mean) @ w, w, my


def inside_kind(rng, kind):
    """A permutation that never leaves the kind of the text."""
    p = np.arange(len(kind))
    for k in np.unique(kind):
        i = np.flatnonzero(kind == k)
        p[i] = rng.permutation(i)
    return p


def interval(diff, doc, rng, times=2000):
    """95% interval of the mean difference, drawing whole documents."""
    _, i = np.unique(doc, return_inverse=True)
    s, n = np.bincount(i, diff), np.bincount(i)
    d = rng.integers(0, len(n), (times, len(n)))
    return [float(x) for x in np.quantile(s[d].sum(1) / n[d].sum(1), (0.025, 0.975))]


def one_layer(out, H, Y, target, part, kind, falses, seed=0):
    """Fit on train, brake chosen on choose, fitted again on both, scored on test."""
    X = features(H, out.streams)
    tr, ch, te = (part == p for p in ("train", "choose", "test"))
    r = Ridge(X[tr])
    lam = max(LAMBDAS, key=lambda v: out.score(r.fit(Y[tr], v)[0](X[ch]), target[ch])[1].mean())
    both = tr | ch
    r = Ridge(X[both])
    fit, w, my = r.fit(Y[both], lam)
    res = {"lam": lam, "translator": out.score(fit(X[te]), target[te]), "direct": out.score(out.mix(H[te]), target[te]), "false": [], "fit": (w, my, r.mean)}
    rng = np.random.default_rng(seed)
    for _ in range(falses):
        res["false"].append(out.score(r.fit(Y[both][inside_kind(rng, kind[both])], lam)[0](X[te]), target[te]))
    return res


def hit(score):
    return (score[0] == 0).astype(float)


def row(layer, r, start, kind, doc, rng):
    """One line of the report. `r` is what one_layer gives, `start` the hits of layer 0; kind and doc are of the test texts."""
    a = hit(r["translator"])
    x = {"layer": layer, "lam": r["lam"], "translator": a.mean(), "top10": (r["translator"][0] < 10).mean(), "ln": r["translator"][1].mean(),
         "direct": hit(r["direct"]).mean(), "above_start": interval(a - start, doc, rng),
         "false": max((hit(f).mean() for f in r["false"]), default=None),
         "above_false": min((interval(a - hit(f), doc, rng) for f in r["false"]), default=None),
         "by_kind": {k: [a[kind == k].mean(), int((kind == k).sum())] for k in np.unique(kind)}}
    x["readable"] = bool(x["above_start"][0] > 0 and (x["above_false"] is None or x["above_false"][0] > 0))
    return x


def summary(rows):
    """Where the next word becomes readable for good, and where the score is half of the last layer's."""
    rows = sorted(rows, key=lambda x: x["layer"])
    return {"first_readable": next((rows[i]["layer"] for i in range(len(rows)) if all(x["readable"] for x in rows[i:])), None),
            "half_way": next((x["layer"] for x in rows if x["translator"] >= rows[-1]["translator"] / 2), None)}
