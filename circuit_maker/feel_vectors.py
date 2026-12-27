"""The direction of each feeling in every layer: its centre minus the mean of all of them, from the
stories, one per feeling at a time: states.npy [stories, layers, width], one state per story.
usage: python feel_vectors.py FOLDER_WITH_STATES OUT     writes OUT/layer-NN.npz, one small file per layer

names       the feelings
directions  [feelings, width]
size        mean length of a state of that layer: the strength of a push is a share of it
"""
import json
import os
import sys

import numpy as np


def make(folder, out, step=lambda k, n: None):
    """Reads the states once, story by story, without loading the file."""
    with open(os.path.join(folder, "stories.json"), encoding="utf-8") as f:
        said = [s["feeling"] for s in json.load(f)]
    X = np.load(os.path.join(folder, "states.npy"), mmap_mode="r")
    if X.ndim != 3 or len(X) != len(said):
        raise SystemExit("states.npy e stories.json não combinam: %s estados e %d histórias." % (X.shape, len(said)))
    names = list(dict.fromkeys(said))
    total, size = np.zeros((len(names), *X.shape[1:])), np.zeros(X.shape[1])
    for i, feeling in enumerate(said):
        x = np.asarray(X[i], np.float64)
        total[names.index(feeling)] += x
        size += np.linalg.norm(x, axis=1)
        if i % 20 == 19 or i + 1 == len(X):
            step(i + 1, len(X))
    centre = total / np.array([said.count(n) for n in names])[:, None, None]
    centre -= centre.mean(0)
    if not np.isfinite(centre).all() or not np.linalg.norm(centre, axis=2).all():
        raise SystemExit("Há estado vazio ou inválido em states.npy.")
    os.makedirs(out, exist_ok=True)
    for l in range(X.shape[1]):
        path = os.path.join(out, "layer-%02d.npz" % l)
        with open(path + ".tmp", "wb") as f:
            np.savez(f, names=names, directions=centre[:, l].astype(np.float32), size=size[l] / len(X))
        os.replace(path + ".tmp", path)
    return X.shape[1]


def layers(out):
    return sorted(int(n[6:-4]) for n in os.listdir(out) if n.startswith("layer-") and n.endswith(".npz")) if os.path.isdir(out) else []


def load(out, layer):
    """({feeling: direction}, mean length of a state)."""
    with np.load(os.path.join(out, "layer-%02d.npz" % layer)) as z:
        return dict(zip(z["names"].tolist(), z["directions"])), float(z["size"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(make(*sys.argv[1:]), "layers")
