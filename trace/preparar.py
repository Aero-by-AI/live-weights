"""Draws the clouds of the loaded model's tensors for the Trace comparison tab: each row of a matrix is a point, seen along the 3 directions in which
the rows vary most. Reads the GGUF file on disk (the original), never the engine. Goes to trace/nuvens/.
Starts with the piece the page is showing (preparo.json, read again at each tensor) and goes on to the others. What already exists is skipped, so
it can be interrupted and resumed at any time."""
import json
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
import numpy as np

import live_weights as pv
import tabs

MEMORIA = 5 << 30


def matriz(t):
    d = t['dims']
    W = np.empty((d[1], d[0]), np.float32)
    passo = max(1, (64 << 20) // d[0])
    for i in range(0, d[1], passo):
        j = min(d[1], i + passo)
        W[i:j] = pv.ler_disco(t, i * d[0], (j - i) * d[0]).reshape(j - i, d[0])
    return W


def quant(P):
    """Points as integers from -32767 to 32767: the 3 directions on the same scale, so the shape does not stretch; a very far point stays on the edge."""
    P = P - np.median(P, 0)
    r = float(np.percentile(np.abs(P[:, :2]), 99.8)) * 1.12 or 1.0
    return np.round(np.clip(P / r, -1, 1) * 32767).astype(np.int16)


def um(nome):
    t = tabs._trace_tensores()[nome]
    X = matriz(t)
    X -= X.mean(0)
    V = np.linalg.qr(np.random.default_rng(1).standard_normal((X.shape[1], 16)).astype(np.float32))[0]
    for _ in range(10):
        V = np.linalg.qr(X.T @ (X @ V))[0]
    Y = X @ V
    U = np.linalg.eigh((Y.T @ Y).astype(np.float64))[1][:, :-4:-1]
    a = tabs._nuvem(t)
    with open(a + '.tmp', 'wb') as f:
        np.save(f, quant(Y @ U.astype(np.float32)))
    os.replace(a + '.tmp', a)


def agora():
    try:
        return json.load(open(os.path.join(AQUI, 'preparo.json'), encoding='utf-8')).get('fam')
    except (OSError, ValueError):
        return None


if __name__ == '__main__':
    ts = tabs._trace_desenhaveis()
    falta = [n for n, t in ts.items() if not os.path.exists(tabs._nuvem(t))]
    if falta:
        os.makedirs(os.path.join(AQUI, 'nuvens'), exist_ok=True)
        n = max(1, min(4, MEMORIA // (2 * 4 * max(ts[x]['n'] for x in falta))))         # each tensor takes up to 2 copies of itself
        with ProcessPoolExecutor(n) as ex:
            indo = set()
            while falta or indo:
                fam = agora()
                falta.sort(key=lambda x: tabs._fam(x)[0] != fam)
                while falta and len(indo) < n:
                    indo.add(ex.submit(um, falta.pop(0)))
                feito, indo = wait(indo, return_when=FIRST_COMPLETED)
                for f in feito:
                    f.result()
