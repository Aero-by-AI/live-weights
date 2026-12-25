"""layer_reader.py with what the Trace tabs need besides the words: the experts of each layer, the whole state, and what decided a word.
Read only. tabs.py starts it as a separate process; one JSON request per line in, one JSON answer per line out.

  {"cmd":"caminho", ...}      as in layer_reader.py; with "especialistas", the experts of each layer; with "cheio" and "guarda", the whole states in a .npz
  {"cmd":"decide", ...}       the same, and what each layer added to each word's lead over the second choice"""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(AQUI), AQUI]
import numpy as np
import layer_reader as lr
import live_weights as pv
import trabalhador as tb
from layer_reader import OCIOSO, sig


class Leitor(lr.Leitor):
    def __init__(self):
        pid, _, inicio = pv.achar_processo()
        tb.conecta(pid)
        rota, self.arqs, self.tq = tb.achar(pid, inicio), tb.partes(), None
        self.lente = tb.Lente(self.arqs)
        self.C = self.lente.camadas
        self.F, self.D = rota['fluxos'], rota['dim'] // rota['fluxos']
        self.nucleo = 8
        self.es, self.cam = tb.Espia(rota, self.C), {}
        self.quer_esp, self.lidos = False, {}

    def meio(self, c, pe, j):
        H = super().meio(c, pe, j)
        if H is not None:
            self.lidos[j + 1 - c['n0']] = H, self.especialistas(pe[j]) if self.quer_esp else None
        return H

    def especialistas(self, peca):
        """The experts of every layer, in the step that has just been read. The copy may bring the ones of the next layer: they too only count when read twice."""
        E, ja = {}, set()
        for v in range(120):
            r, k, L = self.es.repete()
            if v % 12 == 11:
                self.es.outro_nucleo()
            if r.get('content') != peca or k != self.C:
                continue
            for (cam, bom, _), (i, w) in zip(L, self.es.exp):
                x = (cam, frozenset(i.tolist()))
                if bom and cam not in E and x in ja:
                    E[cam] = sorted(([int(e), round(float(y), 3)] for e, y in zip(i, w)), key=lambda y: -y[1])
                if bom:
                    ja.add(x)
            if len(E) == self.C:
                return [E[x] for x in range(self.C)]
        return None

    def caminho(self, q):
        self.quer_esp, self.lidos = bool(q.get('especialistas')), {}
        r = super().caminho(q)
        nada = np.full((self.C, self.F * self.D), np.nan, np.float32), None          # the word did not come out of the draw
        lidos = [self.lidos.get(w['i'], nada) for w in r['palavras']]
        if self.quer_esp:
            for w, (_, e) in zip(r['palavras'], lidos):
                w['esp'] = e
        if q.get('cheio'):
            self.cam[q['nome']]['cheio'] = [H for H, _ in lidos]
            if q.get('guarda'):
                os.makedirs(os.path.dirname(q['guarda']), exist_ok=True)
                np.savez_compressed(q['guarda'], cheio=np.array([H for H, _ in lidos], np.float32))
        return r

    def _partes(self):
        """The arithmetic of the layers, shared with toque.py."""
        if self.tq is None:
            import toque

            class Partes(toque.Toque):
                def separa(self, I, H):
                    """The state between attention and experts, and in which layers it can be trusted. Each part writes one vector into the 4 streams, with
                    weights the model computes; what does not fit (sobra) marks the layer. Runs until each layer stops changing."""
                    peso = lambda lado, y: 2 * sig(np.einsum('cij,cj->ci', self._todas(f'hc_{lado}_inject'),
                                                                self._nor(y.reshape(self.C, -1), self._todas(f'hc_{lado}_norm')).astype(np.float64)) / 4)
                    w, E = peso('attn', I), H - I
                    G = E @ E.transpose(0, 2, 1)
                    U = np.linalg.eigh(G)[1][:, :, 2:]
                    Q, m, anda = U @ U.transpose(0, 2, 1), I + E / 2, np.ones(self.C, bool)
                    for _ in range(200):
                        u = peso('ffn', m)
                        A = np.stack([w, np.einsum('cij,cj->ci', Q, u)], 2)
                        R = np.linalg.pinv(A)
                        novo = I + w[:, :, None] * np.einsum('ci,cid->cd', R[:, 0], E)[:, None]
                        anda = np.abs(novo - m).max((1, 2)) > 1e-5 * np.abs(E).max((1, 2))
                        m = novo
                        if not anda.any():
                            break
                    A = np.stack([w, u], 2)                                  # now with the true weight of the experts
                    P = np.eye(4) - A @ np.linalg.pinv(A)
                    sobra = np.sqrt(np.maximum(np.einsum('cij,cjk,cki->c', P, G, P), 0) / np.maximum(np.trace(G, axis1=1, axis2=2), 1e-12))
                    cos = (w * u).sum(1) / np.linalg.norm(w, axis=1) / np.linalg.norm(u, axis=1)
                    seno = np.sqrt(np.maximum(1 - cos * cos, 1e-12))         # weights too alike across the 4 streams amplify any error
                    self.medida = {'sobra': sobra, 'seno': seno, 'anda': anda}
                    # measured on Qwen4: when right, the leftover is below 1e-4; at 0.01 the number already comes out wrong
                    return m, ~anda & (sobra / seno < .002)
            self.tq = Partes(self.arqs, self.C)
        return self.tq

    def quem(self, H, entra, alvo):
        """What decided the word: the lead of the chosen word over the second one, split by what the input, the attention and the experts of each layer
        added to the state. The norm and the gate of the output stay as they were at this word, so the parts add up to the whole lead."""
        L, tq = self.lente, self._partes()
        N, A, B = L.hc
        f = self.F
        h = H.reshape(self.C, f, -1).astype(np.float64)
        x, N = h[-1], N.reshape(f, -1)
        n = np.sqrt((x * x).mean(1, keepdims=True) + 1e-6)
        y = (x / n * N).reshape(-1) @ A.T / f
        porta = sig((y * sig(y)) @ B.T).reshape(f, -1)
        z = L.O @ (x / n * N * porta).mean(0).astype(np.float32)
        o = z.copy()
        o[alvo] = -np.inf
        rival = int(o.argmax())
        g = (L.O[alvo].astype(np.float64) - L.O[rival]) * porta * N / n / f                      # how much each number of the state is worth to the lead
        t = tq.ts['token_embd.weight']
        e = np.tile(np.asarray(pv.ler_disco(t, entra * self.D, self.D), np.float64), (f, 1))
        I = np.concatenate([e[None], h[:-1]])
        toda = ((h - I) * g).sum((1, 2))
        m, sep = tq.separa(I, h)
        sep[list(tq.sem_entrada)] = False                                                       # gets one more input, which is not read
        at = ((m - I) * g).sum((1, 2))
        soma, vale = float((e * g).sum() + toda.sum()), float(z[alvo] - z[rival])
        if not abs(soma - vale) <= .02 + .002 * abs(vale):
            raise RuntimeError(f'the parts do not add up to the lead ({soma:.2f} and {vale:.2f})')
        p = lambda k: round(float(np.exp(z[k] - z.max() - np.log(np.exp((z - z.max()).astype(np.float64)).sum()))), 4)
        r = lambda v: [round(float(k), 3) for k in v]
        return {'rival': L.peca(rival), 'vantagem': round(vale, 3), 'chance': p(alvo), 'rival_chance': p(rival), 'entrada': round(float((e * g).sum()), 3),
                'toda': r(toda), 'atencao': [round(float(a), 3) if s else None for a, s in zip(at, sep)]}

    def decide(self, q):
        r = self.caminho(dict(q, cheio=True))
        c = self.cam[q['nome']]
        for w, H in zip(r['palavras'], c['cheio']):
            k = c['n0'] + w['i']
            w['quem'] = self.quem(H, c['tk'][k - 1], c['tk'][k]) if np.isfinite(H).all() else None
        return r


if __name__ == '__main__':
    import select
    try:
        M = Leitor()
        print(json.dumps({'ev': 'pronto', 'camadas': M.C}), flush=True)
    except Exception as e:
        print(json.dumps({'ev': 'erro', 'msg': str(e)}, ensure_ascii=False), flush=True)
        os._exit(1)
    while select.select([sys.stdin], [], [], OCIOSO)[0]:
        l = sys.stdin.readline()
        if not l:
            break
        q = json.loads(l)
        try:
            print(json.dumps({'ev': 'ok', 'r': getattr(M, {'caminho': 'caminho', 'decide': 'decide'}[q['cmd']])(q)}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({'ev': 'erro', 'msg': str(e) or type(e).__name__}, ensure_ascii=False), flush=True)
    os._exit(0)
