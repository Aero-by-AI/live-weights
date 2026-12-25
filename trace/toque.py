"""Where each word touches the drawings of the tensors, layer by layer, in the loaded model. The input of each piece comes from the state read in the
engine, through the model's own arithmetic (qwen4exp). The points touched are the rows of the tensor that respond most to the word; the word's place
in the cloud is the average of those points."""
import os
import re

import numpy as np

import live_weights as pv
import tabs

# in the order the word goes through them inside a layer
PECAS = ['hc_attn_down', 'hc_attn_up', 'attn_qkv', 'attn_gate', 'attn_q', 'attn_k', 'attn_v', 'indexer.q_proj', 'indexer.k_proj', 'ssm_alpha', 'ssm_beta',
         'attn_output', 'ssm_out', 'hc_ffn_down', 'hc_ffn_up', 'ffn_gate_inp', 'ffn_gate_shexp', 'ffn_up_shexp', 'ffn_down_shexp',
         'hc_attn_down_inject', 'attn_qkv_gate', 'ssm_beta_alpha', 'hc_ffn_down_inject']      # the last ones are two pieces stored as one
LEVE = 200_000_000          # up to here the weights stay in memory and the word shows up at once; above it, only at the end of the answer
sig = lambda x: 1 / (1 + np.exp(np.minimum(-x, 80)))
silu = lambda x: x * sig(x)
vez = lambda W, x: np.einsum('cij,cj->ci', W, x, optimize=True)


class SemNuvem(Exception):
    """trace/preparar.py has not drawn this piece yet."""


class Toque:
    def __init__(self, arqs, camadas):
        self.ts, self.C, self.fam, self.g = {}, camadas, None, {}
        for a in arqs:
            self.ts.update(pv.ler_gguf(a))
        self.sem_entrada = {c for c in range(camadas) if f'blk.{c}.ple_key.weight' in self.ts}      # gets an extra input that is not read
        self.nova()

    def nova(self):
        self.pal, self.feito = [], set()

    def _m(self, n):
        if n not in self.ts and n.startswith('blk.') and re.search(r'\.hc_\w+_(down|inject)\.', n):       # the 4 inject rows come at the end of the down matrix
            x = self._m(re.sub('_(down|inject)[.]', '_down_inject.', n))
            return x[-4:] if '_inject.' in n else x[:-4]
        t = self.ts[n]
        x = np.asarray(pv.ler_disco(t, 0, t['n']), np.float32)
        return x.reshape(t['dims'][1], t['dims'][0]) if len(t['dims']) > 1 else x

    def _todas(self, k):
        if k not in self.g:
            self.g[k] = np.stack([self._m(f'blk.{c}.{k}.weight') for c in range(self.C)])
        return self.g[k]

    def poe(self, i, tok, H, perdidas=()):
        self.pal.append((i, tok, H, set(perdidas) | {c + 1 for c in perdidas}))

    def escolhe(self, fam):
        """Changes the piece and drops the previous one from memory."""
        if fam not in PECAS:
            raise ValueError('the word does not go through this tensor in a way that can be shown')
        if fam == self.fam:
            return
        cam = [c for c in range(self.C) if f'blk.{c}.{fam}.weight' in self.ts]
        arqs = [tabs._nuvem(self.ts[f'blk.{c}.{fam}.weight']) for c in cam]
        if not all(map(os.path.exists, arqs)):
            raise SemNuvem()
        self.nuvem = [np.load(a).astype(np.float32) / 32767 for a in arqs]
        self.fam, self.cam, self.feito = fam, cam, set()
        self.pesada = fam not in self.PRONTA and sum(self.ts[f'blk.{c}.{fam}.weight']['n'] for c in self.cam) > LEVE
        self.g = {k: v for k, v in self.g.items() if k.startswith('hc_attn') or fam.startswith(('hc_ffn', 'ffn')) and k.startswith(('hc_ffn', 'ffn'))}
        self.W = None if self.pesada or fam in self.PRONTA else self.g.get(fam) if fam in self.g else [self._m(f'blk.{c}.{fam}.weight') for c in self.cam]

    # ---- the model's arithmetic, all layers at once
    def _nor(self, x, N):
        y = x.reshape(self.C, 4, -1)
        return (y / np.sqrt((y * y).mean(2, keepdims=True) + 1e-6)).reshape(self.C, -1) * N

    def _mistura(self, x, lado):
        x = self._nor(x, self._todas(f'hc_{lado}_norm'))
        a = vez(self._todas(f'hc_{lado}_down'), x) / 4
        b = silu(a)
        g = vez(self._todas(f'hc_{lado}_up'), b)
        return x, a, g, (x * sig(g)).reshape(self.C, 4, -1).mean(1)

    def _juntas(self, lado, x, a):
        """Response of the rows of down and, at the end, of the 4 of inject."""
        return np.concatenate([a, vez(self._todas(f'hc_{lado}_inject'), x) / 4], 1)

    def _meio(self, I, F):
        """State after attention, from the start and the end of the layer: end - start = w*attention + u*experts, with w and u known."""
        w = 2 * sig(vez(self._todas('hc_attn_inject'), self._nor(I, self._todas('hc_attn_norm'))) / 4).astype(np.float64)
        I4 = I.reshape(self.C, 4, -1).astype(np.float64)
        E = F.reshape(self.C, 4, -1) - I4
        G = E @ E.transpose(0, 2, 1)
        U = np.linalg.eigh(G)[1][:, :, 2:]
        Q, m = U @ U.transpose(0, 2, 1), I4 + E / 2
        for _ in range(12):
            u = 2 * sig(vez(self._todas('hc_ffn_inject'), self._nor(m.astype(np.float32), self._todas('hc_ffn_norm'))) / 4).astype(np.float64)
            A = np.stack([w, np.einsum('cij,cj->ci', Q, u)], 2)
            R = np.linalg.pinv(A)
            a = np.einsum('ci,cid->cd', R[:, 0], E)
            m, velho = I4 + w[:, :, None] * a[:, None], m
            if np.median(np.abs(m - velho).max((1, 2))) < 1e-4:
                break
        P = np.eye(4) - A @ R                                   # what is left over says whether the sum closes in this layer
        res = np.sqrt(np.maximum(np.einsum('cij,cjk,cki->c', P, G, P), 0) / np.maximum(np.trace(G, axis1=1, axis2=2), 1e-12))
        return m.astype(np.float32).reshape(self.C, -1), a.astype(np.float32), res < .05

    def _entrada(self, tok, H):
        """(input of the piece in each layer, layers where it can be trusted)."""
        f, bom = self.fam, np.ones(self.C, bool)
        I = np.empty_like(H)
        I[1:] = H[:-1]
        if tok is None:
            I[0], bom[0] = H[0], False
        else:
            I[0] = np.tile(np.asarray(pv.ler_disco(self.ts['token_embd.weight'], tok * (H.shape[1] // 4), H.shape[1] // 4), np.float32), 4)
        bom[list(self.sem_entrada)] = False
        if f in ('hc_attn_down', 'hc_attn_up', 'hc_attn_down_inject') or not f.startswith(('hc_', 'ffn', 'attn_output', 'ssm_out')):
            x, a, g, z = self._mistura(I, 'attn')
            return self._juntas('attn', x, a) if f == 'hc_attn_down_inject' else {'hc_attn_down': a, 'hc_attn_up': g}.get(f, z), bom
        m, a, fecha = self._meio(I, H)
        bom &= fecha
        if f in ('attn_output', 'ssm_out'):
            return a, bom
        x, b, g, z = self._mistura(m, 'ffn')
        return self._juntas('ffn', x, b) if f == 'hc_ffn_down_inject' else {'hc_ffn_down': b, 'hc_ffn_up': g}.get(f, z), bom

    PRONTA = ('hc_attn_down', 'hc_attn_up', 'hc_ffn_down', 'hc_ffn_up', 'hc_attn_down_inject', 'hc_ffn_down_inject', 'attn_output', 'ssm_out')     # the input is already the rows' response

    def _resposta(self, k, X):
        """Response of each row of the piece's k-th layer to the words X (n x input)."""
        c = self.cam[k]
        if self.fam in self.PRONTA:
            return X
        W = self.W[k] if self.W is not None else self._m(f'blk.{c}.{self.fam}.weight')
        if self.fam == 'ffn_down_shexp':
            X = silu(X @ self._todas('ffn_gate_shexp')[c].T) * (X @ self._todas('ffn_up_shexp')[c].T)
        return X @ W.T

    def falta(self):
        return [p for p in self.pal if p[0] not in self.feito]

    def faz(self, quais, esp=None):
        """Touches of the words: [{i, p: place in the cloud per layer, k: rows that respond most, f: weight of each one in %}]."""
        ent = [self._entrada(t, H) for _, t, H, _ in quais]
        sai = [{'i': p[0], 'p': [], 'k': [], 'f': []} for p in quais]
        for k, c in enumerate(self.cam):
            Y = self._resposta(k, np.stack([e[0][c] for e in ent]))
            n = Y.shape[1]
            q = min(64, max(10, n // 100))
            for s, y, (_, bom), (i, _, _, perdidas) in zip(sai, Y, ent, quais):
                real = (esp or {}).get(i) if self.fam == 'ffn_gate_inp' else None
                if real and real[c]:                              # in the router, the experts the engine really picked
                    o, w = np.array([e for e, _ in real[c]]), np.array([v for _, v in real[c]], np.float32)
                elif bom[c] and c not in perdidas:
                    o = np.argpartition(-y, q)[:q + 1]
                    o = o[np.argsort(-y[o])]
                    w = y[o[:q]] - y[o[q]]
                    o = o[:q]
                else:
                    s['p'].append(None), s['k'].append([]), s['f'].append([])
                    continue
                w = w / (w.sum() or 1)
                s['p'].append([round(float(v), 3) for v in w @ self.nuvem[k][o]])
                s['k'].append(o[:16].tolist())
                s['f'].append([round(100 * float(v), 1) for v in w[:16]])
        self.feito |= {p[0] for p in quais}
        return sai
