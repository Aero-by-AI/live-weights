# Read-only: measures whether W_huihui - W_original has a rank-1 direction on the residual axis (2560), against controls.
import sys, glob, json, time
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
def abrir(pasta):
    ts = {}
    for c in sorted(glob.glob(pasta + '/*.gguf')):
        if 'mmproj' in c or 'mtp' in c.lower(): continue
        for t in GGUFReader(c).tensors: ts[t.name] = t
    return ts
O = abrir(sys.argv[1]); H = abrir(sys.argv[2])
print('tensors original', len(O), 'huihui', len(H), 'names in common', len(set(O) & set(H)))
def mat(t):
    x = dequantize(t.data, t.tensor_type).astype(np.float32)
    d = [int(v) for v in t.shape]            # ggml order: [ne0, ne1]
    return x.reshape(d[1], d[0])             # rows = ne1
def analisa(nome, eixo):
    # eixo: 0 = residual on the rows (output writes to the residual), 1 = residual on the columns (matrix reads the residual)
    a, b = O[nome], H[nome]
    Wo, Wh = mat(a), mat(b)
    if eixo == 1: Wo, Wh = Wo.T, Wh.T
    D = Wh - Wo                                # (2560, n)
    G = D @ D.T
    w, V = np.linalg.eigh(G.astype(np.float64))
    s2 = w[::-1]; u = V[:, -1]
    n = D.shape[1]; rng = np.random.default_rng(0); p = rng.permutation(n); A, B = D[:, p[:n//2]], D[:, p[n//2:]]
    wa, Va = np.linalg.eigh((A @ A.T).astype(np.float64)); ua = Va[:, -1]
    frac_b = float(((ua @ B) ** 2).sum() / (B ** 2).sum())
    return dict(nome=nome, tipo_o=a.tensor_type.name, tipo_h=b.tensor_type.name,
                rel=float(np.linalg.norm(D) / np.linalg.norm(Wo)), s1_s2=float(np.sqrt(s2[0] / s2[1])),
                energia1=float(s2[0] / s2.sum()), metade=frac_b, acaso=1.0 / D.shape[0]), u
res, dirs = [], {}
alvos = [(f'blk.{i}.attn_output.weight', 0, 'alvo') for i in range(3, 48, 4)]
ctrl = [(f'blk.{i}.attn_q.weight', 1, 'controle') for i in (3, 23, 43)] + [(f'blk.{i}.hc_attn_up.weight', 0, 'controle?') for i in (3, 23, 43)] + [(f'blk.{i}.ffn_down_shexp.weight', 0, 'alvo?') for i in (3, 23, 43)]
for nome, eixo, papel in alvos + ctrl:
    if nome not in O or nome not in H: print('missing', nome); continue
    if list(O[nome].shape) != list(H[nome].shape): print('different shape', nome, O[nome].shape, H[nome].shape); continue
    t0 = time.time()
    try: r, u = analisa(nome, eixo)
    except Exception as e: print('error', nome, repr(e)[:150]); continue
    r['papel'] = papel; res.append(r)
    if u.shape[0] == 2560: dirs[nome] = u
    print(f"{papel:9} {nome:28} {r['tipo_o']:5}->{r['tipo_h']:7} |D|/|W| {r['rel']:.4f}  s1/s2 {r['s1_s2']:6.2f}  energy1 {r['energia1']*100:6.2f}%  half {r['metade']*100:6.2f}% (chance {r['acaso']*100:.2f}%)  {time.time()-t0:.0f}s", flush=True)
ks = [k for k in dirs if 'attn_output' in k]
if len(ks) > 1:
    M = np.abs(np.array([[dirs[a] @ dirs[b] for b in ks] for a in ks]))
    fora = M[~np.eye(len(ks), dtype=bool)]
    print('direction agreement across layers |ri.rj|: mean %.3f  min %.3f  max %.3f  (chance ~%.3f)' % (fora.mean(), fora.min(), fora.max(), 0.8 / np.sqrt(2560)))
json.dump(res, open('delta_sinal.json', 'w'), indent=1)
np.savez('delta_dirs.npz', **{k.replace('.', '_'): v for k, v in dirs.items()})
