#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scanner: reads the GGUF files of a model WITHOUT loading the model in an engine and computes measurements of the weights.

Three measurements, all taken from the file alone (CPU, numpy):

  1. Write of each expert. D is the matrix that writes to the internal space (ffn_down_exps, d x m).
       G = D^T D,  eigenvalues l1 >= l2 >= ...
       stable rank     r = ||D||_F^2 / l1                 (how many directions matter in the write)
       effective rank  e = exp(-sum p_i ln p_i), p_i = l_i / sum l
       write direction u_i = D v_i / sqrt(l_i)            (v_i = eigenvector of G)
  2. Lexical signature. O is the output matrix (vocabulary x d).
       s = O u_i ;  the N tokens with the highest and lowest values are kept (both poles; the sign of u_i is arbitrary).
       Hypothesis: the write seen directly through the output matrix, without the layers and the norm in between.
  3. Router geometry. R is the key matrix (ffn_gate_inp, experts x d).
       cosine between the keys, nearest neighbor of each one, effective rank of R.

Two more relations between tensors, free with what has already been computed:
       |cos(u1_e, u1_nb)| with nb = key neighbor: do experts that compete for the same choice write in the same direction?
       nearest neighbor by the write itself.
Weight shape of each expert (in the same read): kurtosis, percentiles of |w|, share beyond 3, 4 and 6 deviations,
       range (max|w| / median|w|), row peak and column peak.
Anomalies: robust z of each measurement within the layer, (x - median) / (1.4826 * median absolute deviation).
Simulated quantization (in the same read): signal/noise in dB = 10 log10(sum w^2 / sum (w - w')^2), with w' the weight
       rounded to INT8 per row, to INT4 per group of 128 and to FP8 (e4m3). It measures how well the weight in the
       file withstands ANOTHER quantization; it does not measure the damage of the quantization the file already has.
Checksum: SHA-256 of each source file, saved with the scan (fontes.json).

Usage:
  moe_scanner.py varrer MODELO-00001-of-00004.gguf [--saida PASTA] [--processos 8] [--linhas 2] [--bloco 32]
                                                   [--direcoes 3] [--tokens 20] [--camadas 0,1,2] [--refazer]
  moe_scanner.py ver PASTA                         table per layer
  moe_scanner.py ver PASTA --camada 12 --esp 345   card of one expert
  moe_scanner.py ver PASTA --forma                 weight shape per layer
  moe_scanner.py ver PASTA --anomalias [30]        experts farthest from the pattern of their own layer
  moe_scanner.py ver PASTA --quant                 signal/noise of the simulated quantization per layer
  moe_scanner.py painel PASTA [--medida NOME]      layer x expert images (PASTA/paineis/*.png)
  moe_scanner.py conferir PASTA [--n 5] [--soma]   recomputes some experts directly and compares;
                                                  --soma recomputes the SHA-256 of the files and says whether they changed

Resumes where it stopped: each finished layer becomes a file, written with a rename at the end.
"""
import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

try:
    import resource
except ImportError:                                   # outside Linux there is no peak measurement
    resource = None

VERSAO = 1
ESCRITA = ('ffn_down_exps', 'ffn_down')               # 3D (experts) or 2D (dense model)
COMUM = 'ffn_down_shexp'
ROTEADOR = 'ffn_gate_inp'
SAIDA = ('output.weight', 'token_embd.weight')


# ---------------------------------------------------------------- GGUF reading

def _partes(arqs):
    """One part of a split file brings the others along."""
    todos = []
    for a in arqs:
        achou = sorted(glob.glob(a)) or [a]
        for x in achou:
            m = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', x)
            if m:
                todos += sorted(glob.glob(x[:m.start()] + '-' + '?' * 5 + '-of-' + m.group(2) + '.gguf'))
            else:
                todos.append(x)
    vistos, saida = set(), []
    for x in todos:
        r = os.path.realpath(x)
        if r not in vistos:
            vistos.add(r)
            saida.append(r)
    return saida


def indice_gguf(arqs):
    """Reads only the headers: where each tensor is, its type and its shape."""
    from gguf import GGUFReader
    tens, meta, tok = {}, {}, None
    for a in arqs:
        r = GGUFReader(a)
        for k, f in r.fields.items():
            if k in ('general.architecture', 'general.name', 'tokenizer.ggml.model'):
                meta[k] = bytes(f.parts[f.data[0]]).decode('utf-8', 'replace')
            elif k.split('.')[-1] in ('block_count', 'embedding_length', 'expert_count', 'expert_used_count'):
                meta[k.split('.')[-1]] = int(f.parts[f.data[0]][0])
        if 'tokenizer.ggml.tokens' in r.fields:
            tok = a
        for t in r.tensors:
            tens[t.name] = {'nome': t.name, 'arq': a, 'pos': int(t.data_offset), 'bytes': int(t.n_bytes),
                            'tipo': t.tensor_type.name, 'qt': int(t.tensor_type),
                            'forma': [int(x) for x in t.data.shape], 'dt': str(t.data.dtype)}
    return tens, meta, tok


def ler(t, i=None, j=None):
    """Tensor weights in F32, straight from disk. With i, j: only slices i..j of the first axis."""
    from gguf import quants, GGMLQuantizationType
    d = np.memmap(t['arq'], dtype=np.dtype(t['dt']), mode='r', offset=t['pos'], shape=tuple(t['forma']))
    if i is not None:
        d = d[i:j]
    if t['tipo'] == 'F32':
        return np.array(d, dtype=np.float32)
    return np.ascontiguousarray(quants.dequantize(np.asarray(d), GGMLQuantizationType(t['qt'])), dtype=np.float32)


def _tokens(arq, modelo_tok):
    from gguf import GGUFReader
    f = GGUFReader(arq).fields['tokenizer.ggml.tokens']
    crus = [bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data]
    return _legiveis(crus) if modelo_tok == 'gpt2' else crus


def _legiveis(crus):
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))   # BPE byte table
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    volta = {chr(c): b for b, c in zip(bs, cs)}
    saida = []
    for s in crus:
        try:
            saida.append(bytes(volta[ch] for ch in s).decode('utf-8', 'replace'))
        except KeyError:
            saida.append(s)
    return saida


def _plano(tens):
    cam = {}
    for n, t in tens.items():
        m = re.match(r'blk\.(\d+)\.(.+?)\.weight$', n)
        if not m:
            continue
        L, f = int(m.group(1)), m.group(2)
        c = cam.setdefault(L, {})
        if f == ESCRITA[0] or (f == ESCRITA[1] and 'escrita' not in c):
            c['escrita'] = t
        elif f == COMUM:
            c['comum'] = t
        elif f == ROTEADOR:
            c['roteador'] = t
    return {L: c for L, c in sorted(cam.items()) if 'escrita' in c}


# ---------------------------------------------------------------- 1 escrita

def _de_escrita(X, d):
    """Puts the matrices as (c, d, m): rows in the internal space."""
    if X.ndim == 2:
        X = X[None]
    if X.shape[1] != d and X.shape[2] == d:
        X = np.ascontiguousarray(X.transpose(0, 2, 1))
    return X


def espectro(D, k):
    """D (c, d, m). Returns norm, stable rank, effective rank, share of the energy in the first 8 directions
    and the first k write directions (c, k, d)."""
    c, d, m = D.shape
    lado = m <= d
    G = np.matmul(D.transpose(0, 2, 1), D) if lado else np.matmul(D, D.transpose(0, 2, 1))
    fro2 = np.maximum(np.einsum('cii->c', G, dtype=np.float64), 1e-30)
    lam, V = np.linalg.eigh(G)
    lam = np.maximum(lam[:, ::-1], 0.0).astype(np.float64)
    V = np.ascontiguousarray(V[:, :, ::-1][:, :, :k])
    p = lam / np.maximum(lam.sum(1), 1e-30)[:, None]
    H = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(1)
    if lado:
        U = np.matmul(D, V) / np.sqrt(np.maximum(lam[:, None, :k], 1e-30)).astype(np.float32)
    else:
        U = V
    e8 = np.zeros((c, 8), np.float32)
    e8[:, :min(8, p.shape[1])] = p[:, :8]
    U = np.ascontiguousarray(U.transpose(0, 2, 1))                   # (c, k, d)
    maior = np.take_along_axis(U, np.abs(U).argmax(2)[:, :, None], 2)
    U *= np.where(maior < 0, -1.0, 1.0).astype(U.dtype)              # sinal fixo: a maior componente fica positiva
    vazia = lam[:, 0] <= 0                                           # matrix with no energy: it has no direction, the ranks are 0
    U[vazia] = 0.0                                                   # nor a write direction: zero in both shapes (wide or tall)
    return {'norma': np.where(vazia, 0.0, np.sqrt(fro2)).astype(np.float32),
            'estavel': np.where(vazia, 0.0, fro2 / np.maximum(lam[:, 0], 1e-30)).astype(np.float32),
            'efetivo': np.where(vazia, 0.0, np.exp(H)).astype(np.float32), 'energia': e8, 'u': U}


def forma(D):
    """Shape of the weight distribution of each write matrix, D (c, d, m).
       curtose (kurtosis) = m4/m2^2 - 3;  fora_k = share of the weights with |w - mean| > k deviations;
       p50, p99, p9999 = percentiles of |w|;  faixa (range) = max|w| / p50;
       pico_linha (row peak) = max(a) / median(a), a_i = max_j |w_ij|  (one channel that dominates the scale); pico_coluna (column peak) likewise."""
    c = D.shape[0]
    X = D.reshape(c, -1)
    n = X.shape[1]
    med = X.mean(1, dtype=np.float64)
    Z = X - med[:, None].astype(np.float32)
    A = np.abs(Z)
    np.square(Z, out=Z)
    m2 = Z.sum(1, dtype=np.float64) / n
    m4 = np.einsum('ij,ij->i', Z, Z, dtype=np.float64) / n
    del Z
    dsv = np.sqrt(m2)
    fora = [(A > (k * dsv)[:, None].astype(np.float32)).mean(1).astype(np.float32) for k in (3, 4, 6)]
    np.abs(X, out=A)
    q = np.percentile(A, [50, 99, 99.99], axis=1)
    A3 = A.reshape(D.shape)
    al, ac = A3.max(2), A3.max(1)
    absmax = al.max(1)
    return {'media': med.astype(np.float32), 'desvio': dsv.astype(np.float32),
            'curtose': (m4 / np.maximum(m2 * m2, 1e-60) - 3.0).astype(np.float32),
            'fora3': fora[0], 'fora4': fora[1], 'fora6': fora[2],
            'p50': q[0].astype(np.float32), 'p99': q[1].astype(np.float32), 'p9999': q[2].astype(np.float32),
            'absmax': absmax.astype(np.float32), 'faixa': (absmax / np.maximum(q[0], 1e-30)).astype(np.float32),
            'pico_linha': (absmax / np.maximum(np.median(al, 1), 1e-30)).astype(np.float32),
            'pico_coluna': (absmax / np.maximum(np.median(ac, 1), 1e-30)).astype(np.float32)}


def quant(D):
    """Simulated quantization of each write matrix, D (c, d, m). Returns the signal/noise in dB (300 = no error).
       INT8: per row, step = max|w| / 127.   INT4: per group of 128 in the row, step = max|w| / 7.
       FP8 e4m3: one scale per matrix (max|w| -> 448), 3 mantissa bits, exponents from 2^-6 to 2^8."""
    c, d, m = D.shape
    sinal = np.maximum(np.einsum('cij,cij->c', D, D, dtype=np.float64), 1e-300)
    A = np.abs(D)

    def db(Q):
        Q -= D
        erro = np.einsum('cij,cij->c', Q, Q, dtype=np.float64)
        return np.where(erro > 0, 10 * np.log10(sinal / np.maximum(erro, 1e-300)), 300.0).astype(np.float32)

    def grade(passo, teto):
        passo = np.where(passo > 0, passo, 1.0).astype(np.float32)
        Q = np.rint(D / passo)
        np.clip(Q, -teto, teto, out=Q)
        Q *= passo
        return Q

    r = {'sqnr_int8': db(grade(A.max(2, keepdims=True) / 127.0, 127))}
    if m % 128 == 0:
        p4 = A.reshape(c, d, m // 128, 128).max(3, keepdims=True) / 7.0
        r['sqnr_int4'] = db(grade(np.repeat(p4, 128, 3).reshape(c, d, m), 7))
        del p4
    else:
        r['sqnr_int4'] = np.full(c, np.nan, np.float32)
    esc = A.reshape(c, -1).max(1) / 448.0
    esc = np.where(esc > 0, esc, 1.0).astype(np.float32)[:, None, None]
    np.divide(A, esc, out=A)
    _, ex = np.frexp(A)
    passo = np.ldexp(np.float32(1.0), np.clip(ex - 1, -6, 8) - 3)
    del ex
    np.divide(A, passo, out=A)
    np.rint(A, out=A)
    A *= passo
    del passo
    np.minimum(A, 448.0, out=A)
    A *= esc
    r['sqnr_fp8'] = db(np.copysign(A, D))
    return r


def _arq(saida, etapa, L):
    return os.path.join(saida, '%s_%02d.npz' % (etapa, L))


def _grava(caminho, **dados):
    tmp = caminho + '.parte'
    with open(tmp, 'wb') as f:
        np.savez(f, **dados)
    os.replace(tmp, caminho)


def _trab_camada(arg):
    L, c, d, k, bloco, saida = arg
    t0 = time.time()
    te = c['escrita']
    n = te['forma'][0] if len(te['forma']) == 3 else 1
    contas = [(q, f) for q, f in (('escrita', lambda D: espectro(D, k)), ('forma', forma), ('quant', quant))
              if not os.path.exists(_arq(saida, q, L))]
    juntar = {q: {} for q, _ in contas}
    for i in range(0, n, bloco):
        X = ler(te, i, min(n, i + bloco)) if len(te['forma']) == 3 else ler(te)
        D = _de_escrita(X, d)
        for q, f in contas:
            for nome, v in f(D).items():
                juntar[q].setdefault(nome, []).append(v)
        del X, D
    dados = {q: {nome: np.concatenate(v) for nome, v in jj.items()} for q, jj in juntar.items()}
    if 'comum' in c:
        D = _de_escrita(ler(c['comum']), d)
        for q, f in contas:
            for nome, v in f(D).items():
                dados[q]['c_' + nome] = v
    for q, dd in dados.items():
        for nome in ('u', 'c_u'):
            if nome in dd:
                dd[nome] = dd[nome].astype(np.float16)
        _grava(_arq(saida, q, L), **dd)
    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    return L, time.time() - t0, pico


def etapa_escrita(plano, d, saida, a):
    falta = [L for L in plano if not all(os.path.exists(_arq(saida, q, L)) for q in ('escrita', 'forma', 'quant'))]
    if not falta:
        return 0.0, 0.0
    t0, pico = time.time(), 0.0
    antes = {v: os.environ.get(v) for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    for v in antes:
        os.environ[v] = str(a.linhas)                 # the child processes start with few BLAS threads each
    try:
        tarefas = [(L, plano[L], d, a.direcoes, a.bloco, saida) for L in falta]
        with mp.get_context('spawn').Pool(min(a.processos, len(falta))) as p:
            for k, (L, seg, pc) in enumerate(p.imap_unordered(_trab_camada, tarefas)):
                pico = max(pico, pc)
                print('  pesos: camada %d pronta em %.1f s (%d de %d; pico %.1f GB no processo)'
                      % (L, seg, k + 1, len(falta), pc / 1024), flush=True)
    finally:
        for v, x in antes.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x
    return time.time() - t0, pico


# ---------------------------------------------------------------- 3 roteador

def etapa_roteador(plano, d, saida):
    cam = [L for L in plano if 'roteador' in plano[L]]
    if not cam or os.path.exists(os.path.join(saida, 'roteador.npz')):
        return 0.0
    t0 = time.time()
    viz, cs, n05, nor, efe, est, chaves = [], [], [], [], [], [], []
    for L in cam:
        R = ler(plano[L]['roteador'])
        if R.shape[1] != d and R.shape[0] == d:
            R = np.ascontiguousarray(R.T)
        nr = np.linalg.norm(R, axis=1)
        Rn = R / np.maximum(nr, 1e-30)[:, None]
        chaves.append(Rn)
        C = Rn @ Rn.T
        np.fill_diagonal(C, -2.0)
        viz.append(C.argmax(1).astype(np.int32))
        cs.append(C.max(1).astype(np.float32))
        n05.append((C > 0.5).sum(1).astype(np.int32))
        nor.append(nr.astype(np.float32))
        sv2 = np.linalg.svd(R.astype(np.float64), compute_uv=False) ** 2
        p = sv2 / sv2.sum()
        efe.append(float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())))
        est.append(float(sv2.sum() / sv2[0]))
    # between layers: the key of expert e in layer i against the key of the SAME index e in layer j
    n = len(cam)
    med, f05 = np.eye(n, dtype=np.float32), np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            if chaves[i].shape == chaves[j].shape:
                c = np.einsum('ed,ed->e', chaves[i], chaves[j])
                med[i, j] = med[j, i] = np.median(c)
                f05[i, j] = f05[j, i] = np.mean(c > 0.5)
            else:
                med[i, j] = med[j, i] = f05[i, j] = f05[j, i] = np.nan
    _grava(os.path.join(saida, 'roteador.npz'), camadas=np.array(cam), viz=np.array(viz), cos=np.array(cs),
           n05=np.array(n05), norma=np.array(nor), efetivo=np.array(efe), estavel=np.array(est),
           entre_mediana=med, entre_acima_05=f05)
    return time.time() - t0


# ---------------------------------------------------------------- 2 assinatura lexical

def _saida_do_modelo(tens, d):
    for n in SAIDA:
        if n in tens:
            O = ler(tens[n])
            return (O if O.shape[1] == d else np.ascontiguousarray(O.T)), n
    raise SystemExit('nao achei a matriz de saida (%s)' % ' ou '.join(SAIDA))


def _polos(S, n):
    """For each row of S: the n largest and the n smallest, in order."""
    V = S.shape[1]
    idx = np.argpartition(S, (n - 1, V - n), axis=1)
    neg, pos = idx[:, :n], idx[:, V - n:]
    vneg, vpos = np.take_along_axis(S, neg, 1), np.take_along_axis(S, pos, 1)
    o1, o2 = np.argsort(vneg, 1), np.argsort(-vpos, 1)
    return (np.take_along_axis(pos, o2, 1), np.take_along_axis(vpos, o2, 1),
            np.take_along_axis(neg, o1, 1), np.take_along_axis(vneg, o1, 1))


def etapa_lexico(plano, tens, d, saida, a):
    falta = [L for L in plano if not os.path.exists(_arq(saida, 'lexico', L))]
    if not falta:
        return 0.0
    t0 = time.time()
    O, nome = _saida_do_modelo(tens, d)
    print('  lexico: matriz de saida %s lida, %d tokens (%.1f s)' % (nome, O.shape[0], time.time() - t0), flush=True)
    ctl = os.path.join(saida, 'lexico_controle.npz')
    if not os.path.exists(ctl):                                      # control: the same calculation with random directions
        Uc = np.random.default_rng(7).standard_normal((512, d)).astype(np.float32)
        Uc /= np.linalg.norm(Uc, axis=1)[:, None]
        S = np.dot(Uc, O.T)
        m, s = S.mean(1), S.std(1)
        _grava(ctl, z=np.maximum((S.max(1) - m) / s, (m - S.min(1)) / s).astype(np.float32))
        del S
    for k, L in enumerate(falta):
        t1 = time.time()
        z = np.load(_arq(saida, 'escrita', L))
        grupos = [z['u']] + ([z['c_u']] if 'c_u' in z.files else [])
        saidas = []
        for U in grupos:                                             # (c, k, d)
            c, kk, _ = U.shape
            pos = np.empty((c, kk, a.tokens), np.int32)
            neg = np.empty((c, kk, a.tokens), np.int32)
            vpos = np.empty((c, kk, a.tokens), np.float32)
            vneg = np.empty((c, kk, a.tokens), np.float32)
            med = np.empty((c, kk), np.float32)
            dsv = np.empty((c, kk), np.float32)
            for i in range(kk):
                S = np.dot(np.ascontiguousarray(U[:, i, :], dtype=np.float32), O.T)   # (c, vocabulario)
                med[:, i], dsv[:, i] = S.mean(1), S.std(1)
                pos[:, i], vpos[:, i], neg[:, i], vneg[:, i] = _polos(S, a.tokens)
                del S
            seg = np.maximum(dsv, 1e-30)
            zt = np.maximum((vpos[:, :, 0] - med) / seg, (med - vneg[:, :, 0]) / seg)   # most extreme token, in deviations
            saidas.append((pos, vpos, neg, vneg, med, dsv, zt))
        dados = dict(zip(('pos', 'vpos', 'neg', 'vneg', 'media', 'desvio', 'ztopo'), saidas[0]))
        if len(saidas) > 1:
            dados.update(zip(('c_pos', 'c_vpos', 'c_neg', 'c_vneg', 'c_media', 'c_desvio', 'c_ztopo'), saidas[1]))
        _grava(_arq(saida, 'lexico', L), **dados)
        print('  lexico: camada %d pronta em %.1f s (%d de %d)' % (L, time.time() - t1, k + 1, len(falta)), flush=True)
    return time.time() - t0


# ---------------------------------------------------------------- relations between tensors and summary

def etapa_relacoes(plano, saida):
    t0 = time.time()
    rot = np.load(os.path.join(saida, 'roteador.npz')) if os.path.exists(os.path.join(saida, 'roteador.npz')) else None
    onde = {int(L): i for i, L in enumerate(rot['camadas'])} if rot is not None else {}
    cam, evz, emx, eviz, eac = [], [], [], [], []
    rng = np.random.default_rng(11)
    for L in plano:
        u = np.load(_arq(saida, 'escrita', L))['u'][:, 0, :].astype(np.float32)
        c = len(u)
        if c < 3:
            continue
        A = np.abs(u @ u.T)
        np.fill_diagonal(A, -1.0)
        cam.append(L)
        emx.append(A.max(1).astype(np.float32))
        eviz.append(A.argmax(1).astype(np.int32))
        per = rng.permutation(c)
        eac.append(np.abs(np.einsum('ij,ij->i', u[per], u[np.roll(per, 1)])).astype(np.float32))
        if L in onde:
            evz.append(A[np.arange(c), rot['viz'][onde[L]]].astype(np.float32))
        else:
            evz.append(np.full(c, np.nan, np.float32))
    if cam:
        _grava(os.path.join(saida, 'relacoes.npz'), camadas=np.array(cam), escrita_viz_chave=np.array(evz),
               escrita_max=np.array(emx), escrita_viz=np.array(eviz), escrita_acaso=np.array(eac))
    return time.time() - t0


def _r(x, n=3):
    x = float(x)
    return None if math.isnan(x) else round(x, n)


def resumo(plano, saida):
    rot = np.load(os.path.join(saida, 'roteador.npz')) if os.path.exists(os.path.join(saida, 'roteador.npz')) else None
    rel = np.load(os.path.join(saida, 'relacoes.npz')) if os.path.exists(os.path.join(saida, 'relacoes.npz')) else None
    oro = {int(L): i for i, L in enumerate(rot['camadas'])} if rot is not None else {}
    ore = {int(L): i for i, L in enumerate(rel['camadas'])} if rel is not None else {}
    ctl = os.path.join(saida, 'lexico_controle.npz')
    corte = float(np.percentile(np.load(ctl)['z'], 95)) if os.path.exists(ctl) else None
    linhas = []
    for L in plano:
        z = np.load(_arq(saida, 'escrita', L))
        e = z['energia']
        x = {'camada': L, 'tipo': plano[L]['escrita']['tipo'], 'especialistas': int(len(z['estavel'])),
             'posto_estavel': _r(np.median(z['estavel']), 2), 'posto_estavel_p10': _r(np.percentile(z['estavel'], 10), 2),
             'posto_estavel_p90': _r(np.percentile(z['estavel'], 90), 2), 'posto_efetivo': _r(np.median(z['efetivo']), 1),
             'norma': _r(np.median(z['norma'])), 'energia1': _r(100 * np.median(e[:, 0]), 2),
             'sigma2_sigma1': _r(np.median(np.sqrt(e[:, 1] / np.maximum(e[:, 0], 1e-30))))}
        if os.path.exists(_arq(saida, 'forma', L)):
            f = np.load(_arq(saida, 'forma', L))
            x.update(curtose=_r(np.median(f['curtose'])), faixa=_r(np.median(f['faixa']), 1), p99_p50=_r(np.median(f['p99'] / f['p50']), 2),
                     pico_linha=_r(np.median(f['pico_linha']), 2), pico_coluna=_r(np.median(f['pico_coluna']), 2),
                     fora4=_r(1e6 * np.median(f['fora4']), 1), desvio=_r(np.median(f['desvio']), 5))
        if os.path.exists(_arq(saida, 'quant', L)):
            q = np.load(_arq(saida, 'quant', L))
            for nome in ('int8', 'int4', 'fp8'):
                v = q['sqnr_' + nome]
                x['sqnr_' + nome] = _r(np.nanmedian(v), 2)
                x['sqnr_' + nome + '_p05'] = _r(np.nanpercentile(v, 5), 2)
        if corte is not None and os.path.exists(_arq(saida, 'lexico', L)):
            zt = np.load(_arq(saida, 'lexico', L))['ztopo'][:, 0]
            x.update(lexico_z=_r(np.median(zt), 2), lexico_z_controle_p95=_r(corte, 2), lexico_acima_do_acaso=_r(100 * np.mean(zt > corte), 1))
        if 'c_estavel' in z.files:
            x.update(comum_posto_estavel=_r(z['c_estavel'][0], 2), comum_posto_efetivo=_r(z['c_efetivo'][0], 1),
                     comum_norma=_r(z['c_norma'][0]))
        if L in oro:
            i = oro[L]
            x.update(roteador_posto_efetivo=_r(rot['efetivo'][i], 1), roteador_posto_estavel=_r(rot['estavel'][i], 2),
                     chave_cos_vizinho=_r(np.median(rot['cos'][i])), chave_cos_acima_05=_r(100 * np.mean(rot['cos'][i] > 0.5), 1),
                     chave_norma=_r(np.median(rot['norma'][i])))
        if L in ore:
            i = ore[L]
            x.update(escrita_do_vizinho_de_chave=_r(np.nanmedian(rel['escrita_viz_chave'][i])) if L in oro else None,
                     escrita_mais_parecida=_r(np.median(rel['escrita_max'][i])), escrita_ao_acaso=_r(np.median(rel['escrita_acaso'][i])))
        linhas.append(x)
    return linhas


# ---------------------------------------------------------------- comandos

def _sha256(arq):
    h = hashlib.sha256()
    buf = bytearray(1 << 24)
    with open(arq, 'rb', buffering=0) as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(memoryview(buf)[:n])
    return h.hexdigest()


def etapa_soma(arqs, saida, refazer=False):
    """SHA-256 of each source file. Reuses the saved checksum if the file's size and date have not changed."""
    from concurrent.futures import ThreadPoolExecutor
    p = os.path.join(saida, 'fontes.json')
    velho = {x['caminho']: x for x in json.load(open(p))} if os.path.exists(p) and not refazer else {}
    t0 = time.time()

    def um(a):
        st, v = os.stat(a), velho.get(a)
        if v and v['bytes'] == st.st_size and v['mtime_ns'] == st.st_mtime_ns:
            return v
        return {'arquivo': os.path.basename(a), 'caminho': a, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns,
                'sha256': _sha256(a), 'quando': time.strftime('%d/%m/%Y %H:%M')}
    with ThreadPoolExecutor(4) as ex:
        fontes = list(ex.map(um, arqs))
    json.dump(fontes, open(p + '.parte', 'w'), ensure_ascii=False, indent=1)
    os.replace(p + '.parte', p)
    return fontes, time.time() - t0


def _identidade(arqs, a):
    base = [[os.path.basename(x), os.path.getsize(x), os.stat(x).st_mtime_ns] for x in arqs]
    cfg = {'versao': VERSAO, 'direcoes': a.direcoes, 'tokens': a.tokens}
    return hashlib.sha1(json.dumps([base, cfg], sort_keys=True).encode()).hexdigest()[:16], base, cfg


def cmd_varrer(a):
    arqs = _partes(a.arquivos)
    if not arqs or not all(os.path.isfile(x) for x in arqs):
        raise SystemExit('arquivo nao encontrado: %s' % ', '.join(a.arquivos))
    t0 = time.time()
    tens, meta, arq_tok = indice_gguf(arqs)
    d = meta.get('embedding_length')
    for n in SAIDA:
        if n in tens:
            d = d or min(tens[n]['forma'][0], tens[n]['forma'][-1])
    plano = _plano(tens)
    if a.camadas:
        quer = {int(x) for x in a.camadas.split(',')}
        plano = {L: c for L, c in plano.items() if L in quer}
    if not plano or not d:
        raise SystemExit('nao achei matrizes de escrita (%s) neste arquivo' % ', '.join(ESCRITA))
    nome = re.sub(r'[^a-z0-9]+', '-', (meta.get('general.name') or os.path.basename(arqs[0])).lower()).strip('-')
    saida = a.saida or os.path.join('varredura', nome)
    os.makedirs(saida, exist_ok=True)
    ident, base, cfg = _identidade(arqs, a)
    ind = os.path.join(saida, 'indice.json')
    if os.path.exists(ind) and not a.refazer:
        velho = json.load(open(ind))
        if velho.get('identidade') != ident:
            raise SystemExit('a pasta %s guarda a varredura de outro arquivo ou de outra configuracao; '
                             'use --saida OUTRA ou --refazer' % saida)
    if a.refazer:
        for f in glob.glob(os.path.join(saida, '*.npz')):
            os.remove(f)
    gb = sum(c['escrita']['bytes'] for c in plano.values()) / 1e9
    print('%s: %d camadas, espaco interno %d, %.1f GB de matrizes de escrita; cabecalhos em %.1f s'
          % (meta.get('general.name', nome), len(plano), d, gb, time.time() - t0), flush=True)
    tempos = {'cabecalhos': round(time.time() - t0, 1)}
    tempos['roteador'] = round(etapa_roteador(plano, d, saida), 1)
    print('  roteador: %.1f s' % tempos['roteador'], flush=True)
    seg, pico = etapa_escrita(plano, d, saida, a)
    tempos['escrita'] = round(seg, 1)
    tempos['lexico'] = round(etapa_lexico(plano, tens, d, saida, a), 1)
    tempos['relacoes'] = round(etapa_relacoes(plano, saida), 1)
    fontes = None
    if not a.sem_soma:
        fontes, seg = etapa_soma(arqs, saida)
        tempos['soma'] = round(seg, 1)
        print('  soma de conferencia (SHA-256) de %d arquivos, %.1f GB: %.0f s'
              % (len(fontes), sum(x['bytes'] for x in fontes) / 1e9, seg), flush=True)
    if arq_tok and not os.path.exists(os.path.join(saida, 'tokens.json')):
        json.dump(_tokens(arq_tok, meta.get('tokenizer.ggml.model')), open(os.path.join(saida, 'tokens.json'), 'w'), ensure_ascii=False)
    linhas = resumo(plano, saida)
    tempos['total'] = round(time.time() - t0, 1)
    json.dump({'versao': VERSAO, 'identidade': ident, 'arquivos': base, 'caminhos': arqs, 'config': cfg, 'modelo': meta,
               'espaco_interno': d, 'camadas': sorted(plano), 'tempos_s': tempos, 'pico_gb_por_processo': round(pico / 1024, 2),
               'quando': time.strftime('%d/%m/%Y %H:%M'), 'fontes': fontes, 'tensores': {L: {q: c[q]['nome'] for q in c} for L, c in plano.items()}},
              open(ind + '.parte', 'w'), ensure_ascii=False, indent=1)
    os.replace(ind + '.parte', ind)
    json.dump(linhas, open(os.path.join(saida, 'resumo.json'), 'w'), ensure_ascii=False, indent=1)
    print('pronto em %.0f s: %s' % (tempos['total'], os.path.abspath(saida)), flush=True)
    print('  ' + ', '.join('%s %.0f s' % (q, v) for q, v in tempos.items() if q != 'total'), flush=True)


def _fmt(x, n=2):
    return '-' if x is None else ('%.*f' % (n, x)).replace('.', ',')


MEDIDAS = (('escrita', 'estavel', 'posto estavel'), ('escrita', 'efetivo', 'posto efetivo'), ('escrita', 'norma', 'norma'),
           ('forma', 'curtose', 'curtose'), ('forma', 'faixa', 'faixa'), ('forma', 'pico_linha', 'pico de linha'),
           ('forma', 'pico_coluna', 'pico de coluna'), ('forma', 'fora4', 'pesos alem de 4 desvios (por milhao)'),
           ('quant', 'sqnr_int8', 'sinal-ruido INT8 (dB)'), ('quant', 'sqnr_int4', 'sinal-ruido INT4 (dB)'),
           ('quant', 'sqnr_fp8', 'sinal-ruido FP8 (dB)'),
           ('lexico', 'ztopo', 'token extremo'), ('roteador', 'cos', 'cosseno da chave vizinha'),
           ('relacoes', 'escrita_max', 'escrita mais parecida'))


def _medidas(pasta, camadas):
    """{name: {layer: values per expert}} of everything measured per expert."""
    soltos = {}
    for q in ('roteador', 'relacoes'):
        p = os.path.join(pasta, q + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            soltos[q] = (z, {int(L): i for i, L in enumerate(z['camadas'])})
    saida = {}
    for L in camadas:
        cache = {}
        for etapa, campo, nome in MEDIDAS:
            if etapa in soltos:
                z, onde = soltos[etapa]
                if L in onde:
                    saida.setdefault(nome, {})[L] = np.asarray(z[campo][onde[L]], np.float64)
                continue
            if etapa not in cache:
                cache[etapa] = np.load(_arq(pasta, etapa, L)) if os.path.exists(_arq(pasta, etapa, L)) else None
            if cache[etapa] is not None and campo in cache[etapa].files:
                v = cache[etapa][campo]
                saida.setdefault(nome, {})[L] = np.asarray(v[:, 0] if v.ndim > 1 else v, np.float64) * (1e6 if campo == 'fora4' else 1.0)
    return saida


def _anomalias(pasta, camadas, n):
    """Experts farthest from the pattern of their own layer: robust z = (x - median) / (1.4826 * median absolute deviation)."""
    achados = {}
    for nome, por_camada in _medidas(pasta, camadas).items():
        for L, x in por_camada.items():
            med = np.median(x)
            mad = 1.4826 * np.median(np.abs(x - med))
            if not mad > 0:
                continue
            z = (x - med) / mad
            for e in np.nonzero(np.abs(z) > 6)[0]:
                achados.setdefault((L, int(e)), []).append((abs(float(z[e])), nome, float(x[e]), float(med), float(z[e])))
    ordem = sorted(achados.items(), key=lambda kv: (-len(kv[1]), -max(v[0] for v in kv[1])))
    print('%d especialistas com alguma medida a mais de 6 desvios robustos da mediana da camada; os %d com mais medidas fora:'
          % (len(ordem), min(n, len(ordem))))
    for (L, e), vs in ordem[:n]:
        vs.sort(reverse=True)
        print('  camada %2d esp %3d: %d medidas fora; %s' % (L, e, len(vs), '; '.join(
            '%s %s (mediana %s, z %s)' % (nome, _fmt(x, 3), _fmt(med, 3), _fmt(z, 1)) for _, nome, x, med, z in vs[:3])))
    por_camada = {}
    for (L, e) in achados:
        por_camada[L] = por_camada.get(L, 0) + 1
    print('por camada: ' + ', '.join('%d:%d' % (L, por_camada[L]) for L in sorted(por_camada)))


def cmd_ver(a):
    ind = json.load(open(os.path.join(a.pasta, 'indice.json')))
    if a.anomalias:
        return _anomalias(a.pasta, ind['camadas'], a.anomalias)
    if a.forma:
        linhas = json.load(open(os.path.join(a.pasta, 'resumo.json')))
        print('%s: forma dos pesos da escrita (mediana dos especialistas de cada camada)' % ind['modelo'].get('general.name', ''))
        print('cam tipo    desvio  curtose  p99/p50   faixa  pico_linha  pico_coluna  alem_4_desvios(por milhao)')
        for x in linhas:
            print('%3d %-6s %7s %8s %8s %7s %11s %12s %14s' % (
                x['camada'], x['tipo'], _fmt(x.get('desvio'), 5), _fmt(x.get('curtose'), 3), _fmt(x.get('p99_p50')), _fmt(x.get('faixa'), 1),
                _fmt(x.get('pico_linha')), _fmt(x.get('pico_coluna')), _fmt(x.get('fora4'), 1)))
        print('curtose: m4/m2^2 - 3 (0 = sino; alta = poucos pesos muito grandes). faixa: maior |peso| sobre o |peso| mediano.')
        print('pico_linha/coluna: maior pico de uma linha (coluna) sobre o pico mediano (alto = um canal domina a escala).')
        return
    if a.quant:
        linhas = json.load(open(os.path.join(a.pasta, 'resumo.json')))
        print('%s: sinal/ruido (dB) se a escrita de cada especialista fosse quantizada de novo' % ind['modelo'].get('general.name', ''))
        print('cam tipo     INT8  (5% piores)     INT4  (5% piores)      FP8  (5% piores)')
        for x in linhas:
            print('%3d %-6s %6s  %11s %8s  %11s %8s  %11s' % (
                x['camada'], x['tipo'], _fmt(x.get('sqnr_int8')), _fmt(x.get('sqnr_int8_p05')), _fmt(x.get('sqnr_int4')),
                _fmt(x.get('sqnr_int4_p05')), _fmt(x.get('sqnr_fp8')), _fmt(x.get('sqnr_fp8_p05'))))
        print('mediana dos especialistas da camada; entre parenteses, o valor que so 5% dos especialistas ficam abaixo.')
        print('cada 6 dB a mais = erro pela metade. INT8: por linha. INT4: por grupo de 128. FP8: e4m3, uma escala por matriz.')
        print('mede o peso que esta no arquivo contra uma NOVA quantizacao; nao e o dano da quantizacao atual.')
        return
    if a.camada is None:
        linhas = json.load(open(os.path.join(a.pasta, 'resumo.json')))
        print('%s  (varredura de %s, %s s)' % (ind['modelo'].get('general.name', ''), ind['quando'], _fmt(ind['tempos_s']['total'], 0)))
        print('cam tipo   posto_est  (p10-p90)     posto_efe energia1%  s2/s1  comum_est  rot_efe  chave_cos  esc_viz  esc_max  acaso  lex_z  lex>acaso%')
        for x in linhas:
            print('%3d %-6s %9s  (%5s-%5s) %9s %9s %6s %10s %8s %10s %8s %8s %6s %6s %11s' % (
                x['camada'], x['tipo'], _fmt(x['posto_estavel']), _fmt(x['posto_estavel_p10'], 1), _fmt(x['posto_estavel_p90'], 1),
                _fmt(x['posto_efetivo'], 1), _fmt(x['energia1']), _fmt(x.get('sigma2_sigma1')), _fmt(x.get('comum_posto_estavel')),
                _fmt(x.get('roteador_posto_efetivo'), 1), _fmt(x.get('chave_cos_vizinho'), 3), _fmt(x.get('escrita_do_vizinho_de_chave'), 3),
                _fmt(x.get('escrita_mais_parecida'), 3), _fmt(x.get('escrita_ao_acaso'), 3), _fmt(x.get('lexico_z')),
                _fmt(x.get('lexico_acima_do_acaso'), 1)))
        print('posto_est/efe: mediana dos especialistas da camada (escrita). energia1: parte da energia na 1a direcao.')
        print('s2/s1: 2o valor singular sobre o 1o (perto de 1 = a 1a direcao nao se destaca).')
        print('comum_est: posto estavel do especialista comum. rot_efe: posto efetivo das chaves do roteador.')
        print('chave_cos: cosseno da chave com a chave mais parecida. esc_viz: |cos| entre a escrita do especialista e a do')
        print('vizinho de chave. esc_max: |cos| com a escrita mais parecida da camada. acaso: |cos| entre escritas sorteadas.')
        print('lex_z: token mais extremo da 1a direcao, em desvios. lex>acaso%: especialistas acima de 95% das direcoes sorteadas'
              + (' (corte %s).' % _fmt(linhas[0].get('lexico_z_controle_p95')) if linhas else '.'))
        rp = os.path.join(a.pasta, 'roteador.npz')
        if os.path.exists(rp):
            rot = np.load(rp)
            if 'entre_mediana' in rot.files and len(rot['camadas']) > 1:
                M, F, cam = rot['entre_mediana'].copy(), rot['entre_acima_05'], rot['camadas']
                np.fill_diagonal(M, np.nan)
                fora = M[~np.isnan(M)]
                pares = [(M[i, j], F[i, j], int(cam[i]), int(cam[j])) for i in range(len(cam)) for j in range(i + 1, len(cam))
                         if not np.isnan(M[i, j]) and M[i, j] > 0.3]
                print()
                print('Chaves de MESMO indice entre camadas (cosseno; mediana de todos os pares de camadas: %s)' % _fmt(np.median(fora), 3))
                if not pares:
                    print('  nenhum par de camadas com mediana acima de 0,3')
                for m, f, i, j in sorted(pares, reverse=True)[:24]:
                    print('  camada %2d e camada %2d (distancia %2d): mediana %s, %s%% dos especialistas acima de 0,5'
                          % (i, j, j - i, _fmt(m, 3), _fmt(100 * f, 0)))
        return
    L, e = a.camada, a.esp or 0
    z = np.load(_arq(a.pasta, 'escrita', L))
    lx = np.load(_arq(a.pasta, 'lexico', L)) if os.path.exists(_arq(a.pasta, 'lexico', L)) else None
    tok = json.load(open(os.path.join(a.pasta, 'tokens.json'))) if os.path.exists(os.path.join(a.pasta, 'tokens.json')) else None
    print('camada %d, especialista %d de %d' % (L, e, len(z['estavel'])))
    print('  posto estavel %s, posto efetivo %s, norma %s' % (_fmt(z['estavel'][e]), _fmt(z['efetivo'][e], 1), _fmt(z['norma'][e], 3)))
    if os.path.exists(_arq(a.pasta, 'forma', L)):
        f = np.load(_arq(a.pasta, 'forma', L))
        print('  curtose %s, faixa %s, pico de linha %s, pico de coluna %s, %s por milhao alem de 4 desvios'
              % (_fmt(f['curtose'][e], 3), _fmt(f['faixa'][e], 1), _fmt(f['pico_linha'][e]), _fmt(f['pico_coluna'][e]), _fmt(1e6 * f['fora4'][e], 1)))
    if os.path.exists(_arq(a.pasta, 'quant', L)):
        q = np.load(_arq(a.pasta, 'quant', L))
        print('  sinal/ruido se quantizado de novo: INT8 %s dB, INT4 %s dB, FP8 %s dB'
              % (_fmt(q['sqnr_int8'][e]), _fmt(q['sqnr_int4'][e]), _fmt(q['sqnr_fp8'][e])))
    lugar = []
    for nome, por_camada in _medidas(a.pasta, [L]).items():
        if L in por_camada:
            x = por_camada[L]
            lugar.append('%s %.0f%%' % (nome, 100 * np.mean(x < x[e])))
    if lugar:
        print('  posicao na camada (parte dos especialistas abaixo dele): ' + ', '.join(lugar))
    rp = os.path.join(a.pasta, 'roteador.npz')
    if os.path.exists(rp):
        rot = np.load(rp)
        i = list(rot['camadas']).index(L) if L in rot['camadas'] else None
        if i is not None:
            print('  chave mais parecida: especialista %d (cosseno %s); %d chaves com cosseno acima de 0,5'
                  % (rot['viz'][i][e], _fmt(rot['cos'][i][e], 3), rot['n05'][i][e]))
    lp = os.path.join(a.pasta, 'relacoes.npz')
    if os.path.exists(lp):
        rel = np.load(lp)
        if L in rel['camadas']:
            i = list(rel['camadas']).index(L)
            print('  escrita mais parecida: especialista %d (|cos| %s); com o vizinho de chave: |cos| %s'
                  % (rel['escrita_viz'][i][e], _fmt(rel['escrita_max'][i][e], 3), _fmt(rel['escrita_viz_chave'][i][e], 3)))
    if lx is not None and tok:
        for k in range(lx['pos'].shape[1]):
            print('  direcao %d (%s%% da energia)' % (k + 1, _fmt(100 * z['energia'][e][k])))
            for polo, ids, vs in (('+', lx['pos'][e][k], lx['vpos'][e][k]), ('-', lx['neg'][e][k], lx['vneg'][e][k])):
                zs = (vs - lx['media'][e][k]) / max(float(lx['desvio'][e][k]), 1e-9)
                print('    %s  %s' % (polo, '  '.join('%r(%s)' % (tok[t], _fmt(v, 1)) for t, v in zip(ids, zs))))


AZUL, MEIO, VERMELHO, PAPEL, TINTA, TINTA2 = (23, 87, 172), (239, 239, 239), (192, 48, 47), (255, 255, 255), (25, 25, 25), (102, 102, 102)
CORTE_PAINEL = 6.0


def _cores(Z):
    """Z in [-1, 1] -> color: blue (below), gray (at the median), red (above). No value = paper."""
    t = np.nan_to_num(Z, nan=0.0)[..., None].astype(np.float32)
    meio = np.array(MEIO, np.float32)
    polo = np.where(t < 0, np.array(AZUL, np.float32), np.array(VERMELHO, np.float32))
    C = meio + np.abs(t) * (polo - meio)
    C[np.isnan(Z)] = PAPEL
    return C.round().astype(np.uint8)


def _num(x):
    return ('%.3g' % x).replace('.', ',')


def _fonte(ImageFont, tamanho):
    for arq in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                'C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf'):
        if os.path.exists(arq):
            return ImageFont.truetype(arq, tamanho)
    return ImageFont.load_default(size=tamanho)


def cmd_painel(a):
    """One image per measurement: row = layer, column = expert, color = robust z within the layer."""
    from PIL import Image, ImageDraw, ImageFont
    ind = json.load(open(os.path.join(a.pasta, 'indice.json')))
    med = _medidas(a.pasta, ind['camadas'])
    if a.medida:
        todas = sorted(med)
        med = {n: v for n, v in med.items() if a.medida.lower() in n.lower()}
        if not med:
            raise SystemExit('medida nao encontrada; existem: ' + ', '.join(todas))
    saida = a.saida or os.path.join(a.pasta, 'paineis')
    os.makedirs(saida, exist_ok=True)
    f_tit, f_txt, f_peq = (_fonte(ImageFont, t) for t in (18, 13, 11))
    lw, lh = a.largura, 13
    py = lh + 1
    modelo = ind['modelo'].get('general.name', '')
    feitos = []
    for nome, por in med.items():
        cs = [L for L in ind['camadas'] if L in por]
        ne = max(len(por[L]) for L in cs)
        if ne < 2:
            continue
        Z, meds = np.full((len(cs), ne), np.nan), []
        for i, L in enumerate(cs):
            x = por[L]
            m = np.nanmedian(x)
            mad = 1.4826 * np.nanmedian(np.abs(x - m))
            meds.append(m)
            if mad > 0:
                Z[i, :len(x)] = np.clip((x - m) / mad / CORTE_PAINEL, -1, 1)
        C = _cores(Z)
        ml, mt, mr, mb = 64, 76, 96, 84
        W, H = ml + ne * lw + mr, mt + len(cs) * py + mb
        im = Image.new('RGB', (W, H), PAPEL)
        g = ImageDraw.Draw(im)
        g.text((ml, 12), '%s  \u00b7  %s' % (nome, modelo), fill=TINTA, font=f_tit)
        g.text((ml, 38), 'cada c\u00e9lula \u00e9 um especialista; a cor diz quanto ele se afasta da mediana da pr\u00f3pria camada',
               fill=TINTA2, font=f_txt)
        g.text((ml - 8, mt - 8), 'camada', fill=TINTA2, font=f_peq, anchor='rs')
        g.text((ml + ne * lw + 10, mt - 8), 'mediana', fill=TINTA2, font=f_peq, anchor='ls')
        for i, L in enumerate(cs):
            y = mt + i * py
            im.paste(Image.fromarray(np.repeat(np.repeat(C[i:i + 1], lw, 1), lh, 0)), (ml, y))
            g.text((ml - 8, y + lh // 2), str(L), fill=TINTA2, font=f_peq, anchor='rm')
            g.text((ml + ne * lw + 10, y + lh // 2), _num(meds[i]), fill=TINTA, font=f_peq, anchor='lm')
        yb = mt + len(cs) * py
        for e in sorted(set(list(range(0, ne, 64)) + [ne - 1])):
            if e != ne - 1 and ne - 1 - e < 24:
                continue
            x = ml + e * lw + lw // 2
            g.line((x, yb + 1, x, yb + 5), fill=(194, 194, 194))
            g.text((x, yb + 8), str(e), fill=TINTA2, font=f_peq, anchor='mt')
        g.text((ml + ne * lw // 2, yb + 24), 'especialista (\u00edndice na camada)', fill=TINTA2, font=f_peq, anchor='mt')
        lx, lyy, ll = ml, H - 36, 240
        barra = _cores(np.linspace(-1, 1, ll)[None, :])
        im.paste(Image.fromarray(np.repeat(barra, 10, 0)), (lx, lyy))
        for t, r in ((0, '\u2212%g' % CORTE_PAINEL), (ll // 2, '0'), (ll, '+%g' % CORTE_PAINEL)):
            g.text((lx + t, lyy + 14), r, fill=TINTA2, font=f_peq, anchor='mt')
        g.text((lx + ll + 16, lyy + 5), 'desvios robustos em rela\u00e7\u00e3o \u00e0 mediana da camada: azul abaixo, cinza na mediana, vermelho acima',
               fill=TINTA2, font=f_peq, anchor='lm')
        arq = os.path.join(saida, re.sub(r'[^a-z0-9]+', '-', nome.lower()).strip('-') + '.png')
        im.save(arq)
        feitos.append(arq)
        print('  %s (%d x %d)' % (arq, W, H))
    print('%d paineis em %s' % (len(feitos), os.path.abspath(saida)))


def _quant_direto(D):
    """The same calculation as quant(), written another way and in 64 bits, for one expert (d, m)."""
    sinal = (D ** 2).sum()

    def db(Q):
        return 10 * math.log10(sinal / ((Q - D) ** 2).sum())
    s = np.abs(D).max(1)[:, None] / 127
    s[s == 0] = 1
    r = [db(np.clip(np.round(D / s), -127, 127) * s)]
    if D.shape[1] % 128 == 0:
        G = D.reshape(D.shape[0], -1, 128)
        s = np.abs(G).max(2)[:, :, None] / 7
        s[s == 0] = 1
        r.append(db((np.clip(np.round(G / s), -7, 7) * s).reshape(D.shape)))
    else:
        r.append(float('nan'))
    tab = np.array(sorted({k / 8 * 2.0 ** -6 for k in range(8)}
                          | {(1 + k / 8) * 2.0 ** (E - 7) for E in range(1, 16) for k in range(8) if not (E == 15 and k == 7)}))
    esc = np.abs(D).max() / 448
    x = np.abs(D) / esc
    i = np.clip(np.searchsorted(tab, x), 1, len(tab) - 1)
    q = np.where(x - tab[i - 1] <= tab[i] - x, tab[i - 1], tab[i])
    r.append(db(np.sign(D) * q * esc))
    return r


def cmd_conferir(a):
    ind = json.load(open(os.path.join(a.pasta, 'indice.json')))
    if a.soma:
        p = os.path.join(a.pasta, 'fontes.json')
        if not os.path.exists(p):
            raise SystemExit('esta varredura nao guardou a soma de conferencia; rode varrer de novo')
        iguais = True
        for v in json.load(open(p)):
            agora = _sha256(v['caminho']) if os.path.isfile(v['caminho']) else None
            iguais &= agora == v['sha256']
            print('%s  %s  %s' % ('IGUAL ' if agora == v['sha256'] else ('SUMIU ' if agora is None else 'MUDOU '), v['sha256'], v['arquivo']))
        print('os arquivos sao os mesmos da varredura' if iguais else 'ATENCAO: os arquivos NAO sao os mesmos da varredura')
        return
    tens, meta, _ = indice_gguf(ind['caminhos'])
    plano = {L: c for L, c in _plano(tens).items() if L in ind['camadas']}
    d, k, nt = ind['espaco_interno'], ind['config']['direcoes'], ind['config']['tokens']
    rng = np.random.default_rng(a.semente)
    O, _ = _saida_do_modelo(tens, d)
    pior = {'posto_estavel': 0.0, 'posto_efetivo': 0.0, 'direcao': 0.0, 'tokens': 0.0}
    for _ in range(a.n):
        L = int(rng.choice(sorted(plano)))
        te = plano[L]['escrita']
        n = te['forma'][0] if len(te['forma']) == 3 else 1
        e = int(rng.integers(n))
        D = _de_escrita(ler(te, e, e + 1) if len(te['forma']) == 3 else ler(te), d)[0].astype(np.float64)
        Us, sv, _vt = np.linalg.svd(D, full_matrices=False)
        p = sv ** 2 / (sv ** 2).sum()
        est, efe = (sv ** 2).sum() / sv[0] ** 2, math.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
        z = np.load(_arq(a.pasta, 'escrita', L))
        lx = np.load(_arq(a.pasta, 'lexico', L))
        cs = abs(float(z['u'][e, 0].astype(np.float64) @ Us[:, 0]))
        s = O @ Us[:, 0].astype(np.float32)
        if float(z['u'][e, 0].astype(np.float32) @ Us[:, 0].astype(np.float32)) < 0:
            s = -s
        topo = set(np.argsort(-s)[:nt].tolist())
        igual = len(topo & set(lx['pos'][e, 0].tolist())) / nt
        r1, r2 = abs(z['estavel'][e] / est - 1), abs(z['efetivo'][e] / efe - 1)
        pior = {'posto_estavel': max(pior['posto_estavel'], r1), 'posto_efetivo': max(pior['posto_efetivo'], r2),
                'direcao': max(pior['direcao'], 1 - cs), 'tokens': max(pior['tokens'], 1 - igual),
                'forma': pior.get('forma', 0.0), 'quant': pior.get('quant', 0.0)}
        if os.path.exists(_arq(a.pasta, 'forma', L)):
            f = np.load(_arq(a.pasta, 'forma', L))
            w = D.reshape(-1)
            cz = w - w.mean()
            curt = (cz ** 4).mean() / (cz ** 2).mean() ** 2 - 3
            p99 = np.percentile(np.abs(w), 99)
            pl = np.abs(D).max() / np.median(np.abs(D).max(1))
            erros = (abs(f['curtose'][e] - curt) / max(abs(curt), 1e-9), abs(f['p99'][e] / p99 - 1), abs(f['pico_linha'][e] / pl - 1))
            pior['forma'] = max(pior['forma'], *erros)
        if os.path.exists(_arq(a.pasta, 'quant', L)):
            q = np.load(_arq(a.pasta, 'quant', L))
            for nome, v in zip(('sqnr_int8', 'sqnr_int4', 'sqnr_fp8'), _quant_direto(D)):
                if not math.isnan(v):
                    pior['quant'] = max(pior.get('quant', 0.0), abs(float(q[nome][e]) - v))
        print('camada %2d esp %3d: posto estavel %s (SVD direta %s), posto efetivo %s (%s), |cos| da direcao %.6f, tokens iguais %d de %d'
              % (L, e, _fmt(z['estavel'][e], 3), _fmt(est, 3), _fmt(z['efetivo'][e], 2), _fmt(efe, 2), cs, round(igual * nt), nt))
    print('pior erro relativo: posto estavel %.2e, posto efetivo %.2e; pior 1-|cos| %.2e; pior parte de tokens diferentes %.0f%%; '
          'forma (curtose, p99, pico de linha) %.2e; sinal/ruido: pior diferenca %.4f dB'
          % (pior['posto_estavel'], pior['posto_efetivo'], pior['direcao'], 100 * pior['tokens'], pior.get('forma', 0.0),
             pior.get('quant', 0.0)))


def main():
    ap = argparse.ArgumentParser(description='Escaneia os pesos de um modelo GGUF sem carregar o modelo.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('varrer')
    v.add_argument('arquivos', nargs='+')
    v.add_argument('--saida')
    v.add_argument('--processos', type=int, default=8)
    v.add_argument('--linhas', type=int, default=2, help='linhas de BLAS por processo')
    v.add_argument('--bloco', type=int, default=32, help='especialistas lidos por vez')
    v.add_argument('--direcoes', type=int, default=3)
    v.add_argument('--tokens', type=int, default=20)
    v.add_argument('--camadas')
    v.add_argument('--refazer', action='store_true')
    v.add_argument('--sem-soma', dest='sem_soma', action='store_true', help='nao calcular o SHA-256 dos arquivos')
    v.set_defaults(f=cmd_varrer)
    w = sub.add_parser('ver')
    w.add_argument('pasta')
    w.add_argument('--camada', type=int)
    w.add_argument('--esp', type=int)
    w.add_argument('--forma', action='store_true', help='tabela da forma dos pesos por camada')
    w.add_argument('--quant', action='store_true', help='sinal/ruido da quantizacao simulada por camada')
    w.add_argument('--anomalias', type=int, nargs='?', const=30, default=0, help='especialistas mais fora do padrao da camada')
    w.set_defaults(f=cmd_ver)
    c = sub.add_parser('conferir')
    c.add_argument('pasta')
    c.add_argument('--n', type=int, default=5)
    c.add_argument('--semente', type=int, default=1)
    c.add_argument('--soma', action='store_true', help='refaz o SHA-256 dos arquivos e compara com o da varredura')
    c.set_defaults(f=cmd_conferir)
    q = sub.add_parser('painel')
    q.add_argument('pasta')
    q.add_argument('--medida', help='parte do nome da medida; sem isso, todas')
    q.add_argument('--saida')
    q.add_argument('--largura', type=int, default=3, help='pixels por especialista')
    q.set_defaults(f=cmd_painel)
    a = ap.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
