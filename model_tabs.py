"""Panel tabs that read the model file or have their own process."""
import argparse
import base64
import contextlib
import ctypes
import fnmatch
import glob
import hashlib
import json
import math
import mmap
import os
import random
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unicodedata
import urllib.request
import zipfile
import zlib
from pathlib import Path

import moe_scanner as E
import numpy as np

import live_weights as pv
import measurements
import tabs

AQUI = os.path.dirname(os.path.abspath(__file__))

LISTA = {'quando': 0, 'itens': []}


def _pastas():
    """The folders with GGUF files: PESOS_MODELS, then trace/pastas.json (a list), then ~/models."""
    if os.environ.get('PESOS_MODELS'):
        return [p for p in os.environ['PESOS_MODELS'].split(os.pathsep) if p]
    try:
        return json.load(open(os.path.join(AQUI, 'trace', 'pastas.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return [os.path.expanduser('~/models')]


def _modelos():
    """GGUF files in the folders listed in trace/pastas.json. Left out: image projectors, drafts, embeddings and skeleton pieces."""
    if time.time() - LISTA['quando'] > 60:
        it = {}
        for p in _pastas():
            for a in glob.glob(os.path.join(p, '**', '*.gguf'), recursive=True):
                n = os.path.basename(a)
                m = re.match(r'(.*)-(\d{5})-of-(\d{5})\.gguf$', n)
                if re.search(r'mmproj|mtp-|draft|dflash|embed|rerank|bge-|nofullattn', n, re.I) or m and m.group(2) != '00001':
                    continue
                tam = sum(os.stat(x).st_size for x in (glob.glob(glob.escape(a[:a.rindex('-00001-of-')]) + '-*.gguf') if m else [a]))
                it[a] = {'id': a, 'nome': m.group(1) if m else n[:-5], 'gb': round(tam / 1e9, 1), 'tam': tam}
        LISTA.update(quando=time.time(), itens=sorted(it.values(), key=lambda x: x['tam']))
    return LISTA['itens']


def _precisa(m):
    return int(m['tam'] * 1.05) + 3 * tabs.GIB          # weights + open output matrix + context


# ===== weight_shapes (was formas.py) =====
"""Shapes (Dec 22): the shape of each tensor in 2D. The tensor becomes a cloud of points (each row, or each column, is a point) and the
cloud is seen along the directions in which it varies most: position = 1st and 2nd direction, color = 3rd. Reads from the GGUF on disk (the original), so it
does not use the model or depend on editing being on. The result is kept in formas/ so it opens instantly the second time."""

weight_shapes_SRV = None

weight_shapes_PASTA = os.path.join(AQUI, 'weight_shapes')
CALC = threading.Lock()
TETO = 800 << 20        # numbers per tensor (the token table has 636 million)
weight_shapes_VERSAO = 4
BASE = np.linalg.qr(np.random.default_rng(11).standard_normal((2560, 128)))[0].astype(np.float32)   # fixed directions of the internal space
FRACOES = np.logspace(-3, 0, 16)
weight_shapes_JOB = {'rodando': False, 'erro': ''}
_MAPA = {}
ORDEM = {'dias': 'roda', 'meses': 'roda', 'numeros': 'linha'}     # how to connect the points of a word group
PRIMEIROS = ['dias', 'meses', 'numeros', 'cores']
_TS = {'t': {}}
INDICE = os.path.join(weight_shapes_PASTA, 'indice.json')
_PF = {}            # perfil -> (arquivos, indice lido deles)
_FILHOS = {}        # profile -> process that computes its tensors        # which GGUF files the model uses, to draw with it unloaded
_LANCA = threading.Lock()       # checking and starting the computation is a single step: two requests at once do not open two processes


def _real(a):
    """The panel sees the loaded model's files through that model's process (/proc/<pid>/root/...), a path that disappears
    when the model is unloaded. Returns the real path on disk, which stays valid with the model unloaded."""
    m = re.match(r'/proc/\d+/root(/.*)$', a)
    return m.group(1) if m and os.path.exists(m.group(1)) else a


def _do_disco():
    """No model loaded: the index comes straight from the GGUF files used the last time there was a model."""
    try:
        arqs = json.load(open(INDICE, encoding='utf-8'))['arquivos']
    except (OSError, ValueError, KeyError):
        return {}
    ts = {}
    for a in arqs:
        if os.path.exists(a):
            ts.update(pv.ler_gguf(a))
    return ts


def _perfis():
    """Saved profiles: {id: {nome, arquivos}}. Each profile is a model on disk; the tab draws any of them without loading it."""
    try:
        return json.load(open(os.path.join(weight_shapes_PASTA, 'perfis.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _carregado():
    """GGUF files of the loaded model (or the last one loaded): the profile with these files is the one for the model the
    rest of the panel works on (Weight editor, Names, Concepts)."""
    try:
        _tensores()
    except SystemExit:
        pass
    if _TS.get('arqs'):
        return sorted(_real(a) for a in _TS['arqs'])
    try:
        return sorted(_real(a) for a in json.load(open(INDICE, encoding='utf-8'))['arquivos'])
    except (OSError, ValueError, KeyError):
        return []


def _dele(x, carregado):
    return bool(carregado) and sorted(_real(a) for a in x.get('arquivos') or []) == carregado


def _qual(perfil):
    """Requested profile -> profile that applies: the requested one, if it exists; else the loaded model's; else '' (the loaded one, without a profile)."""
    ps = _perfis()
    if perfil in ps:
        return perfil
    c = _carregado()
    return next((i for i, x in ps.items() if _dele(x, c)), '')


def _tensores(perfil=''):
    """Tensor index. With a profile: read from the profile's GGUF files (needs no loaded model).
    Without a profile: the loaded model. Panel busy with another operation: uses the last index read.
    Model unloaded: uses the last index read or, if the panel has just started, reads the index from the GGUF files themselves."""
    if perfil:
        x = _perfis().get(perfil)
        if not x:
            pv.fim('Esse perfil de modelo não existe mais.')
        chave = tuple(x['arquivos'])
        if _PF.get(perfil, (None, None))[0] != chave:
            ts = {}
            for a in chave:
                if not os.path.exists(a):
                    pv.fim(f'O arquivo do modelo não está no disco: {a}')
                ts.update(pv.ler_gguf(a))
            _PF[perfil] = (chave, ts)
        return _PF[perfil][1]
    ocupado = True
    if weight_shapes_SRV.TRAVA.acquire(timeout=3):
        ocupado = False
        try:
            ts = dict(weight_shapes_SRV.sessao().tensores)
            arqs = sorted({_real(t['arq']) for t in ts.values()})
            if arqs != _TS.get('arqs'):
                try:
                    os.makedirs(weight_shapes_PASTA, exist_ok=True)
                    with open(INDICE + '.tmp', 'w', encoding='utf-8') as f:
                        json.dump({'arquivos': arqs}, f)
                    os.replace(INDICE + '.tmp', INDICE)
                    _TS['arqs'] = arqs
                except OSError:
                    pass
            _TS.update(t=ts, sem_modelo=False)
        except (SystemExit, Exception):
            _TS['sem_modelo'] = True
        finally:
            weight_shapes_SRV.TRAVA.release()
    if not _TS['t']:
        _TS['t'] = _do_disco()
    if not _TS['t']:
        pv.fim('O painel está ocupado com outra operação. Tente de novo em instantes.' if ocupado else
               'Sem modelo carregado e sem lista de tensores guardada. Carregue o modelo uma vez e abra esta aba de novo.')
    return _TS['t']


def _nomes():
    """Names already given to the tensors (Tensor names tab), read from that tab's file: does not depend on the model."""
    try:
        return {k: [v.get('nome', ''), v.get('faz', '')] for k, v in tabs._tensor_names_carrega()['nomes'].items() if v.get('nome')}
    except Exception:
        return {}


def _tensor_names_camadas():
    """Names already given to the layers (by the AI, after skipping each one): {number: [name, what happened in the test]}."""
    try:
        return {k: [v.get('nome', ''), v.get('faz', '')] for k, v in tabs._tensor_names_carrega().get('camadas', {}).items() if v.get('nome')}
    except Exception:
        return {}


def _tensor_names_perfil(perfil):
    """Tensor names of a profile that is not the loaded one (inherited, or given from the facts alone, without a test): {tensor: [name, what it does]}."""
    try:
        return {k: v for k, v in json.load(open(os.path.join(weight_shapes_PASTA, f'nomes_{perfil}.json'), encoding='utf-8'))['nomes'].items() if v and v[0]}
    except (OSError, ValueError, KeyError):
        return {}


def _serve(t):
    d = t['dims']
    return len(d) == 2 and min(d) >= 16 and t['n'] <= TETO and t['tipo'] in pv.LEITURA


def _fam(nome):
    m = re.match(r'blk\.(\d+)\.(.+?)(\.weight)?$', nome)
    return (m.group(2), int(m.group(1))) if m else (re.sub(r'\.weight$', '', nome), None)


def _matriz(t):
    d = t['dims']
    W = np.empty((d[1], d[0]), np.float32)
    passo = max(1, (64 << 20) // d[0])
    for i in range(0, d[1], passo):
        j = min(d[1], i + passo)
        W[i:j] = pv.ler_disco(t, i * d[0], (j - i) * d[0]).reshape(j - i, d[0])
    return W


def _forma(A, k=3):
    """A (M, n) with n <= M. Returns the M points and the n points, each cloud centered and seen along its k strongest directions,
    and how much of each cloud's variation lies in each direction."""
    M, n = A.shape
    mu = A.mean(0, dtype=np.float64)
    nu = A.mean(1, dtype=np.float64)
    G, G2 = np.zeros((n, n), np.float64), np.zeros((n, n), np.float64)
    passo = max(1, (64 << 20) // (n * 4))
    for i in range(0, M, passo):                        # takes the mean out BEFORE the product: taking it out afterwards leaves rounding
        b = A[i:i + passo].astype(np.float64)           # residue, which in an almost constant matrix showed up as variation
        c = (b - mu).astype(np.float32)
        G += (c.T @ c).astype(np.float64)
        c = (b - nu[i:i + passo, None]).astype(np.float32)
        G2 += (c.T @ c).astype(np.float64)
    lam, V = np.linalg.eigh(G)
    lam, V = np.maximum(lam[::-1], 0), V[:, ::-1]
    grande = (A @ V[:, :k].astype(np.float32)) - (mu @ V[:, :k]).astype(np.float32)
    lam2, V2 = np.linalg.eigh(G2)
    lam2, V2 = np.maximum(lam2[::-1], 0), V2[:, ::-1]
    pequeno = (V2[:, :k] * np.sqrt(lam2[:k])).astype(np.float32)
    return grande, pequeno, (lam / (lam.sum() or 1)).astype(np.float32), (lam2 / (lam2.sum() or 1)).astype(np.float32)


def _quant(P):
    """Points as integers from -32767 to 32767: the 3 directions on the same scale (the shape is not stretched), a very distant point stays on the edge.
    Also returns the number and the true place of those left on the edge, on the same scale: the drawing uses that one."""
    xy = P[:, :2] - np.median(P[:, :2], 0)
    r = float(np.percentile(np.abs(xy), 99.8)) * 1.12 or 1.0
    q = np.empty((len(P), 3), np.int16)
    q[:, :2] = np.round(np.clip(xy / r, -1, 1) * 32767)
    v = np.column_stack((xy, P[:, 2] - np.median(P[:, 2]))) / r
    q[:, 2] = np.round(np.clip(v[:, 2], -1, 1) * 32767)     # 3rd direction on the same scale: it is the depth
    i = np.flatnonzero((np.abs(v) > 1).any(1))
    return q, i.astype(np.int32), v[i].astype(np.float32)


def _feitio(W):
    """Numbers that describe the tensor's shape regardless of its size: how the values are distributed and how much
    the rows and columns differ in strength. Plus the use of the internal space (2560), when one side of the tensor is in it."""
    am = W.reshape(-1)[:: max(1, W.size // 1_000_000)]
    q = np.percentile(np.abs(am), [50, 90, 99, 99.9, 99.99]) / (float(am.std()) or 1.0)
    nl = np.sqrt(np.einsum('ij,ij->i', W, W, dtype=np.float64))
    nc = np.sqrt(np.einsum('ij,ij->j', W, W, dtype=np.float64))
    extra = [nl.std() / (nl.mean() or 1), np.log(max(nl.max(), 1e-30) / (nl.mean() or 1)), nc.std() / (nc.mean() or 1), np.log(max(nc.max(), 1e-30) / (nc.mean() or 1))]
    sk = np.zeros(0, np.float32)
    if 2560 in W.shape:
        X = W @ BASE if W.shape[1] == 2560 else np.ascontiguousarray(W.T) @ BASE
        sk = (X.T @ X)[np.triu_indices(BASE.shape[1])].astype(np.float32)
    return np.concatenate([np.log(np.maximum(q, 1e-30)), extra]).astype(np.float32), sk


def _curva(e):
    """How much of the variation is already in the first directions, at 16 fixed fractions of the total number of directions."""
    c = np.concatenate([[0.0], np.cumsum(e, dtype=np.float64)])       # c[k] = share of the first k directions
    return np.interp(FRACOES * len(e), np.arange(len(c)), c)


def _weight_shapes_arq(t):
    try:
        mt = int(os.path.getmtime(t['arq']))
    except OSError:
        mt = 0
    chave = f'{weight_shapes_VERSAO}|{os.path.basename(t["arq"])}|{t["pos"]}|{t["bytes"]}|{mt}'
    return os.path.join(weight_shapes_PASTA, hashlib.sha1(chave.encode()).hexdigest()[:20] + '.npz')


def _weight_shapes_le(arq):
    try:
        with np.load(arq) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def _pega(nome, perfil=''):
    t = _tensores(perfil).get(nome)
    if not t or not _serve(t):
        pv.fim('Esse tensor não tem forma em 2D para desenhar.')
    arq = _weight_shapes_arq(t)
    z = _weight_shapes_le(arq)
    if z and 'cv' in z:             # those saved before Dec 25 lack the true place of the distant points: redo
        return t, z, True
    with CALC:
        z = _weight_shapes_le(arq)
        if z and 'cv' in z:
            return t, z, True
        t0 = time.time()
        W = _matriz(t)
        aq, sk = _feitio(W)
        virou = W.shape[0] < W.shape[1]
        A = np.ascontiguousarray(W.T) if virou else W
        del W
        grande, pequeno, eg, ep = _forma(A)
        del A
        linhas, colunas, el, ec = (pequeno, grande, ep, eg) if virou else (grande, pequeno, eg, ep)
        (pl, li, lv), (pc, ci, cv) = _quant(linhas), _quant(colunas)
        z = {'pl': pl, 'pc': pc, 'li': li, 'lv': lv, 'ci': ci, 'cv': cv, 'el': el, 'ec': ec, 'aq': aq, 'sk': sk, 'seg': np.float32(time.time() - t0)}
        os.makedirs(weight_shapes_PASTA, exist_ok=True)
        with open(arq + '.tmp', 'wb') as f:
            np.savez(f, **z)
        os.replace(arq + '.tmp', arq)
        return t, z, False


def weight_shapes_r_estado(_, q):
    perfil = _qual(q.get('perfil') or '')
    ps, carr = _perfis(), _carregado()
    princ = not perfil or _dele(ps[perfil], carr)
    fam = {}
    for nome, t in _tensores(perfil).items():
        if not _serve(t):
            continue
        f, c = _fam(nome)
        fam.setdefault(f, {'id': f, 'dims': t['dims'], 'tipo': t['tipo'], 'itens': []})['itens'].append([c, nome])
    lista = sorted(fam.values(), key=lambda x: (x['itens'][0][0] is None, x['id']))
    for x in lista:
        x['itens'].sort(key=lambda i: -1 if i[0] is None else i[0])
    return {'familias': lista, 'sem_modelo': princ and bool(_TS.get('sem_modelo')), 'nomes': _nomes() if princ else _tensor_names_perfil(perfil), 'camadas': _tensor_names_camadas() if princ else {}, 'perfil': perfil, 'principal': princ,
            'perfis': [{'id': i, 'nome': x.get('nome', i), 'principal': _dele(x, carr)} for i, x in ps.items()]}


def _no_raio(P):
    return P / (float(np.percentile(np.sqrt((P * P).sum(1)), 99.5)) * 1.1 or 1.0)


def _longe_juntas(fatores, nl):
    """(number, true place) of the points that _juntas brought to the edge, on the drawing's scale."""
    V = np.concatenate((_no_raio(fatores[:nl]), _no_raio(fatores[nl:])))
    i = np.flatnonzero((V * V).sum(1) > 1)
    return i, V[i]


def _lista_longe(i, V):
    return [[int(k), *(round(float(x), 4) for x in v)] for k, v in zip(i, V)]


def _juntas(W, k=3):
    """Rows and columns of the same tensor in the same space. Without centering: W = U S Vt, row i sits at U[i]*sqrt(S) and column j at
    V[j]*sqrt(S), so the product of the row's point and the column's point is the weight W[i, j] in the part the k directions show.
    Each cloud is set to the same radius (multiplying a whole cloud by a number does not change which side each point is on)."""
    virou = W.shape[0] < W.shape[1]
    A = np.ascontiguousarray(W.T) if virou else W
    M, n = A.shape
    G = np.zeros((n, n), np.float64)
    passo = max(1, (256 << 20) // (n * 4))
    for i in range(0, M, passo):
        b = A[i:i + passo]
        G += (b.T @ b).astype(np.float64)
    lam, V = np.linalg.eigh(G)
    lam, V = np.maximum(lam[::-1], 0), V[:, ::-1]
    rs = np.sqrt(np.sqrt(lam[:k]))
    pequeno = V[:, :k] * rs
    grande = (A @ V[:, :k].astype(np.float32)).astype(np.float64) / np.maximum(rs, 1e-30)
    linhas, colunas = (pequeno, grande) if virou else (grande, pequeno)
    partes = []
    for P in (linhas, colunas):
        P = _no_raio(P)
        raio = np.sqrt((P * P).sum(1))
        partes.append(P / np.maximum(raio, 1.0)[:, None])       # a very distant point comes to the edge without changing sides
    fatores = np.concatenate((linhas, colunas)).astype(np.float64)
    return np.round(np.concatenate(partes) * 32767).astype(np.int16), (lam / (lam.sum() or 1)).astype(np.float32), fatores


def _pega_juntas(nome, perfil=''):
    t = _tensores(perfil).get(nome)
    if not t or not _serve(t):
        pv.fim('Esse tensor não tem forma em 2D para desenhar.')
    arq = os.path.join(weight_shapes_PASTA, 'juntas-v2', os.path.basename(_weight_shapes_arq(t)))
    z = _weight_shapes_le(arq)
    if z:
        return t, z, True
    with CALC:
        z = _weight_shapes_le(arq)
        if z:
            return t, z, True
        t0 = time.time()
        pj, ej, fatores = _juntas(_matriz(t))
        z = {'pj': pj, 'ej': ej, 'fatores': fatores, 'seg': np.float32(time.time() - t0)}
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        with open(arq + '.tmp', 'wb') as f:
            np.savez(f, **z)
        os.replace(arq + '.tmp', arq)
        return t, z, False


def _metade(e):
    if not np.any(e):
        return None
    return int(np.searchsorted(np.cumsum(e, dtype=np.float64), 0.5)) + 1


def _weight_shapes_indice(valor, tamanho):
    if type(valor) is not int or not 0 <= valor < tamanho:
        pv.fim('Índice fora das dimensões do tensor.')
    return valor


def r_par(_, q):
    perfil = _qual(q.get('perfil') or '')
    t, z, _ = _pega_juntas(q.get('t') or '', perfil)
    nc, nl = t['dims'][:2]
    i = _weight_shapes_indice(q.get('linha'), nl)
    j = _weight_shapes_indice(q.get('coluna'), nc)
    peso = float(pv.ler_disco(t, i * nc + j, 1)[0])
    estimativa = float(z['fatores'][i] @ z['fatores'][nl + j])
    return {'peso': peso, 'estimativa': estimativa, 'diferenca': peso - estimativa}


def r_grupo(_, q):
    t = _tensores(_qual(q.get('perfil') or '')).get(q.get('t') or '')
    if not t or not _serve(t):
        pv.fim('Tensor indisponível.')
    nc, nl = t['dims'][:2]
    ids = q.get('linhas')
    if not isinstance(ids, list) or not 0 < len(ids) < nl:
        pv.fim('Selecione uma parte das linhas e deixe outras para comparação.')
    grupo = np.zeros(nl, dtype=bool)
    for i in ids:
        grupo[_weight_shapes_indice(i, nl)] = True
    ids_ref = q.get('referencia')
    if ids_ref is None:
        referencia = ~grupo
    else:
        if not isinstance(ids_ref, list) or not 0 < len(ids_ref) < nl:
            pv.fim('Selecione um grupo de referência válido.')
        referencia = np.zeros(nl, dtype=bool)
        for i in ids_ref:
            referencia[_weight_shapes_indice(i, nl)] = True
        if np.any(grupo & referencia):
            pv.fim('Os grupos precisam ter linhas distintas.')
    n_ref = int(referencia.sum())
    n = int(grupo.sum())
    soma = np.zeros(nc, np.float64)
    restante = np.zeros_like(soma)
    passo = max(1, (4 << 20) // nc)
    with CALC:
        for ini in range(0, nl, passo):
            fim = min(nl, ini + passo)
            bloco = pv.ler_disco(t, ini * nc, (fim - ini) * nc).reshape(-1, nc)
            mascara = grupo[ini:fim, None]
            soma += bloco.sum(axis=0, where=mascara, dtype=np.float64)
            restante += bloco.sum(axis=0, where=referencia[ini:fim, None], dtype=np.float64)
    delta = soma / n - restante / n_ref
    ordem = np.argsort(-np.abs(delta), kind='stable')[:10]
    return {'linhas': n, 'restantes': n_ref,
            'colunas': [[int(j), float(delta[j])] for j in ordem]}


def r_ver(_, q):
    nome, perfil = q.get('t') or '', _qual(q.get('perfil') or '')
    if q.get('lado') == 'juntas':
        t, z, guardado = _pega_juntas(nome, perfil)
        P, e, d = z['pj'], z['ej'], t['dims']
        return {'nome': nome, 'dims': d, 'tipo': t['tipo'], 'lado': 'juntas', 'pontos': int(len(P)), 'nl': d[1], 'nc': d[0], 'palavras': _vocab_liga(nome, t), 'pulso': _pulso_liga(nome, t),
                'duas': float(e[:2].sum()), 'tres': float(e[:3].sum()),
                'meia': _metade(e), 'direcoes': int(len(e)),
                'espectro': [round(float(x), 5) for x in e[:200] / (float(e[0]) or 1)],
                'guardado': guardado, 'seg': round(float(z['seg']), 1), 'longe': _lista_longe(*_longe_juntas(z['fatores'], d[1])),
                'dados': base64.b64encode(np.ascontiguousarray(P, '<i2').tobytes()).decode()}
    lado = 'colunas' if q.get('lado') == 'colunas' else 'linhas'
    t, z, guardado = _pega(nome, perfil)
    P, e = (z['pl'], z['el']) if lado == 'linhas' else (z['pc'], z['ec'])
    d = t['dims']
    return {'nome': nome, 'dims': d, 'tipo': t['tipo'], 'lado': lado, 'pontos': int(len(P)), 'palavras': _vocab_liga(nome, t), 'pulso': _pulso_liga(nome, t),
            'tamanho': d[0] if lado == 'linhas' else d[1], 'duas': float(e[:2].sum()), 'tres': float(e[:3].sum()), 'primeira': float(e[0]),
            'meia': _metade(e), 'direcoes': int(len(e)),
            'espectro': [round(float(x), 5) for x in e[:200] / (float(e[0]) or 1)],
            'guardado': guardado, 'seg': round(float(z['seg']), 1),
            'longe': _lista_longe(z['li'], z['lv']) if lado == 'linhas' else _lista_longe(z['ci'], z['cv']),
            'dados': base64.b64encode(np.ascontiguousarray(P, '<i2').tobytes()).decode()}


def _plano(C):
    """Words (n, dim) -> position along the cloud's 3 strongest directions (x and y on the same scale) and how much the first 2 show."""
    X = C - C.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    P = np.zeros((len(C), 3))
    P[:, :min(3, len(S))] = (U * S)[:, :3]
    e = S ** 2 / ((S ** 2).sum() or 1)
    P /= float(np.abs(P).max()) * 1.25 or 1.0
    return P, float(e[:2].sum()), float(e[:3].sum())


def _vizinhos(C, ordem):
    """How many words have the previous or next word of the list as their nearest neighbor (in the whole measured state), and how many would by chance."""
    n = len(C)
    if ordem not in ('roda', 'linha') or n < 4:
        return None
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    np.fill_diagonal(D, np.inf)
    perto, k, acaso = D.argmin(1), 0, 0.0
    for i in range(n):
        viz = {(i - 1) % n, (i + 1) % n} if ordem == 'roda' else {j for j in (i - 1, i + 1) if 0 <= j < n}
        k += int(perto[i]) in viz
        acaso += len(viz) / (n - 1)
    return [int(k), n, round(acaso, 1)]


def r_conceitos(_, q):
    perfil = _qual(q.get('perfil') or '')
    pasta = 'conceitos' if not perfil or _dele(_perfis()[perfil], _carregado()) else 'conceitos_' + perfil      # the measured words come from a single model
    gs = []
    for a in glob.glob(os.path.join(weight_shapes_PASTA, pasta, '*.json')):
        try:
            g = json.load(open(a, encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if len(g.get('palavras') or []) >= 3:
            gs.append(g)
    gs.sort(key=lambda g: (PRIMEIROS.index(g['id']) if g['id'] in PRIMEIROS else len(PRIMEIROS), g['id']))
    saida, tudo, donos = [], [], []
    for n, g in enumerate(gs):
        C = np.array([p['c'] for p in g['palavras']], np.float64)
        ordem = ORDEM.get(g['id'], g.get('ordem') or '')
        P, mostra, mostra3 = _plano(C)
        saida.append({'id': g['id'], 'nome': g['nome'], 'moldura': g.get('moldura', ''), 'quando': g.get('quando', ''), 'ordem': ordem,
                      'mostra': mostra, 'mostra3': mostra3, 'vizinhos': _vizinhos(C, ordem),
                      'pontos': [{'txt': p['txt'], 'resposta': p.get('resposta', ''), 'x': round(float(P[i, 0]), 4), 'y': round(float(P[i, 1]), 4),
                                  'z': round(float(P[i, 2]), 4)} for i, p in enumerate(g['palavras'])]})
        tudo += [p['c'] for p in g['palavras']]
        donos += [(n, p['txt'], p.get('resposta', '')) for p in g['palavras']]
    todos = None
    if len(gs) >= 2:
        P, mostra, mostra3 = _plano(np.array(tudo, np.float64))
        todos = {'id': 'todos', 'nome': 'Todos juntos', 'ordem': '', 'mostra': mostra, 'mostra3': mostra3, 'vizinhos': None, 'grupos': [g['nome'] for g in gs],
                 'pontos': [{'txt': t, 'resposta': r, 'g': n, 'x': round(float(P[i, 0]), 4), 'y': round(float(P[i, 1]), 4), 'z': round(float(P[i, 2]), 4)}
                            for i, (n, t, r) in enumerate(donos)]}
    return {'grupos': saida, 'todos': todos}


def _mapa(perfil=''):
    """Map of the whole model: each tensor is a point; close = similar shape. (data or None, done, total)."""
    ts = _tensores(perfil)
    nomes = [n for n, t in ts.items() if _serve(t)]
    arqs = [_weight_shapes_arq(ts[n]) for n in nomes]
    tem = [os.path.exists(a) for a in arqs]
    if not nomes or not all(tem):
        return None, sum(tem), len(nomes)
    chave = (len(arqs), max(os.path.getmtime(a) for a in arqs))
    m = _MAPA.setdefault(perfil, {})
    if m.get('chave') != chave:
        A = []
        for a in arqs:
            with np.load(a) as z:
                A.append(np.concatenate([_curva(z['el']), _curva(z['ec']), z['aq']]))
        A = np.array(A, np.float64)
        A = (A - A.mean(0)) / (A.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(A, full_matrices=False)
        xy = U[:, :3] * S[:3]
        e = S ** 2 / ((S ** 2).sum() or 1)
        xy = xy - (xy.max(0) + xy.min(0)) / 2
        xy = xy / (float(np.abs(xy).max()) or 1.0)
        pontos, conta = [], {}
        for n, (x, y, z) in zip(nomes, xy):
            f, c = _fam(n)
            conta[f] = conta.get(f, 0) + 1
            pontos.append({'nome': n, 'fam': f, 'cam': c, 'x': round(float(x), 4), 'y': round(float(y), 4), 'z': round(float(z), 4)})
        m.update(chave=chave, dados={'pontos': pontos, 'mostra': float(e[:2].sum()), 'mostra3': float(e[:3].sum()), 'familias': sorted(conta.items())})
    return m['dados'], len(nomes), len(nomes)


def _marca(perfil):
    return os.path.join(weight_shapes_PASTA, 'calculo-' + (perfil or 'carregado') + '.json')


def _calculo(perfil):
    """(running, error) of the computation of all tensors of this profile, which runs in another process (weight_shapes_calcular.py)."""
    f = _FILHOS.get(perfil)
    if f and f.poll() is None:      # opened a moment ago: it has not left its mark yet (poll also reaps the one that has finished)
        return True, ''
    try:
        m = json.load(open(_marca(perfil), encoding='utf-8'))
    except (OSError, ValueError):
        return False, ''
    try:
        pid = int(m.get('pid') or 0)
        vivo = pid > 0 and open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError, ValueError):
        vivo = False
    return (True, '') if vivo else (False, m.get('erro', ''))


def weight_shapes_r_mapa(_, q):
    perfil = _qual(q.get('perfil') or '')
    dados, feitos, total = _mapa(perfil)
    with _LANCA:
        rodando, erro = _calculo(perfil)
        if dados is None and q.get('calcular') and not rodando:
            _FILHOS[perfil] = subprocess.Popen([sys.executable, os.path.join(AQUI, 'cli.py'), 'weight_shapes_calcular', perfil], cwd=AQUI, start_new_session=True,
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rodando, erro = True, ''
    return dict(dados or {}, pronto=dados is not None, feitos=feitos, total=total, rodando=rodando, erro='' if dados is not None else erro)


def weight_shapes_r_medidas(_, q):
    """Per-layer measures already saved for the profile's model, to color the Model map. Only reads the disk."""
    perfil = _qual(q.get('perfil') or '')
    arqs = _perfis()[perfil]['arquivos'] if perfil else _carregado()
    camadas = [c for c in (_vis_camada(t) for t in _tensores(perfil)) if c is not None]
    if not arqs or not camadas:
        return {'medidas': []}
    um, n = _vis_modelo_id(arqs), max(camadas) + 1
    pasta, ind = _lidas().get(um, (None, None))
    return {'medidas': _vis_disco(*_vis_salvas(um), n) + [t for t in (_vis_moe(_moe_scanner_aba_medidas(pasta, ind), n) if ind else []) if t]}


def r_perfil(_, q):
    """Saves a profile. Without 'arquivos': the loaded model's (or the last one loaded)."""
    nome = (q.get('nome') or '').strip()
    pid = re.sub(r'[^a-z0-9]+', '-', (q.get('id') or nome).lower()).strip('-')
    if not nome or not pid:
        pv.fim('Dê um nome ao perfil.')
    arqs = q.get('arquivos') or _carregado()
    if not arqs:
        pv.fim('Não sei quais arquivos o modelo carregado usa. Abra a aba com o modelo carregado uma vez.')
    arqs = [_real(str(a)) for a in arqs]
    for a in arqs:
        if not a.endswith('.gguf') or not os.path.isfile(a):
            pv.fim(f'Não é um arquivo GGUF no disco: {a}')
    ps = _perfis()
    ps[pid] = {'nome': nome, 'arquivos': arqs}
    os.makedirs(weight_shapes_PASTA, exist_ok=True)
    with open(os.path.join(weight_shapes_PASTA, 'perfis.json.tmp'), 'w', encoding='utf-8') as f:
        json.dump(ps, f, ensure_ascii=False, indent=1)
    os.replace(os.path.join(weight_shapes_PASTA, 'perfis.json.tmp'), os.path.join(weight_shapes_PASTA, 'perfis.json'))
    return {'ok': True, 'id': pid, 'tensores': len(_tensores(pid))}


def r_cores(_, q):
    """Color presets of the screen: {name: {l, l2, c, c2, f, q}}. With 'salvar' (name) and 'cores' it saves one."""
    arq = os.path.join(weight_shapes_PASTA, 'cores.json')
    try:
        ps = json.load(open(arq, encoding='utf-8'))
    except (OSError, ValueError):
        ps = {}
    nome = str(q.get('salvar') or '').strip()[:40]
    if nome:
        c = {k: str(v).lower() for k, v in (q.get('cores') or {}).items()
             if k in ('l', 'l2', 'c', 'c2', 'f', 'q') and re.fullmatch(r'#[0-9a-fA-F]{6}', str(v))}
        if len(c) < 6:
            pv.fim('Faltam cores para guardar o preset.')
        ps[nome] = c
        os.makedirs(weight_shapes_PASTA, exist_ok=True)
        with open(arq + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(ps, f, ensure_ascii=False, indent=1)
        os.replace(arq + '.tmp', arq)
    return {'presets': ps}


# ---------- drawing category (screen filter) ----------
VTIPO = 1                                   # if the cutoffs or the calculation change: increase it, and everything is classified again
TIPOS = os.path.join(weight_shapes_PASTA, 'tipos.json')   # {arquivo .npz: [categoria das linhas, categoria das colunas]}
_TIPOS = {'v': None, 'job': False, 'erro': ''}
_TT = threading.Lock()


def _blocos(U, k=4):
    """k-means error with k centers, divided by the same error on a random cloud of the same size: well below 1 = there are blocks."""
    rg = np.random.default_rng(0)
    U = U[rg.choice(len(U), min(3000, len(U)), False)]

    def erro(X):
        melhor = np.inf
        for _ in range(3):
            c = X[rg.choice(len(X), k, False)]
            for _ in range(25):
                d = ((X[:, None] - c[None]) ** 2).sum(2)
                g = d.argmin(1)
                c = np.array([X[g == i].mean(0) if (g == i).any() else c[i] for i in range(k)])
            melhor = min(melhor, float(d.min(1).mean()))
        return melhor
    return erro(U) / erro(rg.standard_normal(U.shape))


def _tipo(P):
    """Category of the 3D drawing (the points already saved). The cutoffs were chosen by looking at examples; it describes only the shape of the cloud."""
    if len(P) < 100:
        return 'poucos'
    X = P.astype(np.float64)
    X -= np.median(X, 0)
    s = X.std(0)
    if s.min() == 0:
        return None
    r = np.sqrt((X ** 2).sum(1))
    C = X[r <= np.percentile(r, 99)]            # without the farthest 1%
    C = C - C.mean(0)
    if C.std(0).min() == 0:
        return None
    U = C / C.std(0)
    if _blocos(U) < .9:
        return 'grupos'
    q = X / s
    rq = np.sqrt((q ** 2).sum(1))
    longe = q[rq >= np.percentile(rq, 95)]
    longe = longe / np.linalg.norm(longe, axis=1)[:, None]
    if np.linalg.norm(longe.mean(0)) > .4 and np.abs((U ** 3).mean(0)).max() > .5:
        return 'cometa'                         # the distant points almost all go to the same side
    w = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(C.T)), 0))
    if w[0] / w[-1] < .6:
        return 'alongada'
    return 'caroco' if (U ** 4).mean(0).max() > 8 else 'bola'


def _tipos():
    if _TIPOS['v'] is None:
        try:
            x = json.load(open(TIPOS, encoding='utf-8'))
            _TIPOS['v'] = x['tipos'] if x.get('versao') == VTIPO else {}
        except (OSError, ValueError, KeyError):
            _TIPOS['v'] = {}
    return _TIPOS['v']


def _classifica(arqs):
    try:
        for i, a in enumerate(arqs):
            z = _weight_shapes_le(a)
            _tipos()[os.path.basename(a)] = [_tipo(z['pl']), _tipo(z['pc'])] if z else [None, None]
            if i % 50 == 49 or i == len(arqs) - 1:
                with open(TIPOS + '.tmp', 'w', encoding='utf-8') as f:
                    json.dump({'versao': VTIPO, 'tipos': dict(_tipos())}, f)
                os.replace(TIPOS + '.tmp', TIPOS)
        _TIPOS['erro'] = ''
    except Exception as e:
        _TIPOS['erro'] = f'{type(e).__name__}: {e}'
    finally:
        _TIPOS['job'] = False


def r_tipos(_, q):
    """Category of each tensor already drawn in the profile: {tensor: [rows, columns]}. Whatever is missing is classified in the background."""
    perfil = _qual(q.get('perfil') or '')
    arqs = {n: _weight_shapes_arq(t) for n, t in _tensores(perfil).items() if _serve(t)}
    with _TT:
        v = _tipos()
        falta = [a for a in arqs.values() if os.path.basename(a) not in v and os.path.exists(a)]
        if falta and not _TIPOS['job'] and not _TIPOS['erro']:
            _TIPOS['job'] = True
            threading.Thread(target=_classifica, args=(falta,), daemon=True).start()
        return {'tipos': {n: v[os.path.basename(a)] for n, a in arqs.items() if os.path.basename(a) in v},
                'faltam': len(falta), 'total': len(arqs), 'erro': _TIPOS['erro']}


# ---------- words: the point that is a vocabulary word (Dec 26) ----------
# In the word input and output tables each row is a word, and the row number is the word number. The text comes
# from the vocabulary that the Model inspection tab extracted from the same file: nothing here is read from the GGUF and nothing is computed.
# In the other tensors the point is a direction, not a word: those are not linked here.
TABELAS_DE_PALAVRAS = {'token_embd.weight': 'entrada', 'output.weight': 'saida'}
PALAVRAS_LISTA = 200            # matches written on the screen
PALAVRAS_ACESAS = 20000         # matches that light up in the cloud
_VOCAB = {'chave': None, 'txt': [], 'baixo': [], 'tipo': []}
_VT = threading.Lock()


def _raiz_gguf(a):
    """The file without its part number: the parts of a split model share the same root."""
    return re.sub(r'-\d{5}(-of-\d{5}\.gguf)$', r'\1', os.path.realpath(_real(a)))


def _vocab_modelo(t):
    """(model name in Model inspection, words extracted) for this tensor's file.
    ('', 0) = the file is not in its list; (name, 0) = not extracted yet."""
    a = _raiz_gguf(t['arq'])
    try:
        for nome, m in tabs._insp_modelos().items():
            if _raiz_gguf(m['id']) == a:
                return nome, int(tabs._insp_indice(nome, m).get('palavras') or 0)
    except (KeyError, TypeError, OSError, ValueError):
        pass
    return '', 0


def _vocab_liga(nome, t):
    """How this tensor's points link to the vocabulary: None (they are not words) or {tabela, modelo, pronto}.
    Only the rows are words. A vocabulary whose size differs from the table's does not belong to this file: no link."""
    tabela = TABELAS_DE_PALAVRAS.get(nome)
    if not tabela:
        return None
    modelo, n = _vocab_modelo(t)
    if not modelo or (n and n != t['dims'][1]):
        return None
    return {'tabela': tabela, 'modelo': modelo, 'pronto': bool(n)}


def _vocab(modelo):
    """(visible text, the same in lowercase, type) of each word, in number order. The last requested model stays in memory."""
    arq = tabs._insp_arq(modelo, 'vocabulary', '.tsv')
    try:
        chave = (arq, os.stat(arq).st_mtime_ns)
    except OSError:
        pv.fim('O vocabulário deste modelo ainda não foi extraído. Extraia na aba Inspeção do modelo.')
    with _VT:
        if _VOCAB['chave'] != chave:
            txt, tipo = [], []
            try:
                with open(arq, encoding='utf-8', newline='\n') as f:
                    for i, linha in enumerate(f.read().split('\n')[:-1]):
                        n, x, ty = linha.split('\t')
                        if int(n) != i:
                            raise ValueError(n)
                        txt.append(x)
                        tipo.append(ty)
            except (OSError, ValueError):
                pv.fim('O vocabulário extraído deste modelo está fora do formato. Extraia de novo na aba Inspeção do modelo.')
            _VOCAB.update(chave=chave, txt=txt, baixo=[x.casefold() for x in txt], tipo=tipo)
        return _VOCAB['txt'], _VOCAB['baixo'], _VOCAB['tipo']


def _vocab_busca(baixo, b):
    """Numbers of the words that match the search, in this order: the word with that number (digits-only search), those equal
    to the text (with or without a leading space), those containing the text. A leading space typed asks only for the form with a space."""
    s = b.strip()
    x = s.replace(' ', '␣').casefold()
    n = int(s) if re.fullmatch(r'[0-9]{1,9}', s) else -1
    primeiro = [n] if 0 <= n < len(baixo) else []
    if b[:1] == ' ':
        x = '␣' + x
        iguais = [i for i, p in enumerate(baixo) if p == x and i != n]
    else:
        iguais = [i for i, p in enumerate(baixo) if (p == x or p == '␣' + x) and i != n]
    fora = set(primeiro + iguais)
    return primeiro + iguais + [i for i, p in enumerate(baixo) if x in p and i not in fora]


def _vocab_perfil(modelo):
    """The profile of this tab that draws the model named `modelo` in Model inspection ('' = the loaded model, without a profile)."""
    m = tabs._insp_modelos().get(modelo)
    if not m:
        pv.fim('Este modelo não está na lista.')
    a = {_raiz_gguf(m['id'])}
    for i, x in _perfis().items():
        if {_raiz_gguf(f) for f in x.get('arquivos') or []} == a:
            return i
    if {_raiz_gguf(f) for f in _carregado()} == a:
        return ''
    pv.fim('Este modelo ainda não tem perfil na aba Formas dos pesos.')


def r_palavras(_, q):
    """Links the cloud to the extracted vocabulary. modelo = name in Model inspection -> the profile and the table to open its cloud.
    With t: ids = row numbers -> the word of each one; busca = text or number -> the rows (points) of those words."""
    if q.get('modelo'):
        return {'perfil': _vocab_perfil(str(q['modelo'])), 'tensor': 'token_embd.weight'}
    nome, perfil = q.get('t') or '', _qual(q.get('perfil') or '')
    t = _tensores(perfil).get(nome)
    v = _vocab_liga(nome, t) if t and _serve(t) else None
    if not v:
        pv.fim('Os pontos deste tensor não são palavras do vocabulário.')
    if not v['pronto']:
        pv.fim('O vocabulário deste modelo ainda não foi extraído. Extraia na aba Inspeção do modelo.')
    txt, baixo, tipo = _vocab(v['modelo'])
    if len(txt) != t['dims'][1]:
        pv.fim('O vocabulário extraído deste modelo está fora do formato. Extraia de novo na aba Inspeção do modelo.')
    item = lambda i: [i, txt[i], tipo[i]]
    if 'ids' in q:
        ids = q['ids']
        if not isinstance(ids, list) or not 0 < len(ids) <= PALAVRAS_LISTA:
            pv.fim('Peça de 1 a 200 linhas por vez.')
        return {'palavras': [item(_weight_shapes_indice(i, len(txt))) for i in ids]}
    b = str(q.get('busca') or '')
    if not b.strip():
        pv.fim('Escreva a palavra ou o número dela.')
    achados = _vocab_busca(baixo, b)
    return {'achados': len(achados), 'itens': [item(i) for i in achados[:PALAVRAS_LISTA]], 'ids': achados[:PALAVRAS_ACESAS]}


# ---------- Pulse cases in the cloud (Dec 26) ----------
# A case's pulse changes the tensors that write to the layer's state (tabs.pulse_FAMILIAS): it removes from each column its part along the direction
# of the case in that layer (live_weights.aplicar_direcao: W' = W - strength * r (r^T W), rows = state). The part that leaves column j, as
# a fraction of its size, is |cos(column j, r)|. Here is the same calculation, read from disk, with no model and writing nothing: which columns have, along
# the case's direction, more than along random directions. The sign: the direction goes from the right answer's path to the model's path
# (pulse/leitor.py, direcao), so a positive cosine = the column writes toward the model's side, negative = toward the right answer's side.
PULSO_SORTEIOS = 200            # random directions; the largest value among them, over all columns, is the chance limit
PULSO_SEMENTE = 100
PULSO_ACESOS = 4000


def _pulso_camada(nome):
    m = re.fullmatch(r'blk\.(\d+)\.(\w+)\.weight', nome)
    return int(m.group(1)) if m and m.group(2) in tabs.pulse_FAMILIAS else None


def _pulso_liga(nome, t):
    """True if this tensor's cloud accepts the Pulse cases: it is one of the tensors the pulse changes."""
    return _pulso_camada(nome) is not None and len(t['dims']) == 2


def _pulso_camadas(ts):
    return 1 + max((int(m.group(1)) for m in (re.match(r'blk\.(\d+)\.', n) for n in ts) if m), default=-1)


def _pulso_casos(camadas, largura):
    """[(case, directions)] of the cases saved in the Pulse tab that belong to this model: one direction per layer, the size of the state.
    A case from another model (different number of layers or different state size) is left out."""
    sai = []
    for a in sorted(glob.glob(os.path.join(tabs.CASOS, '*.json')), reverse=True):
        try:
            c = json.load(open(a, encoding='utf-8'))
            V = np.load(a[:-5] + '.npy', mmap_mode='r', allow_pickle=False)
            if V.shape == (camadas, largura) and c['palavras'][c['ponto']]['p'] is not None:
                sai.append((c, V))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return sai


def _pulso_testes(casos, V, k):
    """What the pulses have already measured in layer k with this direction (gain in the ln of the right word's probability). Each test the user runs
    in the Pulse tab saves, per layer, the gain from loosening, from tightening and from the random control, and whether the layer was kept (beat the control
    by a margin). Pulses of the same case have the same direction and are added up here; nothing extra is saved: what is on disk is reread on every request."""
    r = np.asarray(V[k], np.float64)
    n = float(np.linalg.norm(r))
    pulsos, ms = 0, []
    for x, U in casos:
        u = np.asarray(U[k], np.float64)
        nu = float(np.linalg.norm(u))
        if not x.get('camadas') or n < 1e-6 or nu < 1e-6 or float(r @ u) < .999 * n * nu:
            continue
        pulsos += 1
        ms += [m for m in x['camadas'] if m.get('camada') == k]
    sai = {'pulsos': pulsos, 'medidas': len(ms), 'passou': sum(bool(m.get('fica')) for m in ms), 'efeito': None}
    if ms:
        sai['efeito'] = 'sim' if 2 * sai['passou'] > len(ms) else 'dividido' if sai['passou'] else 'nao'
        for nome in ('afrouxar', 'tensionar', 'acaso'):
            v = [float(m[nome]) for m in ms if isinstance(m.get(nome), (int, float))]
            if v:
                sai[nome] = [round(min(v), 3), round(max(v), 3)]
    return sai


def _pulso_resumo(c, testes):
    """What the screen writes about a case: the right answer's word at the working point, the one the model wanted and the Pulse tests."""
    w = c['palavras'][c['ponto']]
    visivel = lambda s: str(s or '').replace(' ', '␣').replace('\n', '\\n')
    return {'id': c['id'], 'quando': c.get('quando', ''), 'pergunta': c.get('pergunta', ''), 'certa': visivel(w['p']), 'modelo': visivel(w.get('quer')), 'testes': testes}


def _pulso_conta(W, r, sorteios=PULSO_SORTEIOS, semente=PULSO_SEMENTE):
    """(cosine of each column of W with r, chance limit). The limit is the largest |cosine| of any column with any of the
    random directions: the same tensor, the same columns, only the direction differs."""
    tam = np.maximum(np.linalg.norm(W, axis=0).astype(np.float64), 1e-12)
    r = np.asarray(r, np.float64)
    r = r / np.linalg.norm(r)
    S = np.random.default_rng(semente).standard_normal((sorteios, W.shape[0]))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    return (r @ W) / tam, float(np.abs((S @ W) / tam).max())


def r_pulso(_, q):
    """Pulse cases in the cloud. With t only: the cases that fit this tensor. With caso: the columns (points) that have more along the case's direction
    than along random directions, with the sign."""
    nome, perfil = q.get('t') or '', _qual(q.get('perfil') or '')
    ts = _tensores(perfil)
    t = ts.get(nome)
    if not t or not _serve(t) or not _pulso_liga(nome, t):
        pv.fim('O Pulso não mexe neste tensor.')
    k, (nc, nl) = _pulso_camada(nome), t['dims'][:2]
    casos = _pulso_casos(_pulso_camadas(ts), nl)
    if not q.get('caso'):
        return {'camada': k, 'casos': [_pulso_resumo(c, _pulso_testes(casos, V, k)) for c, V in casos]}
    par = next((x for x in casos if x[0]['id'] == q['caso']), None)
    if not par:
        pv.fim('Esse caso do Pulso não é deste modelo.')
    c, V = par
    r = np.array(V[k], np.float64)
    if not np.isfinite(r).all() or np.linalg.norm(r) < 1e-6:
        pv.fim('Este caso não tem direção nesta camada.')
    with CALC:
        W = _matriz(t)
    cos, limite = _pulso_conta(W, r)
    acima = np.flatnonzero(np.abs(cos) > limite)
    acima = acima[np.argsort(-np.abs(cos[acima]), kind='stable')]
    return {'camada': k, 'pontos': int(nc), 'limite': limite, 'maior': float(np.abs(cos).max()), 'acima': int(len(acima)),
            'modelo': int((cos[acima] > 0).sum()), 'certa': int((cos[acima] < 0).sum()), 'sorteios': PULSO_SORTEIOS,
            'ids': [[int(j), round(float(cos[j]), 4)] for j in acima[:PULSO_ACESOS]], 'caso': _pulso_resumo(c, _pulso_testes(casos, V, k)),
            'cos': [int(round(float(v) * 10000)) for v in cos]}             # the measure of every point, in ten-thousandths: it is the horizontal axis of the drawing


def weight_shapes_rotas():
    return {'weight_shapes_estado': weight_shapes_r_estado, 'weight_shapes_ver': r_ver, 'weight_shapes_par': r_par, 'weight_shapes_grupo': r_grupo, 'weight_shapes_conceitos': r_conceitos, 'weight_shapes_mapa': weight_shapes_r_mapa, 'weight_shapes_medidas': weight_shapes_r_medidas, 'weight_shapes_perfil': r_perfil, 'weight_shapes_cores': r_cores, 'weight_shapes_tipos': r_tipos, 'weight_shapes_palavras': r_palavras, 'weight_shapes_pulso': r_pulso}


def weight_shapes_ligar(srv):
    global weight_shapes_SRV
    weight_shapes_SRV = srv
    srv.SEM_TRAVA.update(weight_shapes_rotas())
    if hasattr(srv, 'SO_DONO'):
        srv.SO_DONO.add('weight_shapes_perfil')


# ===== moe_scanner_aba (was escaneador_aba.py) =====
"""MoE scanner tab of the panel (Dec 24): shows what moe_scanner.py computed for each expert and runs the reading of a file.
Only reads the GGUF files from disk: does not use the loaded model or write weights. The reading runs in another process, at
minimum priority, and does not start if another tool holds the weights reservation (one heavy load at a time)."""

moe_scanner_aba_PASTA = os.path.join(AQUI, 'varredura')
CORTE = 6.0                                  # the scanner's own cutoff for an odd expert
PROCESSOS = 3
TRAVA = threading.RLock()
moe_scanner_aba_JOB = {'proc': None, 'arquivo': '', 'pasta': '', 'parou': False, 'erro': '', 'inicio': 0.0}
CABECA = {}                                  # {file: (mtime, experts per layer)}
GUARDA = {}                                  # {folder: (signature, measures)}: the numbers of the last reading opened

# name in the scanner -> (name on screen, what it means)
NOMES = {
    'posto estavel': ('Direções fortes', 'quantas direções dominam o que ele escreve'),
    'posto efetivo': ('Direções usadas', 'em quantas direções a escrita dele se espalha'),
    'norma': ('Tamanho', 'o tamanho total dos pesos dele'),
    'curtose': ('Pesos extremos', 'quanto os pesos fogem de uma distribuição comum'),
    'faixa': ('Maior peso', 'o maior peso em relação ao peso típico'),
    'pico de linha': ('Pico de linha', 'se uma linha tem um peso muito maior que as outras'),
    'pico de coluna': ('Pico de coluna', 'se uma coluna tem um peso muito maior que as outras'),
    'pesos alem de 4 desvios (por milhao)': ('Pesos raros', 'pesos muito fora do comum, por milhão'),
    'sinal-ruido INT8 (dB)': ('Resiste a INT8', 'quanto sobra do peso se for comprimido para INT8, em dB'),
    'sinal-ruido INT4 (dB)': ('Resiste a INT4', 'quanto sobra do peso se for comprimido para INT4, em dB'),
    'sinal-ruido FP8 (dB)': ('Resiste a FP8', 'quanto sobra do peso se for comprimido para FP8, em dB'),
    'token extremo': ('Palavra mais forte', 'quanto a palavra mais forte se destaca das outras'),
    'cosseno da chave vizinha': ('Chamado junto', 'semelhança com o especialista chamado em situações parecidas'),
    'escrita mais parecida': ('Escrita repetida', 'semelhança com o especialista que escreve mais parecido')}


def _moe_scanner_aba_indice(pasta):
    try:
        return json.load(open(os.path.join(pasta, 'indice.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _lidas():
    """{model file: (folder, index)} of the finished readings."""
    saida = {}
    for p in sorted(glob.glob(os.path.join(moe_scanner_aba_PASTA, '*', 'indice.json'))):
        ind = _moe_scanner_aba_indice(os.path.dirname(p))
        if ind and ind.get('caminhos'):
            saida[os.path.realpath(ind['caminhos'][0])] = (os.path.dirname(p), ind)
    return saida


def _de(q):
    """Folder and index of the requested reading (q['pasta'] = folder name, never a path)."""
    nome = str(q.get('pasta') or '')
    pasta = os.path.join(moe_scanner_aba_PASTA, nome)
    ind = _moe_scanner_aba_indice(pasta) if re.fullmatch(r'[a-z0-9][a-z0-9._-]*', nome) else None
    return (pasta, ind) if ind else pv.fim('Este modelo ainda não foi escaneado.')


def _numero(q, campo, maximo):
    try:
        v = int(q.get(campo))
    except (TypeError, ValueError):
        pv.fim(f'Falta o campo {campo}.')
    return v if 0 <= v < maximo else pv.fim(f'{campo} vai de 0 a {maximo - 1}.')


def _moe_scanner_aba_medidas(pasta, ind):
    """{name: {layer: (values, median, z)}}; stays in memory while the reading on disk does not change."""
    assina = (os.stat(os.path.join(pasta, 'indice.json')).st_mtime_ns, len(glob.glob(os.path.join(pasta, '*.npz'))))
    with TRAVA:
        if GUARDA.get(pasta, (None,))[0] != assina:
            m = {}
            for nome, por in E._medidas(pasta, ind['camadas']).items():
                for L, x in por.items():
                    med = float(np.nanmedian(x))
                    mad = 1.4826 * float(np.nanmedian(np.abs(x - med)))
                    m.setdefault(nome, {})[L] = (x, med, (x - med) / mad if mad > 0 else np.zeros_like(x))
            GUARDA.clear()
            GUARDA[pasta] = (assina, m)
        return GUARDA[pasta][1]


def _especialistas(arq):
    """How many experts per layer the GGUF header declares (0 = model without experts or unreadable file)."""
    try:
        assina = os.stat(arq).st_mtime_ns
        if CABECA.get(arq, (None,))[0] != assina:
            CABECA[arq] = (assina, _le_cabecalho(arq))
        return CABECA[arq][1]
    except (OSError, ValueError, struct.error, KeyError, UnicodeDecodeError):
        return 0


def _le_cabecalho(arq):
    fixo = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    with open(arq, 'rb') as f:
        def n(t):
            return struct.unpack('<' + t, f.read(struct.calcsize(t)))[0]

        def texto():
            t = n('Q')
            return f.read(t) if t < 1 << 26 else pv.fim('cabecalho estranho')

        def valor(t):
            if t == 8:
                return texto()
            if t != 9:
                return n(fixo[t])
            de, quantos = n('I'), n('Q')
            if de in fixo:
                f.seek(quantos * struct.calcsize(fixo[de]), 1)
            else:
                for _ in range(quantos):
                    valor(de)
        if f.read(4) != b'GGUF' or n('I') < 2:
            return 0
        n('Q')
        for _ in range(n('Q')):
            chave, v = texto().decode(), valor(n('I'))
            if chave.endswith('.expert_count'):
                return int(v)
    return 0


def _rotulo(nome):
    return dict(zip(('nome', 'quer_dizer'), NOMES.get(nome, (nome, ''))), id=nome)


def _n(x):
    x = float(x)
    return x if np.isfinite(x) else None


# ---------------------------------------------------------------- a leitura (outro processo)

def _andamento():
    """Status of the reading in progress, counted from the files it has already written."""
    p = moe_scanner_aba_JOB['proc']
    if p is None:
        return {'rodando': False, 'erro': moe_scanner_aba_JOB['erro']}
    linhas = []
    try:
        linhas = open(os.path.join(moe_scanner_aba_JOB['pasta'], 'escaneador.log'), encoding='utf-8', errors='replace').read().split('\n')
    except OSError:
        pass
    if p.poll() is not None:
        moe_scanner_aba_JOB['proc'] = None
        if p.returncode and not moe_scanner_aba_JOB['parou']:
            ultima = next((l.strip() for l in reversed(linhas) if l.strip()), '')
            moe_scanner_aba_JOB['erro'] = 'A leitura parou: ' + (ultima or f'código {p.returncode}')
        return {'rodando': False, 'erro': moe_scanner_aba_JOB['erro']}
    total = next((int(m.group(1)) for l in linhas for m in [re.search(r': (\d+) camadas, espaco interno', l)] if m), 0)
    feitos = sum(len(glob.glob(os.path.join(moe_scanner_aba_JOB['pasta'], f'{e}_[0-9]*.npz'))) for e in ('escrita', 'forma', 'quant', 'lexico'))
    return {'rodando': True, 'erro': '', 'arquivo': moe_scanner_aba_JOB['arquivo'], 'seg': round(time.time() - moe_scanner_aba_JOB['inicio']),
            'pct': min(99, round(100 * feitos / (4 * total))) if total else 0}


def moe_scanner_aba_r_estado(_, q):
    lidas, modelos = _lidas(), []
    for m in _modelos():
        if _especialistas(m['id']) < 2:                  # the tab compares experts: without them there is nothing to show
            continue
        pasta, ind = lidas.get(os.path.realpath(m['id']), (None, None))
        x = {'id': m['id'], 'nome': m['nome'], 'gb': m['gb'], 'pasta': '', 'falta': ''}
        if ind:
            falta = [L for L in ind['camadas'] if not os.path.exists(E._arq(pasta, 'quant', L))]
            x.update(pasta=os.path.basename(pasta), quando=ind.get('quando', ''), camadas=ind['camadas'],
                     esp=_especialistas(m['id']), falta='compressão' if falta else '')
        modelos.append(x)
    nomes = [x['nome'] for x in modelos]
    for x in modelos:                                    # two files with the same name: the folder tells which is which
        if nomes.count(x['nome']) > 1:
            x['nome'] += ' (' + os.path.basename(os.path.dirname(x['id'])) + ')'
    modelos.sort(key=lambda x: (not x['pasta'], x['nome'].lower()))
    with TRAVA:
        job = _andamento()
    return {'modelos': modelos, 'job': job, 'ocupado': pv.ocupado()}


def r_escanear(_, q):
    arq = str(q.get('arquivo') or '')
    if arq not in {m['id'] for m in _modelos()} or _especialistas(arq) < 2:
        pv.fim('Este modelo não está na lista ou não tem especialistas.')
    if pv.ocupado():
        pv.fim(pv.ocupado() + ' Espere terminar para escanear.')
    _moe_scanner_comeca(arq)
    return {'ok': True}


def _moe_scanner_comeca(arq):
    """Starts reading the file in another process. The caller is responsible for the weights reservation (the play button already holds it)."""
    with TRAVA:
        if _andamento()['rodando']:
            pv.fim('Já há uma leitura em andamento.')
        lida = _lidas().get(os.path.realpath(arq))
        pasta = lida[0] if lida else os.path.join(moe_scanner_aba_PASTA, re.sub(r'[^a-z0-9]+', '-', os.path.basename(arq)[:-5].lower()).strip('-'))
        os.makedirs(pasta, exist_ok=True)
        with open(os.path.join(pasta, 'escaneador.log'), 'w', encoding='utf-8') as log:
            moe_scanner_aba_JOB.update(arquivo=arq, pasta=pasta, parou=False, erro='', inicio=time.time(), proc=subprocess.Popen(
                ['nice', '-n', '19', sys.executable, '-u', '-B', os.path.join(AQUI, 'moe_scanner.py'), 'varrer', arq, '--saida', pasta,
                 '--processos', str(PROCESSOS), '--sem-soma'], cwd=AQUI, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True))


def moe_scanner_aba_r_parar(_, q):
    with TRAVA:
        p = moe_scanner_aba_JOB['proc']
        if p is None or p.poll() is not None:
            pv.fim('Nenhuma leitura em andamento.')
        moe_scanner_aba_JOB['parou'] = True
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(5)
        moe_scanner_aba_JOB['proc'] = None
    return {'ok': True}


# ---------------------------------------------------------------- what the reading found

def moe_scanner_aba_r_mapa(_, q):
    """One measure over the whole model: distance of each expert from the median of its own layer, in int8 (127 = CORTE)."""
    pasta, ind = _de(q)
    med = _moe_scanner_aba_medidas(pasta, ind)
    nome = q.get('medida') if q.get('medida') in med else next((n for n in ('curtose',) if n in med), next(iter(med)))
    por = med[nome]
    camadas = [L for L in ind['camadas'] if L in por]
    largura = max(len(por[L][0]) for L in camadas)
    Z = np.zeros((len(camadas), largura), np.int8)
    for i, L in enumerate(camadas):
        z = np.nan_to_num(por[L][2], nan=0.0, posinf=CORTE, neginf=-CORTE)
        Z[i, :len(z)] = np.round(np.clip(z / CORTE, -1, 1) * 127).astype(np.int8)
    return {'medida': nome, 'medidas': [_rotulo(n) for n in med], 'camadas': camadas, 'esp': largura, 'corte': CORTE,
            'z': base64.b64encode(Z.tobytes()).decode()}


def r_estranhos(_, q):
    pasta, ind = _de(q)
    so = None if q.get('camada') in (None, '') else int(q['camada'])
    achados = {}
    for nome, por in _moe_scanner_aba_medidas(pasta, ind).items():
        for L, (x, med, z) in por.items():
            for e in np.nonzero(np.abs(z) > CORTE)[0]:
                achados.setdefault((L, int(e)), []).append((abs(float(z[e])), nome, float(z[e])))
    escolha = [kv for kv in achados.items() if so is None or kv[0][0] == so]
    escolha.sort(key=lambda kv: (-len(kv[1]), -max(v[0] for v in kv[1])))
    itens = []
    for (L, e), vs in escolha[:30]:
        vs.sort(reverse=True)
        itens.append({'camada': L, 'esp': e, 'fora': len(vs), 'por': [{'nome': _rotulo(n)['nome'], 'z': round(z, 1)} for _, n, z in vs[:3]]})
    return {'total': len(escolha), 'itens': itens}


def r_ficha(_, q):
    pasta, ind = _de(q)
    L = _numero(q, 'camada', max(ind['camadas']) + 1)
    if L not in ind['camadas']:
        pv.fim(f'A camada {L} não está nesta leitura.')
    med = _moe_scanner_aba_medidas(pasta, ind)
    total = max(len(por[L][0]) for por in med.values() if L in por)
    e = _numero(q, 'esp', total)
    medidas = []
    for nome, por in med.items():
        if L in por and e < len(por[L][0]):
            x, m, z = por[L]
            medidas.append(dict(_rotulo(nome), valor=_n(x[e]), mediana=_n(m), z=_n(z[e]), abaixo=round(100 * float(np.mean(x < x[e]))),
                                fora=bool(abs(z[e]) > CORTE)))
    saida = {'camada': L, 'esp': e, 'total': total, 'medidas': medidas, 'parecidos': [], 'direcoes': []}
    for arq, qual, viz, cos in (('roteador', 'chamado', 'viz', 'cos'), ('relacoes', 'escrita', 'escrita_viz', 'escrita_max')):
        p = os.path.join(pasta, arq + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            if L in z['camadas']:
                i = list(z['camadas']).index(L)
                saida['parecidos'].append({'tipo': qual, 'esp': int(z[viz][i][e]), 'cos': round(float(z[cos][i][e]), 3)})
    p, t = E._arq(pasta, 'lexico', L), os.path.join(pasta, 'tokens.json')
    if os.path.exists(p) and os.path.exists(t):
        lx, tok, en = np.load(p), json.load(open(t, encoding='utf-8')), np.load(E._arq(pasta, 'escrita', L))['energia'][e]
        c = os.path.join(pasta, 'lexico_controle.npz')
        acaso = float(np.percentile(np.load(c)['z'], 95)) if os.path.exists(c) else None
        for k in range(lx['pos'].shape[1]):
            lados = [[{'t': tok[int(i)], 'z': round(abs(float((v - lx['media'][e][k]) / max(float(lx['desvio'][e][k]), 1e-9))), 1)}
                      for i, v in zip(lx[a][e][k][:12], lx['v' + a][e][k][:12])] for a in ('pos', 'neg')]
            saida['direcoes'].append({'parte': round(100 * float(en[k]), 2), 'lados': lados,
                                      'acima_do_acaso': None if acaso is None else bool(lx['ztopo'][e][k] > acaso)})
    return saida


def moe_scanner_aba_rotas():
    return {'moe_scanner_estado': moe_scanner_aba_r_estado, 'moe_scanner_escanear': r_escanear, 'moe_scanner_parar': moe_scanner_aba_r_parar,
            'moe_scanner_mapa': moe_scanner_aba_r_mapa, 'moe_scanner_estranhos': r_estranhos, 'moe_scanner_ficha': r_ficha}


if __name__ == '__main__':
    COMANDOS = {'expert_usage': tabs._expert_usage_comando, 'partial_load': tabs._partial_load_comando}
    if len(sys.argv) < 2 or sys.argv[1] not in COMANDOS:
        sys.exit('uso: model_tabs.py ' + '|'.join(COMANDOS) + ' ...')
    sys.argv[:2] = [sys.argv[0] + ' ' + sys.argv[1]]
    COMANDOS[sys.argv[0].rsplit(' ', 1)[1]]()


# ===== visuals (26/12) =====
"""Layer tracks and Timeline tabs. Layer tracks puts on the same axis, the layer, what the other tabs have already measured, and tells which
measures move together. Timeline summarizes the panel's log. They only read what is already saved: they do not use the model or write weights."""

VIS_JUNTO = 12                               # with fewer layers in common than this, two measures cannot be compared
VIS_REPETE = {'sinal-ruido INT4 (dB)', 'sinal-ruido FP8 (dB)', 'pico de coluna', 'posto estavel'}      # repetem outra medida (testes/limites, 26/12)
VIS_ASSUNTO = {'aritmetica': 'Contas longas', 'datas': 'Datas', 'unidades': 'Unidades', 'texto': 'Texto', 'ordem': 'Lógica de ordem', 'sequencia': 'Sequências',
               'tabela': 'Leitura de tabela', 'codigo': 'Código', 'humano': 'Perguntas comuns'}
_VIS = {'marca': None, 'dado': None}
_VIS_DIA = {'marca': None, 'linhas': []}
_VIS_T = threading.Lock()


def _vis_camada(t):
    m = re.match(r'blk\.(\d+)\.', t or '')
    return int(m.group(1)) if m else None


def _vis_trilha(id, grupo, nome, aba, por, n, dica='', un='', zero=False, cruza=True):
    """por: {layer: value}. zero: the bar starts at zero (count, loss); otherwise the screen uses the measure's own range.
    None when the measure does not have at least two layers."""
    v = [None] * n
    for c, x in por.items():
        if x is not None and 0 <= int(c) < n and np.isfinite(x):
            v[int(c)] = float(f'{float(x):.5g}')
    return {'id': id, 'grupo': grupo, 'nome': nome, 'aba': aba, 'v': v, 'dica': dica, 'un': un, 'zero': zero, 'cruza': cruza} if sum(x is not None for x in v) > 1 else None


def _vis_zeradas(camadas, n):
    """Right answers that disappear when the whole layer is zeroed (Tensor names tab, batches A and B together), in total and by subject."""
    soma = {}
    for c, x in camadas.items():
        for lote in ('A', 'B'):
            r = (x.get('teste') or {}).get(lote) or {}
            for qual, t in [('total', r.get('total')), *(r.get('assuntos') or {}).items()]:
                if t:
                    s = soma.setdefault(qual, {}).setdefault(int(c), [0, 0])
                    s[0] += t['original'] - t['atual']
                    s[1] += t['original']
    saida = []
    for qual, por in soma.items():
        de = max(s[1] for s in por.values())
        if de < 10:                          # with fewer than 10 right answers in the original, a single question is already more than 10%
            continue
        nome = 'Acertos perdidos' if qual == 'total' else VIS_ASSUNTO.get(qual, qual)
        saida.append(_vis_trilha('zera.' + qual, 'Se zerar a camada', nome, 'tensor_names', {c: 100 * s[0] / s[1] for c, s in por.items() if s[1]}, n,
                                 f'De {de} acertos do original, quantos somem com a camada zerada.', '%', True))
    return saida


def _vis_pesos(familias, papeis, n):
    saida = []
    for f, x in familias.items():
        curto = re.sub(r'\.weight$', '', f)
        por = {_vis_camada(c['nome']): c['conc'] for c in x['camadas'] if _vis_camada(c['nome']) is not None}
        saida.append(_vis_trilha('pesos.' + curto, 'Concentração dos pesos', papeis.get(f) if papeis.get(f) not in (None, '', 'Peça sem papel conhecido') else curto, 'outlier_scan', por, n,
                                 f'{curto}: quanto do peso está na direção mais forte.', '%'))
    return saida


def _vis_moe(medidas, n):
    saida, fora = [], {}
    for nome, por in medidas.items():
        for L, (x, _med, z) in por.items():
            fora.setdefault(L, np.zeros(len(x), bool))
            fora[L][:len(z)] |= np.abs(np.nan_to_num(z)) > CORTE
        if nome not in VIS_REPETE:
            r = _rotulo(nome)
            saida.append(_vis_trilha('moe.' + nome, 'Especialistas', r['nome'], 'moe_scanner', {L: med for L, (_x, med, _z) in por.items()}, n,
                                     f"O especialista do meio de cada camada: {r['quer_dizer']}."))
    if fora:
        saida.append(_vis_trilha('moe.fora', 'Especialistas', 'Fora do padrão', 'moe_scanner', {L: int(f.sum()) for L, f in fora.items()}, n,
                                 'Quantos especialistas fogem muito da própria camada.', '', True))
    return saida


def _vis_modelo_id(arqs):
    """The first part of the file: saved readings are stored under it; the loaded model may show only the other parts."""
    return os.path.realpath(re.sub(r'-\d{5}(-of-\d{5})', r'-00001\1', arqs[0]))


def _vis_salvas(um):
    """(trail, twins) saved by the Trail map and Twin layers tabs for this file; {} when missing or when the file changed since."""
    nome, m = next(((k, x) for k, x in tabs._insp_modelos().items() if os.path.realpath(x['id']) == um), ('', None))
    saida = []
    for arq in (_rm_arq(nome), _lt_arq(nome)):
        try:
            with open(arq, encoding='utf-8') as f:
                x = json.load(f)
            saida.append(x if m and x['tam'] == m['tam'] else {})
        except (OSError, ValueError, KeyError):
            saida.append({})
    return saida


def _vis_disco(rastro, irmas, n):
    saida = []
    if rastro:
        g, H = 'Mapa do rastro', rastro['cabecas']
        saida += [_vis_trilha('ssm.meia', g, 'Meia-vida da marca', 'retention_map', {c['l']: c['mediana'] for c in rastro['camadas']}, n,
                              'Tokens até a marca cair pela metade, na cabeça do meio da camada. Só pelos pesos.', ' tokens'),
                  _vis_trilha('ssm.longa', g, 'Cabeças de memória longa', 'retention_map', {c['l']: c['muito'] for c in rastro['camadas']}, n,
                              f'Quantas das {H} cabeças guardam a marca por mais de {RM_MUITO} tokens. Só pelos pesos.', '', True)]
    if irmas:
        g, ne, seg, maior = 'Camadas irmãs', irmas['especialistas'], {}, {}
        L = irmas['camadas']
        prox = dict(zip(L, L[1:]))
        for a, b, k, *_ in irmas['tabela']:
            if prox.get(a) == b:
                seg[a] = 100 * k / ne
            for c in (a, b):
                maior[c] = max(maior.get(c, 0), 100 * k / ne)
        acaso = f"Por acaso seriam {100 * irmas['acaso']:.2f}%.".replace('.', ',', 1)
        saida += [_vis_trilha('irmas.seguinte', g, 'Par na camada seguinte', 'layer_twins', seg, n, 'Quantos especialistas têm um correspondente na camada seguinte. ' + acaso, '%', True),
                  _vis_trilha('irmas.maior', g, 'Par na camada mais parecida', 'layer_twins', maior, n, 'Quantos especialistas têm um correspondente na camada mais parecida com esta. ' + acaso, '%', True)]
    return [t for t in saida if t]


def _vis_rastro(ev, n):
    """The last question of the Activation trace tab: how much the path turns, where the next word settles and how many experts change."""
    toks = {e['i']: e for e in ev if e['ev'] == 'tok' and e['de'] != 'moldura'}
    lentes = {e['i']: e for e in ev if e['ev'] == 'lente' and e['i'] in toks}
    if not toks or len(next(iter(toks.values()))['giro']) != n:
        return []
    firma, troca = {c: 0 for c in range(n)}, {}
    for e in lentes.values():
        k = n - 1
        while k and e['pal'][k - 1][0] == e['pal'][n - 1][0]:
            k -= 1
        firma[k] += 1
    for i, e in toks.items():
        a = toks.get(i - 1)
        if a and a.get('esp') and e.get('esp'):
            for c in range(n):
                x, y = {p[0] for p in a['esp'][c]}, {p[0] for p in e['esp'][c]}
                if x and y:
                    troca.setdefault(c, []).append(100 * (1 - len(x & y) / max(len(x), len(y))))
    g, m = 'Última pergunta', len(toks)
    return [_vis_trilha('rastro.giro', g, 'Quanto o caminho vira', 'trace', {c: float(np.mean([e['giro'][c] for e in toks.values()])) for c in range(1, n)}, n, f'Média de {m} palavras.', '°'),
            _vis_trilha('rastro.certeza', g, 'Certeza da palavra que sai', 'answer_grid', {c: 100 * float(np.mean([e['fim'][c] for e in lentes.values()])) for c in range(n)} if lentes else {}, n,
                        f'Chance que a camada já dá à palavra que vai sair, média de {len(lentes)} palavras.', '%', True),
            _vis_trilha('rastro.firma', g, 'Palavras que firmam aqui', 'answer_grid', firma if lentes else {}, n, 'Quantas palavras param de mudar nesta camada.', '', True),
            _vis_trilha('rastro.troca', g, 'Especialistas trocados', 'expert_board', {c: float(np.mean(x)) for c, x in troca.items()}, n, 'De uma palavra para a seguinte, quantos especialistas mudam.', '%', True)]


def _vis_edicao(cmp, dec, caso, n):
    saida = []
    if cmp and cmp.get('primeira') is not None and len(cmp['camadas']) == n:
        saida.append(_vis_trilha('edicao.mudou', 'Edição', 'Quanto a edição mudou', 'trace', {c: 100 * v for c, v in enumerate(cmp['camadas'])}, n,
                                 'Diferença do estado para o original, na última comparação do Rastro.', '%', True))
    quem = [w['quem'] for w in (dec or {}).get('palavras', []) if w.get('quem') and len(w['quem']['toda']) == n]
    if quem:
        at, es = {}, {}
        for c in range(n):
            p = [(q['atencao'][c], q['toda'][c]) for q in quem if q['atencao'][c] is not None]
            if p:
                at[c], es[c] = float(np.mean([a for a, _ in p])), float(np.mean([t - a for a, t in p]))
        d = f'Empurrão a favor da palavra escrita, média de {len(quem)} palavras.'
        saida += [_vis_trilha('decidiu.atencao', 'Quem decidiu', 'Atenção', 'word_circuit', at, n, d, '', True),
                  _vis_trilha('decidiu.esp', 'Quem decidiu', 'Especialistas', 'word_circuit', es, n, d, '', True)]
    if caso and len(caso.get('distancia') or []) == n:
        saida.append(_vis_trilha('pulso.distancia', 'Pulso', 'Distância entre os dois caminhos', 'pulse', dict(enumerate(caso['distancia'])), n,
                                 'Resposta certa e resposta dele, no caso aberto no Pulso.'))
        for lado in ('afrouxar', 'tensionar'):
            por = {c: b[lado] for b in caso.get('varredura') or [] if b.get(lado) is not None for c in b['camadas']}
            saida.append(_vis_trilha('pulso.' + lado, 'Pulso', 'Ganho ao ' + lado, 'pulse', por, n, 'Medido por bloco de camadas, por isso repete o valor.', '', True, False))
    return saida


# ---- quais medidas andam juntas

def _vis_posto(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    fim = np.cumsum(n)
    return ((fim - n + fim - 1) / 2)[inv]


def _vis_par(a, b):
    """(rank correlation, effective n, p) of two per-layer measures, or None. A layer resembles its neighbor, so 40 layers
    count as fewer points: effective n from Pyper and Peterman (1998), lag up to n/5; p by Fisher's approximation."""
    ok = [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    n = len(ok)
    if n < VIS_JUNTO:
        return None
    x, y = (_vis_posto(np.array([v[i] for i in ok])) for v in (a, b))
    x, y = x - x.mean(), y - y.mean()
    vx, vy = float(x @ x), float(y @ y)
    if vx == 0 or vy == 0:
        return None
    r = float(x @ y) / math.sqrt(vx * vy)
    s = sum((n - j) / n * float(x[j:] @ x[:-j]) / vx * float(y[j:] @ y[:-j]) / vy for j in range(1, n // 5 + 1))
    ef = min(n, max(4.0, 1 / (1 / n + 2 / n * s))) if 1 / n + 2 / n * s > 0 else float(n)
    z = math.atanh(max(-.999999, min(.999999, r))) * math.sqrt(ef - 3) / 1.03
    return r, ef, math.erfc(abs(z) / math.sqrt(2))


def _vis_cruza(trilhas):
    """{id: [[other, correlation, effective n, passes], ...]}, strongest first. Only between different groups: measures of the same group come from the same
    calculation. passes: still holds after accounting for how many comparisons each of the two makes (Benjamini-Hochberg, 5%, in both rows: the answer is the
    same from either side)."""
    ts = [t for t in trilhas if t['cruza']]
    par = {}
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            if a['grupo'] != b['grupo']:
                par[a['id'], b['id']] = par[b['id'], a['id']] = _vis_par(a['v'], b['v'])
    linhas, corte = {}, {}
    for a in ts:
        linhas[a['id']] = [(b['id'], *par[a['id'], b['id']]) for b in ts if par.get((a['id'], b['id']))]
        ps = sorted(x[3] for x in linhas[a['id']])
        corte[a['id']] = max([p for k, p in enumerate(ps, 1) if p <= .05 * k / len(ps)], default=-1)
    return {a: [[i, round(r, 2), round(ef, 1), p <= min(corte[a], corte[i])] for i, r, ef, p in sorted(l, key=lambda x: -abs(x[1]))] for a, l in linhas.items()}


def _vis_monta(modelo, n, nomes, familias, medidas, ev, cmp, dec, caso, editados, rastro=None, irmas=None):
    papeis = {k: v.get('papel') or v.get('nome') or '' for k, v in (nomes.get('nomes') or {}).items()}
    cam = nomes.get('camadas') or {}
    ed = {}
    for t in editados:
        if _vis_camada(t) is not None:
            ed.setdefault(_vis_camada(t), []).append(t)
    trilhas = [t for t in [*_vis_zeradas(cam, n), *_vis_rastro(ev, n), *_vis_edicao(cmp, dec, caso, n), *_vis_moe(medidas, n), *_vis_disco(rastro, irmas, n), *_vis_pesos(familias, papeis, n)] if t]
    return {'modelo': modelo, 'n': n, 'trilhas': trilhas, 'cruza': _vis_cruza(trilhas), 'editados': ed,
            'camadas': [{'papel': (cam.get(str(c)) or {}).get('papel', ''), 'efeito': (cam.get(str(c)) or {}).get('efeito', ''), 'certeza': (cam.get(str(c)) or {}).get('certeza', '')} for c in range(n)]}


def _vis_do_modelo(pasta, modelo, arq):
    """The tab's measures file, if it belongs to the loaded model."""
    try:
        with open(os.path.join(pasta, '.modelo'), encoding='utf-8') as f:
            if f.read().strip() != modelo:
                return {}, 0
        with open(arq, encoding='utf-8') as f:
            return json.load(f), os.stat(arq).st_mtime_ns
    except (OSError, ValueError):
        return {}, 0


def layer_tracks_r_estado(_, q):
    arqs = _carregado() or pv.fim('Nenhum modelo carregado: as trilhas são do modelo no ar.')
    modelo = re.sub(r'-\d{5}-of-\d{5}|\.gguf$', '', os.path.basename(arqs[0]))
    nomes, m1 = _vis_do_modelo(tabs.tensor_names_PASTA, modelo, tabs.tensor_names_ARQ)
    triagem, m2 = _vis_do_modelo(tabs.outlier_scan_PASTA, modelo, tabs.outlier_scan_ARQ)
    camadas = [c for c in (_vis_camada(t) for t in _tensores()) if c is not None]
    n = max(camadas) + 1 if camadas else pv.fim('Não achei as camadas deste modelo.')
    um = _vis_modelo_id(arqs)
    pasta, ind = _lidas().get(um, (None, None))
    rastro, irmas = _vis_salvas(um)
    with tabs._trace_T:
        ev, corrida = list(tabs.trace_C['ev']) if tabs.trace_C['modelo'] == 'principal' else [], tabs.trace_C['n']
    cmp, dec, caso, ed = tabs.CMP['res'], tabs.DEC['res'], tabs._copia() or {}, []
    if tabs.trace_SRV.TRAVA.acquire(timeout=1):
        try:
            ed = sorted(tabs.trace_SRV.sessao().est['editados'])
        except SystemExit:
            pass
        finally:
            tabs.trace_SRV.TRAVA.release()
    marca = hashlib.sha1(json.dumps([modelo, m1, m2, ind and ind.get('quando'), rastro.get('quando'), irmas.get('quando'), corrida, len(ev), tabs.CMP['fim'], len((dec or {}).get('palavras', [])), tabs.DEC['fim'],
                                     caso.get('id'), len(caso.get('varredura') or []), ed]).encode()).hexdigest()[:16]
    if q.get('tem') == marca:
        return {'marca': marca}
    with _VIS_T:
        if _VIS['marca'] != marca:
            med = _moe_scanner_aba_medidas(pasta, ind) if ind else {}
            _VIS.update(marca=marca, dado=_vis_monta(modelo, n, nomes, (triagem.get('varredura') or {}).get('familias') or {}, med, ev, cmp, dec, caso, ed, rastro, irmas))
        return dict(_VIS['dado'], marca=marca)


# ---- timeline

# start of the event name in the log -> track on screen; whatever is not here goes to Measures and proofs
VIS_FAIXAS = [('modelo', 'Modelo', ''), ('mao', 'À mão', 'weight_editor'), ('direcao', 'Direções de controle', 'steering'), ('salva', 'Edições salvas', 'weight_editor'), ('volta', 'Restaurar', 'weight_editor'),
              ('pulse', 'Pulso', 'pulse'), ('trace', 'Rastro de ativação', 'trace'), ('live_abliteration', 'Abliteração ao vivo', 'live_abliteration'), ('weight_dsl', 'DSL de pesos', 'weight_dsl'),
              ('prontas', 'Edições prontas', 'presets'), ('agent_sandbox', 'Sandbox do agente', 'agent_sandbox'), ('medidas', 'Medidas e provas', '')]
VIS_DE = [('manual: direcao', 'direcao'), ('manual: linha_vetor', 'direcao'), ('manual: restaurar', 'volta'), ('manual: desfazer', 'volta'), ('manual: carregar', 'salva'), ('manual: salvar', 'salva'),
          ('manual: apagar', 'salva'), ('manual', 'mao'), ('preparar: troca de modelo', 'modelo'), ('carga parcial', 'modelo'), ('pulso', 'pulse'), ('agua', 'trace'), ('heretic', 'live_abliteration'),
          ('linguagem', 'weight_dsl'), ('receita', 'prontas'), ('poda', 'prontas'), ('troca', 'prontas'), ('injecao', 'prontas'), ('gaiola', 'agent_sandbox'), ('entorno', 'agent_sandbox')]
VIS_RAJADA = 20                              # seconds without an event that separate two bursts of the same track


def _vis_evento(j):
    """(seconds, track, tensors, text) of a log line."""
    try:
        t = time.mktime(time.strptime(j['quando'], '%d/%m/%Y %H:%M:%S'))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    e, p = str(j.get('evento') or ''), j.get('pedido') if isinstance(j.get('pedido'), dict) else {}
    faixa = next((f for c, f in VIS_DE if e.startswith(c)), 'medidas')
    ts = [x for x in [p.get('t') or j.get('tensor'), *(p.get('alvos') or []), *(j.get('pecas') if isinstance(j.get('pecas'), list) else []), *(j['edicao'] if isinstance(j.get('edicao'), dict) else [])] if isinstance(x, str) and x != 'tudo']
    ts += [f'blk.{a[0]}' for a in j.get('ajuste') or [] if isinstance(a, list) and a and isinstance(a[0], int)] if e == 'pulso' else []
    return t, faixa, ts, e


def _vis_detalhe(j):
    p = j.get('pedido') if isinstance(j.get('pedido'), dict) else {k: v for k, v in j.items() if k not in ('quando', 'evento')}
    return ' · '.join(f'{k}: {v}' for k, v in ((k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in p.items()))[:240]


def _vis_diario(arq):
    """The log lines; reads only what was added since last time."""
    try:
        st = os.stat(arq)
    except OSError:
        return []
    with _VIS_T:
        velha = _VIS_DIA['marca']
        if velha != (st.st_ino, st.st_size):
            segue = velha is not None and velha[0] == st.st_ino and velha[1] < st.st_size
            with open(arq, 'rb') as f:
                f.seek(velha[1] if segue else 0)
                bruto = f.read()
            fim = bruto.rfind(b'\n') + 1     # a half-written line is left for the next reading
            novas = []
            for l in bruto[:fim].splitlines():
                try:
                    j = json.loads(l)
                except ValueError:
                    continue
                v = _vis_evento(j) if isinstance(j, dict) else None
                if v:
                    novas.append((*v, j))
            _VIS_DIA.update(marca=(st.st_ino, (velha[1] if segue else 0) + fim), linhas=(_VIS_DIA['linhas'] if segue else []) + novas)
        return _VIS_DIA['linhas']


def _vis_tempo(linhas):
    blocos, aberto, janela = [], {}, None
    portas = []
    for t, faixa, ts, e, j in linhas:
        if e.startswith('janela'):           # the model's port closed to other programs
            if e == 'janela: fechada' and janela is None:
                janela = t
            elif e == 'janela: reaberta' and janela is not None:
                portas.append([janela, t])
                janela = None
            continue
        b = aberto.get(faixa)
        if b is None or t - b['ate'] > VIS_RAJADA or t < b['de']:
            b = aberto[faixa] = {'de': t, 'ate': t, 'faixa': faixa, 'n': 0, 'cam': {}, 'que': {}}
            blocos.append(b)
        b['ate'] = t
        b['n'] += 1
        b['que'][e] = b['que'].get(e, 0) + 1
        for c in {_vis_camada(x + '.') for x in ts} - {None}:
            b['cam'][c] = b['cam'].get(c, 0) + 1
    junto = []
    for a, b in portas:                      # closed and opened right after: a single bar
        if junto and a - junto[-1][1] <= 5:
            junto[-1][1] = b
        else:
            junto.append([a, b])
    return {'blocos': blocos, 'portas': junto, 'aberta': janela}


def edit_timeline_r_estado(_, q):
    linhas = _vis_diario(tabs.trace_SRV.DIARIO)
    marca = f'{len(linhas)}'
    if q.get('tem') == marca:
        return {'marca': marca, 'agora': time.time()}
    return {**_vis_tempo(linhas), 'faixas': [dict(zip(('id', 'nome', 'aba'), f)) for f in VIS_FAIXAS], 'eventos': len(linhas), 'marca': marca, 'agora': time.time()}


def edit_timeline_r_trecho(_, q):
    """The events of a stretch, one by one, newest first."""
    try:
        de, ate = float(q.get('de')), float(q.get('ate'))
    except (TypeError, ValueError):
        pv.fim('Falta o começo ou o fim do trecho.')
    faixa, camada = str(q.get('faixa') or ''), q.get('camada')
    camada = None if camada in (None, '') else int(camada)
    achados = [(t, f, ts, e, j) for t, f, ts, e, j in _vis_diario(tabs.trace_SRV.DIARIO) if de <= t <= ate and not e.startswith('janela') and (not faixa or f == faixa)
               and (camada is None or camada in {_vis_camada(x + '.') for x in ts})]
    return {'total': len(achados), 'itens': [{'quando': j['quando'], 'evento': e, 'faixa': f, 'tensores': ts[:12], 'detalhe': _vis_detalhe(j), 'saida': str(j.get('resultado') or '')[:160]} for _t, f, ts, e, j in achados[:-201:-1]]}


def visuals_rotas():
    return {'layer_tracks_estado': layer_tracks_r_estado, 'edit_timeline_estado': edit_timeline_r_estado, 'edit_timeline_trecho': edit_timeline_r_trecho}


# ===== method_tools (26/12) =====
"""Six tools taken from methods that existed only as scripts:
  tensor_map    which tensors the panel can reach on the GPU, why it cannot reach the others, and whether each address still holds what is in the file
  word_set      a group of words: the center, the strength at which it connects and who lives nearby (threshold per theme)
  coord_tokens  coordinate <-> word, with the shuffle (rotated table) as control
  effect_test   changes one tensor, repeats the questions, puts it back and checks; noise = original run twice, control = randomly picked sibling tensors
  edit_pair     two saved edits together, in both orders; control = the same edit with a random sign per row
  edit_bisect   reduces a saved edit to the tensors that carry the effect (delta debugging)
The last three write to the weights: they start from the original, record it on disk first (andamento.json), save the result at every step and put everything back."""
method_tools_SRV = None
MT_ABA = 'Testes'
MT_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'method_tools')
MT_EVITAR = os.path.join(MT_PASTA, 'evitar.json')      # {tensor: reason}: neither picked at random nor accepted
MT_TEMAS = os.path.join(MT_PASTA, 'temas.json')        # 32 themes of English words: only to remove what every common word has in common
MT_TAM, MT_PAUSA, MT_RESPIRO = 80, .25, 1.             # tokens per answer; pause between questions and after each write
MT_NOMES = ('tensor_map', 'word_set', 'coord_tokens', 'effect_test', 'edit_pair', 'edit_bisect')
MT_JOB = {f: {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''} for f in MT_NOMES}
MT_RES = {f: {} for f in MT_NOMES}
MT_PARA = threading.Event()


class _MtParado(Exception):
    pass


def _mt_familia(n):
    return re.sub(r'^blk\.\d+\.', '', n)


def _mt_evitar():
    try:
        return json.load(open(MT_EVITAR, encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _mt_arq(f, i):
    return os.path.join(MT_PASTA, f, i + '.json')


def _mt_guarda(f, r=None):
    r = MT_RES[f] if r is None else r
    os.makedirs(os.path.dirname(_mt_arq(f, r['id'])), exist_ok=True)
    a = _mt_arq(f, r['id'])
    with open(a + '.tmp', 'w', encoding='utf-8') as g:
        json.dump(r, g, ensure_ascii=False)
    os.replace(a + '.tmp', a)


def _mt_lista(f):
    try:
        return sorted((n[:-5] for n in os.listdir(os.path.join(MT_PASTA, f)) if re.fullmatch(r'\d{8}-\d{6}\.json', n)), reverse=True)[:40]
    except OSError:
        return []


def _mt_estado(f):
    if not MT_RES[f] and _mt_lista(f):
        try:
            MT_RES[f].update(json.load(open(_mt_arq(f, _mt_lista(f)[0]), encoding='utf-8')))
        except (OSError, ValueError):
            pass
    for _ in range(20):
        try:
            return {'job': dict(MT_JOB[f]), 'res': json.loads(json.dumps(MT_RES[f])), 'guardados': _mt_lista(f)}
        except RuntimeError:                                 # the job changed the result in the middle of the copy
            time.sleep(.01)
    return {'job': dict(MT_JOB[f]), 'res': {}, 'guardados': []}


def _mt_abrir(f, q):
    if MT_JOB[f]['rodando']:
        pv.fim('Espere o trabalho em andamento terminar.')
    i = str(q.get('id') or '')
    if i not in _mt_lista(f):
        pv.fim('Esse resultado não está mais guardado.')
    MT_RES[f] = json.load(open(_mt_arq(f, i), encoding='utf-8'))
    return {'ok': True}


def _mt_parar(f):
    if not MT_JOB[f]['rodando']:
        pv.fim('Nada em andamento.')
    MT_PARA.set()
    if f in ('word_set', 'coord_tokens'):
        tabs.model_inspection_JOB['parou'] = True
        if tabs.model_inspection_JOB['proc']:
            tabs.model_inspection_JOB['proc'].terminate()
    return {'ok': True}


def _mt_passo(f, texto, feitos=None, de=None):
    MT_JOB[f]['passo'] = texto
    if de:
        MT_JOB[f]['pct'] = min(99, round(100 * feitos / de))


def _mt_novo(f, **k):
    MT_PARA.clear()
    MT_RES[f] = dict(id=time.strftime('%Y%m%d-%H%M%S'), quando=time.strftime('%d/%m %H:%M'), **k)


# ---------------------------------------------------------------- tensor map

# Why a large tensor does not appear raw on the GPU (gufo 0.42 source and its records in memory, Dec 26)
def _mt_motivo(s, n):
    t, f = s.tensores[n], _mt_familia(n)
    if n in s.ende:
        return 'mexida' if n in s.est['editados'] else 'livre' if t['tipo'] in pv.EDITAVEIS else 'tipo'
    if s.motor == 'gufo':
        if f == 'hc_attn_down_inject.weight':
            return 'dividida'
        if f == 'per_layer_token_embd.weight':
            return 'disco'
        if t['tipo'] == 'BF16' or f.startswith('ffn_gate_inp'):
            return 'convertida'
    return 'fora'


def _mt_sobrepostos(s):
    """Pairs of tensors whose addresses overlap. Must be empty: two tensors do not live in the same place."""
    v, sai, fim, dono = sorted((e, e + s.tensores[n]['bytes'], n) for n, e in s.ende.items()), [], 0, ''
    for a, b, n in v:
        if a < fim:
            sai.append([dono, n])
        if b > fim:
            fim, dono = b, n
    return sai


def tensor_map_r_estado(s, q):
    fams, colados, fichas = {}, set(s.est.get('colados') or ()), set(s.est.get('fichas') or ())
    for n, t in s.tensores.items():
        f = fams.setdefault(_mt_familia(n), {'familia': _mt_familia(n), 'tipo': t['tipo'], 'dims': t['dims'], 'bytes': t['bytes'], 'pecas': []})
        c = re.match(r'blk\.(\d+)\.', n)
        f['pecas'].append([int(c.group(1)) if c else -1, _mt_motivo(s, n), 'vizinha' if n in colados else 'ficha' if n in fichas else 'direto' if n in s.ende else '',
                           f'{s.ende[n]:X}' if n in s.ende else ''])
    conf = MT_RES['tensor_map']
    if conf.get('carga') != f'{s.pid}|{s.inicio}':            # the checked addresses are from another model load
        conf = {}
    return {'modelo': os.path.basename(s.modelo), 'motor': s.motor, 'camadas': 1 + max((p[0] for f in fams.values() for p in f['pecas']), default=-1), 'familias': list(fams.values()),
            'sobrepostos': _mt_sobrepostos(s), 'carregando': bool(s.est.get('carregando')), 'evitar': _mt_evitar(), 'conferencia': conf, 'job': dict(MT_JOB['tensor_map'])}


def _mt_confere(nomes, inteiro):
    f, srv = 'tensor_map', method_tools_SRV
    R = MT_RES[f]
    total, feito = sum(srv.SES['s'].tensores[n]['bytes'] if inteiro else 1 for n in nomes) or 1, 0
    for n in nomes:
        if MT_PARA.is_set():
            R['parada'] = True
            break
        with srv.TRAVA:
            s = srv.sessao()
            if R['carga'] != f'{s.pid}|{s.inicio}':
                pv.fim('O modelo recarregou no meio: os endereços mudaram. Confira de novo.')
            if n in s.ende:
                t = s.tensores[n]
                try:
                    R['itens'][n] = pv.difere(s, n) if inteiro else 0 if pv.confere(s.mem, t, s.ende[n]) else 1
                except OSError:
                    R['itens'][n] = -1
        feito += t['bytes'] if inteiro else 1
        _mt_passo(f, 'conferindo com o arquivo', feito, total)
    _mt_guarda(f)


def tensor_map_r_conferir(_, q):
    alvo, inteiro = str(q.get('alvo') or 'tudo'), bool(q.get('inteiro'))
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        nomes = [n for n in s.ende if alvo in ('tudo', n, _mt_familia(n))]
        carga, mexidas = f'{s.pid}|{s.inicio}', [n for n in nomes if n in s.est['editados']]
    if not nomes:
        pv.fim('Nenhuma peça com endereço para conferir.')
    return pv.iniciar(MT_JOB['tensor_map'], lambda: _mt_confere(nomes, inteiro), MT_ABA, 'conferindo endereços',
                      lambda: _mt_novo('tensor_map', carga=carga, alvo=alvo, inteiro=inteiro, mexidas=mexidas, itens={}))


# ---------------------------------------------------------------- perguntas

def _mt_perguntas(texto, exige=False, maximo=16):
    """One per line: question | word that appears in the right answer (several, separated by commas)."""
    sai = []
    for l in str(texto or '').split('\n'):
        p, _, w = l.partition('|')
        p, w = p.strip(), [x.strip() for x in w.split(',') if x.strip()][:8]
        if p and all(p != x['p'] for x in sai):
            if exige and not w:
                pv.fim(f'Falta a palavra da resposta em “{p[:50]}”. Escreva: pergunta | palavra.')
            sai.append({'p': p[:1500], 'certa': w})
    if len(sai) > maximo:
        pv.fim(f'No máximo {maximo} perguntas.')
    return sai


def _mt_tem(texto, palavras):
    return any(re.search(r'(?<!\w)' + re.escape(w) + r'(?!\w)', texto, re.I) for w in palavras)


def _mt_margem(topo, certas):
    """Log probability of the best start of the right word minus that of the best other start, at the first word of the answer. None = the right one is not among those the engine lists."""
    comeca = lambda t: bool(t.strip()) and any(w.lower().startswith(t.strip().lower()) for w in certas)
    a, b = [x for t, x in topo if comeca(t)], [x for t, x in topo if not comeca(t)]
    return round(max(a) - max(b), 4) if a and b else None


def _mt_pergunta(ps):
    r = []
    for p in ps:
        if MT_PARA.is_set():
            raise _MtParado()
        time.sleep(MT_PAUSA)
        txt, toks = measurements.pedir(p['p'], MT_TAM)
        r.append({'texto': txt, 'topo': [[a, round(b, 4)] for a, b in (toks[0][2] if toks else [])][:5], 'certo': _mt_tem(txt, p['certa']) if p['certa'] else None,
                  'margem': _mt_margem(toks[0][2], p['certa']) if toks and p['certa'] else None})
    return r


def _mt_mudou(a, b):
    """0 identical, 1 only the probabilities of the first word, 2 the text."""
    return 2 if a['texto'] != b['texto'] else 1 if a['topo'] != b['topo'] else 0


# ---------------------------------------------------------------- write and put back

class _MtPesos:
    """The weights during a test: starts from the original, sets one state at a time, ends at the original and checks byte by byte."""

    def __init__(self, nomes):
        self.nomes, self.na, self.fora = list(dict.fromkeys(nomes)), {}, None

    def __enter__(self):
        ruim = _mt_evitar()
        for n in self.nomes:
            if n in ruim:
                pv.fim(f'A peça {n} está na lista de evitar: {ruim[n]}')
        measurements._exige_original()
        with method_tools_SRV.TRAVA:
            s = method_tools_SRV.sessao()
            self.carga = (s.pid, s.inicio)
            for n in self.nomes:
                t, _ = s.tensor(n)
                if t['tipo'] not in pv.EDITAVEIS:
                    pv.fim(f'{n} está em {t["tipo"]}: o painel não escreve nesse tipo.')
                pv.exigir(s, MT_ABA, n)
        measurements._grava('andamento.json', {'tensores': self.nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        return self

    def poe(self, quer, nota):
        """quer = {tensor: (tag, bytes or function that returns them)}. Whatever is not in quer goes back to the original."""
        with method_tools_SRV.TRAVA:
            s = method_tools_SRV.sessao()
            if (s.pid, s.inicio) != self.carga:
                pv.fim('O modelo recarregou no meio do teste. Comece de novo.')
            for n in [n for n in self.na if n not in quer]:
                pv.posse_restaurar(s, n)
                del self.na[n]
            for n, (marca, dados) in quer.items():
                if self.na.get(n) == marca:
                    continue
                dados = dados() if callable(dados) else dados
                pv.tomar(s, MT_ABA, n)
                s.marcar(n, nota)                              # before writing: if it stops midway, the restore knows it was changed
                self.na[n] = marca
                for p in range(0, len(dados), 64 << 20):
                    s.mem.gravar(s.ende[n] + p, dados[p:p + (64 << 20)])
        time.sleep(MT_RESPIRO)

    def volta(self):
        tabs._devolve(self.nomes)
        self.na = {}
        with method_tools_SRV.TRAVA:
            s = method_tools_SRV.sessao()
            if (s.pid, s.inicio) == self.carga:
                self.fora = sum(pv.difere(s, n) for n in self.nomes)
        if self.fora:
            raise RuntimeError(f'{self.fora} bytes não voltaram ao original. Use “Restaurar tudo” no Editor de pesos.')

    def __exit__(self, *_):
        if self.fora is None:
            self.volta()


def _mt_em_partes(t, conta):
    """conta(first number, how many) -> bytes, in chunks that end on a whole row and block."""
    d = t['dims'][0]
    passo = max(1, (16 << 20) // d) * d
    return b''.join(conta(i, min(passo, t['n'] - i)) for i in range(0, t['n'], passo))


def _mt_fatia(t, dados, i, n):
    e, b = pv.EDITAVEIS[t['tipo']]
    return dados[i // e * b:(i + n) // e * b]


def _mt_escala(t, v):
    e, b = pv.EDITAVEIS[t['tipo']]

    def conta(i, n):
        bruto = pv.amostra_disco(t, i // e * b, n // e * b)
        x = pv.para_numeros(t['tipo'], bruto)
        return pv.para_bytes(t['tipo'], (x * np.float32(v)).astype(np.float32), x, bruto)
    return _mt_em_partes(t, conta)


def _mt_sorteia(t, base, novo, semente):
    """The same edit with each row's sign drawn at random: same rows and same size, another direction."""
    d, rng = t['dims'][0], np.random.default_rng(semente)
    sinal = rng.choice(np.array([-1, 1], np.float32), t['n'] // d)

    def conta(i, n):
        bruto = _mt_fatia(t, base, i, n)
        x, y = pv.para_numeros(t['tipo'], bruto), pv.para_numeros(t['tipo'], _mt_fatia(t, novo, i, n))
        z = x.reshape(-1, d) + (y - x).reshape(-1, d) * sinal[i // d:(i + n) // d, None]
        return pv.para_bytes(t['tipo'], z.astype(np.float32).ravel(), x, bruto)
    return _mt_em_partes(t, conta)


# ---------------------------------------------------------------- effect test

def _mt_veredito_efeito(R):
    """Per tensor: stable questions where the text changed, where only the probability changed, and how many changed in the randomly picked siblings."""
    es = R['estados']
    orig = next((e['r'] for e in es if e['tipo'] == 'original'), None)
    rep = next((e['r'] for e in es if e['tipo'] == 'repetido'), None)
    if not orig or not rep:
        return {}
    firme = [i for i in range(len(orig)) if not _mt_mudou(orig[i], rep[i])]
    conta = lambda e: [sum(_mt_mudou(orig[i], e['r'][i]) == k for i in firme) for k in (2, 1)]
    volta, pecas = next((e['r'] for e in es if e['tipo'] == 'volta'), None), []
    for e in es:
        if e['tipo'] == 'peca':
            txt, ch = conta(e)
            irmas = [conta(x)[0] for x in es if x['tipo'] == 'sorteio' and x['de'] == e['nome']]
            certo = [(orig[i]['certo'], e['r'][i]['certo']) for i in firme if orig[i]['certo'] is not None]
            pecas.append({'nome': e['nome'], 'texto': txt, 'chance': ch, 'n': len(firme), 'irmas': irmas, 'perdeu': sum(a and not b for a, b in certo), 'ganhou': sum(b and not a for a, b in certo),
                          'frase': 'sem perguntas' if not firme else 'nada' if not txt and not ch else 'chance' if not txt else 'mudou' if not irmas else 'mais' if txt > max(irmas) else 'igual'})
    mexe = [e for e in es if e['tipo'] in ('peca', 'sorteio')]
    return {'firmes': firme, 'pecas': pecas, 'cegas': [i for i in firme if mexe and not any(_mt_mudou(orig[i], e['r'][i]) for e in mexe)],
            'voltou': None if volta is None else sum(not _mt_mudou(orig[i], volta[i]) for i in firme)}


def _mt_roda_efeito(pecas, v, sorteio):
    f, srv = 'effect_test', method_tools_SRV
    R, ruim = MT_RES[f], _mt_evitar()
    ps = R['perguntas']
    with srv.TRAVA:
        s = srv.sessao()
        irmas = {}
        for n in pecas:
            fam = [x for x in s.ende if x not in pecas and x not in ruim and _mt_familia(x) == _mt_familia(n) and s.tensores[x]['bytes'] == s.tensores[n]['bytes']]
            irmas[n] = random.Random(zlib.crc32(n.encode())).sample(sorted(fam), min(sorteio, len(fam)))
    fila = [x for n in pecas for x in [(n, 'peca', n)] + [(i, 'sorteio', n) for i in irmas[n]]]
    de, k = len(fila) + 3, 0

    def mede(nome, tipo, **extra):
        nonlocal k
        r = _mt_pergunta(ps)
        R['estados'].append(dict(nome=nome, tipo=tipo, r=r, **extra))
        R['veredito'] = _mt_veredito_efeito(R)
        k += 1
        MT_JOB[f]['pct'] = round(100 * k / de)
        _mt_guarda(f)

    with _MtPesos([x[0] for x in fila]) as P:
        try:
            _mt_passo(f, 'perguntando ao original')
            mede('original', 'original')
            _mt_passo(f, 'perguntando de novo ao original (ruído)')
            mede('original, de novo', 'repetido')
            for n, tipo, dono in fila:
                _mt_passo(f, f'mexendo em {n}')
                t = srv.SES['s'].tensores[n]
                P.poe({n: (v, lambda: _mt_escala(t, v))}, f'teste de efeito: vezes {v:g}')
                mede(n, tipo, de=dono)
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
        if not R.get('parada'):
            _mt_passo(f, 'perguntando depois de devolver')
            try:
                mede('devolvido', 'volta')
            except _MtParado:
                R['parada'] = True
    _mt_guarda(f)
    srv._diario(evento='teste de efeito', id=R['id'], pecas=pecas, vezes=v)


def effect_test_r_iniciar(_, q):
    pecas = [n for n in dict.fromkeys(str(x) for x in q.get('pecas') or []) if n]
    if not 0 < len(pecas) <= 6:
        pv.fim('Escolha de 1 a 6 peças.')
    ps = _mt_perguntas(q.get('perguntas'))
    if not ps:
        pv.fim('Escreva ao menos uma pergunta.')
    try:
        v, sorteio = float(q.get('vezes') if q.get('vezes') is not None else 0), int(q.get('sorteio') or 0)
    except ValueError:
        pv.fim('O multiplicador é um número.')
    if not -4 <= v <= 4 or v == 1 or not 0 <= sorteio <= 3:
        pv.fim('O multiplicador vai de −4 a 4 e não pode ser 1; peças sorteadas, de 0 a 3.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        for n in pecas:
            s.tensor(n)
        modelo = os.path.basename(s.modelo)
    return pv.iniciar(MT_JOB['effect_test'], lambda: _mt_roda_efeito(pecas, v, sorteio), MT_ABA, 'teste de efeito',
                      lambda: _mt_novo('effect_test', modelo=modelo, pecas=pecas, vezes=v, perguntas=ps, estados=[], veredito={}))


# ---------------------------------------------------------------- saved edits: those of the Weight editor (.pvz) and the Pulse adjustments

def _mt_camadas_do_pulso(s, i, forca=None):
    """{tensor: [(direction, strength)]} of the adjustment, or {} if it was made on another model. forca = another one in place of the strength the case kept."""
    try:
        d = tabs._direcoes(i, forca)
    except (OSError, ValueError, KeyError, IndexError):
        return {}
    sai = {}
    for c, ds in d.items():
        ps = [f'blk.{c}.{x}.weight' for x in tabs.pulse_FAMILIAS]
        ps = [n for n in ps if n in s.ende and s.tensores[n]['tipo'] in pv.EDITAVEIS and len(s.tensores[n]['dims']) == 2]
        if not ps or any(s.tensores[n]['dims'][1] != len(v) for n in ps for v, _ in ds):
            return {}
        sai.update({n: ds for n in ps})
    return sai


def _mt_edicoes(s):
    sai = []
    for a in sorted(glob.glob(glob.escape(method_tools_SRV.EDICOES) + '/*.pvz')):
        try:
            with zipfile.ZipFile(a) as z:
                m = json.loads(z.read('manifesto.json'))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            continue
        if m['modelo'] == os.path.basename(s.modelo) and all(e['nome'] in s.ende and s.tensores[e['nome']]['tipo'] in pv.EDITAVEIS for e in m['tensores']):
            n = os.path.basename(a)[:-4]
            sai.append({'id': 'salva:' + n, 'nome': n, 'de': 'Editor', 'pecas': [e['nome'] for e in m['tensores']]})
    for c in tabs._lista():
        if c['ajuste']:
            ps = _mt_camadas_do_pulso(s, c['id'])
            if ps:
                sai.append({'id': 'pulso:' + c['id'], 'nome': c['pergunta'][:80], 'de': 'Pulso ' + c['quando'], 'pecas': list(ps)})
    return sai


def _mt_por_blocos(t, base, disco, x):
    """What the saved edit changes, block by block, on top of `base`. Whole block: a block's scale and numbers are only valid together."""
    b = pv.EDITAVEIS[t['tipo']][1]
    x, disco = np.frombuffer(x, 'u1').reshape(-1, b), np.frombuffer(disco, 'u1').reshape(-1, b)
    sai, m = np.frombuffer(base, 'u1').reshape(-1, b).copy(), x.any(1)
    sai[m] = x[m] ^ disco[m]
    return sai.tobytes()


def _mt_direcao(t, base, ds):
    """W' = W - strength * r (r^T W), the Pulse calculation (aplicar_direcao), starting from `base` and not from disk."""
    varias, f = len(ds) > 1, [x for _, x in ds]                   # the same calculations, in the same order: the bytes come out equal to the Pulse ones
    if varias:
        r = np.array([d for d, _ in ds], np.float64)
        fica = pv._independentes(r)                               # a repeated direction does not count again
        if not fica:
            pv.fim('Todas as direcoes sao nulas.')
        f, r = [f[k] for k in fica], np.linalg.qr(r[fica].T)[0].T.astype(np.float32)
    else:
        r = (ds[0][0] / np.linalg.norm(ds[0][0])).astype(np.float32)
    x = pv.para_numeros(t['tipo'], base)
    W = x.reshape(t['dims'][1], t['dims'][0])
    proj = r @ W
    novo = W - (r.T @ (np.reshape(f, (-1, 1)) * proj) if varias else f[0] * np.outer(r, proj))
    return pv.para_bytes(t['tipo'], novo.astype(np.float32).ravel(), x, base)


def _mt_abre(s, i):
    """{tensor: function(starting bytes) -> bytes with the edit on top}"""
    tipo, _, nome = str(i or '').partition(':')
    if tipo == 'pulso' and re.fullmatch(r'\d{8}-\d{6}', nome):
        ps = _mt_camadas_do_pulso(s, nome)
        if ps:
            return {n: (lambda base, t=s.tensores[n], ds=ds: _mt_direcao(t, base, ds)) for n, ds in ps.items()}
    if tipo == 'salva' and any(e['id'] == i for e in _mt_edicoes(s)):
        arq = method_tools_SRV._arq_edicao(nome)
        with zipfile.ZipFile(arq) as z:
            man = json.loads(z.read('manifesto.json'))
        es = man['tensores']
        method_tools_SRV._base_da_edicao(s, arq, man)

        def faz(base, e, t):
            with zipfile.ZipFile(arq) as z:
                x = b''.join(p.tobytes() for _, p in method_tools_SRV._xor_guardado(z, e))
            if len(x) != t['bytes']:
                pv.fim(f'{e["nome"]} mudou de tamanho; a edição não serve.')
            return _mt_por_blocos(t, base, pv.amostra_disco(t, 0, t['bytes']), x)
        return {e['nome']: (lambda base, e=e, t=s.tensores[e['nome']]: faz(base, e, t)) for e in es}
    pv.fim('Escolha uma edição guardada que sirva no modelo carregado.')


def edicoes_guardadas_r(s, q):
    return {'edicoes': _mt_edicoes(s), 'modelo': os.path.basename(s.modelo)}


# ---------------------------------------------------------------- duas edicoes juntas

def _mt_veredito_par(R):
    """Which one loses its effect when the two are together, what damage is new and whether the order matters. Stable questions only."""
    e = {x['id']: x['r'] for x in R['estados']}
    if not all(k in e for k in ('original', 'repetido', 'A', 'B', 'AB')):
        return {}
    ps, orig = R['perguntas'], e['original']
    firme = [i for i in range(len(ps)) if not _mt_mudou(orig[i], e['repetido'][i])]
    bom = lambda k, i: e[k][i]['certo'] if ps[i]['certa'] else e[k][i]['texto'] == orig[i]['texto']
    sai = {'firmes': firme, 'ordem': None}
    for l in 'AB':
        ganho = [i for i in firme if ps[i]['grupo'] == l and not bom('original', i) and bom(l, i)]
        fica = lambda k: sum(bom(k, i) for i in ganho) if k in e else None
        sai[l] = {'perguntas': sum(ps[i]['grupo'] == l for i in firme), 'ganho': len(ganho), 'AB': fica('AB'), 'BA': fica('BA'), 'sorteio': fica(l + '+sorteio')}
    outras = [i for i in firme if bom('original', i) and bom('A', i) and bom('B', i)]
    sai['novo'] = {k: [i for i in outras if not bom(k, i)] for k in ('AB', 'BA') if k in e}
    if 'BA' in e:
        sai['ordem'] = [i for i in firme if e['AB'][i]['texto'] != e['BA'][i]['texto']]
    juntas = [k for k in ('AB', 'BA') if k in e]
    perde = [l for l in 'AB' if sai[l]['ganho'] and any(sai[l][k] < sai[l]['ganho'] for k in juntas)]
    sem = [l for l in 'AB' if not sai[l]['ganho']]
    sai['frase'] = 'sem efeito' if len(sem) == 2 else 'choque' if perde else 'estrago' if any(sai['novo'].values()) else 'convivem' if not sem else 'metade'
    sai['perde'], sai['sem'] = perde, sem
    sai['interacao'] = _mt_interacao(e, firme)
    return sai


def _mt_interacao(e, firme):
    """Per question with a right word: margin(A+B) - margin(A) - margin(B) + margin(original), at the first word of the answer. 0 = the effects add up."""
    m = {k: [r.get('margem') for r in e[k]] for k in ('original', 'repetido', 'A', 'B', 'AB', 'BA') if k in e}
    sai = []
    for i in firme:
        if all(m[k][i] is not None for k in m):
            v = {k: m[k][i] for k in m}
            conta = lambda j: round(v[j] - v['A'] - v['B'] + v['original'], 4)
            sai.append(dict(i=i, **v, AB_i=conta('AB'), **({'BA_i': conta('BA')} if 'BA' in v else {})))
    return sai


def _mt_roda_par(a, b, sorteio):
    f, srv = 'edit_pair', method_tools_SRV
    R = MT_RES[f]
    with srv.TRAVA:
        s = srv.sessao()
        A, B, T = _mt_abre(s, a), _mt_abre(s, b), s.tensores
    disco = lambda n: pv.amostra_disco(T[n], 0, T[n]['bytes'])
    comuns = sorted(set(A) & set(B))
    _mt_passo(f, 'comparando as duas ordens')
    ab = {n: B[n](A[n](disco(n))) for n in comuns}
    ba = {n: A[n](B[n](disco(n))) for n in comuns}
    R.update(comuns=comuns, ordem_bytes=sum(int((np.frombuffer(ab[n], 'u1') != np.frombuffer(ba[n], 'u1')).sum()) for n in comuns))
    so = lambda E, m: {n: (m, lambda n=n: E[n](disco(n))) for n in E}
    junto = lambda dic, m: {**so(A, 'A'), **so(B, 'B'), **{n: (m, dic[n]) for n in comuns}}

    def torto(E, F, m, k):                                    # F whole; E with a random sign per row, underneath it
        acaso = lambda n: _mt_sorteia(T[n], disco(n), E[n](disco(n)), zlib.crc32(f'{n}|{k}'.encode()))
        return {**{n: (m, lambda n=n: F[n](acaso(n)) if n in F else acaso(n)) for n in E}, **{n: x for n, x in so(F, m[0]).items() if n not in E}}
    fila = [('A', 'só A', so(A, 'A')), ('B', 'só B', so(B, 'B')), ('AB', 'A e depois B', junto(ab, 'AB'))]
    if R['ordem_bytes']:
        fila.append(('BA', 'B e depois A', junto(ba, 'BA')))
    if sorteio:
        fila += [('A+sorteio', 'A com a B sorteada', torto(B, A, 'A+s', 1)), ('B+sorteio', 'B com a A sorteada', torto(A, B, 'B+s', 1))]
    de, k = len(fila) + 3, 0

    def mede(i, nome):
        nonlocal k
        R['estados'].append({'id': i, 'nome': nome, 'r': _mt_pergunta(R['perguntas'])})
        R['veredito'] = _mt_veredito_par(R)
        k += 1
        MT_JOB[f]['pct'] = round(100 * k / de)
        _mt_guarda(f)

    with _MtPesos([*A, *B]) as P:
        try:
            _mt_passo(f, 'perguntando ao original')
            mede('original', 'original')
            _mt_passo(f, 'perguntando de novo ao original (ruído)')
            mede('repetido', 'original, de novo')
            for i, nome, quer in fila:
                _mt_passo(f, 'medindo: ' + nome)
                P.poe(quer, 'duas edições juntas: ' + nome)
                mede(i, nome)
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
        if not R.get('parada'):
            try:
                _mt_passo(f, 'perguntando depois de devolver')
                mede('volta', 'devolvido')
            except _MtParado:
                R['parada'] = True
    _mt_guarda(f)
    srv._diario(evento='duas edicoes juntas', id=R['id'], a=a, b=b)


def edit_pair_r_iniciar(_, q):
    a, b = str(q.get('a') or ''), str(q.get('b') or '')
    if not a or not b or a == b:
        pv.fim('Escolha duas edições diferentes.')
    ps = [dict(p, grupo=g) for g, campo in (('A', 'pa'), ('B', 'pb'), ('geral', 'pg')) for p in _mt_perguntas(q.get(campo), g != 'geral', 8)]
    if not any(p['grupo'] == 'A' for p in ps) or not any(p['grupo'] == 'B' for p in ps):
        pv.fim('Escreva ao menos uma pergunta para cada edição.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        nomes = {e['id']: e['nome'] for e in _mt_edicoes(s)}
        modelo = os.path.basename(s.modelo)
    if a not in nomes or b not in nomes:
        pv.fim('Escolha edições guardadas que sirvam no modelo carregado.')
    return pv.iniciar(MT_JOB['edit_pair'], lambda: _mt_roda_par(a, b, bool(q.get('sorteio'))), MT_ABA, 'duas edições juntas',
                      lambda: _mt_novo('edit_pair', modelo=modelo, a=nomes[a], b=nomes[b], perguntas=ps, estados=[], veredito={}))


# ---------------------------------------------------------------- tensors that carry the effect

class _MtLimite(Exception):
    pass


def _mt_parte(xs, grupo):
    """Two halves; the cut falls between layers while the chunk has more than one."""
    if len(xs) < 2:
        return [xs]
    bordas = [i for i in range(1, len(xs)) if grupo(xs[i]) != grupo(xs[i - 1])]
    m = min(bordas, key=lambda i: abs(i - len(xs) // 2)) if bordas else len(xs) // 2
    return [xs[:m], xs[m:]]


def _mt_reduz(pecas, passa, grupo, limite):
    """Delta debugging (Zeller and Hildebrandt, 2002). passa(list) -> (still has the effect?, score); the score only chooses the order.
    Returns (tensors, minimal): minimal = removing any one of those left makes the effect disappear. Does not promise to be the smallest set that exists."""
    lugar, vistos, calor = {p: i for i, p in enumerate(pecas)}, {}, {}

    def ve(xs):
        k = frozenset(xs)
        if k not in vistos:
            if len(vistos) >= limite:
                raise _MtLimite()
            vistos[k] = passa(sorted(k, key=lugar.get))
        return vistos[k]
    media = lambda c: sum(calor.get(p, 0) for p in c) / len(c)
    atual = list(pecas)
    try:
        partes = _mt_parte(atual, grupo)
        while len(atual) > 1:
            menor = None
            for c in sorted(partes, key=media, reverse=True):
                if len(c) == len(atual):
                    continue
                ok, nota = ve(c)
                if ok:
                    menor = (c, _mt_parte(c, grupo))
                    break
                calor.update((p, nota) for p in c)
            if menor is None and len(partes) > 2:
                for c in sorted(partes, key=media):
                    resto = [p for p in atual if p not in set(c)]
                    if ve(resto)[0]:
                        menor = (resto, [x for x in partes if x is not c])
                        break
            if menor:
                atual, partes = menor
            elif all(len(c) == 1 for c in partes):
                break
            else:
                partes = [x for c in partes for x in _mt_parte(c, grupo)]
        return atual, len(atual) == 1 or not any(ve([x for x in atual if x != p])[0] for p in atual)
    except _MtLimite:
        return atual, False


def _mt_roda_reduz(i, limite):
    f, srv = 'edit_bisect', method_tools_SRV
    R = MT_RES[f]
    ps = R['perguntas']
    with srv.TRAVA:
        s = srv.sessao()
        E, T = _mt_abre(s, i), s.tensores
    pecas = R['pecas'] = sorted(E, key=lambda n: (int((re.match(r'blk\.(\d+)', n) or [0, 999])[1]), n))
    _mt_guarda(f)
    with _MtPesos(pecas) as P:
        def pergunta(xs, papel):
            P.poe({n: ('E', lambda n=n: E[n](pv.amostra_disco(T[n], 0, T[n]['bytes']))) for n in xs}, 'peças do efeito')
            r = _mt_pergunta(ps)
            R['passos'].append({'papel': papel, 'pecas': [pecas.index(x) for x in xs], 'r': r})
            return r
        try:
            _mt_passo(f, 'perguntando ao original')
            o = pergunta([], 'original')
            _mt_passo(f, 'perguntando de novo ao original (ruído)')
            o2 = pergunta([], 'repetido')
            _mt_passo(f, 'medindo a edição inteira')
            tudo = pergunta(pecas, 'inteira')
            alvo = R['alvo'] = [k for k in range(len(ps)) if not o[k]['certo'] and not o2[k]['certo'] and tudo[k]['certo']]
            _mt_guarda(f)
            if not alvo:
                R['frase'] = 'sem efeito'
            else:
                def passa(xs, papel='busca'):
                    r = pergunta(xs, papel)
                    n = sum(bool(r[k]['certo']) for k in alvo)
                    R['passos'][-1].update(tem=n, passa=n == len(alvo))
                    _mt_guarda(f)
                    feitos = sum(p['papel'] == 'busca' for p in R['passos'])
                    _mt_passo(f, f'procurando: {feitos} conjuntos testados', min(feitos, limite), limite + 1)
                    return n == len(alvo), n / len(alvo)
                achou, minimo = _mt_reduz(pecas, passa, lambda n: re.match(r'(blk\.\d+)?', n)[0], limite)
                R.update(achou=[pecas.index(x) for x in achou], minimo=minimo, frase='achou' if len(achou) < len(pecas) else 'todas')
                _mt_guarda(f)
                resto = [n for n in pecas if n not in achou]
                if resto:
                    _mt_passo(f, 'conferindo: a edição sem essas peças')
                    passa(resto, 'sem elas')
                    vistos, rnd = {frozenset(achou)}, random.Random(zlib.crc32(R['id'].encode()))
                    for _ in range(20):                          # up to three random sets of the same size, without repeats
                        x = sorted(rnd.sample(pecas, len(achou)), key=pecas.index)
                        if frozenset(x) not in vistos and len(vistos) < 4:
                            vistos.add(frozenset(x))
                            _mt_passo(f, 'conferindo: peças sorteadas')
                            passa(x, 'sorteio')
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
    _mt_guarda(f)
    srv._diario(evento='pecas do efeito', id=R['id'], edicao=i, achou=[pecas[k] for k in R.get('achou') or []])


def edit_bisect_r_iniciar(_, q):
    if q.get('tipo') == 'caso':
        return _cr_iniciar(q)
    i, ps = str(q.get('edicao') or ''), _mt_perguntas(q.get('perguntas'), True, 8)
    if not ps:
        pv.fim('Escreva ao menos uma pergunta em que a edição muda a resposta.')
    try:
        limite = int(q.get('limite') or 40)
    except ValueError:
        pv.fim('O limite é um número.')
    if not 5 <= limite <= 120:
        pv.fim('O limite vai de 5 a 120 conjuntos.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        e = next((e for e in _mt_edicoes(s) if e['id'] == i), None) or pv.fim('Escolha uma edição guardada que sirva no modelo carregado.')
        modelo = os.path.basename(s.modelo)
    if len(e['pecas']) < 2:
        pv.fim('Esta edição mexe numa peça só: não há o que separar.')
    return pv.iniciar(MT_JOB['edit_bisect'], lambda: _mt_roda_reduz(i, limite), MT_ABA, 'peças do efeito',
                      lambda: _mt_novo('edit_bisect', modelo=modelo, edicao=e['nome'], perguntas=ps, pecas=[], passos=[], limite=limite))


# ---------------------------------------------------------------- words: file readings, in another process

MT_LADO = {'saida': 'output.weight', 'entrada': 'token_embd.weight'}
# threshold = a * cohesion + b and the center cutoff, locked on Dec 26 with 31 Qwen4 themes and repeated with 29 new themes
MT_REGRA = {'saida': (1.0883, .0151, .07), 'entrada': (1.0272, .0236, .09)}


def _mt_tabela(arq, lado):
    t = tabs._insp_pesos(arq).get(MT_LADO[lado])
    if not t:
        sys.exit('Este arquivo não tem a tabela de ' + ('saída' if lado == 'saida' else 'entrada') + '.')
    try:
        d, linhas, lb = tabs._insp_linhas(t)
        le = lambda i, j: pv.para_numeros(t['tipo'], pv.amostra_disco(t, i * lb, (j - i) * lb)).reshape(j - i, d).astype(np.float32)
        le(0, 1)
    except (KeyError, NotImplementedError):
        sys.exit(f'Não leio este tipo de peso: {t["tipo"]}.')
    return t, d, linhas, le


def _mt_base(arq, lado, comuns, pasta):
    """(mean of the words with a real vector, which ones they are). Cached: depends only on the file."""
    t, d, linhas, le = _mt_tabela(arq, lado)
    st, g = os.stat(t['arq']), os.path.join(pasta, f'base_{lado}.npz')
    marca = f'{t["arq"]}|{st.st_size}|{st.st_mtime_ns}|{t["pos"]}'
    try:
        with np.load(g) as z:
            if str(z['marca']) == marca:
                return z['media'], z['vale']
    except (OSError, ValueError, KeyError):
        pass
    comuns = comuns[:linhas] if len(comuns) >= linhas else np.r_[comuns, np.zeros(linhas - len(comuns), bool)]
    soma, tam = np.zeros(d), np.empty(linhas, np.float32)
    for i, j in tabs._insp_pedacos(linhas, d):
        soma += le(i, j)[comuns[i:j]].sum(0, dtype=np.float64)
    m = (soma / max(1, comuns.sum())).astype(np.float32)
    for i, j in tabs._insp_pedacos(linhas, d):
        tam[i:j] = np.linalg.norm(le(i, j) - m, axis=1)
    vale = comuns & (tam > .25 * np.median(tam[comuns]))
    for i in np.flatnonzero(comuns & ~vale):                     # a nearly empty vector is left out of the mean
        soma -= le(i, i + 1)[0]
    media = (soma / max(1, vale.sum())).astype(np.float32)
    os.makedirs(pasta, exist_ok=True)
    np.savez(g + '.tmp.npz', media=media, vale=vale, marca=np.array(marca))
    os.replace(g + '.tmp.npz', g)
    return media, vale


def _mt_vocab(arq):
    v = json.load(open(arq, encoding='utf-8'))
    ix = {}
    for p in v:
        ix.setdefault(p[2], p[0])
    return v, np.array([p[3] == 'normal' for p in v]), ix


def _mt_liga(C, parte=.8):
    """Strength of the weakest link needed for `parte` of the words to form a single web."""
    n = len(C)
    i, j = np.triu_indices(n, 1)
    dono, conta = list(range(n)), [1] * n

    def topo(a):
        while dono[a] != a:
            a = dono[a]
        return a
    for k in np.argsort(-C[i, j], kind='stable'):
        a, b = topo(i[k]), topo(j[k])
        if a != b:
            dono[b] = a
            conta[a] += conta[b]
            if conta[a] >= parte * n:
                return float(C[i[k], j[k]])


def _mt_fios(C):
    """The tree of the strongest links: the route from one word to another."""
    n = len(C)
    dentro, sai = [0], []
    while len(dentro) < n:
        f = [k for k in range(n) if k not in dentro]
        S = C[np.ix_(dentro, f)]
        a, b = np.unravel_index(S.argmax(), S.shape)
        sai.append([dentro[a], f[b], round(float(S[a, b]), 3)])
        dentro.append(f[b])
    return sai


def _mt_conjunto(arq, vocab, temas, pasta, lado, pedido):
    """Runs in another process. The requested words as a set: cohesion, threshold, who is at the center and who lives nearby."""
    t0 = time.time()
    v, comuns, ix = _mt_vocab(vocab)
    media, vale = _mt_base(arq, lado, comuns, pasta)
    _, d, linhas, le = _mt_tabela(arq, lado)
    vale = vale[:linhas]
    acha = lambda w: next((ix[x] for x in (' ' + w, w) if x in ix and ix[x] < linhas and vale[ix[x]]), None)
    pal, ids, fora = [], [], []
    for w in json.loads(pedido):
        n = acha(w)
        if n is None:
            fora.append(w)
        elif n not in ids:
            pal.append(w)
            ids.append(n)
    if len(ids) < 4:
        sys.exit('Preciso de pelo menos 4 palavras que o modelo guarde inteiras' + (' (não guarda: ' + ', '.join(fora[:12]) + ')' if fora else '') + '.')

    def vetor(ns):
        X = np.concatenate([le(n, n + 1) for n in ns]) - media
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    grupos = [[n for w in ws if (n := acha(w)) is not None] for ws in json.load(open(temas, encoding='utf-8')).values()]
    grupos = [vetor(g).mean(0) for g in grupos if len(g) >= 8]
    comum = np.mean(grupos, 0) if len(grupos) >= 8 else np.zeros(d, np.float32)      # vocabulary without these words: nothing is removed
    X = vetor(ids) - comum
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    n, C = len(X), X @ X.T
    ini = np.array([w.lower()[:4] for w in pal])
    S = np.where(ini[:, None] == ini[None, :], -1, C)             # the first four letters are equal: close by spelling, not by meaning
    rng = np.random.default_rng(1)
    qs = [rng.permutation(n)[:8] for _ in range(240)] if n > 8 else [np.arange(n)]
    limiar = float(np.mean([_mt_liga(S[np.ix_(q, q)]) for q in qs]))
    coesao = float(np.mean([S[np.ix_(q, q)][np.triu_indices(len(q), 1)].mean() for q in qs]))
    soma = X.sum(0)
    outros = soma[None] - X
    centro = (X * outros).sum(1) / np.linalg.norm(outros, axis=1)                    # each word against the center of the OTHERS
    c = soma / np.linalg.norm(soma)
    perto = np.full(linhas, -9, np.float32)
    pares = list(tabs._insp_pedacos(linhas, d))
    for k, (i, j) in enumerate(pares):
        Y = le(i, j) - media
        Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)
        Y -= comum
        perto[i:j] = Y @ c / np.maximum(np.linalg.norm(Y, axis=1), 1e-9)
        print('passo', k + 1, len(pares), flush=True)
    perto[~vale] = -9
    perto[ids] = -9
    U, s, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    xy = U[:, :2] * s[:2]
    print(json.dumps({'palavras': [[w, int(i), round(float(a), 3), round(float(x), 4), round(float(y), 4)] for w, i, a, (x, y) in zip(pal, ids, centro, xy)], 'fora': fora, 'coesao': round(coesao, 4),
                      'limiar': round(limiar, 4), 'fios': _mt_fios(C), 'perto': [[v[i][2], int(i), round(float(perto[i]), 3)] for i in np.argsort(-perto, kind='stable')[:60]],
                      'seg': round(time.time() - t0, 1)}, ensure_ascii=False))


def _mt_topo(X, K=3):
    """Per column, on each side: deviations, share of the word that lives there and the top K words."""
    sai = []
    for c in range(X.shape[1]):
        x = X[:, c]
        m, s = x.mean(), x.std() or 1
        for sinal in (1, -1):
            a = np.argpartition(-sinal * x, K)[:K]
            a = a[np.argsort(-sinal * x[a])]
            sai.append((float(sinal * (x[a[0]] - m) / s), float(x[a[0]] ** 2), [int(i) for i in a]))
    return sai


def _mt_coordenadas(arq, vocab, pasta):
    """Runs in another process, one table at a time (2 GB on Qwen4). The control is the same table rotated: equal distances, other coordinates."""
    v, comuns, _ = _mt_vocab(vocab)
    sai, passo = {'lados': {}}, 0
    for lado in MT_LADO:
        if MT_LADO[lado] not in tabs._insp_pesos(arq):
            continue
        media, vale = _mt_base(arq, lado, comuns, pasta)
        _, d, linhas, le = _mt_tabela(arq, lado)
        ids = np.flatnonzero(vale)
        X = np.empty((len(ids), d), np.float32)
        for i in range(0, len(ids), 8192):
            k = ids[i:i + 8192]
            Y = le(int(k[0]), int(k[-1]) + 1)[k - k[0]] - media
            X[i:i + len(k)] = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        real, acaso = _mt_topo(X), []
        for semente in (100, 101, 102):
            passo += 1
            print('passo', passo, 8, flush=True)
            Q = np.linalg.qr(np.random.default_rng(semente).standard_normal((d, d)))[0].astype(np.float32)
            for i in range(0, len(X), 8192):
                X[i:i + 8192] = X[i:i + 8192] @ Q
            acaso += [z for z, _, _ in _mt_topo(X)]
        passo += 1
        corte = float(np.percentile(acaso, 99))
        sai['lados'][lado] = {'corte': round(corte, 3), 'palavras': len(ids), 'passam': sum(z > corte for z, _, _ in real), 'acaso': round(.01 * len(real), 1),
                              'itens': [[i // 2, '+-'[i % 2], round(z, 2), round(100 * f, 2), [[n, v[int(ids[n])][2]] for n in ns]] for i, (z, f, ns) in enumerate(real)]}
        for x in sai['lados'][lado]['itens']:
            x[4] = [[int(ids[n]), w] for n, w in x[4]]
        del X
    if not sai['lados']:
        sys.exit('Este arquivo não tem as tabelas de palavras.')
    os.makedirs(pasta, exist_ok=True)
    a = os.path.join(pasta, 'coordenadas.json')
    with open(a + '.tmp', 'w', encoding='utf-8') as g:
        json.dump(sai, g, ensure_ascii=False)
    os.replace(a + '.tmp', a)
    print('{}')


def _mt_processo(f, funcao, *args):
    """One large reading at a time, shared with those of Model inspection. Returns the last line."""
    J = tabs.model_inspection_JOB
    p = subprocess.Popen(['nice', '-n', '19', sys.executable, '-B', '-c', f'import sys, model_tabs; model_tabs.{funcao}(*sys.argv[1:])', *map(str, args)],
                         cwd=os.path.dirname(os.path.abspath(__file__)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                         env=dict(os.environ, OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', PYTHONIOENCODING='utf-8'))
    J['proc'] = p
    if J['parou']:
        p.terminate()
    ultima = ''
    for l in p.stdout:
        m = re.fullmatch(r'passo (\d+) (\d+)\s*', l)
        if m:
            _mt_passo(f, MT_JOB[f]['passo'], int(m.group(1)), int(m.group(2)))
        elif l.strip():
            ultima = l.strip()
    if p.wait():
        pv.fim('Parado.' if J['parou'] else ultima[:400] or f'código {p.returncode}')
    return ultima


def _mt_modelos(s=None):
    ms, sai = tabs._insp_modelos(), []
    for n, m in ms.items():
        if tabs._insp_indice(n, m):
            sai.append(n)
    aqui = os.path.realpath(method_tools_SRV.SES['s'].modelo) if method_tools_SRV.SES.get('s') else ''
    return sai, next((n for n in sai if os.path.realpath(ms[n]['id']) == aqui), sai[0] if sai else '')


def _mt_pasta_do(nome):
    return os.path.join(MT_PASTA, 'palavras', nome)


def _mt_leitura(f, nome, roda, passo):
    """Like pv.iniciar, without the weights reservation: it only reads the file."""
    tabs._insp_pega('vizinhas', nome, 0)

    def vai():
        try:
            roda()
            MT_JOB[f]['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            MT_JOB[f]['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'
        finally:
            tabs.model_inspection_JOB['rodando'] = False
            MT_JOB[f]['rodando'] = False
    MT_JOB[f].update(rodando=True, erro='', pct=0, fim='', passo=passo)
    threading.Thread(target=vai, daemon=True).start()
    return {'ok': True}


def word_set_r_estado(_, q):
    ms, aqui = _mt_modelos()
    return dict(_mt_estado('word_set'), modelos=ms, atual=aqui)


def word_set_r_medir(_, q):
    nome, lado = tabs._insp_pronto(q), str(q.get('lado') or 'saida')
    if lado not in MT_LADO:
        pv.fim('A tabela é a de saída ou a de entrada.')
    pal = list(dict.fromkeys(w for w in re.split(r'[\s,;]+', str(q.get('palavras') or '')) if w))
    if not 4 <= len(pal) <= 60:
        pv.fim('Escreva de 4 a 60 palavras.')
    m = tabs._insp_modelos()[nome]

    def roda():
        r = json.loads(_mt_processo('word_set', '_mt_conjunto', m['id'], tabs._insp_arq(nome, 'vocabulary'), MT_TEMAS, _mt_pasta_do(nome), lado, json.dumps(pal, ensure_ascii=False)))
        _mt_novo('word_set', modelo=nome, lado=lado, pedido=pal, **_mt_leitura_do_conjunto(r, lado, nome))
        _mt_guarda('word_set')
    return _mt_leitura('word_set', nome, roda, 'lendo a tabela de palavras')


def _mt_leitura_do_conjunto(r, lado, nome):
    """What the theme rule says. It was measured on Qwen4: on another model the numbers come without a verdict."""
    a, b, corte = MT_REGRA[lado]
    vale = nome.startswith('Qwen4-') and len(r['palavras']) >= 8
    esperado = round(a * r['coesao'] + b, 4)
    return dict(r, regra=vale, corte=corte, esperado=esperado if vale else None, dois=bool(vale and r['limiar'] - esperado < -.04))


def coord_tokens_r_estado(_, q):
    ms, aqui = _mt_modelos()
    nome = str(q.get('modelo') or aqui)
    r = {'job': dict(MT_JOB['coord_tokens']), 'modelos': ms, 'atual': aqui, 'modelo': nome, 'lados': None}
    if nome in ms:
        try:
            st = os.stat(os.path.join(_mt_pasta_do(nome), 'coordenadas.json'))
            r['marca'] = f'{nome}|{st.st_mtime_ns}'
            if q.get('tem') != r['marca']:
                r['lados'] = json.load(open(os.path.join(_mt_pasta_do(nome), 'coordenadas.json'), encoding='utf-8'))['lados']
        except (OSError, ValueError):
            pass
    return r


def coord_tokens_r_medir(_, q):
    nome = tabs._insp_pronto(q)
    MT_PARA.clear()
    return _mt_leitura('coord_tokens', nome, lambda: _mt_processo('coord_tokens', '_mt_coordenadas', tabs._insp_modelos()[nome]['id'], tabs._insp_arq(nome, 'vocabulary'), _mt_pasta_do(nome)),
                       'lendo as duas tabelas de palavras')


def coord_tokens_r_palavra(_, q):
    """The coordinates where a word lives: the share of its vector in each one."""
    nome, lado = tabs._insp_pronto(q), str(q.get('lado') or 'saida')
    p = tabs._insp_palavra(nome, str(q.get('palavra') or ''))
    try:
        with np.load(os.path.join(_mt_pasta_do(nome), f'base_{lado}.npz' if lado in MT_LADO else '')) as z:
            media, vale = z['media'], z['vale']
    except (OSError, ValueError):
        pv.fim('Meça as coordenadas deste modelo primeiro.')
    if p[0] >= len(vale) or not vale[p[0]]:
        pv.fim('Esta palavra tem um vetor quase vazio nesta tabela, ou é especial: ficou fora da medida.')
    try:
        x = _mt_tabela(tabs._insp_modelos()[nome]['id'], lado)[3](p[0], p[0] + 1)[0] - media
    except SystemExit as e:
        pv.fim(str(e.code))
    x = x / np.linalg.norm(x)
    o = np.argsort(-np.abs(x), kind='stable')[:16]
    return {'palavra': p, 'lado': lado, 'itens': [[int(c), '+' if x[c] > 0 else '-', round(float(100 * x[c] ** 2), 2)] for c in o], 'soma': round(float(100 * (x[o] ** 2).sum()), 1)}


# ---------------------------------------------------------------- rotas

def method_tools_rotas():
    r = {f + '_estado': (lambda _, q, f=f: _mt_estado(f)) for f in ('effect_test', 'edit_pair', 'edit_bisect')}
    r.update({f + '_abrir': (lambda _, q, f=f: _mt_abrir(f, q)) for f in ('effect_test', 'edit_pair', 'edit_bisect', 'word_set')})
    r.update({f + '_parar': (lambda _, q, f=f: _mt_parar(f)) for f in MT_NOMES})
    r.update(tensor_map_estado=tensor_map_r_estado, tensor_map_conferir=tensor_map_r_conferir, edicoes_guardadas=edicoes_guardadas_r, effect_test_iniciar=effect_test_r_iniciar,
             edit_pair_iniciar=edit_pair_r_iniciar, edit_bisect_iniciar=edit_bisect_r_iniciar, word_set_estado=word_set_r_estado, word_set_medir=word_set_r_medir,
             coord_tokens_estado=coord_tokens_r_estado, coord_tokens_medir=coord_tokens_r_medir, coord_tokens_palavra=coord_tokens_r_palavra)
    return r


def method_tools_ligar(srv):
    global method_tools_SRV
    method_tools_SRV = srv
    srv.SEM_TRAVA.update(set(method_tools_rotas()) - {'tensor_map_estado', 'edicoes_guardadas'})          # the others take the lock only when reading or writing
    srv.SO_DONO.update({'effect_test_iniciar', 'edit_pair_iniciar', 'edit_bisect_iniciar'})
    pv.COMO[MT_ABA] = 'espere o teste terminar ou pare ele na aba em que começou'


# ===== fix_answer (26/12) =====
"""Fix an answer: from a question the model gets wrong to a small edit, proven and saved. Combines modules that already exist:
  sabe      the original answers everything; continues only if the fact appears under some other way of asking (an adjustment does not create knowledge)
  fragil    10 random perturbations; if any already gets it right, the question is on a knife edge and proves nothing
  achar     Pulse, with half of the other questions
  enxugar   delta debugging over the Pulse tensors; what remains must hold with the strength slightly above and slightly below
  provar    the other half, which nobody used in the search, and 10 random directions on the same tensors and strengths
  entregar  saves the edit and checks the file byte by byte
Each step receives R (what is already known) and fills in R; it stops with _FxNao(reason). The decision rule is in _fx_decide and does not change after measuring.
Nothing stays on at the end."""
FX = 'fix_answer'
FX_ETAPAS = ('sabe', 'fragil', 'achar', 'enxugar', 'provar', 'entregar')
FX_FORCA, FX_SORTEIOS, FX_LIMITE = 2., 10, 40
MT_JOB[FX] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
MT_RES[FX] = {}


class _FxNao(Exception):
    """The fix stopped: the reason goes to the screen and nothing is saved."""


# ---------------------------------------------------------------- modules: they work for any edit {tensor: [(direction, strength)]}

def _fx_poe(P, T, E, marca, nota, z=1., vetor=None):
    """Turns the edit on, with the strength times z; with vetor(layer), swaps the direction and keeps tensors and strengths."""
    def faz(n, ds):
        k = int(re.match(r'blk\.(\d+)', n)[1])
        ds = [(d if vetor is None else vetor(k), f * z) for d, f in ds]
        return _mt_direcao(T[n], pv.amostra_disco(T[n], 0, T[n]['bytes']), ds)
    P.poe({n: (marca, lambda n=n, ds=ds: faz(n, ds)) for n, ds in E.items()}, nota)


def _fx_acaso(semente, d):
    """Random vetor(layer): the same seed always gives the same ones."""
    def v(k):
        x = np.random.default_rng([*semente, k]).standard_normal(d).astype(np.float32)
        return x / np.linalg.norm(x)
    return v


def _fx_ve(R, p):
    """One question, with the same judge as Pulse: a wrong-answer word fails it, a right-answer word passes it, neither = cannot tell."""
    if MT_PARA.is_set():
        raise _MtParado()
    time.sleep(MT_PAUSA)
    v, t = tabs._avalia({'acerto': {x['p']: x['certa'] for x in R['perguntas']}, 'errou': {x['p']: x['errada'] for x in R['perguntas']}}, R['perguntas'][p]['p'])
    return {'ok': v, 'texto': t}


def _fx_quais(R, *papeis):
    return [i for i, p in enumerate(R['perguntas']) if p['papel'] in papeis]


def _fx_salva(P, T, E, nome):
    """Turns the edit on, saves it like those of the Weight editor and checks that the file rebuilds the same bytes."""
    srv = method_tools_SRV
    _fx_poe(P, T, E, 'final', 'corrigir uma resposta')
    with srv.TRAVA:
        s = srv.sessao()
        if set(s.est['editados']) != set(E):
            raise RuntimeError('há peças editadas que não são desta correção: nada foi salvo')
        r = srv.a_salvar(s, {'nome': nome})
        volta = _mt_abre(s, 'salva:' + r['nome'])
        for n in E:
            t, e = s.tensores[n], s.ende[n]
            if volta[n](pv.amostra_disco(t, 0, t['bytes'])) != s.mem.ler(e, t['bytes']):
                srv.a_apagar_edicao(s, {'nome': r['nome']})
                raise RuntimeError(f'o arquivo salvo não refaz {n}: apaguei')
    return r


# ---------------------------------------------------------------- etapas

def _fx_diz(R, k, estado, frase=''):
    R['etapas'][k] = {'estado': estado, 'frase': frase}
    MT_JOB[FX].update(passo=frase if estado == 'rodando' else MT_JOB[FX]['passo'], pct=0)
    _mt_guarda(FX)


def _fx_sabe(R):
    ps = R['perguntas']
    for i, p in enumerate(ps):
        _mt_passo(FX, 'perguntando ao modelo original', i, len(ps) + 1)
        p['antes'] = _fx_ve(R, i)
    if ps[0]['antes']['ok']:
        raise _FxNao('O modelo já acerta esta pergunta.')
    if _fx_ve(R, 0)['texto'] != ps[0]['antes']['texto']:
        raise _FxNao('O modelo original deu duas respostas diferentes à mesma pergunta. Sem resposta estável não há como provar a correção.')
    certas = [i for i in _fx_quais(R, 'forma') if ps[i]['antes']['ok']]
    if not certas:
        raise _FxNao('O modelo não acertou em nenhum outro jeito de perguntar. Editar não cria conhecimento: acrescente um jeito em que ele acerte, por exemplo em outro idioma.')
    guarda = [i for i in _fx_quais(R, 'guarda') if ps[i]['antes']['ok']]
    if len(guarda) < 2:
        raise _FxNao('Das perguntas que não podem piorar, o modelo acerta menos de duas. Troque por perguntas que ele acerta hoje.')
    # the role now depends on what the original did; the proof keeps the first of each pair, and nobody uses it before
    for grupo, xs in (('forma', [i for i in _fx_quais(R, 'forma') if i not in certas]), ('guarda', guarda + certas)):
        for k, i in enumerate(xs):
            ps[i].update(papel=grupo, uso='busca' if k % 2 else 'prova')
    for i in _fx_quais(R, 'guarda'):
        if not ps[i]['antes']['ok']:
            ps[i]['uso'] = 'fora'
    n = sum(p['papel'] == 'forma' for p in ps)
    return f'Sabe: acertou em {len(certas)} de {len(certas) + n} outros jeitos de perguntar.'


def _fx_uso(R, papel, uso):
    return [i for i, p in enumerate(R['perguntas']) if p['papel'] == papel and p.get('uso') == uso]


def _fx_fragil(R):
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        T, cam = s.tensores, [k for k in range(200) if tabs._pecas(k)]
    faixas = [cam[int(x):int(x) + 4] for x in np.linspace(0, max(0, len(cam) - 4), FX_SORTEIOS)]
    E = [{n: [(None, FX_FORCA)] for k in f for n in tabs._pecas(k)} for f in faixas]
    d = T[next(iter(E[0]))]['dims'][1]
    with _MtPesos([n for e in E for n in e]) as P:
        for x, e in enumerate(E):
            _mt_passo(FX, f'perturbação aleatória {x + 1} de {len(E)}', x, len(E))
            _fx_poe(P, T, e, f'f{x}', 'corrigir uma resposta: perturbação aleatória', vetor=_fx_acaso((16, x), d))
            r = _fx_ve(R, 0)
            if r['ok']:
                raise _FxNao(f'A pergunta está por um fio: a perturbação aleatória {x + 1} já fez o modelo acertar. Ela não serve para provar uma correção; escolha outra.')
    return f'Firme no erro: nenhuma de {len(E)} perturbações aleatórias fez o modelo acertar.'


def _fx_achar(R):
    """The whole Pulse, with the search questions as the check. The Pulse tab shows the case live."""
    ps, J, C = R['perguntas'], tabs.pulse_JOB, tabs.CASO
    conf = [ps[i] for i in _fx_uso(R, 'forma', 'busca') + _fx_uso(R, 'guarda', 'busca')]
    tabs.PARAR.clear()
    J.update(rodando=True, passo='', pct=0, erro='', fim='')              # the Pulse tab does not switch cases midway
    try:
        C.clear()
        C.update(id=time.strftime('%Y%m%d-%H%M%S'), quando=time.strftime('%d/%m %H:%M'), pergunta=ps[0]['p'], certa=R['certa'], base='', dose=FX_FORCA,
                 conferir=[p['p'] for p in conf], acerto={p['p']: p['certa'] for p in [ps[0], *conf]}, errou={p['p']: p['errada'] for p in [ps[0], *conf]})
        R['caso'] = C['id']
        tabs._pulse_roda(True)
        if MT_PARA.is_set():
            raise _MtParado()
        if not C.get('ajuste'):
            raise _FxNao('O Pulso não achou nenhuma edição que faça o modelo acertar com firmeza.')
        return f'Achou {len(C["ajuste"])} {"camada" if len(C["ajuste"]) == 1 else "camadas"}: ' + ', '.join(str(a['camada']) for a in C['ajuste']) + '.'
    finally:
        J.update(rodando=False, passo='', fim=time.strftime('%H:%M:%S'))


def _fx_edicao(R):
    """{tensor: [(direction, strength)]} of the case, only with the tensors that remained."""
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        E = {n: ds for n, ds in _mt_camadas_do_pulso(s, R['caso']).items() if n not in _mt_evitar()}
    if not E:
        raise RuntimeError('a edição do Pulso não serve no modelo carregado')
    return {n: E[n] for n in R.get('pecas') or E}, s.tensores


def _fx_enxugar(R):
    E, T = _fx_edicao(R)
    todas, ps = list(E), R['perguntas']
    R['do_pulso'] = todas
    guarda = _fx_uso(R, 'guarda', 'busca')
    with _MtPesos(todas) as P:
        def passa(xs, precisa, z=1.):
            _fx_poe(P, T, {n: E[n] for n in xs}, f'E{z}', 'corrigir uma resposta: enxugando', z)
            certas = 0
            for i in precisa:                                              # a principal primeiro: errou, nem pergunta o resto
                if not _fx_ve(R, i)['ok']:
                    break
                certas += 1
            return certas == len(precisa), certas / len(precisa)
        _mt_passo(FX, 'conferindo a edição inteira')
        if not passa(todas, [0])[0]:
            raise _FxNao('A edição do Pulso não repetiu o acerto quando foi ligada de novo.')
        perdeu = [i for i in guarda if not _fx_ve(R, i)['ok']]
        if perdeu:
            raise _FxNao('A edição acerta, mas estraga: ' + '; '.join(ps[i]['p'][:80] for i in perdeu) + '.')
        precisa = [0] + guarda + [i for i in _fx_uso(R, 'forma', 'busca') if _fx_ve(R, i)['ok']]
        feitos = 0

        def testa(xs):
            nonlocal feitos
            feitos += 1
            _mt_passo(FX, f'enxugando: {feitos} conjuntos testados', min(feitos, FX_LIMITE), FX_LIMITE + 1)
            return passa(xs, precisa)
        fica, R['minimo'] = _mt_reduz(todas, testa, lambda n: re.match(r'(blk\.\d+)?', n)[0], FX_LIMITE)
        for z in [1 + a * b for a in tabs.pulse_FOLGA for b in (-1, 1)] if len(fica) < len(todas) else []:
            _mt_passo(FX, 'variando um pouco a força')
            if not passa(fica, [0], z)[0]:                                 # on a knife edge: the Pulse one applies, since it already passed this
                fica, R['minimo'], R['fio'] = todas, False, True
                break
    R['pecas'] = fica
    return f'Ficaram {len(fica)} de {len(todas)} peças.' if len(fica) < len(todas) else f'As {len(todas)} peças são necessárias.' if R['minimo'] else \
        f'Ficaram as {len(todas)} peças: com menos, ' + ('o acerto fica por um fio.' if R.get('fio') else 'nada foi aprovado dentro do limite de testes.')


def _fx_decide(R):
    """(vale, reason). vale: 'geral', 'so esta' or '' (rejected). Uses only the provar step."""
    v = R['prova']
    if not v['principal']:
        return '', 'A edição enxuta não acertou a pergunta na prova.'
    if v['perdeu']:
        return '', 'A edição estraga: ' + '; '.join(R['perguntas'][i]['p'][:80] for i in v['perdeu']) + '.'
    if v['acaso']:
        return '', f'Direções aleatórias também fazem o modelo acertar: {v["acaso"]} de {v["sorteios"]}. O efeito não é desta edição.'
    if v['certas'] >= 2 and v['certas'] * 2 >= v['formas'] and v['certas'] > max(v['acaso_formas'], default=0):
        return 'geral', ''
    return 'so esta', ''


def _fx_provar(R):
    E, T = _fx_edicao(R)
    ps = R['perguntas']
    formas, guarda = _fx_uso(R, 'forma', 'prova'), _fx_uso(R, 'guarda', 'prova') + _fx_uso(R, 'guarda', 'busca')
    d, semente = T[next(iter(E))]['dims'][1], zlib.crc32(json.dumps([ps[0]['p'], R['certa']]).encode())
    todas, de, k = [0, *formas, *guarda], 0, 0
    de = len(todas) + FX_SORTEIOS * (1 + len(formas))

    def pergunta(i, texto):
        nonlocal k
        k += 1
        _mt_passo(FX, texto, k, de)
        return _fx_ve(R, i)
    with _MtPesos(list(E)) as P:
        _fx_poe(P, T, E, 'E', 'corrigir uma resposta: prova')
        for i in todas:
            ps[i]['depois'] = pergunta(i, 'prova: perguntas que a busca não viu')
        v = R['prova'] = {'principal': ps[0]['depois']['ok'] is True, 'perdeu': [i for i in guarda if not ps[i]['depois']['ok']], 'formas': len(formas),
                          'certas': sum(ps[i]['depois']['ok'] is True for i in formas), 'guardas': len(guarda), 'acaso': 0, 'acaso_formas': [], 'sorteios': 0}
        _mt_guarda(FX)
        if v['principal'] and not v['perdeu']:                              # already rejected, no control needed
            for x in range(FX_SORTEIOS):
                _fx_poe(P, T, E, f'a{x}', 'corrigir uma resposta: direção aleatória', vetor=_fx_acaso((semente, x), d))
                v['acaso'] += pergunta(0, f'direção aleatória {x + 1} de {FX_SORTEIOS}')['ok'] is True
                v['acaso_formas'].append(sum(pergunta(i, f'direção aleatória {x + 1} de {FX_SORTEIOS}')['ok'] is True for i in formas))
                v['sorteios'] += 1
                _mt_guarda(FX)
    R['vale'], motivo = _fx_decide(R)
    if not R['vale']:
        raise _FxNao(motivo)
    return (f'Fora da busca, acertou {v["certas"]} de {v["formas"]} outros jeitos de perguntar. ' if v['formas'] else 'Os outros jeitos de perguntar já estavam certos. ') + \
        f'Nenhuma das {v["guardas"]} respostas que ele acertava foi perdida. Direções aleatórias: {v["acaso"]} de {v["sorteios"]}.'


def _fx_entregar(R):
    E, T = _fx_edicao(R)
    base = re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFKD', R['perguntas'][0]['p']).encode('ascii', 'ignore').decode().lower()).strip('-')[:40].strip('-') or 'resposta'
    with _MtPesos(list(E)) as P:
        _mt_passo(FX, 'salvando e conferindo o arquivo')
        R['salva'] = _fx_salva(P, T, E, f'corrige-{base}-{R["id"][4:]}')
    if _fx_ve(R, 0)['texto'] != R['perguntas'][0]['antes']['texto']:
        R['aviso'] = 'Depois de devolver os pesos, a resposta não voltou a ser a do original, embora os bytes confiram.'
    return f'Salva como {R["salva"]["nome"]} ({R["salva"]["tensores"]} {"peça" if R["salva"]["tensores"] == 1 else "peças"}).'


def _fx_roda():
    R = MT_RES[FX]
    tabs.pulse_FORA.update(_mt_evitar())                                    # applies to Pulse and to the perturbations
    try:
        for k in FX_ETAPAS:
            _fx_diz(R, k, 'rodando')
            try:
                _fx_diz(R, k, 'ok', globals()['_fx_' + k](R))
            except _FxNao as e:
                R['motivo'] = str(e)
                _fx_diz(R, k, 'nao', str(e))
                break
            except _MtParado:
                R['parada'] = True
                _fx_diz(R, k, 'parou', 'Parado.')
                break
            except BaseException:
                _fx_diz(R, k, 'erro')
                raise
    finally:
        tabs.pulse_FORA.clear()
        _mt_guarda(FX)
        method_tools_SRV._diario(evento='corrigir uma resposta', id=R['id'], vale=R.get('vale') or '', motivo=R.get('motivo') or '', pecas=R.get('pecas') or [], salva=(R.get('salva') or {}).get('nome'))


# ---------------------------------------------------------------- rotas

def _fx_pedido(q):
    pal = lambda t: [w for w in (x.strip().lower() for x in str(t or '').split(',')) if w][:12]
    p, certa, sim, nao = str(q.get('pergunta') or '').strip(), str(q.get('certa') or '').strip(), pal(q.get('acerto')), pal(q.get('erro'))
    if not p or not certa or not sim:
        pv.fim('Escreva a pergunta, a resposta certa e a palavra que só aparece na resposta certa.')
    if len(p) > 1500 or len(certa) > 1500:
        pv.fim('Texto longo demais: até 1.500 letras em cada campo.')
    if not any(w in certa.lower() for w in sim):
        pv.fim('A resposta certa que você escreveu não tem a palavra do acerto.')
    ps = [{'p': p, 'papel': 'principal', 'certa': sim, 'errada': nao}]
    for papel, campo in (('forma', 'formas'), ('guarda', 'guardas')):
        for l in str(q.get(campo) or '').split('\n'):
            x, _, w = l.partition('|')
            x, w = x.strip()[:1500], pal(w)
            if not x or any(x == y['p'] for y in ps):
                continue
            if papel == 'guarda' and not w:
                pv.fim(f'Falta a palavra da resposta em “{x[:50]}”. Escreva: pergunta | palavra.')
            ps.append({'p': x, 'papel': papel, 'certa': w or sim, 'errada': nao if papel == 'forma' else []})
    n = {k: sum(x['papel'] == k for x in ps) for k in ('forma', 'guarda')}
    if not 2 <= n['forma'] <= 8 or not 2 <= n['guarda'] <= 12:
        pv.fim('Escreva de 2 a 8 outros jeitos de perguntar e de 2 a 12 perguntas que não podem piorar.')
    for x in ps:
        w = next((w for w in x['certa'] if w in x['p'].lower()), None)
        if w:
            pv.fim(f'A palavra “{w}” já está na pergunta “{x["p"][:50]}”: ela não separa o certo do errado.')
    return ps, certa


def fix_answer_r_iniciar(_, q):
    ps, certa = _fx_pedido(q)
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        modelo = os.path.basename(s.modelo)
        if s.est['editados']:
            pv.fim('Há edição ligada no modelo. A correção parte do original: use “Restaurar tudo” no Editor de pesos antes.')
    return pv.iniciar(MT_JOB[FX], _fx_roda, MT_ABA, 'corrigir uma resposta', lambda: _mt_novo(FX, modelo=modelo, certa=certa, perguntas=ps, etapas={}))


def fix_answer_r_estado(_, q):
    r = _mt_estado(FX)
    if tabs.pulse_JOB['rodando'] and r['job']['rodando']:                   # o Pulso conta o andamento dele
        r['job'].update(passo=tabs.pulse_JOB['passo'], pct=tabs.pulse_JOB['pct'])
    return r


def fix_answer_r_parar(_, q):
    _mt_parar(FX)
    tabs.PARAR.set()
    return {'ok': True}


def fix_answer_rotas():
    return {'fix_answer_estado': fix_answer_r_estado, 'fix_answer_iniciar': fix_answer_r_iniciar, 'fix_answer_parar': fix_answer_r_parar, 'fix_answer_abrir': lambda _, q: _mt_abrir(FX, q)}


def fix_answer_ligar(srv):
    srv.SEM_TRAVA.update(fix_answer_rotas())
    srv.SO_DONO.add('fix_answer_iniciar')


# ===== damage_map (26/12) =====
"""Damage map: damages the loaded model on purpose, one tensor at a time and always put back, to see which tensor breaks which question and whether the
user's battery would notice. The program damage_map/eval_mutation.py does the damaging, asking and putting back, in its own process, through the panel's
routes (reservation, load, restore). This section only starts it, stops it and reads what it writes: nothing here touches the model.
Each run lives in damage_map/runs/ID: pedido.json, battery.json and reference.json (copies), worker.sh, worker.log, worker.pid, report.partial.json (each
defect measured, while it runs or if it stopped), report.journal (what still has to be put back) and report.json (finished)."""
damage_map_SRV = None
DM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'damage_map')
DM_UNIDADE = 'live-weights-damage-map'
DM_FAMILIAS = ('zero', 'noise', 'precision')
DM_NIVEIS = ('noise=0.3,1,3', 'precision=4,3,2')                                 # those of the Dec 26 run
DM_TIPOS = ('ssm_out.weight', 'attn_output.weight', 'attn_q.weight', 'hc_attn_up.weight')
DM_PECAS = tuple(f'blk.{c}.ffn_{f}_exps.weight' for f in ('down', 'gate') for c in (6, 20, 34))
DM_EVITAR = ()                # tensors left out of every run on this machine
DM_GRAVA = ('F32', 'F16', 'Q8_0')                                                # types in which the program can add noise and round
DM_SEG, DM_IGUAIS = 5 / 32, 4                                                    # seconds per question measured on Dec 26; the program's runs without a defect
DM_ESPERA = 240                                                                  # how long Stop waits: for the current load to finish (the program only hears the signal after it) and for the weights to be put back
DM_TRAVA = threading.Lock()                                                      # one start at a time
_DM_LIDOS = {}


def _dm_runs(*p):
    return os.path.join(DM_PASTA, 'runs', *p)


def _dm_json(arq):
    """The file already read (None if missing or half-written); reads it again only when it changes."""
    try:
        st = os.stat(arq)
        marca = (st.st_mtime_ns, st.st_size)
        if _DM_LIDOS.get(arq, (None,))[0] != marca:
            with open(arq, encoding='utf-8') as f:
                _DM_LIDOS[arq] = (marca, json.load(f))
        return _DM_LIDOS[arq][1]
    except (OSError, ValueError):
        return None


def _dm_grava(arq, dado):
    with open(arq + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dado, f, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)


# ---------------------------------------------------------------- baterias

def _dm_bateria_le(texto):
    """The items of a battery, with the program's rules: a JSON list or one object per line; every item with "prompt"; right answer in "expect"."""
    texto = str(texto or '').strip()
    try:
        itens = json.loads(texto) if texto.startswith('[') else [json.loads(x) for x in texto.splitlines() if x.strip()]
    except ValueError:
        pv.fim('Isto não é JSON. Use uma lista [{"prompt": "...", "expect": "..."}] ou um objeto por linha.')
    if not itens:
        pv.fim('A bateria está vazia.')
    for i, x in enumerate(itens):
        if not isinstance(x, dict) or not isinstance(x.get('prompt'), str) or not x['prompt'].strip():
            pv.fim(f'O item {i + 1} não tem "prompt".')
        certas = x['expect'] if isinstance(x.get('expect'), list) else [x.get('expect', 'x')]
        if not certas or any(isinstance(c, bool) or not isinstance(c, (str, int, float)) or not str(c).strip() for c in certas):      # an empty one would be in any answer
            pv.fim(f'O item {i + 1} tem um "expect" que não serve: escreva o texto que a resposta certa contém.')
    if not any('expect' in x for x in itens):
        pv.fim('Nenhum item tem "expect": sem a resposta certa não dá para dizer o que quebrou.')
    return itens


def _dm_baterias():
    sai = []
    for arq in sorted(glob.glob(os.path.join(glob.escape(DM_PASTA), 'batteries', '*.json'))):
        itens = _dm_json(arq)
        if isinstance(itens, list):
            sai.append({'nome': os.path.basename(arq)[:-5], 'perguntas': sum('expect' in x for x in itens), 'grupos': list(dict.fromkeys(x['group'] for x in itens if x.get('group')))})
    return sai


def _dm_bateria(nome):
    nome = str(nome or '')
    if nome not in {b['nome'] for b in _dm_baterias()}:
        pv.fim(f'A bateria “{nome}” não está guardada.')
    with open(os.path.join(DM_PASTA, 'batteries', nome + '.json'), encoding='utf-8') as f:
        return _dm_bateria_le(f.read())


def damage_map_r_bateria(_, q):
    nome = re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFKD', str(q.get('nome') or '')).encode('ascii', 'ignore').decode().lower()).strip('-')[:40]
    if not nome:
        pv.fim('Dê um nome à bateria.')
    if len(str(q.get('texto') or '')) > 1 << 20:
        pv.fim('A bateria passa de 1 MB.')
    itens, arq = _dm_bateria_le(q.get('texto')), os.path.join(DM_PASTA, 'batteries', nome + '.json')
    if os.path.exists(arq):
        pv.fim(f'Já existe uma bateria chamada “{nome}”. Use outro nome.')
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    _dm_grava(arq, itens)
    return {'ok': True, 'nome': nome, 'perguntas': sum('expect' in x for x in itens)}


# ---------------------------------------------------------------- rodadas guardadas

def _dm_vivo(pasta):
    """pid of this run's program, or None. The number is only valid with its command line: it may have been reused."""
    try:
        with open(os.path.join(pasta, 'worker.pid')) as f:
            pid = int(f.read())
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return pid if os.fsencode(pasta) in f.read() else None
    except (OSError, ValueError):
        return None


def _dm_situacao(pasta):
    if _dm_vivo(pasta):
        return 'rodando'
    if os.path.exists(os.path.join(pasta, 'report.json')):
        return 'pronta'
    return 'parada' if os.path.exists(os.path.join(pasta, 'report.partial.json')) else 'falhou'


def _dm_rodadas():
    """From newest to oldest."""
    sai = []
    for arq in glob.glob(os.path.join(glob.escape(_dm_runs()), '*', 'pedido.json')):
        p = _dm_json(arq)
        if p:
            i = os.path.basename(os.path.dirname(arq))
            sai.append({'id': i, 'inicio': p['inicio'], 'modelo': p['modelo'], 'situacao': _dm_situacao(_dm_runs(i))})
    return sorted(sai, key=lambda r: -r['inicio'])


def _dm_mapa(mutantes, referencia):
    """The cause map: layers x tensor types. Missing cell = not tested; 0 = tested and nothing broke; N = the worst defect there turned N reference
    questions from right to wrong. A defect that changed no bytes tests nothing."""
    feitos = [m for m in mutantes if m.get('class') and m['class'] != 'vanished']
    defeitos, celulas = [], {}
    for m in feitos:
        quebrou = [i for i, v in enumerate(m['reference_moves']) if v == 1]
        c = -1 if m['layer'] is None else m['layer']
        defeitos.append({'tensor': m['tensor'], 'tipo': m['kind'], 'camada': c, 'familia': m['family'], 'nivel': m['level'], 'quebrou': quebrou, 'saldo': m['reference_drop'],
                         'conta': m['class'] in ('caught', 'missed'), 'avisou': bool(m['alarm']), 'na_bateria': m['battery_drop'], 'grave': m.get('severity') == 'catastrophic'})
        linha = celulas.setdefault(m['kind'], {})
        linha[c] = max(linha.get(c, 0), len(quebrou))
    defeitos.sort(key=lambda d: (-len(d['quebrou']), d['camada'], d['tensor']))
    cs = {d['camada'] for d in defeitos}
    return {'camadas': ([-1] if -1 in cs else []) + list(range(max(cs, default=-1) + 1)), 'celulas': celulas, 'defeitos': defeitos,
            'perguntas': [{'texto': x['prompt'], 'grupo': str(x.get('group') or '')} for x in referencia], 'sem_mudar': len(mutantes) - len(feitos)}


def _dm_veredito(rep):
    """The battery part, with the numbers and rules of the program's report. The chance figures are the ones from control_summary."""
    c, s = rep['calibration'], [x['score'] for x in rep['controls'] if x['score'] is not None]
    f = [x for x in rep['controls'] if x['fair_score'] is not None]
    media = lambda v: sum(v) / len(v)
    return {'palavra': {'sensitive': 'sensivel', 'partial': 'parcial', 'blind': 'cega'}.get(rep['verdict'], 'sem'), 'placar': rep['score'], 'limites': rep['thresholds'],
            'gravidade': rep['severity'], 'metades': rep['halves'], 'classes': rep['classes'], 'defeitos': len(rep['mutants']), 'limpo': rep['clean'],
            'iguais': len(c['noops']), 'alarme_falso': c['false_alarm_rate_used'], 'queda_alarme': [c['alarm_drop_asked'], c['alarm_drop_used'], c['false_alarm_rate_asked']], 'queda_estrago': [c['min_drop_asked'], c['min_drop_used']],
            'acaso': {'n': len(s), 'media': media(s), 'menor': min(s), 'maior': max(s)} if s else None,
            'justo': {'acaso': media([x['fair_score'] for x in f]), 'sua': media([x['fair_user'] for x in f])} if f else None,
            'cegos': [{'grupo': g['group'], 'quebras': g['broken_when_missed'], 'na_bateria': g['battery_items']} for g in rep['groups'] if g['broken_when_missed']],
            'fora': {'defeitos': len(rep.get('left_out') or []), 'tensores': {n: sum(m['tensor'] == n for m in rep['left_out']) for n in sorted({m['tensor'] for m in rep.get('left_out') or []})}},
            'repetidas': rep['shared_prompts'], 'sem_resposta': rep['items_without_expect'], 'alarme_sem_estrago': rep['alarms_without_shown_harm'],
            'nao_cabe': [[x['family'], x['type'], x['combinations']] for x in rep['not_applicable']]}


def _dm_andamento(pasta, pedido):
    """How many defects have been measured and what the program is doing now, from its log and its saved file."""
    arq, linhas, idade = os.path.join(pasta, 'worker.log'), [], 0
    try:
        with open(arq, encoding='utf-8', errors='replace') as f:
            linhas = f.read().split('\n== ')[-1].splitlines()                    # only the last start
        idade = time.time() - os.path.getmtime(arq)
    except OSError:
        pass
    acha = lambda r: next((int(m[1]) for x in reversed(linhas) if (m := re.match(r, x))), None)
    salvo = _dm_json(os.path.join(pasta, 'report.partial.json'))
    planejados, fora = acha(r'(\d+) mutants, up to '), acha(r'(\d+) planned mutants left out') or 0
    uteis = [x.strip() for x in linhas if x.strip()]
    descansa = pedido.get('descanso', 0) - idade if uteis and uteis[-1].startswith('Resting ') else 0
    erro = next((x for x in reversed(uteis) if re.match(r'[\w.]*(Error|Exception)\b', x)), '')
    return {'feitos': len(salvo['mutants']) if salvo else 0, 'total': planejados - fora if planejados else None,
            'fase': 'comecando' if planejados is None else 'original' if not salvo else 'descansando' if descansa > 0 else 'medindo',
            'falta_descanso': max(0, round(descansa)), 'segundos': round(time.time() - pedido['inicio_parte']) if pedido.get('inicio_parte') else None, 'erro': erro}


def _dm_rodada(i):
    pasta = _dm_runs(i)
    pedido, rep, sit = _dm_json(os.path.join(pasta, 'pedido.json')), _dm_json(os.path.join(pasta, 'report.json')), _dm_situacao(pasta)
    salvo = None if rep else _dm_json(os.path.join(pasta, 'report.partial.json'))
    ref = rep['reference'] if rep else [x for x in _dm_json(os.path.join(pasta, 'reference.json')) or [] if 'expect' in x]      # the program's own figure uses only the ones that have an answer
    return {'id': i, 'situacao': sit, 'pedido': pedido, 'mapa': _dm_mapa((rep or salvo or {'mutants': []})['mutants'], ref), 'veredito': _dm_veredito(rep) if rep else None,
            'andamento': None if rep else _dm_andamento(pasta, pedido), 'relatorio': os.path.exists(os.path.join(pasta, 'report.html'))}


# ---------------------------------------------------------------- what the panel offers

def _dm_oferece(s, n):
    """The same tensors the program accepts: with an address, used by the engine, router excluded."""
    efeito = getattr(damage_map_SRV, 'EFEITO', {}).get(re.sub(r'^blk\.\d+\.', '', n)) if s.motor == 'gufo' else None
    return n in s.ende and efeito is not False and 'ffn_gate_inp.' not in n


def _dm_tipos(s):
    sai = {}
    for n, t in list(s.tensores.items()):
        m = re.match(r'blk\.(\d+)\.(.+)', n)
        if m and _dm_oferece(s, n):
            x = sai.setdefault(m[2], {'tipo': m[2], 'camadas': 0, 'mb': 0, 'so_zero': True})
            x['camadas'] += 1
            x['mb'] = max(x['mb'], round(t['bytes'] / 2**20, 1))
            x['so_zero'] = x['so_zero'] and t['tipo'] not in DM_GRAVA
    return sorted(sai.values(), key=lambda x: (x['tipo'] not in DM_TIPOS, x['tipo']))


def _dm_editados(s):
    """(all edited tensors, the ones this program placed)."""
    ed = dict(s.est['editados']) if s else {}
    return list(ed), [n for n, notas in ed.items() if any('lwkit_' in str(x) for x in (notas if isinstance(notas, list) else [notas]))]


def damage_map_r_estado(_, q):
    """Reads only files and what the panel already has in memory: it does not wait for the lock or touch the model, so the page stays live while a tensor loads."""
    s, rodadas = damage_map_SRV.SES.get('s'), _dm_rodadas()
    viva = next((r['id'] for r in rodadas if r['situacao'] == 'rodando'), None)
    alvo = viva or (q.get('id') if q.get('id') in {r['id'] for r in rodadas} else rodadas[0]['id'] if rodadas else None)
    editados, nossas = _dm_editados(s)
    evitar = list(dict.fromkeys([*DM_EVITAR, *_mt_evitar()]))
    return {'modelo': os.path.basename(s.modelo) if s else '', 'tipos': _dm_tipos(s) if s else [], 'baterias': _dm_baterias(), 'rodadas': rodadas, 'viva': viva,
            'ocupado': '' if viva else pv.ocupado(), 'editados': 0 if viva else len(editados), 'sobrou': [] if viva else nossas, 'rodada': _dm_rodada(alvo) if alvo else None,
            'padrao': {'tipos': DM_TIPOS, 'pecas': DM_PECAS, 'familias': DM_FAMILIAS, 'defeitos': 96, 'trabalho': 90, 'descanso': 45, 'evitar': evitar, 'seg': DM_SEG, 'iguais': DM_IGUAIS}}


# ---------------------------------------------------------------- start and stop

def _dm_padroes(texto, campo):
    ps = list(dict.fromkeys(str(texto or '').split()))
    for p in ps:
        if not re.fullmatch(r'[A-Za-z0-9*?][\w.*?\[\]-]*', p):
            pv.fim(f'“{p[:60]}” não é um nome de tensor válido em “{campo}”. Escreva por exemplo blk.6.attn_q.weight ou blk.*.attn_q.weight.')
    return ps


def _dm_numero(q, k, menor, maior, nome):
    try:
        v = int(q.get(k))
    except (TypeError, ValueError):
        v = None
    if v is None or not menor <= v <= maior:
        pv.fim(f'{nome}: escreva um número de {menor} a {maior}.')
    return v


def _dm_pedido(s, q):
    """The checked request. Everything that can be refused is refused here, before the folder is created."""
    familias = [f for f in DM_FAMILIAS if f in (q.get('familias') or [])]
    if not familias:
        pv.fim('Escolha ao menos um jeito de estragar.')
    ofertas = [n for n in s.ende if _dm_oferece(s, n)]
    tipos = {re.sub(r'^blk\.\d+\.', '', n) for n in ofertas}
    alvos = [f'blk.*.{t}' for t in q.get('tipos') or [] if t in tipos]
    alvos += [p for p in _dm_padroes(q.get('pecas'), 'outros tensores') if p not in alvos]
    evitar = _dm_padroes(q.get('evitar'), 'não tocar')
    casa = lambda n, ps: any(fnmatch.fnmatch(n, p) for p in ps)
    pegos = [n for n in ofertas if casa(n, alvos)]
    if not pegos:
        pv.fim('Nenhum tensor do modelo carregado foi escolhido.')
    pegos = [n for n in pegos if not casa(n, evitar)]
    if not pegos:
        pv.fim('Todos os tensores escolhidos estão em “não tocar”.')
    if 'zero' not in familias and not any(s.tensores[n]['tipo'] in DM_GRAVA for n in pegos):
        pv.fim('Nos tensores escolhidos só dá para zerar: o tipo deles não aceita ruído nem arredondamento.')
    return {'bateria': str(q.get('bateria')), 'referencia': str(q.get('referencia')), 'familias': familias, 'niveis': [n for n in DM_NIVEIS if n.split('=')[0] in familias], 'alvos': alvos,
            'evitar': evitar, 'defeitos': _dm_numero(q, 'defeitos', 1, 2000, 'Quantos defeitos'), **_dm_ritmo(q)}


def _dm_ritmo(q):
    return {'trabalho': _dm_numero(q, 'trabalho', 5, 3600, 'Segundos de trabalho'), 'descanso': _dm_numero(q, 'descanso', 1, 3600, 'Segundos de descanso')}


def _dm_comando(pasta, p):
    """The worker.sh script. If a dead run left weights to put back, it puts them back first; Stop in the middle of that waits for it to finish."""
    a = lambda n: os.path.join(pasta, n)
    prog = [sys.executable, '-B', '-u', os.path.join(DM_PASTA, 'eval_mutation.py')]
    devolve = [*prog, 'restore', '--engine', 'panel:recover', '--journal', a('report.journal')]
    roda = [*prog, 'run', '--engine', 'panel', '--battery', a('battery.json'), '--reference', a('reference.json'), '--families', ','.join(p['familias']),
            *(['--levels', *p['niveis']] if p['niveis'] else []), '--targets', *p['alvos'], *(['--skip', *p['evitar']] if p['evitar'] else []),
            '--max-mutants', str(p['defeitos']), '--pace', f'{p["trabalho"]},{p["descanso"]}', '--out', a('report.json'), '--html', a('report.html')]
    j = shlex.join
    return '\n'.join([f'echo $$ > {j([a("worker.pid")])}', f'exec >> {j([a("worker.log")])} 2>&1', 'echo', 'echo "== $(date)"', 'S=', 'trap S=1 TERM',
                      f'if [ -f {j([a("report.journal")])} ]; then {j(devolve)} || exit 1; fi', '[ -z "$S" ] || exit 143', 'trap - TERM', f'exec {j(roda)}', ''])


def _dm_lanca(pasta, p):
    """In its own systemd service: restarting the panel does not kill the program in the middle of a defect."""
    arq = os.path.join(pasta, 'worker.sh')
    with open(arq, 'w', encoding='utf-8', newline='\n') as f:
        f.write(_dm_comando(pasta, p))
    r = subprocess.run(['systemd-run', f'--unit={DM_UNIDADE}', '--collect', '-q', '-p', f'WorkingDirectory={DM_PASTA}',
                        f'--setenv=LIVE_WEIGHTS_DIR={os.path.dirname(DM_PASTA)}', '--setenv=PYTHONUTF8=1', '/bin/sh', arq],
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        pv.fim('O programa não começou: ' + r.stderr.strip()[-200:])


def _dm_salvo_melhor(pasta):
    """Machine crash in the middle of a write: if the .tmp is complete and has more defects than the saved file, the .tmp is used."""
    arq = os.path.join(pasta, 'report.partial.json')
    novo, velho = _dm_json(arq + '.tmp'), _dm_json(arq)
    if novo and len(novo['mutants']) > len((velho or {'mutants': []})['mutants']):
        os.replace(arq + '.tmp', arq)


def damage_map_r_iniciar(_, q):
    """Starts a run, or continues the one that stopped (continuar = id): same request; only "do not touch" and the pace can change."""
    srv, i = damage_map_SRV, str(q.get('continuar') or '')
    if not DM_TRAVA.acquire(blocking=False):
        pv.fim('Outra rodada está começando agora.')
    try:
        if any(r['situacao'] == 'rodando' for r in _dm_rodadas()):
            pv.fim('Já há uma rodada em andamento.')
        if pv.ocupado():
            pv.fim(pv.ocupado())
        with srv.TRAVA:
            s = srv.sessao()
            modelo = os.path.basename(s.modelo)
            if s.est['editados']:
                pv.fim('Há edição ligada no modelo. O mapa parte do original: use “Restaurar tudo” no Editor de pesos antes.')
            if not i:
                pedido = _dm_pedido(s, q)
        if i:
            pasta = _dm_runs(i)
            if i not in {r['id'] for r in _dm_rodadas() if r['situacao'] in ('parada', 'falhou')}:
                pv.fim('Essa rodada não está parada: não há o que continuar.')
            pedido = dict(_dm_json(os.path.join(pasta, 'pedido.json')))
            if pedido['modelo'] != modelo:
                pv.fim(f'Essa rodada é do modelo {pedido["modelo"]}, e o carregado é {modelo}.')
            pedido.update(evitar=_dm_padroes(q.get('evitar'), 'não tocar'), parada=False, **_dm_ritmo(q))
            _dm_salvo_melhor(pasta)
        else:
            bat, ref = _dm_bateria(q.get('bateria')), _dm_bateria(q.get('referencia'))
            i = base = time.strftime('%Y-%m-%d-%H%M%S-') + (re.sub(r'[^a-z0-9]+', '-', re.sub(r'\.gguf$', '', modelo.lower())).strip('-')[:40].strip('-') or 'modelo')
            pasta = _dm_runs(base)
            os.makedirs(pasta)
            _dm_grava(os.path.join(pasta, 'battery.json'), bat)
            _dm_grava(os.path.join(pasta, 'reference.json'), ref)
            pedido.update(modelo=modelo, inicio=time.time())
        pedido['inicio_parte'] = time.time()
        _dm_grava(os.path.join(pasta, 'pedido.json'), pedido)
        with contextlib.suppress(OSError):
            os.remove(os.path.join(pasta, 'worker.pid'))
        try:
            _dm_lanca(pasta, pedido)
        except BaseException:
            if not q.get('continuar'):                                           # it did not start: the folder would only clutter the list
                shutil.rmtree(pasta, ignore_errors=True)
            raise
        for _ in range(50):                                                      # ate o programa dizer o pid dele
            if _dm_vivo(pasta) or os.path.exists(os.path.join(pasta, 'report.json')):      # a short run may already be over
                break
            time.sleep(.1)
        else:
            pv.fim('O programa não ficou de pé: ' + (_dm_andamento(pasta, pedido)['erro'] or 'veja worker.log na pasta da rodada.'))
        srv._diario(evento='mapa de estrago: comecou', id=i, continuar=bool(q.get('continuar')), alvos=pedido['alvos'], evitar=pedido['evitar'], defeitos=pedido['defeitos'])
        return {'ok': True, 'id': i}
    finally:
        DM_TRAVA.release()


def damage_map_r_parar(_, q):
    """Asks the program to exit (it puts the weights back first), waits, and says what the panel shows at the end.
    If a tensor is being written, the program only responds when that write ends: the wait covers this."""
    srv, i = damage_map_SRV, next((r['id'] for r in _dm_rodadas() if r['situacao'] == 'rodando'), None)
    if not i:
        pv.fim('Nada em andamento.')
    pasta = _dm_runs(i)
    _dm_grava(os.path.join(pasta, 'pedido.json'), dict(_dm_json(os.path.join(pasta, 'pedido.json')), parada=True))
    pid = _dm_vivo(pasta)
    if pid:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    t0 = time.time()
    while _dm_vivo(pasta):
        if time.time() - t0 > DM_ESPERA:
            return {'ok': True, 'terminou': False, 'sobrou': [], 'aviso': 'O programa ainda está devolvendo os pesos. Espere antes de mexer no modelo.'}
        time.sleep(.2)
    with srv.TRAVA:
        editados, _nossas = _dm_editados(srv.sessao())
    srv._diario(evento='mapa de estrago: parou', id=i, sobrou=editados)
    return {'ok': not editados, 'terminou': True, 'sobrou': editados, 'aviso': f'O programa saiu sem devolver tudo. Ainda editado no modelo: {", ".join(editados[:4])}. Use “Restaurar tudo”.' if editados else ''}


def damage_map_rotas():
    return {'damage_map_estado': damage_map_r_estado, 'damage_map_iniciar': damage_map_r_iniciar, 'damage_map_parar': damage_map_r_parar, 'damage_map_bateria': damage_map_r_bateria}


def damage_map_ligar(srv):
    global damage_map_SRV
    damage_map_SRV = srv
    srv.SEM_TRAVA.update(damage_map_rotas())
    srv.SO_DONO.update({'damage_map_iniciar', 'damage_map_parar', 'damage_map_bateria'})


# ===== diff_repair (26/12) =====
"""Compare and repair: two files of the same model, where they differ, and the copy from the other file into the loaded model, tensor by tensor.
The comparison is done by diff_repair/gguf_diff.py, in its own process: it only reads the disk and does not take the weights reservation. The copy writes through the same
path as the other tabs (reservation, ownership, mark, Memoria.gravar), with the raw bytes of the other file: nothing is requantized. What has been copied lives
in s.est['diff_repair'], next to 'editados' and 'posse', and disappears with them when the model reloads.
Each comparison lives in diff_repair/runs/ID: pedido.json (the two files, with size and date), worker.sh, worker.log, worker.pid, report.json,
plan.json, medidas.json (the questions asked) and edicoes.json (what was saved as an edit).
The damage scan without the original (diff_repair/repair_equation.py --scan) looks at a single file and uses the same process and the same slot. Its request
is called procura.json, not pedido.json: it never passes for a comparison, not even in an old version of this tab."""
diff_repair_SRV = None
DR_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diff_repair')
DR_UNIDADE = 'live-weights-compare-repair'
DR_ABA = 'Reparo'                                                                # the name used in the ownership and in the reservation
DR_LADOS = ('original', 'modificado')
DR_TAM = 24                                                                      # tokens per answer: the same as the Damage map tab uses with these batteries
DR_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'tipo': '', 'aviso': '', 'pulados': []}
DR_PARA = threading.Event()
DR_TRAVA = threading.Lock()                                                      # one start at a time
DR_FORMAS = {'few rows': 'linhas', 'few columns': 'colunas', 'low rank': 'direcao', 'spread over the tensor': 'espalhada'}
_DR_MAPAS, _DR_TABELAS = {}, {}


def _dr_runs(*p):
    return os.path.join(DR_PASTA, 'runs', *p)


# ---------------------------------------------------------------- the two files

def _dr_partes(arq):
    """All the files of the model: one split into -00001-of-0000N counts as a single one."""
    m = re.match(r'(.*)-00001-of-(\d{5})\.gguf$', arq)
    return [f'{m[1]}-{k + 1:05d}-of-{m[2]}.gguf' for k in range(int(m[2]))] if m else [arq]


def _dr_marcas(arq):
    """[[real path, size, date]] of each part: if anything here changes, the comparison is no longer valid."""
    return [[os.path.realpath(p), st.st_size, st.st_mtime_ns] for p in _dr_partes(arq) for st in [os.stat(p)]]


def _dr_velha(pedido):
    try:
        return any([p, st.st_size, st.st_mtime_ns] != [p, tam, data] for l in DR_LADOS if l in pedido for p, tam, data in pedido[l]['marcas'] for st in [os.stat(p)])
    except OSError:
        return True


def _dr_ids(arqs):
    """Which file it is on disk, whatever the path: the engine may see it from inside a container."""
    return {(st.st_dev, st.st_ino) for a in arqs for st in [os.stat(a)]}


def _dr_mesma(s):
    """Is the engine still the same process as in this session?"""
    return pv.nascimento(s.pid) == s.inicio


def _dr_ligado(s):
    """When the engine started. Two seconds of slack: the machine's boot clock only has whole seconds."""
    return tabs._dep_desde(s.pid)[1] + 2


def _dr_trocado(s):
    """Was any file of the loaded model replaced or modified after the engine started? Then what is in memory may not be what is on disk.
    The ctime counts too: an mv over the file brings the old date of the new file."""
    try:
        return bool(s) and any(max(st.st_mtime, st.st_ctime) > _dr_ligado(s) for a in {t['arq'] for t in list(s.tensores.values())} for st in [os.stat(a)])
    except (OSError, ValueError, IndexError):
        return False                                                             # without the file or the process, _dr_do_motor already says that neither side is the loaded one


def _dr_do_motor(s):
    """The files each tensor of the loaded model came from (empty if that cannot be known or if they changed after the model load: then neither side is the loaded one)."""
    try:
        return _dr_ids({t['arq'] for t in list(s.tensores.values())}) if s and not _dr_trocado(s) else set()
    except OSError:
        return set()


def _dr_sessao():
    """The session of this model load, for the page: like the other state routes, but without waiting for the lock. None = no engine running."""
    srv = diff_repair_SRV
    if srv.TRAVA.acquire(blocking=False):
        try:
            return srv.sessao()
        except (OSError, SystemExit, ValueError, IndexError):                    # no engine, or it exited while the panel was reading it
            return None
        finally:
            srv.TRAVA.release()
    s = srv.SES.get('s')
    return s if s and _dr_mesma(s) else None


def _dr_e_ele(motor, arqs):
    try:
        return bool(motor) and motor <= _dr_ids(arqs)
    except OSError:
        return False


def _dr_lado(motor, pedido):
    return next((l for l in DR_LADOS if _dr_e_ele(motor, [m[0] for m in pedido[l]['marcas']])), None)


def _dr_modelos(s, motor):
    ms = [dict(m) for m in _modelos()]
    if s and all(m['id'] != s.modelo for m in ms) and os.path.exists(s.modelo) and not any(_dr_e_ele(motor, _dr_partes(m['id'])) for m in ms):
        n = os.path.basename(s.modelo)
        ms.append({'id': s.modelo, 'nome': re.sub(r'-\d{5}-of-\d{5}|\.gguf', '', n), 'tam': sum(os.path.getsize(p) for p in _dr_partes(s.modelo) if os.path.exists(p))})
    nomes = [m['nome'] for m in ms]
    return [{'id': m['id'], 'tam': m['tam'], 'nome': m['nome'] if nomes.count(m['nome']) == 1 else f'{os.path.basename(os.path.dirname(m["id"]))}/{m["nome"]}',
             'carregado': _dr_e_ele(motor, _dr_partes(m['id']))} for m in ms]


def _dr_tabela(marcas):
    """{tensor: where it is on disk}, from all parts, read the way the panel reads the loaded model."""
    k = json.dumps(marcas)
    if k not in _DR_TABELAS:
        while len(_DR_TABELAS) > 2:
            _DR_TABELAS.pop(next(iter(_DR_TABELAS)))
        _DR_TABELAS[k] = {n: t for p, _, _ in marcas for n, t in pv.ler_gguf(p).items()}
    return _DR_TABELAS[k]


# ---------------------------------------------------------------- what the comparison found

def _dr_linha(t):
    """A tensor that differs, with what the page shows. nivel: p < 1%, m up to 10%, g above, n not measured, x the bytes cannot be swapped."""
    m, c = t.get('change') or {}, re.match(r'blk\.(\d+)\.(.+)', t['name'])
    x = {'nome': t['name'], 'tipo': c[2] if c else t['name'], 'camada': int(c[1]) if c else -1, 'tipos': [t.get('base_type') or t['type'], t.get('variant_type') or t['type']], 'bytes': t['bytes'],
         'estado': t['status'], 'tam': None, 'numeros': None, 'linhas': None, 'forma': '', 'parte': None}
    if t['status'] != 'changed':
        return dict(x, nivel='x')
    if not m.get('measured'):
        return dict(x, nivel='n')
    r, forma = m['relative'], DR_FORMAS.get(m['hint'], '')
    x.update(tam=r, numeros=m['elements_changed'], nivel='g' if r is None or r > .1 else 'm' if r >= .01 else 'p',
             forma=forma or ('nada' if not m['delta_norm'] else 'grande' if 'rows' in m else 'semtabela'))
    if 'rows' in m:
        x.update(linhas=[m['rows_changed'], m['rows']], parte={'direcao': m['first_share'], 'linhas': m['top_rows'], 'colunas': m['top_cols']}.get(forma))
    return x


def _dr_frases(rep, linhas):
    """(the sentence, the ones below it). The form that accounts for more than half of the difference, summed by size, is the one stated."""
    mil, total, n = lambda x: f'{x:,}'.replace(',', '.'), len(rep['tensors']), len(linhas)
    if not n:
        return 'Os dois arquivos têm os mesmos pesos.', []
    cs, baixo, soma = len({l['camada'] for l in linhas} - {-1}), [], {}
    frase = f'{mil(n)} de {mil(total)} tensores {"difere" if n == 1 else "diferem"}, ' + (f'em {cs} {"camada" if cs == 1 else "camadas"}.' if cs else 'fora das camadas.')
    for t in rep['tensors']:
        m = t.get('change') or {}
        if t['status'] == 'changed' and m.get('measured'):
            f = DR_FORMAS.get(m['hint'], '')
            soma[f] = soma.get(f, 0) + m['delta_norm'] ** 2
    maior = max(soma, key=soma.get, default='')
    if maior and soma[maior] * 2 > sum(soma.values()):
        baixo.append('A maior parte da diferença ' + {'direcao': 'tem a forma de uma direção só.', 'linhas': 'está em poucas linhas.', 'colunas': 'está em poucas colunas.', 'espalhada': 'está espalhada pelos tensores.'}[maior])
    fora = [l for l in linhas if l['nivel'] == 'x']
    if fora:
        so_um = any(l['estado'].startswith('only') for l in fora)
        baixo.append((f'{mil(len(fora))} tensores diferem e não podem ser copiados' if len(fora) > 1 else '1 tensor difere e não pode ser copiado') +
                     (' (tipo ou tamanho diferente, ou só existe em um dos arquivos).' if so_um else ' (tipo ou tamanho diferente nos dois arquivos).'))
    return frase, baixo


def _dr_fora_dos_pesos(rep):
    """What differs and is not a tensor, in one sentence ('' = nothing)."""
    quais = {'chat template': lambda k: 'chat_template' in k, 'tokenizer': lambda k: k.startswith('tokenizer.'),
             'descrição do arquivo': lambda k: k.startswith(('general.', 'quantize.')) and k != 'general.architecture', 'configuração do modelo': lambda k: True}
    tem = {next(n for n, f in quais.items() if f(m['key'])) for m in rep.get('metadata') or []}
    return f'Os arquivos também diferem fora dos pesos: {", ".join(n for n in quais if n in tem)}. Isso não se repara copiando tensores.' if tem else ''


def _dr_mapa(pasta):
    rep = _dm_json(os.path.join(pasta, 'report.json'))
    if rep is None:
        return None
    if _DR_MAPAS.get(pasta, (None,))[0] is not rep:
        ls = [_dr_linha(t) for t in rep['tensors'] if t['status'] != 'same']
        ls.sort(key=lambda l: (l['nivel'] == 'x', -(l['tam'] if l['tam'] is not None else 9e9 if l['nivel'] == 'g' else 0), l['camada'], l['nome']))
        difere, existe = {l['tipo'] for l in ls if l['camada'] >= 0}, {}         # which layers have a tensor of each type: without this, what does not exist would look equal
        for t in rep['tensors']:
            m = re.match(r'blk\.(\d+)\.(.+)', t['name'])
            if m and m[2] in difere:
                existe.setdefault(m[2], []).append(int(m[1]))
        cs = [int(m[1]) for t in rep['tensors'] if (m := re.match(r'blk\.(\d+)\.', t['name']))]
        frase, baixo = _dr_frases(rep, ls)
        _DR_MAPAS[pasta] = (rep, {'frase': frase, 'baixo': baixo + [x for x in [_dr_fora_dos_pesos(rep)] if x], 'camadas': max(cs, default=-1) + 1, 'existe': existe, 'linhas': ls})
    return _DR_MAPAS[pasta][1]


# ---------------------------------------------------------------- what the scan without the original found

def _dr_porque_fora(t):
    """Why the scan did not examine this tensor."""
    w, n = t['why'], len(t['dims'])
    if w.startswith('not a 2-D'):
        return f'{n} dimensões (especialistas)' if n > 2 else 'lista de números, sem linhas e colunas'
    if w.startswith('type '):
        return f'o tipo {t["type"]} não pode ser lido aqui'
    m = re.match(r'only (\d+) layers of type (\S+) in this family; (\d+)', w)
    if m:
        return f'só {m[1]} {"camada" if m[1] == "1" else "camadas"} com o tipo {m[2]} na família, e são precisas {m[3]}'
    m = re.match(r'only (\d+) usable layers; (\d+)', w)
    return f'a família tem só {m[1]} camadas que dá para comparar, e são precisas {m[2]}' if m else 'o tamanho é diferente do resto da família' if w.startswith('its shape') else \
        'fora das camadas: não há irmãos para comparar' if w.startswith('outside') else 'a conta não fechou'


def _dr_achados(pasta):
    rep = _dm_json(os.path.join(pasta, 'report.json'))
    if rep is None:
        return None
    if _DR_MAPAS.get(pasta, (None,))[0] is not rep:
        mil, n, de, fora, linhas = lambda x: f'{x:,}'.replace(',', '.'), rep['flagged'], rep['examined'], {}, {}
        for f in rep['families']:
            linhas[f['family'], f['type']] = [{'nome': x['name'], 'camada': x['layer'], 'nota': x['score'], 'sinal': x['feature'], 'suspeito': x['flagged'], 'nao': ''} for x in f['layers']]
        for t in rep['not_examined']:
            porque, m = _dr_porque_fora(t), re.match(r'blk\.(\d+)\.(.+?)(?:\.weight)?$', t['name'])
            q = fora.setdefault(porque, {'porque': porque, 'quantos': 0, 'tipos': []})
            q['quantos'] += 1
            q['tipos'] += [x for x in [m[2] if m else t['name']] if x not in q['tipos']]
            onde = [k for k in linhas if m and k[0] == m[2]]                     # the map rows of this family, one per type
            onde = [k for k in onde if k[1] == t['type']] or onde
            if len(onde) == 1:                                                   # missing only in this layer: it appears on the map, marked
                linhas[onde[0]].append({'nome': t['name'], 'camada': int(m[1]), 'nota': None, 'sinal': '', 'suspeito': False, 'nao': porque})
        nomes = [k[0] for k in linhas]
        pior = lambda ls: max((9e9 if l['nota'] is None else l['nota'] for l in ls if l['suspeito']), default=0)
        frase = 'Nenhum tensor pôde ser examinado neste arquivo.' if not de else f'{mil(n) if n else "Nenhum"} {"tensores suspeitos" if n > 1 else "tensor suspeito"} em {mil(de)} {"examinado" if de == 1 else "examinados"}.'
        _DR_MAPAS[pasta] = (rep, {'frase': frase, 'limite': rep['rule']['flag_above'], 'camadas': max((l['camada'] for ls in linhas.values() for l in ls), default=-1) + 1,
                                  'familias': [{'nome': k[0] if nomes.count(k[0]) == 1 else ' · '.join(k), 'linhas': ls} for k, ls in sorted(linhas.items(), key=lambda x: -pior(x[1]))], 'fora': list(fora.values())})
    return _DR_MAPAS[pasta][1]


# ---------------------------------------------------------------- what applies to the loaded model

def _dr_nossos(s):
    """The tensors this tab copied in this model load, by ownership: a Restore in another tab counts too."""
    ed = s.est['editados'] if s else {}
    return [n for n, d in list((s.est.get('posse') or {}).items()) if DR_ABA in d and n in ed] if s else []


def _dr_porque(s, l, evitar):
    """Why the bytes of the other file cannot go into this tensor ('' = they can)."""
    n = l['nome']
    if l['nivel'] == 'x':
        return {'type_differs': 'o tipo é diferente nos dois arquivos', 'shape_differs': 'o tamanho é diferente nos dois arquivos', 'only_in_base': 'só existe no original',
                'only_in_variant': 'só existe no modificado'}[l['estado']]
    if n in evitar:
        return 'está em “não tocar”'
    if s is None:
        return ''
    if n not in s.ende or 'ffn_gate_inp.' in n:
        return 'o painel não alcança este tensor na memória do modelo'
    if s.motor == 'gufo' and getattr(diff_repair_SRV, 'EFEITO', {}).get(_mt_familia(n)) is False:
        return 'o motor não usa este tensor direto da memória, e copiar não mudaria nada'
    return '' if s.tensores[n]['tipo'] == l['tipos'][0] else 'o tipo no modelo carregado é outro'


def _dr_vivo(s, linhas, doador):
    """[(row, why not, time it was copied)]. doador = marks of the file being copied from; None = neither of the two is loaded."""
    evitar = _mt_evitar()
    if doador is None:
        return [(l, _dr_porque(None, l, evitar), '') for l in linhas]
    nossos, reg, posse, sai = set(_dr_nossos(s)), s.est.get('diff_repair') or {}, s.est.get('posse') or {}, []
    copiando = DR_JOB['rodando'] and DR_JOB['tipo'] in ('copiar', 'devolver')
    for l in linhas:
        n, r = l['nome'], reg.get(l['nome'])
        if n in nossos and r and r['doador'] == doador:
            sai.append((l, '', r['hora']))
        elif n in nossos:
            sai.append((l, 'foi copiado de outro arquivo: use “Desfazer” antes' if r else '' if copiando else 'a cópia parou no meio: use “Desfazer”', ''))
        elif n in s.est['editados']:
            sai.append((l, 'está editado por ' + next(iter(posse.get(n) or ['Editor'])), ''))
        else:
            sai.append((l, _dr_porque(s, l, evitar), ''))
    return sai


def _dr_outras(s, copiados):
    """What is edited in memory and did not come from this comparison."""
    return sorted(set(s.est['editados']) - set(copiados))


def _dr_medidas(pasta, s, copiados):
    """The measurements of this model load. The first and the last are only compared with the same battery and the same other edits in memory."""
    ms = [m for m in _dm_json(os.path.join(pasta, 'medidas.json')) or [] if s and m['carga'] == f'{s.pid}|{s.inicio}']
    if not ms:
        return None
    curta = lambda m: {'quando': m['quando'], 'bateria': m['bateria'], 'certas': m['certas'], 'de': m['de'], 'copiados': len(m['copiados']), 'outras': len(m['outras_edicoes'])}
    igual = lambda m: (m['bateria'], sorted(m['outras_edicoes']))
    return {'lista': [curta(m) for m in ms], 'primeira': curta(next(m for m in ms if igual(m) == igual(ms[-1]))), 'ultima': curta(ms[-1]),
            'atual': set(ms[-1]['copiados']) == set(copiados) and sorted(ms[-1]['outras_edicoes']) == _dr_outras(s, copiados)}


# ---------------------------------------------------------------- validate the repair: question by question

DR_CLASSES = ('regrediu', 'passou a acertar', 'errada nas duas', 'certa nas duas')      # in this order on the page: what got worse comes first


def _dr_casos(itens, antes, depois):
    """Each question of the battery with the answer before and the answer after. 'mudou' = the answer text is not the same, even if the score is."""
    casos = []
    for k, (x, a, b) in enumerate(zip(itens, antes, depois)):
        classe = ('certa nas duas' if b['certo'] else 'regrediu') if a['certo'] else ('passou a acertar' if b['certo'] else 'errada nas duas')
        casos.append({'n': k + 1, 'pergunta': str(x['prompt'])[:600], 'esperado': x['expect'], 'antes': a['texto'], 'depois': b['texto'], 'classe': classe, 'mudou': a['texto'] != b['texto']})
    casos.sort(key=lambda c: (DR_CLASSES.index(c['classe']), c['n']))
    return {'conta': {c: sum(x['classe'] == c for x in casos) for c in DR_CLASSES}, 'mudaram': sum(c['mudou'] for c in casos), 'casos': casos}


def diff_repair_r_casos(_, q):
    """Read only: compares two measurements already saved from this model load. It asks the model nothing.
    Without 'antes' and 'depois' (positions in the list of measurements), it uses the last one and the first one with the same battery and the same other edits."""
    r = next((r for r in _dr_comparacoes() if r['id'] == q.get('id') and r['situacao'] == 'pronta' and not r['busca']), None)
    if not r:
        pv.fim('Essa comparação não está guardada.')
    s = _dr_sessao()
    ms = [m for m in _dm_json(_dr_runs(r['id'], 'medidas.json')) or [] if s and m['carga'] == f'{s.pid}|{s.inicio}']
    if len(ms) < 2:
        pv.fim('Faltam duas medidas desta carga do modelo: meça antes e depois do reparo.')
    igual = lambda m: (m['bateria'], sorted(m['outras_edicoes']))
    try:
        b = ms[-1] if q.get('depois') is None else ms[int(q['depois'])]
        a = next(m for m in ms if igual(m) == igual(b)) if q.get('antes') is None else ms[int(q['antes'])]
    except (IndexError, ValueError, TypeError):
        pv.fim(f'Há {len(ms)} medidas: a posição vai de 0 a {len(ms) - 1}.')
    if a is b:
        pv.fim('Só há uma medida com esta bateria e as mesmas outras edições: meça de novo depois do reparo.')
    if a['bateria'] != b['bateria']:
        pv.fim(f'As duas medidas usaram baterias diferentes ({a["bateria"]} e {b["bateria"]}): não dá para comparar pergunta por pergunta.')
    itens = [x for x in _dm_bateria(b['bateria']) if 'expect' in x]
    if not len(itens) == len(a.get('respostas') or ()) == len(b.get('respostas') or ()):
        pv.fim('A bateria não tem mais as mesmas perguntas das medidas. Meça de novo.')
    lado = lambda m: {'quando': m['quando'], 'copiados': len(m['copiados']), 'outras': len(m['outras_edicoes']), 'certas': m['certas'], 'de': m['de']}
    return {'bateria': b['bateria'], 'antes': lado(a), 'depois': lado(b), 'outras_iguais': sorted(a['outras_edicoes']) == sorted(b['outras_edicoes']),
            **_dr_casos(itens, a['respostas'], b['respostas'])}


# ---------------------------------------------------------------- comparacoes guardadas

def _dr_andamento(pasta):
    """(done, out of how many, % of the bytes, error), from the program's log."""
    try:
        with open(os.path.join(pasta, 'worker.log'), encoding='utf-8', errors='replace') as f:
            t = f.read()
    except OSError:
        t = ''
    p, e = re.findall(r'(\d+) of (\d+) tensors (?:compared|examined) \(([\d.]+)%', t)[-1:], re.findall(r'^(?:error: |[\w.]*(?:Error|Exception): )(.+)', t, re.M)[-1:]
    return {'feitos': int(p[0][0]) if p else 0, 'total': int(p[0][1]) if p else None, 'pct': float(p[0][2]) if p else 0, 'erro': e[0][:300] if e else ''}


def _dr_comparacoes():
    """From newest to oldest, with the single-file scans (busca, without the original) in between."""
    sai = []
    for arq in [a for n in ('pedido.json', 'procura.json') for a in glob.glob(os.path.join(glob.escape(_dr_runs()), '*', n))]:
        p, pasta = _dm_json(arq), os.path.dirname(arq)
        if p:
            sit = 'rodando' if _dm_vivo(pasta) else 'pronta' if os.path.exists(os.path.join(pasta, 'report.json')) else 'comecando' if time.time() - p['inicio'] < 8 else 'falhou'
            sai.append({'id': os.path.basename(pasta), 'inicio': p['inicio'], 'busca': 'original' not in p, 'original': p.get('original', {}).get('nome'), 'modificado': p['modificado']['nome'], 'situacao': sit, 'velha': _dr_velha(p), 'pedido': p})
    return sorted(sai, key=lambda r: -r['inicio'])


def _dr_rodada(r, s, motor):
    pasta, p = _dr_runs(r['id']), r['pedido']
    sai = {k: r[k] for k in ('id', 'inicio', 'situacao', 'velha', 'busca')}
    if r['busca']:                                                               # a single file: nothing to copy, measure or save
        achados = _dr_achados(pasta) if r['situacao'] == 'pronta' else None
        return dict(sai, modificado={k: p['modificado'][k] for k in ('nome', 'id')}, segundos=round(time.time() - p['inicio']), carregado=None, mapa=None, achados=achados, andamento=None if achados else _dr_andamento(pasta))
    sai.update({l: {'nome': p[l]['nome'], 'id': p[l]['id']} for l in DR_LADOS}, carregado=_dr_lado(motor, p), mapa=None, medidas=None, salva=None, segundos=round(time.time() - p['inicio']))
    mapa = _dr_mapa(pasta) if r['situacao'] == 'pronta' else None
    if not mapa:
        return dict(sai, andamento=_dr_andamento(pasta))
    lado = sai['carregado']
    vivo = _dr_vivo(s, mapa['linhas'], p[DR_LADOS[lado == 'original']]['marcas'] if lado else None)
    copiados = [l['nome'] for l, _, h in vivo if h]
    sai.update(mapa=dict(mapa, linhas=[dict(l, nao=nao, copiado=h) for l, nao, h in vivo]), copiados=len(copiados), faltam=sum(not nao and not h for _, nao, h in vivo),
               medidas=_dr_medidas(pasta, s, copiados) if lado else None, salva=next(({'nome': e['nome'], 'tensores': len(e['tensores'])} for e in _dr_guardadas(pasta)[::-1]), None))
    return sai


def diff_repair_r_estado(_, q):
    """Reads only files and what the panel already knows about the model: it does not wait for the lock, so the page stays live while a tensor loads."""
    s, rs, f = _dr_sessao(), _dr_comparacoes(), pv._da_vez()
    motor, nossos, reg = _dr_do_motor(s), _dr_nossos(s), (s.est.get('diff_repair') or {}) if s else {}
    prontas, viva = [r for r in rs if r['situacao'] == 'pronta'], next((r for r in rs if r['situacao'] == 'rodando'), None)
    usada = next((reg[n]['id'] for n in nossos if n in reg), None)                # with no request, opens the comparison that the copied tensors came from
    r = viva or next((r for i in (q.get('id'), usada) for r in prontas if r['id'] == i), None) or next(iter(prontas), None)
    return {'modelos': _dr_modelos(s, motor), 'baterias': _dm_baterias(), 'evitar': list(_mt_evitar()), 'viva': viva['id'] if viva else None,
            'ocupado': '' if f is None or f['quem'] == DR_ABA else f['quem'] + (f' ({f["oque"]})' if f['oque'] else ''), 'job': dict(DR_JOB), 'nossos': len(nossos), 'trocado': _dr_trocado(s),
            'falha': _dr_andamento(_dr_runs(rs[0]['id']))['erro'] or f'veja worker.log na pasta da {_dr_oque(rs[0])}' if rs and rs[0]['situacao'] == 'falhou' else '', 'falha_busca': bool(rs) and rs[0]['busca'],
            'comparacoes': [{k: r[k] for k in ('id', 'inicio', 'original', 'modificado', 'velha', 'busca')} for r in prontas], 'rodada': _dr_rodada(r, s, motor) if r else None}


# ---------------------------------------------------------------- compare and scan

def _dr_oque(r):
    return 'procura' if r['busca'] else 'comparação'


def _dr_comando(pasta, a, b=None):
    """b = None: scans for damage in file a only."""
    j, x = shlex.join, lambda n: os.path.join(pasta, n)
    programa = ['gguf_diff.py', a, b, '--out', x('report.json'), '--plan', x('plan.json'), '--progress'] if b else ['repair_equation.py', *_dr_partes(a), '--scan', '--out', x('report.json')]
    return '\n'.join([f'echo $$ > {j([x("worker.pid")])}', f'exec >> {j([x("worker.log")])} 2>&1',
                      'exec ' + j([sys.executable, '-B', '-u', os.path.join(DR_PASTA, programa[0]), *programa[1:]]), ''])


def _dr_lanca(pasta, a, b=None):
    """In its own systemd service, at the lowest priority: the model and the other jobs go first on the CPU and the disk."""
    arq = os.path.join(pasta, 'worker.sh')
    with open(arq, 'w', encoding='utf-8', newline='\n') as f:
        f.write(_dr_comando(pasta, a, b))
    pede = lambda: subprocess.run(['systemd-run', f'--unit={DR_UNIDADE}', '--collect', '-q', '-p', f'WorkingDirectory={DR_PASTA}', '-p', 'Nice=15', '-p', 'IOSchedulingClass=best-effort', '-p', 'IOSchedulingPriority=7',
                        '-p', 'IOWeight=10', '-p', 'MemoryHigh=4G', '--setenv=PYTHONUTF8=1', '--setenv=OPENBLAS_NUM_THREADS=4', '--setenv=OMP_NUM_THREADS=4', '--setenv=MKL_NUM_THREADS=4', '/bin/sh', arq], capture_output=True, text=True, timeout=60)
    r = pede()
    if r.returncode and 'already' in r.stderr:                                   # the one that just stopped is still leaving systemd
        time.sleep(1)
        r = pede()
        if r.returncode and 'already' in r.stderr:
            pv.fim('O trabalho anterior ainda está saindo. Tente de novo em instantes.')
    if r.returncode:
        pv.fim('O programa não começou: ' + r.stderr.strip()[-200:])


def _dr_escolhidos(q, lados):
    s = _dr_sessao()
    ms, novo = {m['id']: m for m in _dr_modelos(s, _dr_do_motor(s))}, {}
    for l in lados:
        i = str(q.get(l) or '')
        if i not in ms:
            pv.fim(f'Escolha o arquivo {l}.')
        try:
            novo[l] = {'id': i, 'nome': ms[i]['nome'], 'marcas': _dr_marcas(i)}
        except OSError as e:
            pv.fim(f'O arquivo {l} não pôde ser lido: {os.path.basename(str(e.filename))}.')
    return novo


def diff_repair_r_comparar(_, q):
    novo = _dr_escolhidos(q, DR_LADOS)
    if {m[0] for m in novo['original']['marcas']} & {m[0] for m in novo['modificado']['marcas']}:
        pv.fim('Escolha dois arquivos diferentes.')
    return _dr_comeca(novo)


def diff_repair_r_procurar(_, q):
    """Scans for damage without the original, in the file chosen under Modified. It only reads the disk."""
    return _dr_comeca(_dr_escolhidos(q, DR_LADOS[1:]))


def _dr_comeca(novo):
    """Both sides = comparison; only the modified one = scan. One or the other, one at a time."""
    busca, oque = 'original' not in novo, _dr_oque({'busca': 'original' not in novo})
    arqs = [novo[l]['id'] for l in DR_LADOS if l in novo]
    with DR_TRAVA:
        if busca and DR_JOB['rodando']:
            pv.fim('Espere terminar o que esta aba já está fazendo.')
        rs = _dr_comparacoes()
        viva = next((r for r in rs if r['situacao'] == 'rodando'), None)
        if viva:
            pv.fim(f'Já há uma {_dr_oque(viva)} em andamento.')
        igual = next((r['id'] for r in rs if r['situacao'] == 'pronta' and r['busca'] == busca and all(r['pedido'][l]['marcas'] == novo[l]['marcas'] for l in novo)), None)
        if igual:                                                                # the same files, without a byte changed: the result would be the same
            return {'ok': True, 'id': igual, 'guardada': True}
        i = time.strftime('%Y-%m-%d-%H%M%S')
        while os.path.exists(_dr_runs(i)):                                       # two in the same second
            time.sleep(.1)
            i = time.strftime('%Y-%m-%d-%H%M%S')
        pasta = _dr_runs(i)
        os.makedirs(pasta)
        _dm_grava(os.path.join(pasta, 'procura.json' if busca else 'pedido.json'), dict(novo, inicio=time.time()))
        try:
            _dr_lanca(pasta, *arqs)
        except BaseException:
            shutil.rmtree(pasta, ignore_errors=True)
            raise
        for _ in range(50):                                                      # until the program reports its pid, or has already finished
            if _dm_vivo(pasta) or os.path.exists(os.path.join(pasta, 'report.json')):
                break
            time.sleep(.1)
        else:
            pv.fim(f'A {oque} não ficou de pé: ' + (_dr_andamento(pasta)['erro'] or f'veja worker.log na pasta da {oque}.'))
    diff_repair_SRV._diario(evento=f'reparo: {"procurou" if busca else "comparou"}', id=i, **{l: novo[l]['id'] for l in novo})
    return {'ok': True, 'id': i, 'guardada': False}


def diff_repair_r_parar(_, q):
    """Stops what this tab is doing. Copy and restore stop between one tensor and the next; the comparison and the scan stop at once, and the part already done is discarded."""
    if DR_JOB['rodando']:
        DR_PARA.set()
        return {'ok': True}
    r = next((r for r in _dr_comparacoes() if r['situacao'] == 'rodando'), None)
    if not r:
        pv.fim('Nada em andamento.')
    pasta = _dr_runs(r['id'])
    pid, t0 = _dm_vivo(pasta), time.time()
    if pid:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    while _dm_vivo(pasta):
        if time.time() - t0 > 30:
            pv.fim(f'A {_dr_oque(r)} ainda não parou. Tente de novo.')
        time.sleep(.1)
    if not os.path.exists(os.path.join(pasta, 'report.json')):                   # it finished at that very moment: the result stays
        shutil.rmtree(pasta, ignore_errors=True)
    return {'ok': True}


# ---------------------------------------------------------------- copy and put back

class _DrParado(Exception):
    pass


def _dr_passo(texto, k, de):
    DR_JOB.update(passo=f'{texto} {k} de {de}', pct=round(100 * (k - 1) / de))
    if DR_PARA.is_set():
        raise _DrParado()


def _dr_inicia(tipo, fn, oque):
    """One job at a time in this tab. oque = '' does not take the reservation: it only reads the disk."""
    def roda():
        try:
            fn()
        except _DrParado:
            DR_JOB['aviso'] = {'copiar': 'Parado. O que já foi copiado continua copiado.', 'devolver': 'Parado. Ainda há tensores copiados.', 'medir': 'Parado. A medida pela metade não foi guardada.',
                               'salvar': 'Parado. Nada foi guardado.'}[tipo]

    def sozinho():
        try:
            roda()
            DR_JOB['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            DR_JOB['erro'] = pv._erro(e)
        finally:
            DR_JOB['rodando'] = False
    with DR_TRAVA:
        if DR_JOB['rodando']:
            pv.fim('Espere terminar o que esta aba já está fazendo.')
        DR_PARA.clear()
        if oque:
            return pv.iniciar(DR_JOB, roda, DR_ABA, oque, lambda: DR_JOB.update(tipo=tipo, aviso='', pulados=[]))
        DR_JOB.update(rodando=True, erro='', pct=0, fim='', passo='', tipo=tipo, aviso='', pulados=[])
        threading.Thread(target=sozinho, daemon=True).start()
        return {'ok': True}


def _dr_abre(q):
    """(folder, request, map) of a comparison that is still valid for copying."""
    r = next((r for r in _dr_comparacoes() if r['id'] == q.get('id') and r['situacao'] == 'pronta'), None)
    if r and r['busca']:
        pv.fim('A procura olhou um arquivo só: não há de onde copiar nem o que medir. Compare com o original.')
    if not r:
        pv.fim('Essa comparação não está guardada.')
    if r['velha']:
        pv.fim('Um dos arquivos mudou depois desta comparação. Compare de novo.')
    return _dr_runs(r['id']), r['pedido'], _dr_mapa(_dr_runs(r['id'])) or pv.fim('Essa comparação não está guardada.')


def _dr_carregado(s, pedido):
    """(loaded side, side being copied from)."""
    if _dr_trocado(s):
        pv.fim('O arquivo do modelo carregado mudou no disco depois da carga. Recarregue o modelo antes de copiar.')
    lado = _dr_lado(_dr_do_motor(s), pedido) or pv.fim('O modelo carregado não é nenhum dos dois arquivos: só dá para comparar.')
    return lado, DR_LADOS[lado == 'original']


def _dr_uteis(t):
    """Bytes of the tensor without the padding up to the next one, which pv.ler_gguf counts for the types that are not editable and which changes from one file to another."""
    e, b = pv.LEITURA.get(t['tipo'], (0, 0))
    return t['n'] // e * b if e else t['bytes']


def _dr_cabe(n, t, d):
    if (d['tipo'], d['dims'], _dr_uteis(d)) != (t['tipo'], t['dims'], _dr_uteis(t)):
        pv.fim(f'{n} não pode ser copiado: o tipo ou o tamanho é diferente nos dois arquivos.')


def _dr_pedacos(t, passo=64 << 20):
    n = _dr_uteis(t)
    return [(p, min(passo, n - p)) for p in range(0, n, passo)]


def _dr_fora(s, t, end, d):
    """How many chunks of memory are not equal to the other file."""
    return sum(s.mem.ler(end + p, q) != pv.amostra_disco(d, p, q) for p, q in _dr_pedacos(t))


def _dr_devolve(s, n):
    """The tensor goes back to the bytes of the loaded file, by ownership. If it equals the disk without anything written, it only leaves the list."""
    if pv.difere(s, n):
        pv.devolver(s, DR_ABA, n)
        if pv.difere(s, n):
            raise RuntimeError(f'{n} não voltou aos bytes do arquivo carregado. Use “Restaurar tudo” no Editor de pesos.')
    s.est['editados'].pop(n, None)
    pv.livro(s)
    (s.est.get('diff_repair') or {}).pop(n, None)
    s.salvar()


def _dr_pode(s, n, d):
    """Refuses (pv.fim) a tensor that cannot receive the bytes of the other file. Nothing has been written yet."""
    t, end = s.tensor(n)
    _dr_cabe(n, t, d)
    pv.exigir(s, DR_ABA, n)
    if n not in s.est['editados'] and _dr_fora(s, t, end, t):                    # the whole tensor, not just the samples of pv.confere: this is what the restore starts from
        pv.fim(f'A memória de {n} não confere com o arquivo carregado. Nada foi escrito nele.')


def _dr_poe(s, n, d, nota, registro):
    """The bytes of the other file in place of tensor n; reads back and checks. If anything fails, the tensor goes back to what it was."""
    t, end = s.tensor(n)
    (s.est.get('diff_repair') or {}).pop(n, None)                                # the record of an old copy, already restored in the Weight editor, would make a half-done copy look complete
    pv.tomar(s, DR_ABA, n)
    s.marcar(n, nota)                                                            # before writing: if it stops midway, the restore knows it was touched. Also saves the removal above
    try:
        for p, q in _dr_pedacos(t):
            dados = pv.amostra_disco(d, p, q)
            if len(dados) != q:
                raise RuntimeError(f'o outro arquivo acabou no meio de {n}')
            # Memoria.gravar never leaves its loop if the engine dies in the middle of the write (pwrite returns 0), and the panel's lock stays held.
            # Checking before each chunk only narrows the window: the engine can still die during a chunk. The fix belongs in Memoria.gravar.
            if not _dr_mesma(s):
                raise RuntimeError(f'o motor saiu do ar durante a cópia de {n}')
            s.mem.gravar(end + p, dados)
        if _dr_fora(s, t, end, d):
            raise RuntimeError(f'a memória de {n} não ficou igual ao outro arquivo; o tensor foi devolvido')
    except BaseException:
        if _dr_mesma(s):                                                         # engine dead: the memory no longer exists, there is nothing to put back
            _dr_devolve(s, n)
        raise
    s.est.setdefault('diff_repair', {})[n] = registro
    s.salvar()


def _dr_copia(i, pedido, nomes, tabela, de, carga):
    srv, feitos, fora = diff_repair_SRV, [], DR_JOB['pulados']
    try:
        for k, n in enumerate(nomes):
            _dr_passo('copiando', k + 1, len(nomes))
            with srv.TRAVA:
                s = srv.sessao()
                if (s.pid, s.inicio) != carga:
                    pv.fim('O modelo recarregou no meio da cópia. Comece de novo.')
                if _dr_velha(pedido):
                    pv.fim('Um dos arquivos mudou depois desta comparação. Compare de novo.')
                try:
                    _dr_pode(s, n, tabela[n])
                except SystemExit as e:                                          # only this tensor is left out; a write or model load failure, below and above, stops everything
                    fora.append({'nome': n, 'porque': pv._erro(e)})
                    continue
                _dr_poe(s, n, tabela[n], f'reparo: copiado do {de}', {'id': i, 'doador': pedido[de]['marcas'], 'hora': time.strftime('%H:%M')})
            feitos.append(n)
            time.sleep(MT_PAUSA)
        if fora and len(nomes) == 1:
            pv.fim(fora.pop()['porque'])
        if fora:
            DR_JOB['aviso'] = f'{len(feitos)} de {len(nomes)} tensores copiados. Os outros ficaram de fora.'
    finally:
        srv._diario(evento='reparo: copiou', id=i, de=de, tensores=feitos, pedidos=len(nomes), pulados=list(fora))


def diff_repair_r_copiar(_, q):
    """tensor = one; camada = the ones that differ in that layer; tudo = all the ones that can be copied."""
    pasta, pedido, mapa = _dr_abre(q)
    with diff_repair_SRV.TRAVA:
        s = diff_repair_SRV.sessao()
        _, de = _dr_carregado(s, pedido)
        vivo = _dr_vivo(s, mapa['linhas'], pedido[de]['marcas'])
        if q.get('tensor'):
            l, nao, hora = next((v for v in vivo if v[0]['nome'] == q['tensor']), None) or pv.fim('Este tensor não difere nesta comparação.')
            if nao or hora:
                pv.fim(f'{l["nome"]} não pode ser copiado: {nao}.' if nao else f'{l["nome"]} já foi copiado.')
        elif q.get('camada') is not None:
            vivo = [v for v in vivo if v[0]['camada'] == int(q['camada'])]
        elif not q.get('tudo'):
            pv.fim('Diga o que copiar.')
        nomes = [l['nome'] for l, nao, hora in vivo if not nao and not hora and (not q.get('tensor') or l['nome'] == q['tensor'])]
        carga = (s.pid, s.inicio)
    if not nomes:
        pv.fim('Não sobrou tensor para copiar.')
    tabela = _dr_tabela(pedido[de]['marcas'])
    ordem = {n: k for k, n in enumerate(tabela)}
    nomes.sort(key=lambda n: (int((re.match(r'blk\.(\d+)', n) or [0, 999])[1]), ordem.get(n, 0)))
    return _dr_inicia('copiar', lambda: _dr_copia(os.path.basename(pasta), pedido, nomes, tabela, de, carga), f'copiando do {de}')


def _dr_volta(nomes, carga):
    srv = diff_repair_SRV
    for k, n in enumerate(nomes):
        _dr_passo('devolvendo', k + 1, len(nomes))
        with srv.TRAVA:
            s = srv.sessao()
            if (s.pid, s.inicio) != carga:                                       # new model load: nothing that was copied exists any more
                return
            if n in _dr_nossos(s):
                _dr_devolve(s, n)
    srv._diario(evento='reparo: devolveu', tensores=nomes)


def diff_repair_r_desfazer(_, q):
    """Only what this tab copied (or one tensor of it). Works even with another comparison open or with the files already changed."""
    with diff_repair_SRV.TRAVA:
        s = diff_repair_SRV.sessao()
        nomes, carga = [n for n in _dr_nossos(s) if not q.get('tensor') or n == q['tensor']], (s.pid, s.inicio)
        if nomes and _dr_trocado(s):                                             # the restore reads the disk, which no longer has the bytes the engine loaded
            pv.fim('O arquivo do modelo carregado mudou no disco depois da carga: não há de onde devolver os bytes certos. Recarregue o modelo.')
    if not nomes:
        pv.fim('Esta aba não tem nada copiado aí.')
    return _dr_inicia('devolver', lambda: _dr_volta(nomes, carga), 'devolvendo ao arquivo carregado')


# ---------------------------------------------------------------- medir

def _dr_certa(texto, certas):
    """The rule of the batteries (lwkit/work.py): the answer contains the expected text, ignoring case. A list = any one of them."""
    return any(str(c).strip().lower() in str(texto).strip().lower() for c in (certas if isinstance(certas, list) else [certas]))


def _dr_mede(pasta, bateria, itens, carga, copiados, outras):
    r, recusas = [], []
    for k, x in enumerate(itens):
        _dr_passo('perguntando', k + 1, len(itens))
        time.sleep(MT_PAUSA)
        try:
            txt = measurements.pedir(x['prompt'], DR_TAM)[0]
        except urllib.error.HTTPError as e:                                      # a damaged model can make the engine refuse: that is a wrong answer, not a measurement failure
            recusas.append(e.code)
            if e.code in (404, 503) or len(recusas) == len(itens):               # no model running, or no answer at all: this is not the model getting it wrong
                pv.fim(f'O motor recusou as perguntas (erro {e.code}). A medida não foi guardada.')
            txt = f'(o motor recusou: {e.code})'
        r.append({'texto': txt[:300], 'certo': _dr_certa(txt, x['expect'])})
    with diff_repair_SRV.TRAVA:
        s = diff_repair_SRV.sessao()
        if (s.pid, s.inicio) != carga:
            pv.fim('O modelo recarregou no meio da medida. Meça de novo.')
    arq = os.path.join(pasta, 'medidas.json')
    _dm_grava(arq, [*(_dm_json(arq) or []), {'quando': time.time(), 'carga': '|'.join(map(str, carga)), 'bateria': bateria, 'certas': sum(x['certo'] for x in r), 'de': len(r), 'copiados': copiados, 'outras_edicoes': outras, 'respostas': r}])


def diff_repair_r_medir(_, q):
    pasta, pedido, mapa = _dr_abre(q)
    itens = [x for x in _dm_bateria(q.get('bateria')) if 'expect' in x]
    with diff_repair_SRV.TRAVA:
        s = diff_repair_SRV.sessao()
        _, de = _dr_carregado(s, pedido)
        copiados, carga = [l['nome'] for l, _, h in _dr_vivo(s, mapa['linhas'], pedido[de]['marcas']) if h], (s.pid, s.inicio)
        outras = _dr_outras(s, copiados)
    return _dr_inicia('medir', lambda: _dr_mede(pasta, str(q.get('bateria')), itens, carga, copiados, outras), 'medindo as respostas')


# ---------------------------------------------------------------- guardar como edicao

def _dr_guardadas(pasta):
    """The edits that came from this comparison and are still in the panel's folder."""
    return [e for e in _dm_json(os.path.join(pasta, 'edicoes.json')) or [] if os.path.exists(diff_repair_SRV._arq_edicao(e['nome']))]


def _dr_salva(pasta, pedido, nome, nomes, lado, de, modelo):
    """The same file that Save in the Weight editor makes (other XOR loaded, compressed), built only from the two files on disk."""
    srv = diff_repair_SRV
    A, B, arq = _dr_tabela(pedido[lado]['marcas']), _dr_tabela(pedido[de]['marcas']), srv._arq_edicao(nome)
    man = {'modelo': modelo, 'criado': time.strftime('%d/%m/%Y %H:%M'), 'tensores': []}
    os.makedirs(srv.EDICOES, exist_ok=True)
    try:
        with zipfile.ZipFile(arq + '.tmp', 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
            for k, n in enumerate(nomes):
                _dr_passo('guardando', k + 1, len(nomes))
                a, b, comp = A[n], B[n], zlib.compressobj(1)
                _dr_cabe(n, a, b)
                with z.open(f't{k}', 'w', force_zip64=True) as saida:
                    for p, q in _dr_pedacos(a, 32 << 20):
                        x = np.bitwise_xor(np.frombuffer(pv.amostra_disco(a, p, q), 'u1'), np.frombuffer(pv.amostra_disco(b, p, q), 'u1'))
                        saida.write(comp.compress(x.tobytes()))
                    saida.write(comp.compress(bytes(a['bytes'] - _dr_uteis(a))) + comp.flush())      # o enchimento fica como esta
                man['tensores'].append({'nome': n, 'bytes': a['bytes'], 'tipo': a['tipo'], 'arquivo': f't{k}', 'notas': [time.strftime('%d/%m %H:%M:%S ') + f'reparo: copiado do {de}']})
            z.writestr('manifesto.json', json.dumps(man))
        if _dr_velha(pedido):
            pv.fim('Um dos arquivos mudou depois desta comparação. Compare de novo.')
        os.replace(arq + '.tmp', arq)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(arq + '.tmp')
        raise
    _dm_grava(os.path.join(pasta, 'edicoes.json'), [*(_dm_json(os.path.join(pasta, 'edicoes.json')) or []), {'nome': os.path.basename(arq)[:-4], 'tensores': nomes, 'modelo': modelo, 'de': de}])
    srv._diario(evento='reparo: guardou edicao', nome=os.path.basename(arq)[:-4], tensores=nomes)


def diff_repair_r_salvar(_, q):
    """What is copied now; if nothing is, everything that can be copied. aproveita = if an identical one is already saved, returns its name."""
    pasta, pedido, mapa = _dr_abre(q)
    with diff_repair_SRV.TRAVA:
        s = diff_repair_SRV.sessao()
        lado, de = _dr_carregado(s, pedido)
        vivo, modelo = _dr_vivo(s, mapa['linhas'], pedido[de]['marcas']), os.path.basename(s.modelo)
    nomes = [l['nome'] for l, _, h in vivo if h] or [l['nome'] for l, nao, _ in vivo if not nao]
    if not nomes:
        pv.fim('Não há diferença que dê para guardar.')
    base = {l: {os.path.basename(x) for x in (pedido[l]['id'], pedido[l]['marcas'][0][0])} for l in DR_LADOS}
    if base[lado] & base[de] or modelo in base[de]:                              # the .pvz file only records the model name: loaded on the wrong file, it would add the damage instead of removing it
        pv.fim('Os dois arquivos têm o mesmo nome, e a edição guardada só registra o nome: ela entraria também no arquivo errado. Renomeie um dos dois e compare de novo.')
    if q.get('aproveita'):                                                       # this is for the Tensors behind the effect tab: it only opens edits of two or more tensors that it can read
        if len(nomes) < 2:
            pv.fim('A aba Peças do efeito separa uma edição de vários tensores, e aqui só há um.')
        for n in nomes:
            if s.tensores[n]['tipo'] not in pv.EDITAVEIS:
                pv.fim(f'A aba Peças do efeito não lê o tipo {s.tensores[n]["tipo"]}, de {n}.')
        tem = next((e['nome'] for e in _dr_guardadas(pasta) if set(e['tensores']) == set(nomes) and e['modelo'] == modelo and e['de'] == de), None)
        if tem:
            return {'ok': True, 'nome': tem}
    limpo = re.sub(r'[^A-Za-z0-9]+', '-', re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', modelo)).strip('-')[:30].strip('-') or 'modelo'
    nome = f'{"reparo" if de == "original" else "dano"}-{limpo}-{time.strftime("%Y%m%d-%H%M%S")}'
    return _dr_inicia('salvar', lambda: _dr_salva(pasta, pedido, nome, nomes, lado, de, modelo), '')


# ---------------------------------------------------------------- rotas

def diff_repair_rotas():
    return {'diff_repair_estado': diff_repair_r_estado, 'diff_repair_comparar': diff_repair_r_comparar, 'diff_repair_procurar': diff_repair_r_procurar, 'diff_repair_parar': diff_repair_r_parar, 'diff_repair_copiar': diff_repair_r_copiar,
            'diff_repair_desfazer': diff_repair_r_desfazer, 'diff_repair_medir': diff_repair_r_medir, 'diff_repair_salvar': diff_repair_r_salvar, 'diff_repair_casos': diff_repair_r_casos}


def diff_repair_ligar(srv):
    global diff_repair_SRV
    diff_repair_SRV = srv
    srv.SEM_TRAVA.update(diff_repair_rotas())                                    # each one takes the lock only when reading or writing
    srv.SO_DONO.update({'diff_repair_copiar', 'diff_repair_desfazer', 'diff_repair_salvar'})
    pv.COMO[DR_ABA] = 'use “Desfazer” na aba Comparar e reparar'


# ===== part_cards (27/12) =====
"""Part cards tab: what each tensor type reads, writes, stores and computes, with the effect expected from the math kept apart from the measured effect.
The cards live in part_cards/cards.json (one per type in PAPEIS, each field with the code line that supports it). The list of parts comes from the header
of the chosen GGUF. A measurement only goes in if it is from this model: the name in tensor_names/.modelo and the size and date of the measured files must match.
Viewing only reads the disk. Generating asks the loaded model (takes the reservation, does not touch the weights) and writes to part_cards/geradas.json, apart from the cards written
by hand; every generated card is a draft until someone approves it."""
part_cards_SRV = None
PC_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'part_cards')
PC_MOTORES = tuple(p for p in os.environ.get('PESOS_ENGINE_SOURCES', '').split(os.pathsep) if p)      # source folders of the engines; the ones that exist become folder suggestions
PC_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
PC_PARA, PC_TRAVA = threading.Event(), threading.Lock()
_PC_LIDOS, _PC_GERADOR, _PC_PASTAS = {}, {}, {}


def _pc_escritor():
    """The generator (part_cards/card_writer.py), which also runs on its own from the command line. Read again if the file changes."""
    import importlib.util
    arq = os.path.join(PC_PASTA, 'card_writer.py')
    marca = os.stat(arq).st_mtime_ns
    if _PC_GERADOR.get('marca') != marca:
        e = importlib.util.spec_from_file_location('part_cards_writer', arq)
        m = importlib.util.module_from_spec(e)
        e.loader.exec_module(m)
        _PC_GERADOR.update(marca=marca, m=m)
    return _PC_GERADOR['m']


def _pc_modelo(marcas):
    """What the page needs from the model, from its parts in order. Keeps the last ones read while the files do not change."""
    k = json.dumps(marcas)
    if k not in _PC_LIDOS:
        meta, ts = {}, []
        for p, _, _ in marcas:
            m, t = _pc_escritor().cabecalho(p)
            meta, ts = {**m, **meta}, ts + t
        a = meta.get('general.architecture') or ''
        g = lambda c: int(meta.get(f'{a}.{c}') or 0)
        d, h, v = g('ssm.state_size'), g('ssm.group_count'), g('ssm.time_step_rank')
        while len(_PC_LIDOS) > 3:
            _PC_LIDOS.pop(next(iter(_PC_LIDOS)))
        _PC_LIDOS[k] = {'arquitetura': a, 'camadas': g('block_count'), 'tensores': ts,
                        'cortes': {'canais_qkv': 2 * h * d + v * d, 'canais_v': v * d, 'cabecas_v': v, 'posto_hc': g('hyper_connection.low_rank'), 'canais_hc': g('hyper_connection.count')}}
    return _PC_LIDOS[k]


def _pc_medidas(nome, marcas):
    """The zeroing tests that the Tensor names tab already ran on THIS model. Another name, or a file with another size or date: nothing."""
    try:
        with open(os.path.join(tabs.tensor_names_PASTA, '.modelo'), encoding='utf-8') as f:
            if f.read().strip() != nome:
                return []
        with open(os.path.join(tabs.tensor_names_PASTA, 'regras.json'), encoding='utf-8') as f:
            regras = json.load(f)
        pecas = tabs._tensor_names_carrega()['nomes']
        medidos, tem = {(x[1], x[2]) for x in regras['identidade']}, {(tam, data) for _, tam, data in marcas}
        if not medidos or not medidos <= tem:
            return []
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return []
    sai = []
    for tipo, x in pecas.items():
        teste, alvos = x.get('teste') or {}, (regras.get('plano') or {}).get(tipo, {}).get('alvos') or []
        lotes = {k: v['total'] for k, v in teste.items() if v.get('total')}
        erro = next((v['erro'] for v in teste.values() if v.get('erro')), None)
        if alvos and (lotes or erro):
            sai.append({'tipo': re.sub(r'\.weight$', '', tipo), 'alvos': alvos, 'veredito': x.get('efeito', ''), 'certeza': x.get('certeza', ''), 'quando': x.get('quando', ''),
                        'lotes': {k: {c: t[c] for c in ('n', 'original', 'atual', 'perdas', 'ganhos')} for k, t in lotes.items()}, 'assunto_C': (teste.get('C') or {}).get('assunto'), 'erro': erro})
    return sai


def _pc_cards():
    with open(os.path.join(PC_PASTA, 'cards.json'), encoding='utf-8') as f:
        return json.load(f)


def _pc_geradas():
    return _pc_escritor().le_geradas(os.path.join(PC_PASTA, 'geradas.json'))


def _pc_poe(chave, ficha):
    """Replaces (or removes, with None) a generated card; rereads the file under the lock, so the page and the generator do not overwrite each other."""
    with PC_TRAVA:
        g = _pc_geradas()
        g.pop(chave, None)
        if ficha:
            g[chave] = ficha
        _pc_escritor().grava_geradas(os.path.join(PC_PASTA, 'geradas.json'), g)


def _pc_pasta(arq):
    """The suggested folder for this architecture: the first one whose code mentions it. The last one is not even read, it is the fallback."""
    if arq not in _PC_PASTAS:
        ps, w = [p for p in PC_MOTORES if os.path.isdir(p)], _pc_escritor()

        def tem(p):
            try:
                return any(not aviso for _, aviso in w.Codigo(p).da_arquitetura(arq))
            except (w.SemCodigo, OSError):
                return False
        _PC_PASTAS[arq] = next((p for p in ps[:-1] if tem(p)), ps[-1] if ps else '')
    return _PC_PASTAS[arq]


def part_cards_r_fichas(_, q):
    return {**_pc_cards(), 'geradas': _pc_geradas(), 'pastas': [p for p in PC_MOTORES if os.path.isdir(p)]}


class _PcParado(Exception):
    pass


def _pc_para():
    if PC_PARA.is_set():
        raise _PcParado()


def _pc_escreve(arq, quer, pasta, lingua, cards):
    """One type at a time, each written as soon as it is ready: stopping midway keeps the ones done."""
    w = _pc_escritor()
    ouve = w.ouve_api(part_cards_SRV._api(), _pc_para)
    try:
        PC_JOB['passo'] = 'lendo o código do motor'
        cod = w.Codigo(pasta)
        for n, (tipo, dims) in enumerate(quer.items()):
            _pc_para()

            def passo(t):
                _pc_para()
                PC_JOB.update(passo=f'{tipo}: {t}', pct=int(100 * n / len(quer)))
            try:
                g = w.gera(cod, arq, tipo, dims, ouve, w.pegadas_de(cards), [c['nome'] for k, c in cards['fichas'].items() if k != tipo], lingua, passo)
            except w.SemCodigo as e:
                g = {'estado': 'sem código', 'tipo': tipo, 'arquitetura': arq, 'pasta': cod.raiz, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'ficha': None, 'fontes': [], 'erros': [str(e)]}
            _pc_poe(f'{arq}|{tipo}', {**g, 'escrita_por': (ouve.modelo or [''])[0]})
    except _PcParado:
        PC_JOB['passo'] = ''
    except urllib.error.HTTPError as e:
        pv.fim(f'O modelo não aceitou o pedido (erro {e.code}).')
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        pv.fim('O modelo não respondeu. Veja se há um modelo carregado e tente de novo.')


def part_cards_r_gerar(_, q):
    s = _dr_sessao()
    m = next((m for m in _dr_modelos(s, _dr_do_motor(s)) if m['id'] == q.get('id')), None) or pv.fim('Este modelo não está no disco.')
    pasta, tipo = str(q.get('pasta') or '').strip(), q.get('tipo')
    if not pasta or not os.path.isdir(pasta):
        pv.fim('Esta pasta não existe nesta máquina.')
    M, w, cards = _pc_modelo(_dr_marcas(m['id'])), _pc_escritor(), _pc_cards()
    quer = w.faltam(cards, {} if tipo else _pc_geradas(), M['arquitetura'], M['tensores'])
    if tipo:
        if tipo not in quer:
            pv.fim('Este tipo já tem ficha conferida, ou não é deste modelo.')
        if _pc_geradas().get(f'{M["arquitetura"]}|{tipo}', {}).get('estado') == 'aprovada':
            pv.fim('Esta ficha já foi aprovada. Descarte antes de gerar outra.')
        quer = {tipo: quer[tipo]}
    if not quer:
        pv.fim('Nenhum tipo deste modelo está sem ficha.')
    if s is not None and s.est.get('editados'):
        pv.fim('Há peso editado: o modelo carregado escreveria pior. Use “Restaurar tudo” no Editor de pesos antes.')
    PC_PARA.clear()
    return pv.iniciar(PC_JOB, lambda: _pc_escreve(M['arquitetura'], quer, pasta, 'en' if q.get('lingua') == 'en' else 'pt', cards), 'Fichas das peças', 'escrever fichas')


def part_cards_r_parar(_, q):
    PC_PARA.set()
    return {'ok': True}


def _pc_uma(q):
    g = _pc_geradas().get(q.get('chave')) or pv.fim('Esta ficha não existe mais.')
    if PC_JOB['rodando']:
        pv.fim('Espere o gerador terminar.')
    return q['chave'], g


def part_cards_r_aprovar(_, q):
    k, g = _pc_uma(q)
    if g['estado'] != 'rascunho':
        pv.fim('Só um rascunho pode ser aprovado.')
    if g['quando'] != q.get('quando'):
        pv.fim('O rascunho mudou depois que você o abriu. Leia de novo.')
    ruins = _pc_escritor().mudou(g)
    if ruins:
        pv.fim('O código mudou desde o rascunho: ' + ', '.join(ruins[:5]) + '. Gere de novo.')
    _pc_poe(k, {**g, 'estado': 'aprovada', 'aprovada_em': time.strftime('%d/%m/%Y %H:%M')})
    return {'ok': True}


def part_cards_r_descartar(_, q):
    _pc_poe(_pc_uma(q)[0], None)
    return {'ok': True}


def _pc_marca():
    try:
        return str(os.stat(os.path.join(PC_PASTA, 'geradas.json')).st_mtime_ns)
    except OSError:
        return ''


def part_cards_r_estado(_, q):
    """The models on disk and the parts of one: the requested one, otherwise the loaded one. With the mark the page already has, the parts are not sent again."""
    s = _dr_sessao()
    ms = _dr_modelos(s, _dr_do_motor(s))
    ligado = next((m['id'] for m in ms if m['carregado']), None) or next((m['id'] for m in ms if s and os.path.basename(m['id']) == os.path.basename(s.modelo)), None)
    r = {'modelos': [{'id': m['id'], 'nome': m['nome'], 'carregado': m['id'] == ligado} for m in ms], 'modelo': None, 'marca': '', 'job': dict(PC_JOB), 'geradas': _pc_marca(), 'erro': '' if ms else 'Não achei nenhum modelo no disco.'}
    m = next((m for i in (q.get('id'), ligado) for m in ms if m['id'] == i), None) or next(iter(ms), None)
    if not m:
        return r
    try:
        marcas = _dr_marcas(m['id'])
        nome = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(m['id']))
        medidas = _pc_medidas(nome, marcas)
        r['marca'] = hashlib.md5(json.dumps([m['id'], marcas, medidas]).encode()).hexdigest()
        r['id'] = m['id']
        if q.get('marca') != r['marca']:
            x = _pc_modelo(marcas)
            r['modelo'] = {'id': m['id'], 'nome': m['nome'], **x, 'medidas': medidas, 'pasta': _pc_pasta(x['arquitetura'])}
    except (OSError, ValueError, KeyError, struct.error, SystemExit) as e:
        r['erro'] = f'O cabeçalho deste arquivo não pôde ser lido: {e}'
    return r


def part_cards_rotas():
    return {'part_cards_estado': part_cards_r_estado, 'part_cards_fichas': part_cards_r_fichas, 'part_cards_gerar': part_cards_r_gerar, 'part_cards_parar': part_cards_r_parar,
            'part_cards_aprovar': part_cards_r_aprovar, 'part_cards_descartar': part_cards_r_descartar}


def part_cards_ligar(srv):
    global part_cards_SRV
    part_cards_SRV = srv
    srv.SEM_TRAVA.update(part_cards_rotas())
    srv.SO_DONO.update(set(part_cards_rotas()) - {'part_cards_estado', 'part_cards_fichas'})


# ===== attention_heads (27/12) =====
"""Attention heads tab: the person writes a sentence and sees which tokens each of the 160 attention heads of Qwen4 pulled information from.
The reading is done by attention_heads/attention_scan.py, in a separate test engine that starts only for the reading and is stopped afterwards: it reads the model file, without the
weights edited live, and does not touch the main engine. It holds the reservation while it starts and reads. The readings live in attention_heads/readings.
Measuring turns off, one at a time, the 16 heads of a layer in that engine and compares the answer (attention_heads/measures); no weight is written."""
AH_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attention_heads')
AH_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
AH_NOVA = {'id': ''}


def _ah():
    import importlib
    if AH_PASTA not in sys.path:
        sys.path.append(AH_PASTA)
    return importlib.import_module('attention_scan')


def _ah_passo(o, seg):
    if o == 'engine':
        AH_JOB.update(passo=f'ligando o motor de leitura: {seg} s de cerca de 110', pct=min(95, int(seg * 95 / 110)))
    elif o == 'measuring':
        AH_JOB.update(passo=f'desligando uma cabeça por vez: {seg} de 16' if seg else 'escrevendo a resposta normal', pct=seg * 6)
    else:
        AH_JOB.update(passo='lendo a frase', pct=97)


def _ah_faz(fn):
    try:
        AH_NOVA['id'] = fn() or ''
    except _ah().Refused as e:
        pv.fim(str(e))


def _ah_inicia(fn, nome):
    s = _dr_sessao()
    if s is not None and s.est.get('editados'):
        pv.fim('Há pesos editados no painel. Restaure tudo antes: a leitura usa o arquivo original e a placa precisa estar livre.')
    AH_NOVA['id'] = ''
    return pv.iniciar(AH_JOB, lambda: _ah_faz(fn), 'Cabeças de atenção', nome)


def _ah_leitura(a, q):
    return next((r for r in a.readings() if r['id'] == q.get('id')), None) or pv.fim('Esta leitura não existe mais.')


def attention_heads_r_estado(_, q):
    a = _ah()
    return {'job': dict(AH_JOB), 'ligado': a.state['on'], 'nova': AH_NOVA['id'], 'limite': a.MOST, 'modelo': re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', os.path.basename(a.MODEL)),
            'leituras': [{'id': r['id'], 'texto': r['text'], 'quando': r['when'], 'tokens': len(r['tokens'])} for r in a.readings()]}


def attention_heads_r_ler(_, q):
    a = _ah()
    r = _ah_leitura(a, q)
    with open(os.path.join(a.READINGS, r['id'] + '.bin'), 'rb') as f:
        return {**r, 'pesos': base64.b64encode(f.read()).decode(), 'medidas': a.measures(r['id'])}


def attention_heads_r_escanear(_, q):
    a, texto = _ah(), str(q.get('texto') or '').strip()
    if len(texto.split()) < 2:
        pv.fim('Escreva pelo menos duas palavras.')
    if len(texto) > 12 * a.MOST:
        pv.fim(f'A frase é longa demais: o limite é {a.MOST} tokens, cerca de 60 palavras.')
    velha = next((r['id'] for r in a.readings() if r['text'] == texto), None)
    if velha:                                                    # the same file and the same text give the same weights: the engine is not started again
        return {'ok': True, 'ja': velha}
    return _ah_inicia(lambda: a.scan(texto, _ah_passo), 'escanear uma frase')


def attention_heads_r_medir(_, q):
    a = _ah()
    r, camada = _ah_leitura(a, q), q.get('camada')
    if camada not in r['layers']:
        pv.fim('Esta camada não tem cabeças de atenção.')
    if camada in a.measures(r['id']):
        return {'ok': True, 'ja': True}
    return _ah_inicia(lambda: a.measure(r, camada, _ah_passo), 'desligar cabeças e medir a resposta')


def attention_heads_r_desligar(_, q):
    a = _ah()
    a.STOP.set()
    if a.LOCK.acquire(blocking=False):                           # preso = it is starting or reading: the notice above stops the start
        try:
            a.down()
        finally:
            a.LOCK.release()
    return {'ok': True}


def attention_heads_rotas():
    return {'attention_heads_estado': attention_heads_r_estado, 'attention_heads_ler': attention_heads_r_ler, 'attention_heads_escanear': attention_heads_r_escanear, 'attention_heads_medir': attention_heads_r_medir,
            'attention_heads_desligar': attention_heads_r_desligar}


def attention_heads_ligar(srv):
    srv.SEM_TRAVA.update(attention_heads_rotas())
    srv.SO_DONO.update({'attention_heads_escanear', 'attention_heads_medir', 'attention_heads_desligar'})


# ===== creativity (27/12) =====
"""Creativity tab: a water jug problem goes through the curiosity circuit with satiety, attempt by attempt, in front of the person.
It is run by creativity/creativity_run.py. Without the push, the loaded model answers, with the edits on; with it, the test engine of the Attention heads tab
answers, which reads the original file. It holds the reservation while it runs. Only the last run is kept, in creativity/last.json."""
CV_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'creativity')
CV_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
CV_SRV = None


def _cv():
    import importlib
    if CV_PASTA not in sys.path:
        sys.path.append(CV_PASTA)
    return importlib.import_module('creativity_run')


def _cv_passo(o):
    o = str(o)
    CV_JOB['passo'] = ('esperando um minuto: o motor à parte só liga com o modelo principal parado' if o == 'wait' else f'ligando o motor à parte: {o[7:]} s de cerca de 110' if o.startswith('engine')
                       else 'escrevendo a resposta final' if o == '0' else f'escrevendo a tentativa {o}')


def _cv_faz(a, b, meta, empurra):
    c, h = _cv(), _ah()
    try:
        c.start((a, b), meta, empurra, CV_SRV._api(), h, _cv_passo)
    except c.Stopped:
        pv.fim('Parado.')
    except h.Refused as e:
        pv.fim(str(e))


def creativity_r_estado(_, q):
    return {'job': dict(CV_JOB), 'rodada': _cv().last(), 'morre': _cv().sa.duality.FLOOR, 'ligado': _ah().state['on']}


def creativity_r_rodar(_, q):
    try:
        a, b, meta = (int(str(q.get(k)).strip()) for k in ('a', 'b', 'meta'))
    except ValueError:
        pv.fim('Preencha os três números, inteiros.')
    if not all(1 <= x <= 99 for x in (a, b, meta)):
        pv.fim('Use números de 1 a 99.')
    empurra, s = bool(q.get('empurrao')), _dr_sessao()
    if s is None and not empurra:
        pv.fim('Nenhum modelo carregado. Carregue o modelo antes.')
    if empurra and s is not None and s.est.get('editados'):
        pv.fim('Há pesos editados no painel. Com o empurrão, quem responde é um motor à parte, com o arquivo original. Restaure tudo antes, ou rode sem o empurrão.')
    return pv.iniciar(CV_JOB, lambda: _cv_faz(a, b, meta, empurra), 'Criatividade', f'jarros de {a} e {b} litros', antes=lambda: _cv().state.update(run=None, read=True), passo='começando')


def creativity_r_parar(_, q):
    if CV_JOB['rodando']:                                        # the separate engine belongs to the other tab: only touch its notice if this tab is the one running
        _cv().STOP.set()
        if CV_JOB['passo'].startswith('ligando'):
            _ah().STOP.set()
    return {'ok': True}


def creativity_rotas():
    return {'creativity_estado': creativity_r_estado, 'creativity_rodar': creativity_r_rodar, 'creativity_parar': creativity_r_parar}


def creativity_ligar(srv):
    global CV_SRV
    CV_SRV = srv
    srv.SEM_TRAVA.update(creativity_rotas())
    srv.SO_DONO.update({'creativity_rodar', 'creativity_parar'})


# ===== model_manual (27/12) =====
"""Model manual tab: how a model on disk processes a word, built only by reading (GGUF header, part cards and saved measurements).
  estrutura  tensor table, layer by layer: what exists is what the model has. A number the header does not carry goes as None ("the file does not say")
  ordem      model_manual/order.json, taken from the engine code (makers/tabs/model_manual/build_order.py), with the line of each part. Architecture not in it: the structure, without order
  fichas     the ones from the Part cards tab, with the same rule as there: checked on this architecture, generated (approved or draft), from another architecture, none
  medidas    only the ones another tab saved from this file. Those that store only the name count if the name is unique on disk and the file is older than the measurement"""
model_manual_SRV = None
MM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_manual')
MM_MIST = {'ssm': 'SSM', 'atencao': 'Atenção', 'as duas': 'Atenção e SSM', 'nada': 'Sem atenção nem SSM', 'extra': 'Camada extra (nextn)', 'vazia': 'Sem peças no arquivo'}
MM_FFN = {'moe': 'especialistas', 'ffn': 'FFN'}
# what separates the parts when the order was not checked: by family, without saying which comes first
MM_SOLTOS = (('entrada', 'Entrada', 'antes'), ('ple', 'Entrada extra de palavras (PLE)', 'camada'), ('ajustes', 'Ajustes e canais', 'camada'), ('ssm', 'SSM (recorrente)', 'mistura'), ('atencao', 'Atenção', 'mistura'),
             ('moe', 'Especialistas', 'camada'), ('ffn', 'Transformação (FFN)', 'camada'), ('outras', 'Outras peças', 'camada'), ('saida', 'Saída', 'depois'))
MM_DISCO = {'entrada': 'Tabelas de palavras', 'saida': 'Tabelas de palavras', 'atencao': 'Atenção', 'ssm': 'SSM', 'moe': 'Especialistas', 'ffn': 'FFN', 'ple': 'Entrada extra (PLE)', 'ajustes': 'Ajustes e canais', 'outras': 'Outras'}
_MM_LIDOS, _MM_TRAVA = {}, threading.Lock()


def _mm_corta(nome):
    """(layer or None, type) of a tensor, with the same type name as the cards."""
    m = re.match(r'blk\.(\d+)\.(.+)', nome)
    return (int(m[1]) if m else None), re.sub(r'\.weight$', '', m[2] if m else nome)


def _mm_grupo(tipo, tem_ssm):
    """Which computation the part takes part in, by name. attn_qkv and attn_gate belong to the SSM only in a layer that has an SSM."""
    if re.search(r'^(per_layer_token_embd|ple_)', tipo):
        return 'ple'
    if re.search(r'^ssm_', tipo) or tem_ssm and re.search(r'^attn_(qkv|gate)', tipo):
        return 'ssm'
    if re.search(r'_(sh)?exps?$|^ffn_gate_inp', tipo):
        return 'moe'
    if re.search(r'^(indexer\.|attn_(q|k|v|qkv|output|gate)(_norm)?(\.|$))', tipo):
        return 'atencao'
    if re.search(r'^ffn_(up|down|gate)(\.|$)', tipo):
        return 'ffn'
    if re.search(r'(^|_)hc_|norm', tipo):
        return 'saida' if tipo.startswith('output') else 'ajustes'
    return 'entrada' if tipo.startswith('token_embd') else 'saida' if re.search(r'^output(\.|$)', tipo) else 'outras'


def _mm_arquivo(marcas):
    """(header, [[name, quant, shape, bytes]]) of all parts; keeps the last ones while the files do not change."""
    k = json.dumps(marcas)
    with _MM_TRAVA:
        if k not in _MM_LIDOS:
            meta, ts = {}, []
            for p, _, _ in marcas:
                m, t = _pc_escritor().cabecalho(p)
                meta, ts = {**m, **meta}, ts + t
            tam = {n: t['bytes'] for n, t in _dr_tabela(marcas).items()}
            while len(_MM_LIDOS) > 3:
                _MM_LIDOS.pop(next(iter(_MM_LIDOS)))
            _MM_LIDOS[k] = (meta, [[n, q, list(d), tam.get(n, 0)] for n, q, d in ts])
        return _MM_LIDOS[k]


def _mm_camadas(ts, total):
    """What each layer has, only from which tensors are present."""
    por = {}
    for n, _, _, b in ts:
        c, t = _mm_corta(n)
        if c is not None:
            x = por.setdefault(c, {'tipos': [], 'bytes': 0})
            x['tipos'].append(t)
            x['bytes'] += b
    sai = []
    for c in range(max(total or 0, max(por, default=-1) + 1)):
        ts_c = por.get(c, {}).get('tipos', [])
        gs = {_mm_grupo(t, any(x.startswith('ssm_') for x in ts_c)) for t in ts_c}
        mist = 'vazia' if not ts_c else 'extra' if any(t.startswith('nextn.') for t in ts_c) else 'as duas' if {'ssm', 'atencao'} <= gs else 'ssm' if 'ssm' in gs else 'atencao' if 'atencao' in gs else 'nada'
        sai.append({'n': c, 'mistura': mist, 'ffn': 'moe' if 'moe' in gs else 'ffn' if 'ffn' in gs else '', 'ple': 'ple' in gs, 'bytes': por.get(c, {}).get('bytes', 0), 'tipos': ts_c})
    return sai


def _mm_fatos(meta, ts, cams):
    """The numbers of the model. From the header, or from the shape of the tensor when it can only be that. None = the file does not say; "lista" = one value per layer."""
    a = meta.get('general.architecture') or ''
    g = lambda c: 'lista' if f'{a}.{c}' in meta and meta[f'{a}.{c}'] is None else meta.get(f'{a}.{c}')
    dims, conta = {}, lambda f: [c['n'] for c in cams if f(c)]
    for n, _, d, _ in ts:
        dims.setdefault(_mm_corta(n)[1], d)
    d = lambda t, i: dims[t][i] if t in dims and len(dims[t]) > i else None
    return {'camadas': g('block_count'), 'atencao': conta(lambda c: c['mistura'] in ('atencao', 'as duas')), 'ssm': conta(lambda c: c['mistura'] in ('ssm', 'as duas')), 'outras': conta(lambda c: c['mistura'] in ('nada', 'extra', 'vazia')),
            'moe': conta(lambda c: c['ffn'] == 'moe'), 'densa': conta(lambda c: c['ffn'] == 'ffn'), 'ple': conta(lambda c: c['ple']), 'vetor': g('embedding_length') or d('token_embd', 0), 'canais': g('hyper_connection.count'),
            'especialistas': d('ffn_gate_exps', 2) or g('expert_count') or None, 'esp_cabecalho': g('expert_count'), 'usados': g('expert_used_count') or None, 'comum': 'ffn_up_shexp' in dims, 'neuronios_esp': d('ffn_gate_exps', 1),
            'neuronios': d('ffn_up', 1) or g('feed_forward_length'), 'contexto': g('context_length'), 'vocabulario': d('token_embd', 1), 'cabecas': g('attention.head_count'), 'cabecas_kv': g('attention.head_count_kv'),
            'tam_cabeca': g('attention.key_length'), 'cabecas_ssm': d('ssm_a', 0) or g('ssm.time_step_rank'), 'estado': g('ssm.state_size'), 'conv_ssm': d('ssm_conv1d', 0) or g('ssm.conv_kernel'), 'canais_conv': d('ssm_conv1d', 1),
            'k': d('attn_k', 1), 'v': d('attn_v', 1), 'indice': d('indexer.k_proj', 1), 'indice_blocos': g('attention.indexer.top_k'), 'ngrama': g('ple.ngram_size'), 'conv_ple': d('ple_conv1d', 0) or g('ple.conv_kernel'),
            'linhas_ple': d('per_layer_token_embd', 1), 'saida_propria': 'output' in dims, 'bytes': sum(t[3] for t in ts), 'pecas': len(ts), 'tipos': len(dims)}


def _mm_ficha(F, G, arq, tipo):
    """The card that applies to this part in this model and how much it is worth. One from another architecture goes without the math: here it may be different."""
    c, g = F['fichas'].get(tipo), G.get(f'{arq}|{tipo}') or {}
    certa = c and arq in c['conferida_em']
    if not certa and not g.get('ficha'):
        return {'estado': 'outra', 'nome': c['nome'], 'de': c['conferida_em']} if c else {'estado': 'sem', 'nome': ''}
    x = {**c, **(c.get('por_arquitetura') or {}).get(arq, {})} if certa else g['ficha']
    onde = F['fontes'] if certa else g['fontes']
    ids = dict.fromkeys(i for k in ('conta', 'le', 'escreve', 'pegada', 'cuidado') for i in x[k]['fonte'])
    base = '' if certa else '/'.join([p for p in re.split(r'[\\/]', g.get('pasta', '')) if p][-2:])
    return {'estado': 'conferida' if certa else 'aprovada' if g['estado'] == 'aprovada' else 'rascunho', 'nome': x['nome'], 'conta': x['conta']['texto'], 'le': x['le']['texto'], 'escreve': x['escreve']['texto'],
            'no_vetor': x['escreve']['no_vetor'] == 'sim', 'pegada': x['pegada'], 'cuidado': x['cuidado']['texto'], 'duvidas': x.get('nao_confirmado') or [], 'quando': g.get('quando', '') if not certa else F['quando'],
            'por': '' if certa else g.get('escrita_por') or '?', 'mistura': bool(certa and (c.get('por_arquitetura') or {}).get(arq)), 'linhas': [{'motor': base or {'gufo': 'gufo 0.42', 'llama': 'llama.cpp'}[onde[i]['base']], 'arquivo': onde[i]['arquivo'], 'linha': onde[i]['linha'], 'trecho': onde[i]['trecho']} for i in ids]}


def _mm_passos(F, G, arq, ts, cams, O):
    """The cards, in code order: in each one, the parts that THIS file has. A double part appears as its two halves, each in its own place."""
    pecas, juntas = {}, F['junções'] if O else {}
    ssm = {c['n'] for c in cams if any(t.startswith('ssm_') for t in c['tipos'])}
    for n, q, d, b in ts:
        c, t = _mm_corta(n)
        for p in ([x['tipo'] for x in juntas[t]['partes']] if t in juntas else [t]):
            x = pecas.setdefault((p, _mm_grupo(p, c in ssm)), {'tipo': p, 'dentro': t if p != t else '', 'nome': n, 'formatos': [], 'quants': [], 'camadas': [], 'bytes': 0})
            x['bytes'] += b
            x['camadas'] += [] if c is None else [c]
            for k, v in (('formatos', d), ('quants', q)):
                x[k] += [] if v in x[k] else [v]
    falta, sai = dict(pecas), []
    for p in (O or {}).get('passos', ()):
        ls = []
        for y in p['pecas']:
            k = next((k for k in falta if k[0] == y['tipo']), None)
            if k:
                ls.append({**falta.pop(k), 'fonte': y['fonte']})
        if ls:
            sai.append({**p, 'pecas': ls, 'conferida': True})
    for i, titulo, onde in MM_SOLTOS:                                    # what is left: everything, if the architecture is not known
        ls = [falta[k] for k in falta if k[1] == i]
        if ls:
            sai.append({'id': i if not O else 'fora_' + i, 'titulo': titulo, 'onde': onde, 'faz': '', 'volta': None, 'chamada': None, 'pecas': ls, 'conferida': False})
    for p in sai:
        p['camadas'] = sorted({c for x in p['pecas'] for c in x['camadas']})
        for x in p['pecas']:
            x['camadas'] = sorted(x['camadas'])
            x['ficha'] = _mm_ficha(F, G, arq, x['tipo'])
    return sai


def _mm_guarda(O, passos, f):
    """What passes from one word to the next: from the footprint of the cards that apply here. Size only when the math comes from the file."""
    vez, sai, n = lambda *x: None if any(not isinstance(y, int) for y in x) else math.prod(x), [], lambda x: x - 1 if isinstance(x, int) else None
    soma = f['k'] + f['v'] if f['k'] and f['v'] else None
    tam = {'cache KV': ('por palavra', soma, vez(soma, len(f['atencao']))), 'cache do índice': ('por palavra', f['indice'], vez(f['indice'], len(f['atencao']))),
           'trilha do estado': ('fixo', vez(f['cabecas_ssm'], f['estado'], f['estado']), vez(f['cabecas_ssm'], f['estado'], f['estado'], len(f['ssm']))), 'histórico do PLE': ('palavras', vez(n(f['conv_ple']), f['ngrama']), None)}
    for k, g in (O or {}).get('guarda', {}).items():
        ps = [x for p in passos if p['conferida'] for x in p['pecas'] if x['ficha']['estado'] not in ('sem', 'outra') and x['ficha']['pegada']['tipo'] == k]
        if ps:
            jeito, um, todas = tam[k]
            sai.append({**g, 'nome': k, 'camadas': sorted({c for x in ps for c in x['camadas']}), 'pecas': [x['tipo'] for x in ps], 'jeito': jeito, 'uma': um, 'todas': todas,
                        'projecoes': n(f['conv_ssm']) if k == 'trilha do estado' else None})
    return sai


def _mm_medidas(m, marcas, nomes):
    """What the other tabs have already saved from this file, tab by tab. Each row: which parts, in which layers, before, after, out of how many."""
    base = os.path.basename(m['id'])
    curto, novo = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', base), max(x[2] for x in marcas) / 1e9
    vale = lambda quando: nomes.count(base) == 1 and quando >= novo       # the measurement stored only the name: another file with the same name, or one replaced later, does not count
    data, cam, sai, fora = lambda s: time.strftime('%d/%m %H:%M', time.localtime(s)), lambda ts: sorted({c for t in ts for c in [_mm_corta(t)[0]] if c is not None}), {}, []

    def poe(aba, **x):
        sai.setdefault(aba, []).append({'pecas': [], 'camadas': [], 'antes': None, 'depois': None, 'de': None, 'frase': '', 'juntas': False, **x})
    for g in _pc_medidas(curto, marcas):
        ls = sorted(g['lotes'].items(), key=lambda x: -x[1]['n'])
        t = ls[0][1] if ls else {}
        poe('tensor_names', pecas=[g['tipo']], camadas=cam(g['alvos']), quando=g['quando'], antes=t.get('original'), depois=t.get('atual'), de=t.get('n'), frase='O teste parou antes de dar resultado.' if g['erro'] else g['veredito'],
            juntas=True, lote=ls[0][0] if ls else '', lotes=[[k, x['original'], x['atual'], x['n']] for k, x in ls[1:]])
    for r in _dm_rodadas():
        rep = _dm_json(_dm_runs(r['id'], 'report.json'))
        if not rep or r['modelo'] != base or not vale(r['inicio']):
            if rep and r['modelo'] != base and curto.lower().startswith(str(r['modelo']).lower()):
                fora.append({'aba': 'damage_map', 'nome': r['modelo'], 'quando': data(r['inicio'])})
            continue
        por, limpo = {}, rep['clean']
        for x in rep['mutants']:
            por.setdefault(re.sub(r'\.weight$', '', x['kind']), []).append(x)
        for t, xs in por.items():
            poe('damage_map', pecas=[t], camadas=sorted({x['layer'] for x in xs if x['layer'] is not None}), quando=data(r['inicio']), antes=limpo['reference_right'], depois=limpo['reference_right'] - max(x['reference_drop'] for x in xs),
                de=limpo['reference_items'], defeitos=len(xs), quebrou=sum(x['reference_drop'] > 0 for x in xs))
    a = _ah()
    if os.path.realpath(a.MODEL) == marcas[0][0]:
        for r in a.readings():
            for c, x in sorted(a.measures(r['id']).items()) if r['when'] >= novo else ():
                ms = sorted(((h['change'], i) for i, h in enumerate(x['heads'])), reverse=True)
                poe('attention_heads', camadas=[c], quando=data(r['when']), cabecas=len(ms), cabeca=ms[0][1], mudanca=ms[0][0], meio=sorted(v for v, _ in ms[1:])[len(ms[1:]) // 2] if ms[1:] else None, texto=r['text'])
    for r in _dr_comparacoes():
        lado = next((l for l in DR_LADOS if l in r['pedido'] and [os.path.realpath(p[0]) for p in r['pedido'][l]['marcas']] == [x[0] for x in marcas] and [p[1:] for p in r['pedido'][l]['marcas']] == [x[1:] for x in marcas]), None)
        res = lado and (_dr_achados if r['busca'] else _dr_mapa)(_dr_runs(r['id']))
        if not res:
            continue
        poe('diff_repair', quando=data(r['inicio']), frase=res['frase'], so_pesos=True, outro='' if r['busca'] else r['pedido'][DR_LADOS[lado == 'original']]['nome'], lado='' if r['busca'] else lado)
        por = {}
        for x in _dm_json(_dr_runs(r['id'], 'medidas.json')) or [] if lado == 'modificado' else ():
            por.setdefault((x['bateria'], x['carga'], json.dumps(x['outras_edicoes'])), []).append(x)
        for (bat, _, _), xs in por.items():
            if len(xs) > 1:                                             # before and after copying tensors from the original, in the same model load
                poe('diff_repair', quando=data(xs[-1]['quando']), antes=xs[0]['certas'], depois=xs[-1]['certas'], de=xs[-1]['de'], bateria=bat, copiados=len(xs[-1]['copiados']), juntas=True, camadas=cam(xs[-1]['copiados']))
    for i in _mt_lista('effect_test'):
        r = _dm_json(_mt_arq('effect_test', i)) or {}
        if r.get('modelo') == base and vale(time.mktime(time.strptime(i, '%Y%m%d-%H%M%S'))):
            for p in (r.get('veredito') or {}).get('pecas') or []:
                poe('effect_test', pecas=[_mm_corta(p['nome'])[1]], camadas=cam([p['nome']]), quando=r['quando'], vezes=r['vezes'], mudou=p['texto'], de=p['n'], frase=p.get('frase') or '')
    return sai, fora


def _mm_manual(m, marcas, nomes):
    meta, ts = _mm_arquivo(marcas)
    arq = meta.get('general.architecture') or ''
    with open(os.path.join(MM_PASTA, 'order.json'), encoding='utf-8') as f:
        O = json.load(f)['arquiteturas'].get(arq)
    F, G, total = _pc_cards(), _pc_geradas(), meta.get(f'{arq}.block_count')
    cams = _mm_camadas(ts, total if isinstance(total, int) else 0)
    f = _mm_fatos(meta, ts, cams)
    passos, tipos, disco = _mm_passos(F, G, arq, ts, cams, O), {}, {}
    for c in cams:
        k = MM_MIST[c['mistura']] + (' + ' + MM_FFN[c['ffn']] if c['ffn'] else '')
        c['tipo'] = k
        tipos.setdefault(k, []).append(c['n'])
    ssm = {c['n'] for c in cams if any(t.startswith('ssm_') for t in c['tipos'])}
    for n, _, _, b in ts:
        c, t = _mm_corta(n)
        k = MM_DISCO[_mm_grupo(t, c in ssm)]
        disco[k] = disco.get(k, 0) + b
    med, fora = _mm_medidas(m, marcas, nomes)
    com = {(t, c) for x in med.values() for y in x if not y.get('so_pesos') and (y['antes'] is not None or y.get('vezes') is not None) for t in y['pecas'] for c in y['camadas'] or [None]}
    todos = {_mm_corta(n)[1] for n, *_ in ts}
    g = lambda k: meta.get(f'{arq}.{k}')
    return {'id': m['id'], 'nome': m['nome'], 'arquitetura': arq, 'motor': O and O['motor'], 'conhecidas': sorted(json.load(open(os.path.join(MM_PASTA, 'order.json'), encoding='utf-8'))['arquiteturas']), 'fatos': f, 'partes': len(marcas),
            'tamanho': sum(x[1] for x in marcas), 'tipos': [{'nome': k, 'camadas': v} for k, v in tipos.items()], 'camadas': [{**{k: c[k] for k in ('n', 'tipo', 'ple', 'bytes')}, 'pecas': len(c['tipos'])} for c in cams],
            'passos': passos, 'laco': O and O['laco'], 'atado': O['atado'] if O and not f['saida_propria'] else None, 'guarda': _mm_guarda(O, passos, f), 'disco': sorted(disco.items(), key=lambda x: -x[1]), 'medidas': med, 'fora': fora,
            'sem_medida': sorted(todos - {t for t, _ in com}), 'com_medida': len(todos & {t for t, _ in com}),
            'diferente': [{'campo': k, 'ficha': v, 'arquivo': g(k)} for k, v in (O or {}).get('escritas_com', {}).items() if g(k) is not None and g(k) != v]}


def model_manual_r_estado(_, q):
    """The models on disk and the manual of one: the requested one, otherwise the loaded one. With the mark the page already has, the manual is not sent again."""
    s = _dr_sessao()
    ms = _dr_modelos(s, _dr_do_motor(s))
    ligado = next((m['id'] for m in ms if m['carregado']), None)
    r = {'modelos': [{k: m[k] for k in ('id', 'nome', 'carregado')} for m in ms], 'id': '', 'marca': '', 'manual': None, 'erro': '' if ms else 'Não achei nenhum modelo no disco.'}
    m = next((m for i in (q.get('id'), ligado) for m in ms if m['id'] == i), None) or next(iter(ms), None)
    if not m:
        return r
    r['id'] = m['id']
    try:
        x = _mm_manual(m, _dr_marcas(m['id']), [os.path.basename(y['id']) for y in ms])
        r['marca'] = hashlib.md5(json.dumps(x).encode()).hexdigest()
        r['manual'] = x if q.get('marca') != r['marca'] else None
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error, SystemExit) as e:
        r['erro'] = 'O manual deste arquivo não pôde ser montado: ' + ('o cabeçalho está incompleto.' if isinstance(e, struct.error) else str(e) or type(e).__name__)
    return r


def model_manual_rotas():
    return {'model_manual_estado': model_manual_r_estado}


def model_manual_ligar(srv):
    global model_manual_SRV
    model_manual_SRV = srv
    srv.SEM_TRAVA.update(model_manual_rotas())


# ===== retention_map (27/12) =====
"""Trail map: how long each SSM head tends to retain, only from the weights in the file. Nothing goes through the model.
Engine math (gufo 0.42, qwen4exp_model/reference.cpp:290): retention per token = exp(a * softplus(alfa + dt)), a < 0; alfa = W.x depends on the word and is zero here.
Half-life = tokens until the trace falls to half by forgetting alone; rewriting (beta) erases more and is not included.
The shapes come from the file's table. alfa comes alone (ssm_alpha) or after beta in the same tensor (ssm_beta_alpha), as in weights.cpp:206."""
retention_map_SRV = None
RM = 'retention_map'
RM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), RM)
RM_MUITO = 100                                         # tokens: "retains more than 100"
RM_NADA = (.01, .01)                                   # retains nothing: less than 1% of the trace is left after one token, and the word weighs less than 1% of normal in the rate
RM_FALTA, RM_TRAVA = {}, threading.Lock()              # {model: ((path, size), why it cannot be done)}
MT_JOB[RM] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}


def _rm_meia_vida(a, dt, alfa=0.):
    return np.minimum(np.log(2) / (-a * np.logaddexp(0, alfa + dt)), 1e12)


def _rm_formas(ts):
    """(heads, [(layer, a, dt, alfa tensor, its first row)]) or the refusal in one sentence."""
    camadas = sorted(int(m[1]) for m in (re.fullmatch(r'blk\.(\d+)\.ssm_a', n) for n in ts) if m)
    if not camadas:
        pv.fim('Este modelo não tem SSM: não há rastro para medir.')
    saida, H = [], ts[f'blk.{camadas[0]}.ssm_a']['n']
    for c in camadas:
        a, dt, junto, so = (ts.get(f'blk.{c}.{f}') for f in ('ssm_a', 'ssm_dt.bias', 'ssm_beta_alpha.weight', 'ssm_alpha.weight'))
        alfa, linhas = (junto, 2 * H) if junto else (so, H)
        if not (dt and alfa and a['dims'] == dt['dims'] == [H] and len(alfa['dims']) == 2 and alfa['dims'][1] == linhas and all(t['tipo'] in pv.LEITURA for t in (a, dt, alfa))):
            pv.fim(f'O SSM da camada {c} está num formato que esta aba não conhece.')
        saida.append((c, a, dt, alfa, linhas - H))
    return H, saida


def _rm_mede(arq):
    """Runs in another process."""
    le = lambda t, i, n: pv.ler_disco(t, i, n).astype(np.float64)
    H, pecas = _rm_formas(tabs._insp_pesos(arq))
    curto, camadas = (lambda x: float(f'{x:.4g}')), []
    for k, (c, a, dt, alfa, linha) in enumerate(pecas):
        d = alfa['dims'][0]
        a, dt, w = le(a, 0, H), le(dt, 0, H), np.linalg.norm(le(alfa, linha * d, H * d).reshape(H, d), axis=1)
        if not (np.isfinite([a, dt, w]).all() and (a < 0).all()):
            pv.fim(f'O SSM da camada {c} tem números que esta conta não aceita.')
        camadas.append((c, a, dt, w, _rm_meia_vida(a, dt)))
        print('passo', k + 1, len(pecas), flush=True)
    V, W = (np.array([x[i] for x in camadas]) for i in (4, 3))
    nada = (V < np.log(2) / -np.log(RM_NADA[0])) & (W < RM_NADA[1] * np.median(W))
    print(json.dumps({
        'cabecas': H, 'alfa': 'ssm_beta_alpha.weight' if pecas[0][4] else 'ssm_alpha.weight',
        'mediana': curto(np.median(V)), 'muito': int((V > RM_MUITO).sum()), 'nada': [[camadas[i][0], int(h)] for i, h in np.argwhere(nada)],
        'camadas': [{'l': c, 'mediana': curto(np.median(v)), 'muito': int((v > RM_MUITO).sum()), 'alfa': curto(np.median(w)),
                     'h': [[int(i), *(curto(_rm_meia_vida(a[i], dt[i], k)) for k in (0, 2, -2)), curto(a[i]), curto(dt[i]), curto(w[i])] for i in np.argsort(v, kind='stable')]}
                    for c, a, dt, w, v in camadas]}))


def _rm_modelos():
    """[[name, why it cannot be done or '']]: the tensor table of each file is read only once."""
    ms = tabs._insp_modelos()
    with RM_TRAVA:
        for n, m in ms.items():
            if RM_FALTA.get(n, (None,))[0] != (m['id'], m['tam']):
                try:
                    _rm_formas(tabs._insp_pesos(m['id']))
                    f = ''
                except (Exception, SystemExit) as e:
                    f = getattr(e, 'msg', None) or 'Não consegui ler o arquivo deste modelo.'
                RM_FALTA[n] = ((m['id'], m['tam']), f)
        return sorted(([n, RM_FALTA[n][1]] for n in ms), key=lambda x: (bool(x[1]), x[0].lower()))


def _rm_arq(nome):
    return os.path.join(RM_PASTA, nome + '.json')


def retention_map_r_estado(_, q):
    ms, todos, s = _rm_modelos(), tabs._insp_modelos(), retention_map_SRV.SES.get('s')
    aqui = os.path.realpath(s.modelo) if s else ''
    carregado = next((n for n in todos if os.path.realpath(todos[n]['id']) == aqui), '')
    serve = [n for n, f in ms if not f]
    nome = next((n for n in (str(q.get('modelo') or ''), carregado, *serve) if n in serve), '')
    r = {'job': dict(MT_JOB[RM]), 'modelos': ms, 'carregado': carregado, 'modelo': nome, 'marca': '', 'res': None}
    try:
        marca = f'{nome}|{os.stat(_rm_arq(nome)).st_mtime_ns}|{todos[nome]["tam"]}'
        x = None if q.get('tem') == marca else json.load(open(_rm_arq(nome), encoding='utf-8'))
        if x is None or x['tam'] == todos[nome]['tam']:        # otherwise the model file changed after the measurement
            r.update(marca=marca, res=x)
    except (OSError, ValueError, KeyError):
        pass
    return r


def retention_map_r_medir(_, q):
    nome, ms = str(q.get('modelo') or ''), tabs._insp_modelos()
    if nome not in ms:
        pv.fim('Este modelo não está na lista.')
    falta = dict(_rm_modelos()).get(nome)
    if falta:
        pv.fim(falta)
    if tabs.model_inspection_JOB['rodando']:
        pv.fim('Outra aba está lendo um arquivo de modelo. Espere ela terminar.')
    m = ms[nome]

    def roda():
        r = json.loads(_mt_processo(RM, '_rm_mede', m['id']))
        tabs._insp_grava(_rm_arq(nome), json.dumps(dict(r, modelo=nome, tam=m['tam'], quando=time.strftime('%d/%m %H:%M'))))
    return _mt_leitura(RM, nome, roda, 'lendo o SSM de ' + nome)


def retention_map_r_parar(_, q):
    if not MT_JOB[RM]['rodando']:
        pv.fim('Nada em andamento.')
    tabs.model_inspection_JOB['parou'] = True
    if tabs.model_inspection_JOB['proc']:
        tabs.model_inspection_JOB['proc'].terminate()
    return {'ok': True}


def retention_map_rotas():
    return {'retention_map_estado': retention_map_r_estado, 'retention_map_medir': retention_map_r_medir, 'retention_map_parar': retention_map_r_parar}


def retention_map_ligar(srv):
    global retention_map_SRV
    retention_map_SRV = srv
    srv.SEM_TRAVA.update(retention_map_rotas())
    srv.SO_DONO.update({'retention_map_medir', 'retention_map_parar'})


# ===== layer_twins (27/12) =====
"""Twin layers: which expert of one layer corresponds to which of the other, only from the weights in the file. Nothing goes through the model.
Compares the router key (one row of ffn_gate_inp per expert), without the part common to all experts of the layer. Pair = each is the other's best match.
Chance cutoff: 60 random draws of two layers, the second with the column signs flipped; only 1 in every 1000 reaches it.
Same math as _rascunho/layer_twins/pairs.py, with the shapes taken from the file's table."""
layer_twins_SRV = None
LT = 'layer_twins'
LT_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), LT)
LT_SORTEIOS, LT_CORTE = 60, .999
LT_FALTA, LT_TRAVA = {}, threading.Lock()              # {model: ((path, size), why it cannot be done)}
MT_JOB[LT] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}


def _lt_formas(ts):
    """({layer: tensor}, experts, width) or the refusal in one sentence."""
    r = {int(m[1]): ts[n] for n in ts for m in [re.fullmatch(r'blk\.(\d+)\.ffn_gate_inp\.weight', n)] if m}
    if not r:
        pv.fim('Este modelo não tem especialistas: não há o que parear.')
    formas = {tuple(t['dims']) for t in r.values()}
    if len(r) < 2 or len(formas) != 1 or len(min(formas)) != 2 or min(formas)[1] < 2 or any(t['tipo'] not in pv.LEITURA for t in r.values()):
        pv.fim('A escolha de especialistas deste modelo está num formato que esta aba não conhece.')
    d, ne = min(formas)
    return dict(sorted(r.items())), ne, d


def _lt_centra(x):
    x = x - x.mean(0)                                  # removes the part common to all experts
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


def _lt_mutuos(a, b):
    """(indices in a, indices in b, cosine) of the pairs where each is the other's best match, and the best cosine of each row of a."""
    c = a @ b.T
    i, j = np.arange(len(a)), c.argmax(1)
    k = c.argmax(0)[j] == i
    return i[k], j[k], c[i[k], j[k]], c.max(1)


def _lt_mede(arq):
    """Runs in another process."""
    pecas, ne, d = _lt_formas(tabs._insp_pesos(arq))
    L, X = list(pecas), []
    n = len(L)
    total = n + n * (n - 1) // 2 + LT_SORTEIOS
    for t in pecas.values():
        X.append(pv.ler_disco(t, 0, t['n']).astype(np.float32).reshape(ne, d))
        print('passo', len(X), total, flush=True)
    if not all(np.isfinite(x).all() for x in X):
        pv.fim('A escolha de especialistas deste modelo tem números inválidos.')
    R, P, g = [_lt_centra(x) for x in X], {}, np.random.default_rng(2)
    for i in range(n):
        for j in range(i + 1, n):
            P[i, j] = _lt_mutuos(R[i], R[j])[:3]
        print('passo', n + len(P), total, flush=True)
    S = [_lt_mutuos(R[i], _lt_centra(X[j] * g.choice([-1, 1], d)))[2:] for i, j in g.integers(0, n, (LT_SORTEIOS, 2))]
    corte = float(np.quantile(np.concatenate([s[1] for s in S]), LT_CORTE))
    tabela, pares = [], {}
    for (i, j), (a, b, c) in P.items():
        k = np.flatnonzero(c > corte)
        k = k[np.argsort(-c[k], kind='stable')]
        # layer, layer, how many pairs pass the cutoff, their median cosine, how many at the same index
        tabela.append([L[i], L[j], len(k), round(float(np.median(c[k])), 4) if len(k) else None, int((a[k] == b[k]).sum())])
        pares[f'{L[i]}-{L[j]}'] = [[int(a[x]), int(b[x]), round(float(c[x]), 3)] for x in k]
    print(json.dumps({'camadas': L, 'especialistas': ne, 'largura': d, 'corte': corte, 'acaso': float(np.mean([(s[0] > corte).sum() / ne for s in S])), 'tabela': tabela, 'pares': pares}))


def _lt_modelos():
    """[[name, why it cannot be done or '']]: the tensor table of each file is read only once."""
    ms = tabs._insp_modelos()
    with LT_TRAVA:
        for n, m in ms.items():
            if LT_FALTA.get(n, (None,))[0] != (m['id'], m['tam']):
                try:
                    _lt_formas(tabs._insp_pesos(m['id']))
                    f = ''
                except (Exception, SystemExit) as e:
                    f = getattr(e, 'msg', None) or 'Não consegui ler o arquivo deste modelo.'
                LT_FALTA[n] = ((m['id'], m['tam']), f)
        return sorted(([n, LT_FALTA[n][1]] for n in ms), key=lambda x: (bool(x[1]), x[0].lower()))


def _lt_arq(nome):
    return os.path.join(LT_PASTA, nome + '.json')


def _lt_guardado(nome):
    """The saved result, if the model file is still the same; otherwise None."""
    try:
        r = json.load(open(_lt_arq(nome), encoding='utf-8'))
        return r if r['tam'] == tabs._insp_modelos()[nome]['tam'] else None
    except (OSError, ValueError, KeyError):
        return None


def layer_twins_r_estado(_, q):
    ms, todos, s = _lt_modelos(), tabs._insp_modelos(), layer_twins_SRV.SES.get('s')
    aqui = os.path.realpath(s.modelo) if s else ''
    carregado = next((n for n in todos if os.path.realpath(todos[n]['id']) == aqui), '')
    serve = [n for n, f in ms if not f]
    nome = next((n for n in (str(q.get('modelo') or ''), carregado, *serve) if n in serve), '')
    r = {'job': dict(MT_JOB[LT]), 'modelos': ms, 'carregado': carregado, 'modelo': nome, 'marca': '', 'res': None}
    try:
        r['marca'] = f'{nome}|{os.stat(_lt_arq(nome)).st_mtime_ns}|{todos[nome]["tam"]}'
    except (OSError, KeyError):
        return r
    if q.get('tem') != r['marca']:
        x = _lt_guardado(nome)
        if x:
            x.pop('pares')                             # the list of each pair comes separately, when it is clicked
            r['res'] = x
        else:
            r['marca'] = ''
    return r


def layer_twins_r_par(_, q):
    r = _lt_guardado(str(q.get('modelo') or '')) if str(q.get('modelo') or '') in tabs._insp_modelos() else None
    x = (r or {}).get('pares', {}).get(f"{q.get('a')}-{q.get('b')}")
    if x is None:
        pv.fim('Esse par não está medido neste modelo.')
    return {'pares': x}


def layer_twins_r_medir(_, q):
    nome, ms = str(q.get('modelo') or ''), tabs._insp_modelos()
    if nome not in ms:
        pv.fim('Este modelo não está na lista.')
    falta = dict(_lt_modelos()).get(nome)
    if falta:
        pv.fim(falta)
    if tabs.model_inspection_JOB['rodando']:
        pv.fim('Outra aba está lendo um arquivo de modelo. Espere ela terminar.')
    m = ms[nome]

    def roda():
        r = json.loads(_mt_processo(LT, '_lt_mede', m['id']))
        tabs._insp_grava(_lt_arq(nome), json.dumps(dict(r, modelo=nome, tam=m['tam'], quando=time.strftime('%d/%m %H:%M'))))
    return _mt_leitura(LT, nome, roda, 'comparando as camadas de ' + nome)


def layer_twins_r_parar(_, q):
    if not MT_JOB[LT]['rodando']:
        pv.fim('Nada em andamento.')
    tabs.model_inspection_JOB['parou'] = True
    if tabs.model_inspection_JOB['proc']:
        tabs.model_inspection_JOB['proc'].terminate()
    return {'ok': True}


def layer_twins_rotas():
    return {'layer_twins_estado': layer_twins_r_estado, 'layer_twins_par': layer_twins_r_par, 'layer_twins_medir': layer_twins_r_medir, 'layer_twins_parar': layer_twins_r_parar}


def layer_twins_ligar(srv):
    global layer_twins_SRV
    layer_twins_SRV = srv
    srv.SEM_TRAVA.update(layer_twins_rotas())
    srv.SO_DONO.update({'layer_twins_medir', 'layer_twins_parar'})


# ===== token_experts (27/12) =====
"""Words and experts tab: type a word and see the experts that the weights link to it, or the other way round.
The math is in token_experts/route_index.py: an SQLite index made from the folder the MoE scanner wrote. Nothing uses the loaded model.
The index lives in token_experts/indexes, one per scan, with the signature of the files it came from."""
TE_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'token_experts')
TE_NICE = ['nice', '-n', '19']
TE_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'leitura': ''}
TE_PROC = {'p': None, 'parou': False}
TE_TRAVA = threading.Lock()
TE_MOSTRA = 200                                      # experts shown per search; the total goes along


def _te():
    import importlib
    if TE_PASTA not in sys.path:
        sys.path.append(TE_PASTA)
    return importlib.import_module('route_index')


def _te_arq(nome, fim):
    return os.path.join(TE_PASTA, 'indexes', nome + fim)


def _te_assina(pasta):
    """Changes when any file of the scan used by the index changes."""
    x = [[os.path.basename(a), os.stat(a).st_size, os.stat(a).st_mtime_ns] for a in sorted(glob.glob(os.path.join(glob.escape(pasta), '*')))
         if re.fullmatch(r'(lexico|lexent|escrita|forma|entrada)_\w+\.npz|(roteador|relacoes)\.npz|(tokens|indice)\.json', os.path.basename(a))]
    return hashlib.sha1(json.dumps(x).encode()).hexdigest()


def _te_falta(pasta, camadas):
    """(what prevents the index, what only leaves it without the reading side). The MoE scanner measures writing; reading only when its version has that stage."""
    tem = lambda n: os.path.exists(os.path.join(pasta, n))
    sem = [L for L in camadas if not tem('lexico_%02d.npz' % L)]
    trava = 'Falta a lista de palavras do modelo.' if not tem('tokens.json') else 'Falta o sorteio com que as ligações são comparadas.' if not tem('lexico_controle.npz') else \
        f'Faltam as palavras que os especialistas escrevem em {len(sem)} das {len(camadas)} camadas.' if sem else ''
    leem = sum(tem('lexent_%02d.npz' % L) for L in camadas) if tem('lexent_controle.npz') else 0
    aviso = '' if leem == len(camadas) else ('Falta a leitura: as palavras que cada especialista lê' + (f', em {len(camadas) - leem} das {len(camadas)} camadas.' if leem else '.')
                                             + (' Refaça a varredura na aba Scanner MoE.' if hasattr(E, 'etapa_lexico_entrada') else ' A aba Scanner MoE ainda não faz essa parte.'))
    return trava and trava + ' Faça a varredura na aba Scanner MoE.', aviso


def _te_leituras():
    """{folder name: (folder, scan index, model name)}"""
    return {os.path.basename(p): (p, ind, re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(ind['caminhos'][0]))) for p, ind in _lidas().values()}


def _te_resumo(nome):
    try:
        with open(_te_arq(nome, '.json'), encoding='utf-8') as f:
            return json.load(f) if os.path.exists(_te_arq(nome, '.sqlite')) else None
    except (OSError, ValueError):
        return None


def _te_abre(q):
    """(route_index, open database, summary) of the requested index."""
    nome = str(q.get('leitura') or '')
    r = _te_resumo(nome) if nome in _te_leituras() else None
    return (_te(), _te().abrir(_te_arq(nome, '.sqlite')), r) if r else pv.fim('Monte o índice desta varredura primeiro.')


def _te_conta(db, ind, r):
    """The index numbers the page shows: per method, the chance cutoff; per direction of travel (read or write), how many directions pass it. And the tensor of each layer in the Weight editor."""
    lado, sai = 2 * ind['config']['tokens'], {}
    for x in r['methods']:
        if x['status'] != 'pendente':
            s = sai.setdefault(x['sense'], {'cortes': {}, 'direcoes': 0, 'passam': 0})
            s['cortes'][x['name']] = round(x['chance_p95'], 1)
            s['direcoes'] += x['links_scanned'] // lado
            s['passam'] += db.execute('select count(*) from (select distinct layer, expert, dir from links where method=?)', (x['id'],)).fetchone()[0]
    pecas = {L: [t.get('escrita'), t.get('comum')] for L, t in (ind.get('tensores') or {}).items()}
    return dict(sentidos=sai, pecas=pecas, palavras=r['meta']['tokens'], ligadas=r['tokens_linked'], camadas=r['meta']['layers'], esp=r['meta']['experts_per_layer'], quando=time.strftime('%d/%m %H:%M'))


def _te_monta(nome, pasta, ind):
    try:
        os.makedirs(os.path.join(TE_PASTA, 'indexes'), exist_ok=True)
        novo, assina = _te_arq(nome, '.novo'), _te_assina(pasta)
        with TE_TRAVA:
            p = TE_PROC['p'] = None if TE_PROC['parou'] else subprocess.Popen(
                [*TE_NICE, sys.executable, '-X', 'utf8', '-B', os.path.join(TE_PASTA, 'route_index.py'), 'build', pasta, '--out', novo], env=dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4'),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8')
        texto = p.communicate()[0] if p else ''
        if TE_PROC['parou']:
            pv.fim('Parado. Nada foi guardado.')
        if p.returncode:
            pv.fim('O índice não foi montado: ' + ([l for l in texto.split('\n') if l.strip()] or [f'código {p.returncode}'])[-1][:300])
        db = _te().abrir(novo)
        try:
            r = _te_conta(db, ind, _te().q_status(db))
        finally:
            db.close()
        os.replace(novo, _te_arq(nome, '.sqlite'))
        with open(_te_arq(nome, '.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(r, assina=assina), f, ensure_ascii=False)
        TE_JOB['fim'] = r['quando']
    except (Exception, SystemExit) as e:
        TE_JOB['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'
    finally:
        if os.path.exists(_te_arq(nome, '.novo')):
            os.remove(_te_arq(nome, '.novo'))
        TE_PROC['p'] = None
        TE_JOB['rodando'] = False


def token_experts_r_estado(_, q):
    ls = []
    for nome, (pasta, ind, modelo) in sorted(_te_leituras().items(), key=lambda x: x[1][2].lower()):
        r, (trava, aviso) = _te_resumo(nome), _te_falta(pasta, ind['camadas'])
        ls.append({'id': nome, 'nome': modelo, 'quando': ind.get('quando', ''), 'trava': trava, 'aviso': aviso, 'indice': r, 'velho': bool(r) and r['assina'] != _te_assina(pasta)})
    return {'job': dict(TE_JOB), 'leituras': ls}


def token_experts_r_montar(_, q):
    nome, ls = str(q.get('leitura') or ''), _te_leituras()
    pasta, ind, _m = ls.get(nome) or pv.fim('Escolha uma varredura da lista.')
    trava = _te_falta(pasta, ind['camadas'])[0]
    if trava:
        pv.fim(trava)
    if moe_scanner_aba_JOB['proc']:
        pv.fim('O Scanner MoE está gravando uma varredura. Espere ele terminar.')
    with TE_TRAVA:
        if TE_JOB['rodando']:
            pv.fim('Já há um índice sendo montado.')
        TE_JOB.update(rodando=True, erro='', fim='', passo='montando o índice', leitura=nome)
        TE_PROC['parou'] = False
    threading.Thread(target=_te_monta, args=(nome, pasta, ind), daemon=True).start()
    return {'ok': True}


def token_experts_r_parar(_, q):
    with TE_TRAVA:
        TE_PROC['parou'] = TE_JOB['rodando']
        if TE_PROC['p']:
            TE_PROC['p'].terminate()
    return {'ok': True}


def token_experts_r_palavra(_, q):
    """The experts linked to the word, one per row with its strongest link, split into those that write and those that read."""
    texto = str(q.get('palavra') or '').strip()
    if not texto:
        pv.fim('Escreva uma palavra.')
    ri, db, r = _te_abre(q)
    try:
        t = ri.q_token(db, texto, 100000)
        if not t['ids']:
            busca = lambda n: [x['piece'] for x in db.execute("select piece from tokens where piece like ? escape '\\' order by length(piece), id limit 8",
                                                              (' ' + re.sub(r'([%_\\])', r'\\\1', texto[:n]) + '%',))]
            perto = next((p for p in map(busca, range(min(len(texto), 8), 2, -1)) if p), [])          # the longest common prefix
            return {'palavra': texto, 'formas': [], 'perto': perto}
        sai, todos = {'palavra': texto, 'formas': [x['piece'] for x in t['ids']], 'perto': []}, set()
        for s in ('write', 'read'):
            por = {}
            for x in t[s]:                                       # already sorted from strongest to weakest
                e = por.setdefault((x['layer'], x['expert']), {'camada': x['layer'], 'esp': x['expert'], 'forca': x['z'], 'acaso': r['sentidos'][s]['cortes'][x['method']], 'por': []})
                e['por'] += [k for k in [x['method'].split('_')[0]] if k not in e['por']]
            todos |= set(por)
            camadas = {}
            for L, _e in por:
                camadas[L] = camadas.get(L, 0) + 1
            sai[s] = None if s not in r['sentidos'] else {'total': len(por), 'itens': list(por.values())[:TE_MOSTRA], 'camadas': sorted(camadas.items())}
        return dict(sai, total=len(todos))
    finally:
        db.close()


def token_experts_r_especialista(_, q):
    """The words of an expert, by direction and by side. esp 'comum' = the shared expert, which every word uses."""
    ri, db, r = _te_abre(q)
    try:
        try:
            L, e = int(str(q.get('camada')).strip()), -1 if str(q.get('esp')).strip().lower() in ('comum', 'shared') else int(str(q.get('esp')).strip())
        except ValueError:
            pv.fim('Preencha a camada e o especialista com números.')
        if L not in r['camadas']:
            pv.fim(f'Esta varredura tem as camadas {min(r["camadas"])} a {max(r["camadas"])}.')
        if not -1 <= e < r['esp']:
            pv.fim(f'Os especialistas vão de 0 a {r["esp"] - 1}.')
        x, sai = ri.q_expert(db, L, e, 100000), {'camada': L, 'esp': e, 'acaso': max(c for s in r['sentidos'].values() for c in s['cortes'].values())}
        for s in ('write', 'read'):
            blocos = {}
            for m, ls in x['links'].items():
                for i in ls:
                    if i['sense'] == s:
                        b = blocos.setdefault((m.split('_')[0], i['dir']), {'por': m.split('_')[0], 'dir': i['dir'] + 1, 'lados': [{}, {}]})
                        lado = b['lados'][0 if i['pole'] > 0 else 1]
                        lado[i['piece']] = max(i['z'], lado.get(i['piece'], 0))
            for b in blocos.values():
                b['lados'] = [sorted(([p, z] for p, z in l.items()), key=lambda y: -y[1]) for l in b['lados']]
            sai[s] = None if s not in r['sentidos'] else sorted(blocos.values(), key=lambda b: (b['por'] != 'key', b['dir']))
        return sai
    finally:
        db.close()


def token_experts_rotas():
    return {'token_experts_estado': token_experts_r_estado, 'token_experts_montar': token_experts_r_montar, 'token_experts_parar': token_experts_r_parar,
            'token_experts_palavra': token_experts_r_palavra, 'token_experts_especialista': token_experts_r_especialista}


def token_experts_ligar(srv):
    srv.SEM_TRAVA.update(token_experts_rotas())
    srv.SO_DONO.update({'token_experts_montar', 'token_experts_parar'})


# ===== ple_reader (27/12) =====
"""Extra input (PLE) tab: the person writes a sentence and sees what the PLE table delivers at each token.
The PLE picks table rows by the current token and the previous ones; their sum enters a layer. The reading is done by ple_reader/ple_query.py, in another process:
only the requested rows, straight from the file. It shows only what matches the engine: the rows, the size of the delivery and the share of each part.
The words the delivery points to are left out: in the 26/12 test (775 positions) they did not beat the control."""
PL_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ple_reader')
PL_GUARDA = PL_PASTA                                 # last/MODEL.json = the last sentence; draws/MODEL.json = the random draws
PL_NICE = ['nice', '-n', '19']
PL_ARCH = 'qwen4exp'                                 # the math that picks the rows was checked against the engine only on this architecture
PL_UMA = threading.Lock()


def _pl_porque(nome):
    """'' if it can be read; otherwise the sentence the page shows."""
    try:
        with open(tabs._insp_arq(nome, 'card'), encoding='utf-8') as f:
            v = {x['chave']: x.get('valor') for x in json.load(f)['chaves']}
    except (OSError, ValueError, KeyError):
        return 'Extraia este modelo de novo na aba Inspeção do modelo.'
    a = v.get('general.architecture')
    if not v.get(f'{a}.ple.layers'):
        return 'Este modelo não tem a entrada extra (PLE).'
    return '' if a == PL_ARCH else 'Este modelo tem a entrada extra, mas a leitura dela só foi conferida no Qwen4.'


def _pl_ultima(nome):
    try:
        with open(os.path.join(PL_GUARDA, 'last', nome + '.json'), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def ple_reader_r_estado(_, q):
    ms, aqui = _mt_modelos()
    nome = str(q.get('modelo') or '')
    nome = nome if nome in ms else aqui
    porque = _pl_porque(nome) if nome else 'Nenhum modelo foi lido ainda. Extraia um na aba Inspeção do modelo.'
    return {'modelos': ms, 'modelo': nome, 'porque': porque, 'res': None if porque else _pl_ultima(nome)}


def ple_reader_r_ler(_, q):
    nome, texto = tabs._insp_pronto(q), str(q.get('texto') or '').strip()
    if _pl_porque(nome):
        pv.fim(_pl_porque(nome))
    if not texto:
        pv.fim('Escreva uma ou mais palavras.')
    if len(texto) > 1000:
        pv.fim('O texto é longo demais: o limite é 80 tokens, cerca de 60 palavras.')
    onde = {n: [t['arq'], t['pos'], [int(x) for x in t['dims']], t['tipo']] for n, t in tabs._insp_pesos(tabs._insp_modelos()[nome]['id']).items() if re.fullmatch(r'per_layer_token_embd\.weight|blk\.\d+\.ple_(key|value)\.weight', n)}
    if not PL_UMA.acquire(blocking=False):
        pv.fim('Já há uma leitura em andamento. Espere alguns segundos.')
    try:
        p = subprocess.run([*PL_NICE, sys.executable, '-X', 'utf8', '-B', os.path.join(PL_PASTA, 'ple_query.py'), os.path.dirname(tabs._insp_arq(nome, 'card')),
                            os.path.join(PL_GUARDA, 'draws', nome + '.json'), texto], env=dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4'), input=json.dumps(onde), capture_output=True, timeout=90, text=True, encoding='utf-8')
    except subprocess.TimeoutExpired:
        pv.fim('A leitura passou de 90 segundos e foi parada. O disco está ocupado.')
    finally:
        PL_UMA.release()
    if p.returncode:
        pv.fim(([l for l in p.stderr.split('\n') if l.strip()] or [f'código {p.returncode}'])[-1][:300])
    r = dict(json.loads(p.stdout.strip().split('\n')[-1]), texto=texto, modelo=nome, quando=time.strftime('%d/%m %H:%M'))
    a = os.path.join(PL_GUARDA, 'last', nome + '.json')
    os.makedirs(os.path.dirname(a), exist_ok=True)
    with open(a + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(r, f, ensure_ascii=False)
    os.replace(a + '.tmp', a)
    return r


def ple_reader_rotas():
    return {'ple_reader_estado': ple_reader_r_estado, 'ple_reader_ler': ple_reader_r_ler}


def ple_reader_ligar(srv):
    srv.SEM_TRAVA.update(ple_reader_rotas())
    srv.SO_DONO.add('ple_reader_ler')


# ===== layer_translator (27/12) =====
"""Layer translator tab: the person writes a sentence and sees which word each layer of Qwen4 would already say, next to the reading without the translator.
The work is done by layer_translator/translator_run.py. Reading the sentence and collecting states use the test engine of the Attention heads tab (_ah), with the reservation
held; no weight is written and the main model is not used. Training and translating are only math, in another process, at the lowest priority."""
LT_ABA = 'layer_translator'
MT_JOB[LT_ABA] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'tipo': ''}


def _lt():
    from layer_translator import translator_run
    return translator_run


def _lt_passo(o, n, de, i=0):
    MT_JOB[LT_ABA].update(passo={'engine': f'ligando o motor à parte: {n} s de cerca de 110', 'texts': 'montando os textos', 'sentence': 'lendo a frase'}.get(o) or f'lendo os textos: bloco {n + 1} de {de}, texto {i}',
                          pct=min(95, int(n * 95 / 110)) if o == 'engine' else round(100 * n / de) if de else 0)


def _lt_coleta():
    a, r = _ah(), _lt()
    try:
        porque = r.gather(a, _lt_passo)
    except r.Stopped:
        pv.fim('Parado. Os blocos inteiros estão guardados.')
    except a.Refused as e:
        pv.fim(str(e))
    if porque:
        pv.fim(f'A coleta parou: {porque}. O que foi lido está guardado.')


def _lt_treina(modelo):
    """In another process: called by _mt_processo."""
    _lt().train(modelo)


def _lt_traduz(i):
    MT_JOB[LT_ABA].update(passo='traduzindo camada por camada', pct=0)
    p = subprocess.run(['nice', '-n', '19', sys.executable, '-B', '-c', 'import sys; from layer_translator import translator_run as r; r.translate(*sys.argv[1:])', i, _ah().MODEL], capture_output=True, text=True, encoding='utf-8',
                       cwd=os.path.dirname(os.path.abspath(__file__)), env=dict(os.environ, OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', PYTHONIOENCODING='utf-8'))
    if p.returncode:
        pv.fim('A tradução não terminou: ' + (p.stderr.strip().splitlines() or [f'código {p.returncode}'])[-1][:300])


def _lt_le(texto, pergunta):
    a, r = _ah(), _lt()
    try:
        i = r.read(a, texto, pergunta, _lt_passo)
    except r.Stopped:
        pv.fim('Parado.')
    except a.Refused as e:
        pv.fim(str(e))
    _lt_traduz(i)


def _lt_motor(fn, tipo, oque):
    """A job that starts the separate engine: with the reservation, and only with no edited weights."""
    s = _dr_sessao()
    if s is not None and s.est.get('editados'):
        pv.fim('Há pesos editados no painel. Restaure tudo antes: a leitura usa o arquivo original e a placa precisa estar livre.')
    return pv.iniciar(MT_JOB[LT_ABA], fn, 'Tradutor por camada', oque, antes=lambda: MT_JOB[LT_ABA].update(tipo=tipo), passo='começando')


def _lt_conta(fn, tipo, passo):
    """A job that is only math: without the weights reservation."""
    r = _mt_leitura(LT_ABA, 'Tradutor por camada', fn, passo)
    MT_JOB[LT_ABA]['tipo'] = tipo
    return r


def _lt_parado():
    if MT_JOB[LT_ABA]['rodando']:
        pv.fim('Espere o trabalho em andamento terminar.')


def _lt_espaco(gb):
    livre = _lt().situation()['free_gb']
    if livre < gb + 10:
        pv.fim(f'Falta espaço no disco: isto ocupa {gb:.1f} GB e há {livre:.0f} GB livres. Deixe pelo menos 10 GB de folga.'.replace('.', ',', 1))


def layer_translator_r_estado(_, q):
    r, a, s = _lt(), _ah(), _dr_sessao()
    outro = os.path.realpath(str(getattr(s, 'modelo', '') or a.MODEL)) if s else ''
    tudo = r.listed()
    return {'job': dict(MT_JOB[LT_ABA]), 'ligado': a.state['on'], 'modelo': re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', os.path.basename(a.MODEL)), 'marca': r.stamp(), 'prep': r.situation(),
            'outro': re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(outro)) if outro and outro != os.path.realpath(a.MODEL) else '',
            'guardados': [{'id': x['id'], 'texto': x['text'], 'pergunta': x['chat'], 'marca': x['stamp']} for x in tudo]}


def layer_translator_r_abrir(_, q):
    return next((x for x in _lt().listed() if x['id'] == q.get('id')), None) or pv.fim('Esta leitura não existe mais.')


def layer_translator_r_ler(_, q):
    _lt_parado()
    r, texto, pergunta = _lt(), str(q.get('texto') or '').strip(), bool(q.get('pergunta'))
    if len(texto.split()) < 2:
        pv.fim('Escreva pelo menos duas palavras.')
    if len(texto) > 1600:
        pv.fim(f'A frase tem {len(texto)} caracteres; o limite é 1600, o tamanho dos textos em que o tradutor aprendeu.')
    if not r.trained():
        pv.fim('Ainda não há tradutores. No cartão Preparar, clique em Treinar os tradutores.')
    velha = r.same(texto, pergunta)
    if velha:                                                    # the same sentence gives the same states: the engine is not started again
        if any(x['id'] == velha and x['stamp'] == r.stamp() for x in r.listed()):
            return {'ok': True, 'ja': velha}
        return _lt_conta(lambda: _lt_traduz(velha), 'ler', 'traduzindo camada por camada')
    return _lt_motor(lambda: _lt_le(texto, pergunta), 'ler', 'ler uma frase')


def layer_translator_r_coletar(_, q):
    _lt_parado()
    p = _lt().situation()
    if p['texts'] and p['blocks'] >= p['blocks_all']:
        pv.fim('Todos os textos já foram lidos.')
    _lt_espaco(.0336 * (p['blocks_all'] - p['blocks'] or 117))
    return _lt_motor(_lt_coleta, 'coletar', 'coletar estados de textos')


def layer_translator_r_treinar(_, q):
    _lt_parado()
    r = _lt()
    p = r.situation()
    if p['states'] < r.LEAST:
        pv.fim(f'Há {p["states"]} textos lidos; para treinar são precisos pelo menos {r.LEAST}. Continue a coleta antes.')
    if p['trained'] == p['states'] and p['report'].get('complete'):
        pv.fim('Os tradutores já usam todos os textos lidos.')
    if getattr(os, 'getloadavg', lambda: (0,))()[0] > 8:
        pv.fim('A máquina está ocupada com outra conta. Tente daqui a pouco.')
    _lt_espaco(1.4)
    return _lt_conta(lambda: _mt_processo(LT_ABA, '_lt_treina', _ah().MODEL), 'treinar', 'treinando um tradutor por camada')


def layer_translator_r_parar(_, q):
    J = MT_JOB[LT_ABA]
    if not J['rodando']:
        pv.fim('Nada em andamento.')
    if J['tipo'] == 'treinar':
        tabs.model_inspection_JOB['parou'] = True
        if tabs.model_inspection_JOB['proc']:
            tabs.model_inspection_JOB['proc'].terminate()
    else:
        _lt().STOP.set()
        if J['passo'].startswith('ligando'):                     # the engine belongs to the other tab: only touch its notice if this tab is the one starting it
            _ah().STOP.set()
    return {'ok': True}


def layer_translator_rotas():
    return {'layer_translator_estado': layer_translator_r_estado, 'layer_translator_abrir': layer_translator_r_abrir, 'layer_translator_ler': layer_translator_r_ler,
            'layer_translator_coletar': layer_translator_r_coletar, 'layer_translator_treinar': layer_translator_r_treinar, 'layer_translator_parar': layer_translator_r_parar}


def layer_translator_ligar(srv):
    srv.SEM_TRAVA.update(layer_translator_rotas())
    srv.SO_DONO.update({'layer_translator_ler', 'layer_translator_coletar', 'layer_translator_treinar', 'layer_translator_parar'})


# ===== circuit_maker (27/12) =====
"""Make a circuit tab: the person builds a recipe that mixes feelings for a goal, sees by calculation how long it lives, and puts it to work on a request.
The math is in circuit_maker/mixtures.py and duality.py; it is run by circuit_maker/circuit_run.py. Without a push the loaded model answers; with a push, and for comparing,
the separate engine of the Attention heads tab does. When the person is the judge, the reservation is released while they think. Runs in circuit_maker/runs, their recipes in recipes.json,
feeling vectors in vectors (generated once, from the states captured on 26/12)."""
CM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'circuit_maker')
CM_ESTADOS = os.environ.get('PESOS_FEELINGS') or os.path.join(CM_PASTA, 'states')       # states.npy [360 short stories, 40 layers, 8192] and stories.json, from Qwen4
CM_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
CM_SRV = None
MT_JOB['circuit_maker'] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}


def _cm():
    import importlib
    _cv()                                                        # circuit_run uses the creativity_run of the Creativity tab
    if CM_PASTA not in sys.path:
        sys.path.append(CM_PASTA)
    return importlib.import_module('circuit_run')


def _cm_certo(fn, *a, **k):
    """Whatever is wrong with the recipe or the request goes to the page as is."""
    try:
        return fn(*a, **k)
    except _cm().Bad as e:
        pv.fim(str(e))


def _cm_vetores(pasta, saida):
    """Runs in a separate process: reads 0.5 GB from disk and writes 26 MB."""
    sys.path.append(CM_PASTA)
    import feel_vectors
    feel_vectors.make(pasta, saida, lambda k, n: print('passo', k, n, flush=True))


def circuit_maker_r_receitas(_, q):
    c = _cm()
    return {'prontas': c.shipped(), 'minhas': c.mine(), 'sentimentos': c.FEELINGS, 'ligados': c.LINKS, 'fracos': c.FAINT, 'teto': c.duality.longest(), 'morre': c.duality.FLOOR}


def circuit_maker_r_conta(_, q):
    """Math only: the life of the recipe with three feeds. What is missing in it comes back in 'erro'."""
    c, r = _cm(), {'erro': '', 'vidas': [], 'par': None}
    try:
        x = c.clean(q.get('receita'))
        r['vidas'] = c.lives(x)
        camada = q.get('camada')
        if x['brake'] and camada in c.fv.layers(c.VECTORS):
            d = c.fv.load(c.VECTORS, camada)[0]
            a, b = d[x['drive']], d[x['brake']]
            r['par'] = round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 2)
        c.dies(x)
    except c.Bad as e:
        r['erro'] = str(e)
    return r


def circuit_maker_r_guardar(_, q):
    c = _cm()
    r = _cm_certo(lambda: c.dies(c.clean(q.get('receita'))))
    _cm_certo(c.save, r)
    return {'ok': True, 'nome': r['name']}


def circuit_maker_r_apagar(_, q):
    _cm().forget(str(q.get('nome') or ''))
    return {'ok': True}


def circuit_maker_r_estado(_, q):
    c, compara = _cm(), str(q.get('comparar')) == '1'
    todas = [r for r in c.every() if r['compare'] == compara]
    r = next((x for x in todas if x['id'] == q.get('id')), todas[0] if todas else None)
    if r and r['status'] == 'running' and not CM_JOB['rodando']:      # the panel restarted midway
        r['status'] = 'stopped'
    marca = r and f"{r['id']}.{r['rev']}.{r['status']}"
    return {'job': dict(CM_JOB), 'marca': marca, 'rodada': None if marca == q.get('tem') else r, 'guardados': [{'id': x['id'], 'nome': x['recipe']['name'], 'pedido': x['ask'][:60]} for x in todas[:60]],
            'vetores': {'camadas': c.fv.layers(c.VECTORS), 'estados': os.path.exists(os.path.join(CM_ESTADOS, 'states.npy')), 'job': dict(MT_JOB['circuit_maker'])}, 'ligado': _ah().state['on']}


def circuit_maker_r_vetores(_, q):
    if not os.path.exists(os.path.join(CM_ESTADOS, 'states.npy')):
        pv.fim('Os estados dos sentimentos não estão nesta máquina.')
    return _mt_leitura('circuit_maker', 'sentimentos', lambda: _mt_processo('circuit_maker', '_cm_vetores', CM_ESTADOS, _cm().VECTORS), 'lendo as 360 historinhas')


def _cm_segue(r, antes=lambda: None):
    c, h, s = _cm(), _ah(), _dr_sessao()
    if r['engine'] == 'loaded' and s is None:
        pv.fim('Nenhum modelo carregado. Carregue o modelo antes.')
    if r['engine'] == 'aside' and s is not None and s.est.get('editados'):
        pv.fim('Há pesos editados no painel. Com o empurrão, quem responde é um motor à parte, com o arquivo original. Restaure tudo antes, ou rode sem o empurrão.')

    def faz():
        diz = lambda t: CM_JOB.update(passo=t)
        try:
            with c.door(r, CM_SRV._api(), h, diz) as motor:
                c.advance(r, motor, diz, lambda: c.cr.STOP.is_set() or h.STOP.is_set() and r['engine'] == 'aside')
        except c.cr.Stopped:
            pv.fim('Parado.')
        except (c.Bad, h.Refused) as e:
            pv.fim(str(e))

    def comeca():
        c.cr.STOP.clear()
        antes()
        r['status'] = 'running'
        c.keep(r)
    return dict(pv.iniciar(CM_JOB, faz, 'Criar circuito', f"circuito {r['recipe']['name']}", antes=comeca, passo='começando'), id=r['id'])


def circuit_maker_r_rodar(_, q):
    c, compara, empurra = _cm(), bool(q.get('comparar')), bool(q.get('empurrao'))
    try:
        camada, forca = int(q.get('camada') or 0), float(q.get('forca') or 0)
    except ValueError:
        pv.fim('Escolha a camada e a força do empurrão.')
    fora = compara or empurra
    r = _cm_certo(lambda: c.new(c.clean(q.get('receita')), q.get('pedido'), q.get('prova'), q.get('certa'), empurra, camada, forca, compara, re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', os.path.basename(_ah().MODEL)) if fora else ''))
    return _cm_segue(r)


def _cm_rodada(q):
    return next((r for r in _cm().every() if r['id'] == q.get('id')), None) or pv.fim('Esta rodada não existe mais.')


def circuit_maker_r_julgar(_, q):
    c, r, e = _cm(), _cm_rodada(q), str(q.get('acontecimento') or '')
    if r['status'] != 'waiting':
        pv.fim('Esta rodada não está esperando você julgar.')
    if e and e not in [r['recipe']['adored'], *(x['name'] for x in r['recipe']['events'])]:
        pv.fim('Este acontecimento não é da receita.')
    return _cm_segue(r, lambda: c.feed(r, r['arms'][r['at']], e))


def circuit_maker_r_seguir(_, q):
    r = _cm_rodada(q)
    if r['status'] == 'done':
        pv.fim('Esta rodada já terminou.')
    return _cm_segue(r)


def circuit_maker_r_parar(_, q):
    if CM_JOB['rodando']:                                        # the separate engine belongs to the other tab: only touch its notice if this tab is the one running
        _cm().cr.STOP.set()
        if CM_JOB['passo'].startswith('ligando'):
            _ah().STOP.set()
    return {'ok': True}


def circuit_maker_rotas():
    return {'circuit_maker_' + n: f for n, f in (('receitas', circuit_maker_r_receitas), ('conta', circuit_maker_r_conta), ('guardar', circuit_maker_r_guardar), ('apagar', circuit_maker_r_apagar),
            ('estado', circuit_maker_r_estado), ('vetores', circuit_maker_r_vetores), ('rodar', circuit_maker_r_rodar), ('julgar', circuit_maker_r_julgar), ('seguir', circuit_maker_r_seguir), ('parar', circuit_maker_r_parar))}


def circuit_maker_ligar(srv):
    global CM_SRV
    CM_SRV = srv
    srv.SEM_TRAVA.update(circuit_maker_rotas())
    srv.SO_DONO.update('circuit_maker_' + n for n in ('guardar', 'apagar', 'vetores', 'rodar', 'julgar', 'seguir', 'parar'))


# ===== subject_map (27/12) =====
"""Subjects tab (27/12): which experts the loaded model picks in each subject, measured on it. The page is still trace/subjects.html.
The reading is done by subject_map/subject_scan.py, with the reader of the Activation trace tab (memory only, nothing is written to the weights); the map is built by subject_build.py.
One map per model, in subject_map/mapas: the name of one model never appears on the experts of another."""
SM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'subject_map')
SM_MAPAS = os.path.join(SM_PASTA, 'mapas')
SM_VELHOS = os.path.join(SM_PASTA, 'old')
SM_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
SM_MOLDES = ('Explique o que é {}.', 'Me dê três fatos sobre {}.', 'Escreva uma frase curta usando a expressão {}.')
SM_PALAVRAS, SM_SEG = 16, .55                                   # words written per text; seconds per word, measured in the Activation trace tab
SM_PARA, SM_PROC, SM_GUARDA = threading.Event(), {'p': None}, {}
subject_map_SRV = None


def _sm_nome(arq):
    return re.sub(r'-\d{5}-of-\d{5}|\.gguf$', '', os.path.basename(arq))


def _sm_arq(nome, fim):
    return os.path.join(SM_MAPAS, nome + fim)


def _sm_mapas():
    """{model: map file}. The old Flash-Next map is valid until someone measures that model again."""
    sai = {}
    for p in (SM_VELHOS, SM_MAPAS):
        for a in sorted(glob.glob(os.path.join(p, '*.json'))):
            if not a.endswith('.plano.json'):
                sai[os.path.basename(a)[:-5]] = a
    return sai


def _sm_mapa(nome):
    a = _sm_mapas().get(nome)
    if not a:
        return None
    marca = os.stat(a).st_mtime_ns
    if SM_GUARDA.get('a') != (a, marca):
        with open(a, encoding='utf-8') as f:
            SM_GUARDA.update(a=(a, marca), mapa=json.load(f))
    return SM_GUARDA['mapa']


def _sm_carregado():
    """(name, why it cannot be measured) of the loaded model."""
    s = _dr_sessao()
    if s is None:
        return '', 'Nenhum modelo carregado.'
    nome = _sm_nome(s.modelo)
    if not any('ffn_gate_inp.' in n for n in s.tensores):
        return nome, 'Este modelo não tem especialistas: não há o que mapear.'
    if s.motor != 'gufo':
        return nome, 'As escolhas do modelo só podem ser lidas quando ele roda no gufo.'
    return nome, ''


def _sm_rotulos():
    """{"layer,expert": subject} of the loaded model; empty if it was not measured."""
    m = _sm_mapa(_sm_carregado()[0])
    return {f'{c[3]},{c[4]}': m['nomes'][c[2]] for c in m['cel']} if m else {}


def _sm_lista(texto):
    """subject: topic, topic, topic (one subject per line)"""
    sai = {}
    for l in str(texto or '').split('\n'):
        a, _, ts = l.partition(':')
        a, ts = a.strip(), list(dict.fromkeys(t.strip() for t in ts.split(',') if t.strip()))
        if not a and not ts:
            continue
        if not a or len(ts) < 3 or a in sai:
            pv.fim(f'Escreva um assunto por linha, sem repetir, com 3 temas ou mais: “{l.strip()[:60]}”.')
        if len(a) > 30 or len(ts) > 12 or any(len(t) > 80 for t in ts):
            pv.fim(f'Nome do assunto com até 30 letras, até 12 temas, cada um com até 80 letras: “{a[:30]}”.')
        sai[a] = ts
    if not 4 <= len(sai) <= 40:
        pv.fim('Escreva de 4 a 40 assuntos: um só é típico em comparação com os outros.')
    return sai


def _sm_roda_processo(arq, *args):
    p = subprocess.Popen([sys.executable, '-u', '-B', os.path.join(SM_PASTA, arq), *args], cwd=SM_PASTA, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding='utf-8', env=dict(os.environ, PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='6'))
    SM_PROC['p'], ultima = p, ''
    if SM_PARA.is_set():
        p.terminate()
    for l in p.stdout:
        m = re.fullmatch(r'passo (\d+) (\d+)\s*', l)
        if m:
            SM_JOB.update(passo=f'lendo o texto {m[1]} de {m[2]}', pct=min(99, round(100 * int(m[1]) / int(m[2]))))
        elif l.strip():
            ultima = l.strip()
    if p.wait():
        pv.fim('Parado. O que já foi lido ficou guardado: Medir continua daqui.' if SM_PARA.is_set() else 'A leitura parou: ' + (ultima[:300] or f'código {p.returncode}'))


def _sm_plano(nome):
    try:
        with open(_sm_arq(nome, '.plano.json'), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _sm_mede(nome):
    plano, lido = _sm_arq(nome, '.plano.json'), _sm_arq(nome, '.jsonl')
    _sm_roda_processo('subject_scan.py', plano, lido)
    SM_JOB.update(passo='montando o mapa', pct=99)
    _sm_roda_processo('subject_build.py', plano, lido, _sm_arq(nome, '.json'))
    for a in (plano, lido):                                    # the reading is kept, out of the way of the next measurement
        os.replace(a, a + '.feito')


def subject_map_r_estado(_, q):
    nome, nao = _sm_carregado()
    p = _sm_plano(nome) if nome and not nao else None
    feitos = 0
    if p and os.path.exists(_sm_arq(nome, '.jsonl')):
        with open(_sm_arq(nome, '.jsonl'), 'rb') as f:
            feitos = f.read().count(b'\n')
    with open(os.path.join(SM_PASTA, 'subjects.json'), encoding='utf-8') as f:
        sugere = json.load(f)
    return {'job': dict(SM_JOB), 'carregado': nome, 'nao': nao, 'mapas': {n: os.stat(a).st_mtime_ns for n, a in _sm_mapas().items()}, 'falta': [feitos, len(p['texts'])] if p else None,
            'lista': '\n'.join(f'{a}: {", ".join(ts)}' for a, ts in (p['lista'] if p else sugere).items()), 'moldes': len(SM_MOLDES), 'segundos': SM_PALAVRAS * SM_SEG}


def subject_map_r_ler(_, q):
    return {'mapa': _sm_mapa(str(q.get('modelo') or '')) or pv.fim('Este modelo ainda não foi medido.')}


def subject_map_r_medir(_, q):
    lista = _sm_lista(q.get('lista'))
    nome, nao = _sm_carregado()
    if nao:
        pv.fim(nao)
    s = _dr_sessao()
    if s.est.get('editados'):
        pv.fim('Há pesos editados no painel. Restaure tudo antes: o mapa é do modelo original.')
    portao = next(t for n, t in s.tensores.items() if 'ffn_gate_inp.weight' in n)
    camadas = 1 + max(int(n.split('.')[1]) for n in s.tensores if n.startswith('blk.'))
    temas = [(a, t) for a, ts in lista.items() for t in ts]
    plano = {'model': nome, 'when': time.strftime('%d/%m %H:%M'), 'layers': camadas, 'experts': portao['dims'][1], 'tokens': SM_PALAVRAS, 'subjects': list(lista), 'lista': lista,
             'texts': [[a, m.format(t)] for a, t in temas for m in SM_MOLDES], 'themes': [i for i in range(len(temas)) for _ in SM_MOLDES]}

    def antes():
        SM_PARA.clear()
        os.makedirs(SM_MAPAS, exist_ok=True)
        velho = _sm_plano(nome)
        if velho and velho['texts'] == plano['texts'] and velho['tokens'] == plano['tokens']:
            return                                             # the same measurement: continues from where it stopped
        if os.path.exists(_sm_arq(nome, '.jsonl')):
            os.remove(_sm_arq(nome, '.jsonl'))
        with open(_sm_arq(nome, '.plano.json'), 'w', encoding='utf-8') as f:
            json.dump(plano, f, ensure_ascii=False)
    return pv.iniciar(SM_JOB, lambda: _sm_mede(nome), 'Assuntos', 'medindo os assuntos', antes=antes, passo='achando onde o motor guarda as escolhas')


def subject_map_r_parar(_, q):
    if SM_JOB['rodando']:
        SM_PARA.set()
        if SM_PROC['p'] and SM_PROC['p'].poll() is None:
            SM_PROC['p'].terminate()
    return {'ok': True}


def subject_map_rotas():
    return {'subject_map_estado': subject_map_r_estado, 'subject_map_ler': subject_map_r_ler, 'subject_map_medir': subject_map_r_medir, 'subject_map_parar': subject_map_r_parar}


def subject_map_ligar(srv):
    global subject_map_SRV
    subject_map_SRV = srv
    srv.SEM_TRAVA.update(subject_map_rotas())
    srv.SO_DONO.update({'subject_map_medir', 'subject_map_parar'})


# ===== family_effect (27/12) =====
"""Which tensor types the engine obeys in the loaded model (27/12). It lives in the Effect test tab; it is used by the Weight editor ("no effect" label), the Damage
map and Compare and repair. Until 27/12 the table measured on Flash-Next was used for all models; it marked ple_key as having no effect, and on Qwen4 that tensor breaks the answer.
Swaps one tensor per type with the one from another layer (no twin: flips the sign), asks, puts it back and checks the bytes. One table per model."""
FE_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'family_effect')
FE_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
FE_GUARDA = {}
FE_COISAS = ('parafusos', 'botões', 'moedas', 'pregos', 'chaves', 'pilhas', 'sementes', 'agulhas')
FE_CORES = ('azuis', 'verdes', 'pretos', 'brancos', 'cinzas')


def _fe_nome(s):
    return re.sub(r'-\d{5}-of-\d{5}|\.gguf$', '', os.path.basename(s.modelo)) if s else ''


def _fe_perguntas():
    """Four short ones and one of more than 2,052 pieces of text: some tensors only work on long text (the Qwen4 indexer)."""
    linhas = [f'A caixa {i} guarda {FE_COISAS[i * 5 % 8]} {FE_CORES[i * 3 % 5]}.' for i in range(1, 241)]
    return _mt_perguntas('Qual é a capital da Austrália? Responda em uma frase.\nQuanto é 17 vezes 23? Mostre a conta.\nExplique em três frases por que o céu é azul.\n'
                         'O texto diz: "Marta guardou a chave azul na gaveta e a verde no armário." Onde está a chave verde?') + [{'p': '\n'.join(linhas) + '\n\nO que a caixa 137 guarda?', 'certa': []}]


def _fe_tabela():
    """{tensor type: True or False} for the loaded model. Empty = not measured, and nothing is hidden."""
    s = getattr(diff_repair_SRV or method_tools_SRV, 'SES', {}).get('s')          # the panel may not have connected the tabs yet
    return {k: v['efeito'] for k, v in _fe_le(_fe_nome(s)).items()}


def _fe_le(nome):
    for p in ('tables', 'old'):
        a = os.path.join(FE_PASTA, p, nome + '.json')
        if nome and os.path.exists(a):
            marca = (a, os.stat(a).st_mtime_ns)
            if FE_GUARDA.get('marca') != marca:
                with open(a, encoding='utf-8') as f:
                    FE_GUARDA.update(marca=marca, t=json.load(f))
            return FE_GUARDA['t']
    return {}


def _fe_pecas(s):
    """(type, middle tensor, sibling or None) for each type the panel writes."""
    fams, ruim, sai = {}, _mt_evitar(), []
    for n in s.ende:
        if s.tensores[n]['tipo'] in pv.EDITAVEIS and n not in ruim:
            fams.setdefault(_mt_familia(n), []).append(n)
    for f, ns in sorted(fams.items()):
        ns.sort(key=lambda n: int((re.match(r'blk\.(\d+)\.', n) or [0, -1])[1]))
        n = ns[len(ns) // 2]
        t = s.tensores[n]
        sai.append((f, n, next((x for x in ns if x != n and s.tensores[x]['tipo'] == t['tipo'] and s.tensores[x]['dims'] == t['dims']), None)))
    return sai


def _fe_mede(nome, pecas):
    s, ps, sai = method_tools_SRV.SES['s'], _fe_perguntas(), {}
    os.makedirs(os.path.join(FE_PASTA, 'tables'), exist_ok=True)
    arq = os.path.join(FE_PASTA, 'tables', nome + '.json')
    try:
        with _MtPesos([n for _, n, _ in pecas]) as P:
            FE_JOB['passo'] = 'perguntando ao original, duas vezes'
            orig, de_novo = _mt_pergunta(ps), _mt_pergunta(ps)
            firmes = [(p, a) for p, a, b in zip(ps, orig, de_novo) if not _mt_mudou(a, b)]
            if len(firmes) < 3:
                pv.fim('O original respondeu diferente à mesma pergunta: não dá para medir agora.')
            for k, (f, n, irma) in enumerate(pecas):
                FE_JOB.update(passo=f'{f}: tipo {k + 1} de {len(pecas)}', pct=round(100 * k / len(pecas)))
                t, o = s.tensores[n], s.tensores.get(irma)
                P.poe({n: (irma or -1, (lambda: bytes(pv.amostra_disco(o, 0, o['bytes']))) if irma else (lambda: _mt_escala(t, -1)))}, 'teste de efeito por tipo')
                mudou = any(_mt_mudou(a, _mt_pergunta([p])[0]) for p, a in firmes)          # stops at the first one that changes
                sai[f] = {'tensor': n, 'tipo': t['tipo'], 'como': 'bytes de ' + irma if irma else 'sinal invertido', 'efeito': mudou, 'perguntas': len(firmes), 'quando': time.strftime('%d/%m %H:%M')}
    except _MtParado:
        pv.fim(f'Parado: {len(sai)} de {len(pecas)} tipos medidos. A tabela não mudou.')
    with open(arq + '.tmp', 'w', encoding='utf-8') as g:
        json.dump(sai, g, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)
    method_tools_SRV._diario(evento='efeito por tipo de peça', modelo=nome, tipos=len(sai))


def family_effect_r_estado(_, q):
    s = _dr_sessao()
    nome = _fe_nome(s)
    return {'job': dict(FE_JOB), 'modelo': nome, 'gufo': bool(s and s.motor == 'gufo'), 'tipos': len(_fe_pecas(s)) if s else 0, 'tabela': _fe_le(nome)}


def family_effect_r_iniciar(_, q):
    s = _dr_sessao()
    if s is None or s.motor != 'gufo':
        pv.fim('Esta medida é do motor gufo, com um modelo carregado.')
    nome, pecas = _fe_nome(s), _fe_pecas(s)
    return pv.iniciar(FE_JOB, lambda: _fe_mede(nome, pecas), MT_ABA, 'efeito por tipo de peça', antes=MT_PARA.clear, passo='começando')


def family_effect_r_parar(_, q):
    if FE_JOB['rodando']:
        MT_PARA.set()
    return {'ok': True}


def family_effect_rotas():
    return {'family_effect_estado': family_effect_r_estado, 'family_effect_iniciar': family_effect_r_iniciar, 'family_effect_parar': family_effect_r_parar}


def family_effect_ligar(srv):
    srv.SEM_TRAVA.update(family_effect_rotas())
    srv.SO_DONO.update({'family_effect_iniciar', 'family_effect_parar'})


# ===== edit_tools (27/12) =====
"""Three new engines on top of the test tools (method_tools):
  edit_dose      the same edit at several strengths, always starting from the original; picks the smallest one that reaches the goal and confirms it on held-out questions
  edit_bisect    gained the "caso" type: reduces the edits and then the prompt of a failure, as long as the same failure keeps showing up
  layer_restore  puts the original state back one layer at a time, with the edit on, and measures how much of the first word's margin returns
layer_restore needs the engine with the per-layer stop (GUFO_TAP_DIR) and without MTP; with any other engine, it refuses."""
ET_NOMES = ('edit_dose', 'layer_restore')
MT_JOB.update({f: {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''} for f in ET_NOMES})
MT_RES.update({f: {} for f in ET_NOMES})


def _et_edicao(s, i):
    return next((e for e in _mt_edicoes(s) if e['id'] == i), None) or pv.fim('Escolha uma edição guardada que sirva no modelo carregado.')


# ---------------------------------------------------------------- edit strength

def _ed_dose(t, base, novo, k):
    """base + k * (new - base). At 1 these are the bytes of the edit itself."""
    if k == 1:
        return novo

    def conta(i, n):
        bruto = _mt_fatia(t, base, i, n)
        x, y = pv.para_numeros(t['tipo'], bruto), pv.para_numeros(t['tipo'], _mt_fatia(t, novo, i, n))
        return pv.para_bytes(t['tipo'], (x + np.float32(k) * (y - x)).astype(np.float32), x, bruto)
    return _mt_em_partes(t, conta)


def _ed_doses(texto):
    try:
        v = sorted({float(x.strip(',').replace(',', '.')) for x in re.split(r'[;\s]+', str(texto or '').strip()) if x.strip(',')})
    except ValueError:
        pv.fim('Escreva as intensidades separadas por espaço: 0.25 0.5 1.')
    if not 2 <= len(v) <= 8 or not all(0 < x <= 4 for x in v):
        pv.fim('De 2 a 8 intensidades diferentes, maiores que 0 e até 4.')
    return v


def _ed_conta(R, r, parte):
    """(targets gained, possible targets, correct answers lost, correct answers there were) in one half. A question that is unstable on the original is left out."""
    o, o2 = R['original'], R['repetido']
    firme = [i for i, p in enumerate(R['perguntas']) if p['parte'] == parte and o[i]['certo'] == o2[i]['certo']]
    alvo = [i for i in firme if R['perguntas'][i]['grupo'] == 'alvo' and not o[i]['certo']]
    guarda = [i for i in firme if o[i]['certo']]                    # the controls and the targets the original already got right
    r = {int(k): v for k, v in r.items()}
    return {'ganhou': [i for i in alvo if i in r and r[i]['certo']], 'alvos': alvo, 'perdeu': [i for i in guarda if i in r and not r[i]['certo']], 'guarda': guarda}


def _ed_serve(R, c):
    return bool(c['alvos']) and 100 * len(c['ganhou']) >= R['meta'] * len(c['alvos']) and len(c['perdeu']) <= R['perdas']


def _ed_veredito(R):
    """The rule, fixed before measuring: the smallest dose that reaches the goal and respects the limit on the search half; the held-out half only says yes or no."""
    if 'repetido' not in R:
        return {}
    V = {'doses': [dict(dose=d['dose'], mudou=d['mudou'], **_ed_conta(R, d['r'], 'busca')) for d in R['doses']]}
    if not _ed_conta(R, {}, 'busca')['alvos']:
        return {**V, 'frase': 'sem alvo'}
    V['escolhida'] = next((d['dose'] for d in V['doses'] if d['mudou'] and _ed_serve(R, d)), None)
    if V['escolhida'] is None:
        return {**V, 'frase': 'nenhuma' if len(R['doses']) == len(R['pedidas']) else ''}
    if 'reserva' in R:
        V['reserva'] = c = _ed_conta(R, R['reserva'], 'reserva')
        V['frase'] = 'sem reserva' if not c['alvos'] else 'confirmada' if _ed_serve(R, c) else 'nao confirmou'
    if 'sorteio' in R:
        V['sorteio'] = {p: _ed_conta(R, R['sorteio'], p) for p in ('busca', 'reserva')}
    return V


def _ed_roda(i):
    f, srv = 'edit_dose', method_tools_SRV
    R = MT_RES[f]
    ps, de, feitos = R['perguntas'], len(R['pedidas']) + 4, 0
    with srv.TRAVA:
        s = srv.sessao()
        E, T = _mt_abre(s, i), s.tensores
    disco = lambda n: pv.amostra_disco(T[n], 0, T[n]['bytes'])
    todas = {p: [k for k, x in enumerate(ps) if x['parte'] == p] for p in ('busca', 'reserva')}

    def anota(texto):
        nonlocal feitos
        feitos += 1
        R['veredito'] = _ed_veredito(R)
        _mt_guarda(f)
        MT_JOB[f]['pct'] = round(100 * feitos / de)

    def pergunta(ks):
        return dict(zip(map(str, ks), _mt_pergunta([ps[k] for k in ks])))

    with _MtPesos(E) as P:
        def liga(k, sorteia=False):
            """Turns the edit on at dose k. Returns how many bytes ended up different from the disk: 0 = the dose vanished in rounding."""
            conta = {}

            def bytes_de(n):
                d = disco(n)
                x = _ed_dose(T[n], d, E[n](d), k)
                if sorteia:
                    x = _mt_sorteia(T[n], d, x, zlib.crc32(n.encode()))
                conta[n] = int((np.frombuffer(x, 'u1') != np.frombuffer(d, 'u1')).sum())
                return x
            P.poe({n: ((k, sorteia), lambda n=n: bytes_de(n)) for n in E}, f'intensidade {k:g}' + (', sorteada' if sorteia else ''))
            return sum(conta.values())
        try:
            for nome, texto in (('original', 'perguntando ao original'), ('repetido', 'perguntando de novo ao original (ruído)')):
                _mt_passo(f, texto)
                R[nome] = _mt_pergunta(ps)
                anota(nome)
            if R['veredito'].get('frase') != 'sem alvo':
                for k in R['pedidas']:
                    _mt_passo(f, f'medindo a intensidade {k:g}')
                    mudou = liga(k)
                    R['doses'].append({'dose': k, 'mudou': mudou, 'r': pergunta(todas['busca'])})
                    anota('dose')
                k = R['veredito']['escolhida']
                if k is not None:
                    _mt_passo(f, f'confirmando a intensidade {k:g} nas perguntas reservadas')
                    liga(k)
                    r = pergunta(todas['reserva'])
                    R['reserva'] = r
                    anota('reserva')
                    _mt_passo(f, 'conferindo: a mesma mudança com o sinal sorteado')
                    liga(k, True)
                    r = pergunta(range(len(ps)))
                    R['sorteio'] = r
                    anota('sorteio')
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
    _mt_guarda(f)
    srv._diario(evento='intensidade da edicao', id=R['id'], edicao=i, escolhida=R['veredito'].get('escolhida'), frase=R['veredito'].get('frase'))


def edit_dose_r_iniciar(_, q):
    i, ds = str(q.get('edicao') or ''), _ed_doses(q.get('doses'))
    ps = [dict(p, grupo=g, parte=('busca', 'reserva')[k % 2]) for g, campo in (('alvo', 'alvo'), ('controle', 'controle')) for k, p in enumerate(_mt_perguntas(q.get(campo), True))]
    for g, nome in (('alvo', 'que a edição deve acertar'), ('controle', 'que não podem piorar')):
        if sum(p['grupo'] == g for p in ps) < 2:
            pv.fim(f'Escreva ao menos duas perguntas {nome}: uma para a busca e uma para a reserva.')
    if len({p['p'] for p in ps}) < len(ps):
        pv.fim('A mesma pergunta está nas duas listas.')
    try:
        meta, perdas = float(str(q.get('meta') or 100).replace(',', '.')), int(q.get('perdas') or 0)
    except ValueError:
        pv.fim('A meta e o limite são números.')
    if not 1 <= meta <= 100 or not 0 <= perdas <= 16:
        pv.fim('A meta vai de 1 a 100%; o limite de acertos perdidos, de 0 a 16.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        e, modelo = _et_edicao(s, i), os.path.basename(s.modelo)
    return pv.iniciar(MT_JOB['edit_dose'], lambda: _ed_roda(i), MT_ABA, 'intensidade da edição',
                      lambda: _mt_novo('edit_dose', modelo=modelo, edicao=e['nome'], perguntas=ps, pedidas=ds, meta=meta, perdas=perdas, doses=[], veredito={}))


# ---------------------------------------------------------------- failure case: fewer edits and less prompt

CR_CORTES = (('linhas', r'[^\n]*\n|[^\n]+'), ('frases', r'.*?(?:[.!?;]+\s+|\n+|$)'), ('palavras', r'\s*\S+\s*'))


def _cr_corta(texto, padrao):
    return [x for x in re.findall(padrao, texto, re.S if padrao == CR_CORTES[1][1] else 0) if x]


def _cr_roda(ids, limite):
    f, srv = 'edit_bisect', method_tools_SRV
    R = MT_RES[f]
    with srv.TRAVA:
        s = srv.sessao()
        E, T = [_mt_abre(s, i) for i in ids], s.tensores
    pecas = sorted({n for e in E for n in e})
    with _MtPesos(pecas) as P:
        def liga(ks):
            """The edits ks, in the order they were chosen, one on top of the other starting from the disk."""
            quer = {}
            for n in pecas:
                quais = tuple(k for k in ks if n in E[k])
                if quais:
                    def dados(n=n, quais=quais):
                        x = pv.amostra_disco(T[n], 0, T[n]['bytes'])
                        for k in quais:
                            x = E[k][n](x)
                        return x
                    quer[n] = (quais, dados)
            P.poe(quer, 'caso de falha')

        def falha(texto, ks, papel, de=None):
            liga(ks)
            r = _mt_pergunta([{'p': texto, 'certa': R['falha']}])[0]
            R['passos'].append({'papel': papel, 'edicoes': list(ks), 'tam': len(texto), 'texto': r['texto'], 'falhou': bool(r['certo'])})
            _mt_guarda(f)
            feitos = sum(p['papel'] in ('edicoes', 'prompt') for p in R['passos'])
            _mt_passo(f, MT_JOB[f]['passo'], min(feitos, limite), limite + 1)
            return bool(r['certo'])
        resta = lambda: limite - sum(p['papel'] in ('edicoes', 'prompt') for p in R['passos'])
        todas, texto = list(range(len(E))), R['prompt']
        try:
            _mt_passo(f, 'repetindo o caso inteiro, duas vezes')
            a, b = falha(texto, todas, 'inteiro'), falha(texto, todas, 'repetido')
            _mt_passo(f, 'perguntando ao original')
            R['original_falha'] = falha(texto, [], 'original') if E else None
            if not (a and b):
                R['frase'] = 'instavel' if a or b else 'nao falha'
            else:
                ks = todas
                if R['original_falha']:
                    ks = []                                        # the failure does not come from the edits: only the prompt is left to reduce
                    R.update(achou=[], minimo_edicoes=True)
                elif E:
                    _mt_passo(f, 'procurando as edições que bastam')
                    ks, R['minimo_edicoes'] = _mt_reduz(todas, lambda xs: ((lambda x: (x, float(x)))(falha(texto, xs, 'edicoes'))), lambda k: k, limite)
                    R['achou'] = ks
                R['minimo_prompt'] = True
                for nome, padrao in CR_CORTES:
                    partes = _cr_corta(texto, padrao)
                    if len(partes) < 2:
                        continue
                    if resta() < 1:
                        R['minimo_prompt'] = False
                        break
                    _mt_passo(f, f'cortando o prompt por {nome}')
                    monta = lambda xs: ''.join(partes[x] for x in xs)
                    # a whitespace-only piece does not become a question: it counts as "the failure is gone"
                    fica, R['minimo_prompt'] = _mt_reduz(list(range(len(partes))), lambda xs: (lambda x: (x, float(x)))(bool(monta(xs).strip()) and falha(monta(xs), ks, 'prompt')), lambda k: k, resta())
                    texto = R['curto'] = monta(fica)
                R['curto'] = texto
                _mt_passo(f, 'conferindo o caso menor')
                R['confere'] = falha(texto, ks, 'final')
                R['original_curto'] = falha(texto, [], 'original curto') if ks else None
                R['frase'] = 'reduzido' if R['confere'] else 'instavel'
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
    _mt_guarda(f)
    srv._diario(evento='caso de falha', id=R['id'], edicoes=ids, achou=R.get('achou'), letras=[len(R['prompt']), len(R.get('curto') or R['prompt'])])


def _cr_iniciar(q):
    ids, texto = [str(x) for x in dict.fromkeys(q.get('edicoes') or [])], str(q.get('prompt') or '').strip()
    falha = [x.strip() for x in str(q.get('falha') or '').split(',') if x.strip()][:8]
    if not texto or len(texto) > 6000:
        pv.fim('Escreva o prompt do caso, com até 6.000 letras.')
    if not falha:
        pv.fim('Escreva a palavra que aparece na resposta errada.')
    if len(ids) > 24:
        pv.fim('No máximo 24 edições.')
    try:
        limite = int(q.get('limite') or 40)
    except ValueError:
        pv.fim('O limite é um número.')
    if not 5 <= limite <= 120:
        pv.fim('O limite vai de 5 a 120 conjuntos.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        nomes, modelo = [_et_edicao(s, i)['nome'] for i in ids], os.path.basename(s.modelo)
    return pv.iniciar(MT_JOB['edit_bisect'], lambda: _cr_roda(ids, limite), MT_ABA, 'caso de falha',
                      lambda: _mt_novo('edit_bisect', tipo='caso', modelo=modelo, nomes=nomes, prompt=texto, falha=falha, limite=limite, passos=[]))


# ---------------------------------------------------------------- put the original state back, layer by layer

LR_PRAZO, LR_SORTEIOS, LR_FLUXOS = 120, 3, 3                      # seconds per question; random changes; open layers per stream


def _lr_para(m, camadas):
    tabs.DEP_X['seq'] = max(int(tabs._dep_kv(m['pasta'] + '/status').get('seq') or 0), tabs.DEP_X.get('seq', 0)) + 1
    tabs._dep_grava('control', f'seq {tabs.DEP_X["seq"]}\nop off\n' + (f'stop {",".join(map(str, camadas))}\nwait 60\nphase prompt\n' if camadas else ''))


def _lr_passa(m, texto, camada, troca=None, fluxo=None):
    """One question, stopping at `camada` during the prompt read, on its last word. With `troca`, pastes that state before going on.
    Returns ([(word, log probability)], state of layers 0 to `camada`)."""
    if MT_PARA.is_set():
        raise _MtParado()
    base, sai, estado, visto, passada = int(tabs._dep_kv(m['pasta'] + '/event').get('id') or 0), {}, None, 0, None
    _lr_para(m, [camada])

    def pede():
        try:
            sai['toks'] = measurements.pedir(texto, 1)[1]
        except (Exception, SystemExit) as e:
            sai['erro'] = pv._erro(e)
    quem = threading.Thread(target=pede, daemon=True)
    quem.start()
    manda = lambda i, **k: tabs._dep_grava('command', f'id {i}\n' + ''.join(f'{a} {b}\n' for a, b in k.items()))
    t0, colou = time.time(), False
    try:
        while quem.is_alive():
            if time.time() - t0 > LR_PRAZO:
                pv.fim('O motor não terminou a pergunta a tempo.')
            e = tabs._dep_kv(m['pasta'] + '/event')
            i = int(e.get('id') or 0)
            if i <= max(base, visto) or e.get('kind') != 'stop' or 'time_ms' not in e:
                if e.get('kind') == 'timeout' and i > base:
                    pv.fim('O motor se soltou sozinho no meio da parada.')
                time.sleep(.003)
                continue
            visto = i
            if e.get('error') or e['reason'] == 'refused':
                pv.fim('O motor recusou: ' + (e.get('error') or e['reason']))
            if passada not in (None, e['pass']):
                pv.fim('A pergunta é longa demais: o motor leu ela em mais de uma vez. Use uma mais curta.')
            passada = e['pass']
            b, n = open(m['pasta'] + '/stop.bin', 'rb').read(), struct.calcsize(tabs.DEP_CAB)
            H = np.frombuffer(b, '<f4', m['camadas'] * m['dim'], n).reshape(m['camadas'], m['dim'])[:camada + 1].copy()
            if e['reason'] == 'edited':
                d = m['dim'] // m['fluxos']
                x = slice(None) if fluxo is None else slice(fluxo * d, (fluxo + 1) * d)
                if not np.allclose(H[camada][x], troca[x], rtol=1e-2, atol=1e-2):       # the engine may store it in 16 bits
                    pv.fim('O estado colado não é o que o motor devolveu na leitura.')
                colou = True
                manda(i, do='continue')
            elif troca is None:
                estado = H
                manda(i, do='continue')
            else:
                tabs._dep_grava('inject.bin', troca.astype('<f4').tobytes())
                manda(i, do='edit', op='replace', **({} if fluxo is None else {'streams': 1 << fluxo}))
        if sai.get('erro'):
            pv.fim(sai['erro'])
        if not sai['toks'] or (estado is None and not colou):
            pv.fim('O motor respondeu sem parar na camada pedida.')
        return sai['toks'][0][2], estado
    finally:
        try:
            _lr_para(m, [])
            if quem.is_alive():
                manda(int(tabs._dep_kv(m['pasta'] + '/event').get('id') or 0), do='detach')
        finally:
            quem.join(20)


def _lr_margem(topo, certa, errada):
    """Log probability of the right word minus that of the wrong one. If a word is not in the engine's list, the lowest probability in the list is used (a bound)."""
    d = dict(topo)
    piso = min(d.values())
    return d.get(certa, piso) - d.get(errada, piso)


def _lr_veredito(R):
    """volta[c] = share of the margin recovered by restoring layer c; ganho[c] = what it adds to the layer below.
    Restoring the last layer returns almost everything by construction; that is why the order is by ganho, not by volta."""
    o, e, ms = R.get('m_original'), R.get('m_editado'), R['camadas']
    if o is None or e is None or not ms or not o - e:
        return {}
    volta = [(x - e) / (o - e) for x in ms]
    ganho = [v - (volta[k - 1] if k else 0) for k, v in enumerate(volta)]
    return {'volta': volta, 'ganho': ganho, 'ordem': sorted(range(len(ms)), key=lambda k: -ganho[k]),
            'sorteio': [(x - e) / (o - e) for x in R.get('sorteio') or []], 'fluxos': {c: [(x - e) / (o - e) for x in v] for c, v in (R.get('fluxos') or {}).items()},
            'nada': None if R.get('m_mesmo') is None else (R['m_mesmo'] - e) / (o - e)}


def _lr_roda(i, m, principal):
    f, srv = 'layer_restore', method_tools_SRV
    R, C, texto = MT_RES[f], m['camadas'], MT_RES[f]['pergunta']
    if principal:
        _mt_passo(f, 'fechando o modelo para os outros programas')
        tabs.debugger_SRV.DEPURANDO = True
        tabs.debugger_SRV.sandbox.fechar('repor por camada')
    with srv.TRAVA:
        s = srv.sessao()
        E, T = _mt_abre(s, i), s.tensores
    de, feitos = C + LR_SORTEIOS + LR_FLUXOS * m['fluxos'] + 4, 0

    def mede(*a, **k):
        nonlocal feitos
        r = _lr_passa(m, texto, *a, **k)
        feitos += 1
        MT_JOB[f]['pct'] = min(99, round(100 * feitos / de))
        return r

    def margem(*a, **k):
        return _lr_margem(mede(*a, **k)[0], R['certa'], R['errada'])
    with _MtPesos(E) as P:
        try:
            _mt_passo(f, 'guardando o estado de cada camada no original')
            to, Ho = mede(C - 1)
            to2, _ = mede(C - 1)
            _mt_passo(f, 'guardando o estado de cada camada com a edição')
            P.poe({n: ('E', lambda n=n: E[n](pv.amostra_disco(T[n], 0, T[n]['bytes']))) for n in E}, 'repor por camada')
            te, He = mede(C - 1)
            melhor = lambda t: max(t, key=lambda x: x[1])[0]
            R.update(certa=melhor(to), errada=melhor(te), distancia=[float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9)) for a, b in zip(Ho, He)])
            if R['certa'] == R['errada']:
                R['frase'] = 'mesma palavra'
            else:
                R.update(m_original=_lr_margem(to, R['certa'], R['errada']), m_editado=_lr_margem(te, R['certa'], R['errada']),
                         ruido=abs(_lr_margem(to, R['certa'], R['errada']) - _lr_margem(to2, R['certa'], R['errada'])))
                _mt_passo(f, 'conferindo: colar o mesmo estado não pode mudar nada')
                R['m_mesmo'] = margem(C // 2, He[C // 2])
                for c in range(C):
                    _mt_passo(f, f'repondo a camada {c}')
                    R['camadas'].append(margem(c, Ho[c]))
                    R['veredito'] = _lr_veredito(R)
                    _mt_guarda(f)
                ordem, rng = R['veredito']['ordem'], np.random.default_rng(zlib.crc32(R['id'].encode()))
                c = ordem[0]
                R['camada_sorteio'] = c
                for _ in range(LR_SORTEIOS):
                    _mt_passo(f, f'conferindo: mudança sorteada do mesmo tamanho na camada {c}')
                    x = rng.standard_normal(m['dim'])
                    x *= np.linalg.norm(Ho[c] - He[c]) / np.linalg.norm(x)
                    R['sorteio'].append(margem(c, (He[c] + x).astype(np.float32)))
                for c in ordem[:LR_FLUXOS]:
                    _mt_passo(f, f'repondo um fluxo por vez na camada {c}')
                    R['fluxos'][str(c)] = [margem(c, Ho[c], fluxo=k) for k in range(m['fluxos'])]
                R['veredito'] = _lr_veredito(R)
                fim, nada = R['veredito']['volta'][-1], R['veredito']['nada']
                R['frase'] = 'controle falhou' if abs(nada) > .1 else 'depois' if fim < .5 else 'achou'
        except _MtParado:
            R['parada'] = True
        _mt_passo(f, 'devolvendo e conferindo os bytes')
        P.volta()
        R['bytes_fora'] = P.fora
    _mt_guarda(f)
    srv._diario(evento='repor por camada', id=R['id'], edicao=i, pergunta=texto, ordem=(R['veredito'].get('ordem') or [])[:5])


def layer_restore_r_iniciar(_, q):
    i, texto = str(q.get('edicao') or ''), str(q.get('pergunta') or '').strip()
    if not texto or len(texto) > 1500:
        pv.fim('Escreva uma pergunta de até 1.500 letras.')
    m = tabs._dep_motor() or pv.fim('O modelo no ar não sabe parar no meio: ele precisa rodar no motor com a parada por camada.')
    if m['mtp']:
        pv.fim('O modelo está com o rascunho MTP ligado, e com ele a parada não funciona.')
    with method_tools_SRV.TRAVA:
        s = method_tools_SRV.sessao()
        e, modelo = _et_edicao(s, i), os.path.basename(s.modelo)
        if int(s.pid) != m['pid']:
            pv.fim('O motor com a parada por camada não é o do modelo carregado no painel.')
    principal = m['porta'] == tabs.srv_porta()

    def no_fim():
        if principal:
            tabs.debugger_SRV.DEPURANDO = False
    return pv.iniciar(MT_JOB['layer_restore'], lambda: _lr_roda(i, m, principal), MT_ABA, 'repor por camada',
                      lambda: _mt_novo('layer_restore', modelo=modelo, edicao=e['nome'], pergunta=texto, camadas=[], sorteio=[], fluxos={}, veredito={}), no_fim)


def layer_restore_r_estado(_, q):
    m = tabs._dep_motor()
    return {**_mt_estado('layer_restore'), 'motor': bool(m and not m['mtp'])}


# ---------------------------------------------------------------- rotas

def edit_tools_rotas():
    r = {f + '_abrir': (lambda _, q, f=f: _mt_abrir(f, q)) for f in ET_NOMES}
    r.update({f + '_parar': (lambda _, q, f=f: _mt_parar(f)) for f in ET_NOMES})
    r.update(edit_dose_estado=lambda _, q: _mt_estado('edit_dose'), edit_dose_iniciar=edit_dose_r_iniciar, layer_restore_estado=layer_restore_r_estado, layer_restore_iniciar=layer_restore_r_iniciar)
    return r


def edit_tools_ligar(srv):
    srv.SEM_TRAVA.update(edit_tools_rotas())
    srv.SO_DONO.update({'edit_dose_iniciar', 'layer_restore_iniciar'})

# ===== finetune_diff (31 Dec) =====
"""What a fine-tune changed: compares a model on Hugging Face with its base, without downloading either. It does not touch the loaded model.
The comparing is done by finetune_diff/finetune_diff.py (the same program as github.com/Aero-by-AI/finetune-diff), in its own process, which can write only in its folder.
Each comparison lives in finetune_diff/runs/ID: pedido.json (the request), worker.log and report.json (tensor by tensor)."""
FD_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'finetune_diff')
FD_UNIDADE = 'live-weights-finetune-diff'
FD_TRAVA = threading.Lock()                                                      # one start at a time
FD_NOME = re.compile(r'(?:https://(?:huggingface\.co|hf\.co)/)?\w[\w.-]*/\w[\w.-]*(?:@[\w./-]+|/tree/[\w./-]+)?/?')
FD_ORDEM = ('changed', 'not compared', 'not proven', 'older base', 'identical')  # what shows when several tensors share a square
FD_ERROS = (  # as the program says it: as the screen says it
    (r'does not say which model it came from', 'The page of this model does not say which one it came from. Fill in the base.'),
    (r'not found, private, or gated', 'This model was not found, or it is not open.'),
    (r'HTTP 40[13]', 'This model asks for access on the site before it can be read.'),
    (r'has only GGUF files', 'This repository has only GGUF files. Download them and use the Compare and repair tab.'),
    (r'no model\.safetensors', 'This repository does not have the weights in safetensors.'),
    (r'no tensor to compare', 'No part of the two models has the same name. Is the base right?'),
    (r'did not answer', 'The site did not answer. Try again in a while.'),
    (r'does not look like a model address', 'Write the model as owner/name.'))


def _fd_runs(*p):
    return os.path.join(FD_PASTA, 'runs', *p)


def _fd_programa():
    """The names of the parts come from the program itself."""
    import importlib
    if FD_PASTA not in sys.path:
        sys.path.append(FD_PASTA)
    return importlib.import_module('finetune_diff')


def _fd_log(pasta):
    try:
        with open(os.path.join(pasta, 'worker.log'), encoding='utf-8', errors='replace') as f:
            return f.read()[-6000:]
    except OSError:
        return ''


def _fd_erro(pasta):
    dito = re.findall(r'^error: (.+)', _fd_log(pasta), re.M)
    if not dito:
        return 'The comparison stopped before the end.'
    return next((t for r, t in FD_ERROS if re.search(r, dito[-1])), dito[-1][:200])


def _fd_andamento(pasta):
    """(what it is doing, from 0 to 100)"""
    log = _fd_log(pasta)
    k = re.findall(r'compared (\d+) of (\d+)', log)
    if 'the base was updated later' in log:
        return 'Checking earlier versions of the base', 95
    if k:
        return 'Comparing the parts', round(90 * int(k[-1][0]) / max(1, int(k[-1][1])))
    return ('Reading the block maps' if 'block maps' in log else 'Reading the list of files'), 0


def _fd_comparacoes():
    """From the newest to the oldest."""
    sai = []
    for arq in glob.glob(os.path.join(glob.escape(_fd_runs()), '*', 'pedido.json')):
        p, pasta = _dm_json(arq), os.path.dirname(arq)
        if p:
            sit = 'rodando' if _dm_vivo(pasta) else 'pronta' if os.path.exists(os.path.join(pasta, 'report.json')) else 'comecando' if time.time() - p['inicio'] < 8 else 'falhou'
            sai.append({'id': os.path.basename(pasta), 'inicio': p['inicio'], 'modelo': p['modelo'], 'base': p['base'], 'situacao': sit})
    return sorted(sai, key=lambda r: -r['inicio'])


def _fd_resumo(d):
    """The report in rows: one part per row, one layer per square. Square: [result, change, lowest, highest, how many tensors, name]."""
    fd = _fd_programa()
    r = {k: d.get(k) for k in ('model', 'model_commit', 'base', 'base_commit', 'seconds', 'bytes_read', 'other_files', 'history_not_checked', 'without_block_map')}
    ts = d.get('tensors') or {}
    if 'adapter' in d:
        r['adapter'] = {k: d['adapter'].get(k) for k in ('rank', 'alpha')}
        ts = {n: {'result': 'added'} for n in d['adapter']['touches']}
    r['total'], r['conta'], pecas = len(ts), {}, {}
    for n, t in ts.items():
        r['conta'][t['result']] = r['conta'].get(t['result'], 0) + 1
        peca, camada = fd.family(n)
        pecas.setdefault(peca, {}).setdefault('' if camada is None else camada, []).append((n, t))
    r['camadas'] = 1 + max([c for q in pecas.values() for c in q if c != ''], default=-1)
    r['pecas'] = []
    for peca, onde in pecas.items():
        cel = {}
        for c, v in onde.items():
            res = min((t['result'] for _, t in v), key=lambda x: FD_ORDEM.index(x) if x in FD_ORDEM else 0)
            m = [t for _, t in v if t['result'] == res and 'change' in t]
            cel[c] = [res, sorted(t['change'] for t in m)[len(m) // 2] if m else None, min((t.get('lowest', t['change']) for t in m), default=None),
                      max((t.get('highest', t['change']) for t in m), default=None), len(v), v[0][0]]
        r['pecas'].append({'nome': peca, 'que': fd.meaning(peca), 'cel': cel, 'mudou': sum(c[0] not in ('identical', 'not proven') for c in cel.values())})
    r['pecas'].sort(key=lambda p: -sum(c[0] in ('changed', 'added') for c in p['cel'].values()))
    r['versao'] = next(({'commit': t['version'], 'data': t['date']} for t in ts.values() if t.get('version')), None)
    for k in ('only_in_base', 'only_in_tuned'):
        r[k] = {'n': len(d.get(k) or []), 'nomes': (d.get(k) or [])[:12]}
    return r


def finetune_diff_r_estado(_, q):
    todas = _fd_comparacoes()
    viva = next((c for c in todas if c['situacao'] in ('rodando', 'comecando')), None)
    r = {'job': {'rodando': bool(viva)}, 'guardadas': [c for c in todas if c['situacao'] == 'pronta'][:60], 'erro': '', 'res': None, 'id': ''}
    if viva:
        passo, pct = _fd_andamento(_fd_runs(viva['id']))
        r['job'].update(id=viva['id'], modelo=viva['modelo'], passo=passo, pct=pct, segundos=round(time.time() - viva['inicio']))
    elif todas and todas[0]['situacao'] == 'falhou':
        r['erro'], r['erro_modelo'] = _fd_erro(_fd_runs(todas[0]['id'])), todas[0]['modelo']
    aberta = next((c for c in r['guardadas'] if c['id'] == q.get('id')), r['guardadas'][0] if r['guardadas'] else None)
    if aberta:
        r['id'] = aberta['id']
        if q.get('tem') != aberta['id']:
            d = _dm_json(_fd_runs(aberta['id'], 'report.json'))
            r['res'] = _fd_resumo(d) if d else None
    return r


def _fd_lanca(pasta, p):
    """Its own systemd service, at the lowest priority and unable to write outside the folder of this comparison: it reads data from outside."""
    j, x = shlex.join, lambda n: os.path.join(pasta, n)
    prog = [sys.executable, '-B', '-u', os.path.join(FD_PASTA, 'finetune_diff.py'), '--progress', '--json', x('report.json'), *([f'--base={p["base"]}'] if p['base'] else []), '--', p['modelo']]
    with open(x('worker.sh'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join([f'echo $$ > {j([x("worker.pid")])}', f'exec >> {j([x("worker.log")])} 2>&1', 'exec ' + j(prog), '']))
    r = subprocess.run(['systemd-run', f'--unit={FD_UNIDADE}', '--collect', '-q', '-p', f'WorkingDirectory={pasta}', '-p', 'Nice=15', '-p', 'MemoryHigh=3G', '-p', 'NoNewPrivileges=yes',
                        '-p', 'PrivateTmp=yes', '-p', 'ProtectSystem=strict', '-p', 'ProtectHome=read-only', '-p', f'ReadWritePaths={pasta}', '--setenv=PYTHONUTF8=1', '--setenv=OPENBLAS_NUM_THREADS=4',
                        '--setenv=OMP_NUM_THREADS=4', '--setenv=GIT_TERMINAL_PROMPT=0', '/bin/sh', x('worker.sh')], capture_output=True, text=True, timeout=60)
    if r.returncode:
        pv.fim('The previous comparison is still ending. Try again in a moment.' if 'already' in r.stderr else 'The program did not start: ' + r.stderr.strip()[-200:])


def finetune_diff_r_comparar(_, q):
    p = {k: str(q.get(k) or '').strip() for k in ('modelo', 'base')}
    if not p['modelo']:
        pv.fim('Write the model as owner/name.')
    if any(v and not FD_NOME.fullmatch(v) for v in p.values()):
        pv.fim('Write it as owner/name, or paste the address of the page on Hugging Face.')
    with FD_TRAVA:
        if any(c['situacao'] in ('rodando', 'comecando') for c in _fd_comparacoes()):
            pv.fim('There is already a comparison under way.')
        for c in _fd_comparacoes():                                              # the one that failed was already shown: it goes, so that its error does not come back later
            if c['situacao'] == 'falhou':
                shutil.rmtree(_fd_runs(c['id']), ignore_errors=True)
        i = time.strftime('%Y-%m-%d-%H%M%S')
        while os.path.exists(_fd_runs(i)):                                       # two in the same second
            time.sleep(.1)
            i = time.strftime('%Y-%m-%d-%H%M%S')
        pasta = _fd_runs(i)
        os.makedirs(pasta)
        _dm_grava(os.path.join(pasta, 'pedido.json'), dict(p, inicio=time.time()))
        try:
            _fd_lanca(pasta, p)
        except BaseException:
            shutil.rmtree(pasta, ignore_errors=True)
            raise
    return {'ok': True, 'id': i}


def finetune_diff_r_parar(_, q):
    r = next((c for c in _fd_comparacoes() if c['situacao'] == 'rodando'), None)
    if not r:
        pv.fim('Nothing under way.')
    pasta, t0 = _fd_runs(r['id']), time.time()
    pid = _dm_vivo(pasta)
    if pid:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    while _dm_vivo(pasta):
        if time.time() - t0 > 15:
            pv.fim('The comparison has not stopped yet. Try again.')
        time.sleep(.1)
    if not os.path.exists(os.path.join(pasta, 'report.json')):                   # it ended just then: the result stays
        shutil.rmtree(pasta, ignore_errors=True)
    return {'ok': True}


def finetune_diff_rotas():
    return {'finetune_diff_estado': finetune_diff_r_estado, 'finetune_diff_comparar': finetune_diff_r_comparar, 'finetune_diff_parar': finetune_diff_r_parar}


def finetune_diff_ligar(srv):
    srv.SEM_TRAVA.update(finetune_diff_rotas())
    srv.SO_DONO.update({'finetune_diff_comparar', 'finetune_diff_parar'})


# ===== architecture_3d (1 Jan) =====
"""3D architecture: every part of the model as a block in space, layer by layer. The list of parts comes from the header of the GGUF; the color says
what has already been measured about each one, taken from what the other tabs saved for this same file. It only reads files: nothing goes through the model."""
architecture_3d_SRV = None
A3_TRAVA = threading.Lock()
_A3 = {'marca': None, 'pecas': {}, 'curto': None}


def _a3_pecas(meta, ts):
    """The inventory, from the header alone. meta = header keys; ts = {tensor: {'bytes': ...}}. One row per part, in the order of the layers."""
    a = meta.get('general.architecture') or ''

    def g(c):                                                    # a list in the header (one value per layer) counts as not stated
        v = meta.get(f'{a}.{c}')
        return v if isinstance(v, int) else 0
    blocos, cabecas, memoria, canais = g('block_count'), g('attention.head_count'), g('ssm.time_step_rank'), g('hyper_connection.count')
    ngrama = max(0, g('ple.ngram_size') - 1) * g('ple.heads_per_ngram')
    camadas, soltos, pecas = {}, [], []
    for n, t in ts.items():
        m = re.match(r'blk\.(\d+)\.(.+)$', n)
        if m:
            camadas.setdefault(int(m[1]), {})[m[2]] = t
        else:
            soltos.append((n, t))

    def poe(pid, tipo, camada, nomes, tam=None, **mais):
        pecas.append({'id': pid, 'tipo': tipo, 'camada': camada, 'tensores': nomes, 'bytes': tam, 'estado': 1, 'medidas_pesos': {}, 'medidas_uso': {}, 'irmas': [], 'evidencias': [], **mais})
    for c in sorted(camadas):
        resto, L = dict(camadas[c]), f'L{c:02d}'
        previsor = {'previsor': True} if blocos and c >= blocos else {}

        def tira(padrao):
            return [(n, resto.pop(n)) for n in list(resto) if re.search(padrao, n)]

        def junta(pid, tipo, achados, **mais):
            if achados:
                poe(f'{L}.{pid}', tipo, c, [f'blk.{c}.{n}' for n, _ in achados], sum(t['bytes'] for _, t in achados), **previsor, **mais)
            return achados

        def cabeca(tipo, quantas, dentro, achados):
            for h in range(quantas):
                poe(f'{L}.{tipo}.{h}', tipo, c, [f'blk.{c}.{n}' for n, _ in achados], dentro_de=f'{L}.{dentro}', **previsor)
        tem_ssm, tem_atencao = any(n.startswith('ssm_') for n in resto), 'attn_output.weight' in resto
        junta('mixer_block', 'mixer_block', tira(r'^hc_attn'))
        junta('mixer_experts', 'mixer_experts', tira(r'^hc_ffn'))
        if tem_ssm:
            n_mem = resto['ssm_a']['dims'][0] if 'ssm_a' in resto else memoria
            cabeca('memory_head', n_mem, 'memory', junta('memory', 'memory_block', tira(r'^(ssm_|attn_qkv_gate)')))
        if tem_atencao:
            junta('indexer', 'indexer', tira(r'^indexer'))
            cabeca('attention_head', cabecas, 'attention', junta('attention', 'attention_block', tira(r'^attn_')))
        junta('router', 'router', tira(r'^ffn_gate_inp\.weight$'))
        esp = tira(r'^ffn_(gate|up|down)_exps')
        quantos = max((t['dims'][2] for _, t in esp if len(t['dims']) == 3), default=0)
        for e in range(quantos):
            poe(f'{L}.expert.{e}', 'expert', c, [f'blk.{c}.{n}' for n, _ in esp], sum(t['bytes'] for _, t in esp) // quantos, **previsor)
        junta('shared_expert', 'shared_expert', tira(r'shexp'))
        junta('dense', 'dense', tira(r'^ffn_(gate|up|down)\.'))
        extra = junta('ngram', 'ngram_block', tira(r'^(ple_|per_layer_token_embd)'))
        cabeca('ngram_head', ngrama if extra else 0, 'ngram', extra)
        for n, t in resto.items():
            poe(f'{L}.other.{n}', 'other', c, [f'blk.{c}.{n}'], t['bytes'], **previsor)
    for n, t in soltos:
        poe(n, 'word_table' if n.startswith('token_embd') else 'output' if n.startswith('output.') else 'mixer_output' if n.startswith('output_hc')
            else 'ngram_table' if n.startswith(('per_layer_token_embd', 'ple')) else 'other', None, [n], t['bytes'])
    return pecas, canais


def _a3_num(x):
    return None if x is None or not np.isfinite(float(x)) else float(f'{float(x):.4g}')


def _a3_fontes(m):
    """[(tab, reader, file)]: what the other tabs saved for this same model file. Each tab keeps its own rule for "same file"."""
    sai, real = [], os.path.realpath(m['id'])
    nome, tam = next(((n, x['tam']) for n, x in tabs._insp_modelos().items() if os.path.realpath(x['id']) == real), (None, 0))
    for titulo, le, arq in (('Trail map', _a3_rastro, _rm_arq), ('Twin layers', _a3_irmas, _lt_arq)):
        if nome and os.path.exists(arq(nome)):
            sai.append((titulo, lambda p, le=le: le(p, tam), arq(nome)))
    pasta, _ = _lidas().get(real, (None, None))
    if pasta:
        sai.append(('MoE scanner', _a3_varredura, os.path.join(pasta, 'indice.json')))
        ind = _te_arq(os.path.basename(pasta), '.sqlite')
        r = _te_resumo(os.path.basename(pasta))
        if r and r.get('assina') == _te_assina(pasta):
            sai.append(('Words and experts', _a3_palavras, ind))
    a = _ah()
    curto = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(real))
    for r in a.readings():
        if r.get('model') == curto:
            sai.append(('Attention heads, reading', _a3_leitura, os.path.join(a.READINGS, r['id'] + '.json')))
            sai += [('Attention heads, measured', _a3_cabecas, p) for p in sorted(glob.glob(os.path.join(a.MEASURES, glob.escape(r['id']) + '-*.json')))]
    return sai


# ---------------------------------------------------------------- one reader per tab: each yields (part, state 2 or 3, weight measures, measures in use, twins)

def _a3_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def _a3_rastro(p, tam):
    d = _a3_json(p)
    for c in d['camadas'] if d['tam'] == tam else ():
        yield f"L{c['l']:02d}.memory", 2, {'median half-life (tokens)': c['mediana'], 'long-memory heads': c['muito'], 'median alpha norm': c['alfa']}, {}, ()
        for h, meia, mais, menos, a, dt, w in c['h']:
            yield f"L{c['l']:02d}.memory_head.{h}", 2, {'half-life (tokens)': meia, 'half-life with alpha +2': mais, 'half-life with alpha -2': menos, 'a': a, 'dt': dt, 'alpha norm': w}, {}, ()


def _a3_irmas(p, tam):
    d = _a3_json(p)
    for par, achados in d['pares'].items() if d['tam'] == tam else ():
        a, b = map(int, par.split('-'))
        for ea, eb, _ in achados:
            ia, ib = f'L{a:02d}.expert.{ea}', f'L{b:02d}.expert.{eb}'
            yield ia, 2, {}, {}, (ib,)
            yield ib, 2, {}, {}, (ia,)


def _a3_varredura(p):
    pasta, nomes = os.path.dirname(p), {'norma': 'write norm', 'estavel': 'stable rank', 'efetivo': 'effective rank', 'curtose': 'kurtosis', 'absmax': 'largest weight', 'sqnr_int8': 'SQNR at 8 bits (dB)', 'sqnr_int4': 'SQNR at 4 bits (dB)'}
    for c in _a3_json(p)['camadas']:
        um = {}
        for q, chaves in (('escrita', ('norma', 'estavel', 'efetivo')), ('forma', ('curtose', 'absmax')), ('quant', ('sqnr_int8', 'sqnr_int4'))):
            if os.path.exists(E._arq(pasta, q, c)):
                with np.load(E._arq(pasta, q, c)) as z:
                    um.update({k: z[k] for ch in chaves for k in (ch, 'c_' + ch) if k in z.files})
        for e in range(len(um.get('norma', ()))):
            yield f'L{c:02d}.expert.{e}', 2, {n: _a3_num(um[k][e]) for k, n in nomes.items() if k in um}, {}, ()
        comum = {n: _a3_num(np.ravel(um['c_' + k])[0]) for k, n in nomes.items() if 'c_' + k in um}
        if comum:
            yield f'L{c:02d}.shared_expert', 2, comum, {}, ()
    r = os.path.join(pasta, 'roteador.npz')
    if os.path.exists(r):
        with np.load(r) as z:
            z = {k: z[k] for k in z.files}
        for i, c in enumerate(z['camadas']):
            yield f'L{c:02d}.router', 2, {'effective rank': _a3_num(z['efetivo'][i]), 'stable rank': _a3_num(z['estavel'][i]), 'key norm (median)': _a3_num(np.median(z['norma'][i]))}, {}, ()
            for e in range(z['viz'].shape[1]):
                yield f'L{c:02d}.expert.{e}', 2, {'closest key in the layer': f"expert {int(z['viz'][i][e])} (cosine {_a3_num(z['cos'][i][e])})", 'key norm': _a3_num(z['norma'][i][e])}, {}, ()


def _a3_palavras(p):
    import sqlite3
    db = sqlite3.connect(Path(p).absolute().as_uri() + '?mode=ro', uri=True)
    try:
        for c, e, n in db.execute('select layer, expert, count(*) from links where method=1 group by 1, 2'):
            yield f'L{c:02d}.expert.{e}', 2, {'words it writes above chance': n}, {}, ()
    finally:
        db.close()


def _a3_leitura(p):
    d = _a3_json(p)
    for c in d['layers']:
        yield f'L{int(c):02d}.attention', 3, {}, {'read on real text': 'yes'}, ()
        for h in range(d['heads']):
            yield f'L{int(c):02d}.attention_head.{h}', 3, {}, {'read on real text': 'yes'}, ()


def _a3_cabecas(p):
    d = _a3_json(p)
    for h, x in enumerate(d['heads']):
        yield f"L{int(d['layer']):02d}.attention_head.{h}", 3, {}, {'change in the answer with the head removed': _a3_num(x.get('change'))}, ()


# ---------------------------------------------------------------- what the page asks for

def _a3_modelo(q):
    s = _dr_sessao()
    ms = _dr_modelos(s, _dr_do_motor(s))
    m = next((m for m in ms if m['id'] == q.get('modelo')), None) or next((m for m in ms if m['carregado']), None) or next(iter(ms), None)
    return ms, m or pv.fim('No model was found on the disk.')


def _a3_le(m):
    """The parts of a model with what has been measured on top. Read again only when a file changes."""
    marcas, fontes = _dr_marcas(m['id']), _a3_fontes(m)
    marca = hashlib.md5(json.dumps([marcas, [[p, os.stat(p).st_size, os.stat(p).st_mtime_ns] for _, _, p in fontes]]).encode()).hexdigest()[:16]
    with A3_TRAVA:
        if _A3['marca'] == marca:
            return _A3
        meta = {}
        for p, _, _ in marcas:
            meta = {**_pc_escritor().cabecalho(p)[0], **meta}
        lista, canais = _a3_pecas(meta, _dr_tabela(marcas))
        pecas, falhas = {p['id']: p for p in lista}, []
        for titulo, le, arq in fontes:
            quando = titulo + ', ' + time.strftime('%d %b %Y', time.localtime(os.path.getmtime(arq)))
            try:
                for pid, estado, pesos, uso, irmas in le(arq):
                    p = pecas.get(pid)
                    if p is None:
                        continue
                    p['estado'] = max(p['estado'], estado)
                    p['medidas_pesos'].update({k: v for k, v in pesos.items() if v is not None})
                    p['medidas_uso'].update({k: v for k, v in uso.items() if v is not None})
                    p['irmas'] += [i for i in irmas if i not in p['irmas']]
                    if quando not in p['evidencias']:
                        p['evidencias'].append(quando)
            except Exception as e:                               # one bad file does not take the drawing down; the page says which one
                falhas.append(f'{titulo}: {type(e).__name__}: {str(e)[:200]}')
        tipos = list(dict.fromkeys(p['tipo'] for p in lista))
        curto = {'id': m['id'], 'modelo': m['nome'], 'marca': marca, 'canais': canais, 'tipos': tipos, 'falhas': falhas,
                 'pecas': [[p['id'], tipos.index(p['tipo']), -1 if p['camada'] is None else p['camada'], p['estado']] for p in lista]}
        _A3.update(marca=marca, pecas=pecas, curto=curto)
        return _A3


def architecture_3d_r_estado(_, q):
    """Every part with its kind, layer and state. With the mark the page already has, it only answers that nothing changed."""
    try:
        ms, m = _a3_modelo(q)
        d = _a3_le(m)
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error) as e:
        return {'erro': 'The parts of this file could not be listed: ' + (str(e) or type(e).__name__)}
    except SystemExit as e:
        return {'erro': pv._erro(e)}
    if q.get('desde') == d['marca']:
        return {'igual': 1, 'marca': d['marca']}
    return {**d['curto'], 'modelos': [[x['id'], x['nome']] for x in ms]}


def architecture_3d_r_peca(_, q):
    """One part: its tensors, its size and every measure, with the tab and the day it came from."""
    d = _a3_le(_a3_modelo(q)[1])
    return d['pecas'].get(str(q.get('id'))) or pv.fim('Part not found: ' + str(q.get('id')))


def architecture_3d_rotas():
    return {'architecture_3d_estado': architecture_3d_r_estado, 'architecture_3d_peca': architecture_3d_r_peca}


def architecture_3d_ligar(srv):
    global architecture_3d_SRV
    architecture_3d_SRV = srv
    srv.SEM_TRAVA.update(architecture_3d_rotas())
