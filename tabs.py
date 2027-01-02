"""The panel tabs."""
import argparse
import base64
import contextlib
import copy
import ctypes
import difflib
import glob
import hashlib
import itertools
import json
import math
import mmap
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
import zipfile
import zlib
from collections import namedtuple
from pathlib import Path

import numpy as np

import live_weights as pv
import measurements


# ===== answer_edit (was troca.py) =====
"""Answer swap: the owner writes a question and the new answer; the code reads the model's final state
on that question, edits rows of the output matrix so the answer becomes the new one, and measures what else changed.

How it reads the state (h, the vector that multiplies output.weight): the API only returns the 20 most likely tokens, so 17
rare tokens get their row overwritten with "row of the top token + a step in one dimension"; the log-prob difference
between them gives one equation per dimension. The borrowed rows are given back at the end.

The edit is "clean": it raises the new word in the state of the question and stays at zero in the other known states
(library + swaps that are off), so it does not leak. Everything that is on is recomputed together at each change.
"""

answer_edit_SRV = None
T = 'output.weight'
AQUI = os.path.dirname(os.path.abspath(__file__))
answer_edit_PASTA = os.path.join(AQUI, 'answer_edit')
answer_edit_ARQ = os.path.join(answer_edit_PASTA, 'trocas.json')
JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
FILA = pv.Fila('Troca')                # alias for the panel's single reservation (trabalho.py)
MARGEM = 6.0
PASSO = 0.25


# ---------------------------------------------------------------- basics

def _answer_edit_carrega():
    os.makedirs(answer_edit_PASTA, exist_ok=True)
    if os.path.exists(answer_edit_ARQ):
        return json.load(open(answer_edit_ARQ, encoding='utf-8'))
    return {'trocas': [], 'bateria': [], 'base': {}, 'agora': {}, 'seq': 0}


def _answer_edit_salva(d):
    tmp = answer_edit_ARQ + '.tmp'
    json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, answer_edit_ARQ)


def _linha(tok, disco=False):
    with answer_edit_SRV.TRAVA:
        s = answer_edit_SRV.sessao()
        t, _ = s.tensor(T)
        ini, cnt = pv.faixa(t, int(tok), 0)
        x = pv.ler_disco(t, ini, cnt) if disco else pv.ler_faixa(s, T, ini, cnt)
        return np.array(x, np.float64)


def _grava(itens, nota=None, aba='Troca'):
    """itens: [(token, vector)] writes the whole row, which then belongs to the tab (refused if it belongs to another one)."""
    with answer_edit_SRV.TRAVA:
        s = answer_edit_SRV.sessao()
        pv.tomar(s, aba, T, pv.trechos(int(tok) for tok, _ in itens))
        for tok, v in itens:
            v = np.asarray(v, np.float32)
            pv.percorrer(s, T, int(tok), 0, lambda x, v=v: v.copy())
        if nota:
            s.marcar(T, nota)


def _exige(toks, aba='Troca'):
    with answer_edit_SRV.TRAVA:
        pv.exigir(answer_edit_SRV.sessao(), aba, T, pv.trechos(toks))


def _volta(aba, so=None, menos=(), solta=True):
    """Puts the tab's rows back to what is on disk (see posse.devolver)."""
    with answer_edit_SRV.TRAVA:
        pv.devolver(answer_edit_SRV.sessao(), aba, T, None if so is None else pv.trechos(so), pv.trechos(menos), solta)


def _restaura_tudo(aba='Troca'):
    """Everything that belongs to the tab goes back to disk; what belongs to another one stays."""
    _volta(aba)


def _tok(texto):
    r = urllib.request.Request(answer_edit_SRV._api() + '/tokenize', json.dumps({'content': texto}).encode(), pv.cabecalhos())
    return json.load(urllib.request.urlopen(r, timeout=30))['tokens']


def _answer_edit_resp(texto, n=12):
    return measurements.pedir(texto, n)[0].strip()


def _sondas():
    arq = os.path.join(answer_edit_PASTA, 'sondas.json')
    if os.path.exists(arq):
        return [tuple(x) for x in json.load(open(arq))]
    voc = os.path.join(answer_edit_PASTA, 'vocab.json')
    if not os.path.exists(voc):
        pv.fim("answer_edit/vocab.json (the model's token list) is missing; it is needed to choose the probes.")
    v, out = json.load(open(voc)), []
    for i in range(len(v) * 5 // 6, len(v)):
        s = v[i]
        if len(s) >= 7 and s.isascii() and s.isalnum() and _tok(s) == [i]:
            out.append((i, s))
            if len(out) == 17:
                break
    json.dump(out, open(arq, 'w'))
    return out


# ---------------------------------------------------------------- reading the state

def medir(prompt, pos, prog=None, aba='Troca'):
    """(h, top token, its text) at position pos of the answer to prompt, with the weights as they are now."""
    txt, toks = measurements.pedir(prompt, pos + 1)
    if len(toks) < pos + 1:
        pv.fim(f'the answer ended before position {pos}: {txt!r}')
    top = dict(toks[pos][2])
    ref_txt = toks[pos][0]
    ids = _tok(txt)
    ref_id = ids[pos] if len(ids) > pos else _tok(ref_txt)[0]
    sd = _sondas()
    for _, s in sd:
        if s in top:
            pv.fim(f'the probe {s!r} already appears among the answers to this question')
    _exige([i for i, _ in sd], aba)
    minhas = [(i, v) for i, v in ((i, _linha(i)) for i, _ in sd) if not np.array_equal(v, _linha(i, disco=True))]     # probe that the tab itself had edited
    wref = _linha(ref_id)
    (ci, cs), xs = sd[0], sd[1:]
    eqs, ms = [], []
    try:
        _grava([(ci, wref)], 'sonda de estado (linhas emprestadas)', aba)
        wc = _linha(ci)
        fila = [(j, PASSO) for j in range(len(wref))]
        total = len(fila)
        while fila:
            lote, fila = fila[:len(xs)], fila[len(xs):]
            itens = []
            for (j, d), (xi, _) in zip(lote, xs):
                v = wref.copy()
                v[j] += d
                itens.append((xi, v))
            _grava(itens, aba=aba)
            t2 = dict(measurements.pedir(prompt, pos + 1)[1][pos][2])
            if cs not in t2:
                pv.fim('the reference probe dropped out of the 20 most likely tokens')
            for (j, d), (xi, xt) in zip(lote, xs):
                if xt in t2:
                    eqs.append(_linha(xi) - wc)
                    ms.append(t2[xt] - t2[cs])
                elif d > 0.002:
                    fila.append((j, d / 4))
            if prog:
                prog(len(ms) / total)
    finally:
        _volta(aba, so=[i for i, _ in sd], solta=False)
        if minhas:
            _grava(minhas, aba=aba)
    h = np.linalg.lstsq(np.array(eqs), np.array(ms), rcond=None)[0]
    # check: differences between the real top tokens, which were not part of the fit
    erro = 0.0
    for s, lp in list(top.items())[1:6]:
        i = _tok(s)
        if len(i) == 1:
            erro = max(erro, abs((lp - top[ref_txt]) - float((_linha(i[0]) - wref) @ h)))
    return h, int(ref_id), ref_txt, erro


def _estado_arq(eid):
    return os.path.join(answer_edit_PASTA, 'estados', eid + '.npy')


def _guarda_estado(eid, h, info):
    os.makedirs(os.path.join(answer_edit_PASTA, 'estados'), exist_ok=True)
    np.save(_estado_arq(eid), h)
    json.dump(info, open(_estado_arq(eid) + '.json', 'w', encoding='utf-8'), ensure_ascii=False)


def _biblioteca():
    """States that belong to no swap: they serve as 'do not touch here'."""
    out = []
    for a in sorted(glob.glob(os.path.join(answer_edit_PASTA, 'estados', 'b_*.npy'))):
        out.append(np.load(a))
    return out


# ---------------------------------------------------------------- apply

def _answer_edit_aplicar(d, so=None, margem=None):
    """Recomputes from scratch all the swaps that are on (or only those whose id is in `so`) and writes the rows. Returns the touched tokens."""
    ligadas = [t for t in d['trocas'] if (t['id'] in so if so is not None else t.get('ligada'))]
    outras = [t for t in d['trocas'] if t not in ligadas]
    mex = {e['alvo'] for t in ligadas for e in t['estados']}
    alvo_h, alvo_tok, alvo_ref = [], [], []
    for t in ligadas:
        for e in t['estados']:
            alvo_h.append(np.load(_estado_arq(e['id'])))
            alvo_tok.append(e['alvo'])
            alvo_ref.append(e['ref'])
    pres = _biblioteca()
    for t in outras:
        pres += [np.load(_estado_arq(e['id'])) for e in t['estados']]
    disco = {k: _linha(k, disco=True) for k in mex | set(alvo_ref)}
    novo = {k: disco[k].copy() for k in mex}
    if alvo_h:
        A = np.array(alvo_h)
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        pres = [p for p in pres if float((A @ (p / np.linalg.norm(p))).max()) < 0.995]   # the same question cannot be both 'swap' and 'do not touch'
        H = np.array(alvo_h + pres)
        G = H @ H.T
        G += np.eye(len(G)) * 1e-6 * np.trace(G) / len(G)
        V = np.linalg.solve(G, H).T                       # V[:, i] . H[j] = 1 if i == j, else 0
        for i, (h, tk, rf) in enumerate(zip(alvo_h, alvo_tok, alvo_ref)):
            sobe = float((disco[rf] - disco[tk]) @ h) + (margem or MARGEM)
            novo[tk] += V[:, i] * max(sobe, 0.5)
    if novo:
        _grava(list(novo.items()), f'troca de respostas: {len(ligadas)} ligada(s)')
    _volta('Troca', menos=novo, solta=so is None)           # the ones that are off go back to disk; in the middle of a job (so) the port stays closed
    return mex


def _bateria_agora(d, chave):
    d[chave] = {p: _answer_edit_resp(p) for p in d['bateria']}
    for t in d['trocas']:
        d[chave]['T:' + t['id']] = _answer_edit_resp(t['pergunta'])


def _passo(txt, pct=None):
    JOB['passo'] = txt
    if pct is not None:
        JOB['pct'] = int(pct)


def _answer_edit_reaplica():
    try:
        _answer_edit_aplicar(_answer_edit_carrega())                                 # never leave a row half done
    finally:
        _passo('')


def _answer_edit_job(fn, oque, antes=None, quem='Troca'):
    return pv.iniciar(JOB, fn, quem, oque, antes, _answer_edit_reaplica)


def _base_se_falta(d):
    falta = [p for p in d['bateria'] if p not in d['base']] + [t for t in d['trocas'] if 'T:' + t['id'] not in d['base']]
    if falta:
        _passo('measuring the original answers of the control set')
        _answer_edit_aplicar(d, so=[])
        _bateria_agora(d, 'base')
        _answer_edit_salva(d)


def _answer_edit_criar(pergunta, nova):
    d = _answer_edit_carrega()
    _passo('turning the swaps off to measure the original model', 1)
    _answer_edit_aplicar(d, so=[])
    original = _answer_edit_resp(pergunta)
    _bateria_agora(d, 'base')
    alvo = _tok(nova)
    if not alvo:
        pv.fim('the new answer is empty')
    d['seq'] += 1
    tr = {'id': f't{d["seq"]:03d}', 'pergunta': pergunta, 'original': original, 'nova': nova, 'ligada': True, 'estados': [],
          'criado': time.strftime('%d/%m %H:%M')}
    d['trocas'].append(tr)
    d['base']['T:' + tr['id']] = original
    fim_id = _tok('<|im_end|>')
    passos = alvo + (fim_id if len(fim_id) == 1 else [])
    _exige(passos)
    for p, tk in enumerate(passos):
        ultimo = p == len(alvo)
        txt, toks = measurements.pedir(pergunta, p + 1)
        ids = _tok(txt)
        if ultimo:
            inteiro = measurements.pedir(pergunta, len(alvo) + 6)[0]
            if _tok(inteiro.strip()) == alvo or inteiro.strip() == nova:
                break                                        # it already stops by itself after the word
        elif ids[:p + 1] == alvo[:p + 1]:
            continue                                         # this piece already comes out right without editing
        elif ids[:p] != alvo[:p]:
            pv.fim(f'piece {p} did not take: the answer became {txt!r}')
        _passo(f'reading the state of piece {p + 1} of {len(passos)}', 5 + 90 * p / len(passos))
        h, ref, ref_txt, erro = medir(pergunta, p, lambda f, p=p: _passo(JOB['passo'], 5 + 90 * (p + f) / len(passos)))
        if ref == tk:
            continue
        eid = f'{tr["id"]}_{p}'
        _guarda_estado(eid, h, {'pergunta': pergunta, 'pos': p, 'ref': ref, 'ref_txt': ref_txt, 'erro': erro})
        tr['estados'].append({'id': eid, 'pos': p, 'alvo': int(tk), 'ref': ref, 'erro': round(erro, 4)})
        _answer_edit_salva(d)
        _answer_edit_aplicar(d, so=[tr['id']])
    _passo('applying all the swaps that are on and measuring the control set', 96)
    _answer_edit_aplicar(d)
    tr['agora'] = _answer_edit_resp(pergunta)
    if tr['agora'] != nova and tr['estados']:
        _answer_edit_aplicar(d, margem=MARGEM * 2)
        tr['agora'] = _answer_edit_resp(pergunta)
        tr['margem2'] = True
    _bateria_agora(d, 'agora')
    _answer_edit_salva(d)
    answer_edit_SRV._diario(evento='answer swap', pergunta=pergunta, original=original, nova=nova, ficou=tr['agora'],
                estados=len(tr['estados']))


def _reaplicar():
    d = _answer_edit_carrega()
    _base_se_falta(d)
    _passo('applying the swaps that are on', 30)
    _answer_edit_aplicar(d)
    _passo('measuring the control set', 60)
    _bateria_agora(d, 'agora')
    for t in d['trocas']:
        t['agora'] = d['agora'].get('T:' + t['id'], '')
    _answer_edit_salva(d)


# ---------------------------------------------------------------- routes

def answer_edit_r_estado(_, q):
    d = _answer_edit_carrega()
    with answer_edit_SRV.TRAVA:
        s = answer_edit_SRV.sessao()
        editado, minha = T in s.est['editados'], pv.de(s, 'Troca', T)
    if not minha and not JOB['rodando'] and any(t.get('ligada') for t in d['trocas']):
        for t in d['trocas']:                                # someone restored the weights from outside
            t['ligada'] = False
        _answer_edit_salva(d)
    linhas = []
    trocadas = {t['pergunta'] for t in d['trocas'] if t.get('ligada')}
    for p in d['bateria']:
        b, a = d['base'].get(p), d['agora'].get(p)
        linhas.append({'pergunta': p, 'base': b, 'agora': a, 'trocada': p in trocadas,
                       'mudou': p not in trocadas and b is not None and a is not None and a != b})
    return {'trocas': d['trocas'], 'bateria': linhas, 'job': JOB, 'porta_fechada': editado,
            'biblioteca': len(glob.glob(os.path.join(answer_edit_PASTA, 'estados', 'b_*.npy')))}


def answer_edit_r_criar(_, q):
    pergunta, nova = (q.get('pergunta') or '').strip(), (q.get('nova') or '').strip()
    if not pergunta or not nova:
        pv.fim('Write the question and the new answer.')
    return _answer_edit_job(lambda: _answer_edit_criar(pergunta, nova), 'new answer swap')


def answer_edit_r_ligar(_, q):
    def grava():
        _exige(())                                          # ownership record up to date BEFORE the file changes: in an old state it is rebuilt from what is on
        d = _answer_edit_carrega()
        for t in d['trocas']:
            if t['id'] == q['id'] or q['id'] == 'todas':
                t['ligada'] = str(q.get('ligada')).lower() in ('1', 'true', 'sim')
                if t['ligada']:
                    _exige(e['alvo'] for e in t['estados'])
        _answer_edit_salva(d)
    return _answer_edit_job(_reaplicar, 'turning swaps on or off', grava)


def answer_edit_r_apagar(_, q):
    def grava():
        _exige(())
        d = _answer_edit_carrega()
        d['trocas'] = [t for t in d['trocas'] if t['id'] != q['id']]
        _answer_edit_salva(d)
    return _answer_edit_job(_reaplicar, 'deleting a swap', grava)


def r_perguntar(_, q):
    """The same question with the swaps on and without them."""
    texto = (q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    with pv.reserva('Troca', 'question with and without the swaps'):
        d = _answer_edit_carrega()
        com = _answer_edit_resp(texto, 40)
        if any(t.get('ligada') for t in d['trocas']):
            _answer_edit_aplicar(d, so=[])
            try:
                sem = _answer_edit_resp(texto, 40)
            finally:
                _answer_edit_aplicar(d)
        else:
            sem = com
        return {'com': com, 'sem': sem, 'mudou': com != sem}


def r_bateria(_, q):
    texto = (q.get('texto') or '').strip()

    def grava():
        d = _answer_edit_carrega()
        if q.get('tirar'):
            d['bateria'] = [p for p in d['bateria'] if p != q['tirar']]
        elif texto and texto not in d['bateria']:
            d['bateria'].append(texto)
        _answer_edit_salva(d)
    return _answer_edit_job(_reaplicar, 'measuring the control set', grava)


def answer_edit_rotas():
    return {'answer_edit_estado': answer_edit_r_estado, 'answer_edit_criar': answer_edit_r_criar, 'answer_edit_ligar': answer_edit_r_ligar, 'answer_edit_apagar': answer_edit_r_apagar,
            'answer_edit_perguntar': r_perguntar, 'answer_edit_bateria': r_bateria}


def answer_edit_ligar(srv):
    global answer_edit_SRV
    answer_edit_SRV = srv
    srv.SEM_TRAVA.update(answer_edit_rotas())
    srv.SO_DONO.update(set(answer_edit_rotas()) - {'answer_edit_estado'})


# ===== steering (was areas.py) =====
"""Areas: instead of editing one question, edit a REGION of the state space.
The owner gives pairs of questions (the same question with the instruction that puts it inside the area and with the one that leaves it outside).
The code reads the final states, finds the direction of the area, and computes ONE edit in the output matrix that pushes a word only inside it:
    a = (K K^T + lam C)^-1 K y      (K = measured states, y = 1 inside and 0 outside, C = states to protect, shrunk)
    row(word) += beta * a
Tested: 8 measured pairs, 30 of 30 new pairs changed inside, 0 of 30 outside."""

steering_SRV = None
steering_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steering')
steering_ARQ = os.path.join(steering_PASTA, 'areas.json')
LAM, RHO = 0.1, 0.3


def _steering_carrega():
    os.makedirs(steering_PASTA, exist_ok=True)
    try:
        return json.load(open(steering_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'areas': [], 'seq': 0}


def _steering_salva(d):
    json.dump(d, open(steering_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(steering_ARQ + '.tmp', steering_ARQ)


def _vetor(a):
    return np.load(os.path.join(steering_PASTA, a['id'] + '_a.npy'))


def resolve(HD, HF, fundo, lam=LAM, rho=RHO):
    """Functional a with a.h ~ 1 on the inside states and ~ 0 on the outside ones, small on the background states."""
    K = np.vstack([HD, HF])
    y = np.r_[np.ones(len(HD)), np.zeros(len(HF))]
    F = np.vstack([fundo, HF]) if len(fundo) else np.array(HF)
    m, n = F.shape
    tau = float((F ** 2).sum() / m / n)
    al, be = rho * tau, (1 - rho) / m
    G = F @ F.T

    def cinv(X):                                   # C^-1 X by Woodbury, C = be F^T F + al I
        S = np.linalg.solve(np.eye(m) / be + G / al, F @ X.T / al)
        return X / al - (S.T @ F) / al
    CK = cinv(K)
    M = K @ CK.T
    return CK.T @ np.linalg.solve(M + lam * np.trace(M) / len(K) * np.eye(len(K)), y)


def _fundo():
    return np.array([np.load(f) for f in sorted(glob.glob(os.path.join(answer_edit_PASTA, 'estados', 'b_*.npy')))])


def _ver(prompt, alvo_txt):
    """(first word of the answer, lead of the top token over the target word, or None if it is not in the top 20)"""
    txt, toks = measurements.pedir(prompt, 6)
    if not toks:
        return '', None
    top = dict(toks[0][2])
    top.setdefault(toks[0][0], toks[0][1])
    return txt.strip()[:40], (max(top.values()) - top[alvo_txt]) if alvo_txt in top else None


# ---------------------------------------------------------------- apply what is on

def _aplica(d):
    """Sets the rows of the target words to exactly disk + sum of the areas that are on; the other rows that belonged to this tab go back to disk."""
    soma = {}
    for a in d['areas']:
        if not a.get('pronta'):
            continue
        if a.get('ligada'):
            soma[a['tok']] = soma.get(a['tok'], 0) + a['beta'] * _vetor(a)
    if soma:
        # posse.py matches the 'areas ligadas' prefix to find the owner of an edit: keep it as is
        _grava([(t, _linha(t, disco=True) + v) for t, v in soma.items()],
                     'areas ligadas: ' + ', '.join(a['nome'] for a in d['areas'] if a.get('ligada')), 'Áreas')
    _volta('Áreas', menos=soma)
    if not any(t.get('ligada') for t in _answer_edit_carrega()['trocas']):
        _restaura_tudo()


def _ligada_de_verdade(a):
    """Checks in memory: does the row of the word really carry the edit of this area?"""
    v = a['beta'] * _vetor(a)
    dif = _linha(a['tok']) - _linha(a['tok'], disco=True)
    return float(dif @ v) / float(v @ v) > 0.5


def _steering_reaplica():
    try:
        _aplica(_steering_carrega())
    finally:
        _passo('')


def _steering_job(fn, oque, antes=None, quem='Áreas'):
    return pv.iniciar(JOB, fn, quem, oque, antes, _steering_reaplica)


def _steering_limpo():
    with steering_SRV.TRAVA:
        if steering_SRV.sessao().est['editados']:
            pv.fim('There are edited weights (a swap or an area is on). Turn everything off first: the measurement needs the original model.')


# ---------------------------------------------------------------- create

def _ajusta(a, HD, HF, margens):
    fundo = _fundo()
    dentro, fora, acertos = [], [], 0
    n = len(HD)
    for k in range(n):
        m = np.ones(n, bool)
        m[k] = False
        ak = resolve(HD[m], HF[m], fundo)
        dentro.append(float(ak @ HD[k]))
        fora.append(float(ak @ HF[k]))
        dk = (HD[m] - HF[m]).mean(0)
        t = dk @ (HD[m].mean(0) + HF[m].mean(0)) / 2
        acertos += int(dk @ HD[k] > t) + int(dk @ HF[k] <= t)
    vet = resolve(HD, HF, fundo)
    np.save(os.path.join(steering_PASTA, a['id'] + '_a.npy'), vet)
    mg = max([x for x in margens if x is not None] or [12.0])
    a['beta'] = 1.5 * mg / max(0.05, min(dentro))
    cos = lambda X, Y: float(np.mean([(x @ y) / np.linalg.norm(x) / np.linalg.norm(y) for x in X for y in Y]))
    a['medidas'] = {'pares': n, 'fronteira': f'{acertos} of {2 * n}', 'dentro_min': round(min(dentro), 2), 'dentro_media': round(float(np.mean(dentro)), 2),
                    'fora_max': round(max(abs(x) for x in fora), 2), 'fundo_max': round(float(np.abs(fundo @ vet).max()) if len(fundo) else 0, 3),
                    'semelhanca_dentro_fora': round(cos(HD, HF), 2), 'semelhanca_dentro': round(cos(HD, HD), 2), 'vantagem_max': round(mg, 1)}
    a['pronta'] = True


def _steering_criar(a):
    _steering_limpo()
    d = _steering_carrega()
    alvo = _tok(a['alvo'])
    a['tok'], a['alvo_txt'] = int(alvo[0]), a['alvo']
    if len(alvo) != 1:
        pv.fim(f'The word "{a["alvo"]}" has {len(alvo)} tokens; use a single-token word (e.g. B, Yes, House, Rome).')
    HD, HF, margens = [], [], []
    total = 2 * len(a['perguntas'])
    for i, p in enumerate(a['perguntas']):
        for lado, inst, H in ((1, a['dentro'], HD), (0, a['fora'], HF)):
            k = 2 * i + (1 - lado)
            prompt = (p + ' ' + inst).strip()
            _passo(f'reading state {k + 1} of {total}: {prompt[:70]}', 100 * k / total)
            resp, mg = _ver(prompt, a['alvo'])
            if lado:
                margens.append(mg)
            h, ref, ref_txt, erro = medir(prompt, 0, lambda f, k=k: _passo(JOB['passo'], 100 * (k + f) / total), 'Áreas')
            eid = f'a_{a["id"]}_{i}_{"d" if lado else "f"}'
            _guarda_estado(eid, h, {'pergunta': prompt, 'pos': 0, 'ref_txt': ref_txt, 'resposta': resp, 'grupo': a['nome'] + (': inside' if lado else ': outside')})
            H.append(h)
    _passo('computing the edit of the area', 99)
    _ajusta(a, np.array(HD), np.array(HF), margens)
    d = _steering_carrega()
    d['areas'].append(a)
    _steering_salva(d)
    steering_SRV._diario(evento='area created', nome=a['nome'], medidas=a['medidas'])


def _steering_testar(aid, perguntas):
    d = _steering_carrega()
    a = next(x for x in d['areas'] if x['id'] == aid)
    era = {x['id']: x.get('ligada') for x in d['areas']}
    linhas = []

    def passada(chave, ini):
        for i, p in enumerate(perguntas):
            _passo(f'{chave}: question {i + 1} of {len(perguntas)}', ini + 50 * i / len(perguntas))
            if chave == 'without the area':
                linhas.append({'pergunta': p})
            for lado, inst in (('dentro', a['dentro']), ('fora', a['fora'])):
                linhas[i][lado + (' antes' if chave == 'without the area' else ' depois')] = _ver((p + ' ' + inst).strip(), a['alvo'])
    try:
        for x in d['areas']:
            x['ligada'] = False
        _aplica(d)
        passada('without the area', 0)
        a['ligada'] = True
        _aplica(d)
        passada('with the area', 50)
    finally:
        d = _steering_carrega()
        for x in d['areas']:
            x['ligada'] = era.get(x['id'])
        a = next(x for x in d['areas'] if x['id'] == aid)
        if linhas and 'fora depois' in linhas[-1]:
            alvo = a['alvo']
            eh = lambda r: r[0].lstrip().startswith(alvo)
            desl = lambda l, lado: (l[lado + ' antes'][1] - l[lado + ' depois'][1]) if l[lado + ' antes'][1] is not None and l[lado + ' depois'][1] is not None else None
            dd = [x for x in (desl(l, 'dentro') for l in linhas) if x is not None]
            df = [x for x in (desl(l, 'fora') for l in linhas) if x is not None]
            a['teste'] = {'quando': time.strftime('%d/%m %H:%M'), 'linhas': linhas, 'n': len(linhas),
                          'dentro_viraram': sum(1 for l in linhas if eh(l['dentro depois']) and not eh(l['dentro antes'])),
                          'fora_mudaram': sum(1 for l in linhas if l['fora depois'][0] != l['fora antes'][0]),
                          'empurrao_dentro': round(float(np.mean(dd)), 1) if dd else None, 'empurrao_fora': round(float(np.mean(df)), 2) if df else None}
        _steering_salva(d)


# ---------------------------------------------------------------- routes

def steering_r_estado(_, q):
    d = _steering_carrega()
    mudou = False
    for a in d['areas']:
        if a.get('pronta') and not JOB['rodando']:
            try:
                real = _ligada_de_verdade(a)
            except BaseException:
                continue
            if bool(a.get('ligada')) != real:
                a['ligada'], mudou = real, True
    if mudou:
        _steering_salva(d)
    return {'areas': d['areas'], 'job': JOB, 'fundo': len(glob.glob(os.path.join(answer_edit_PASTA, 'estados', 'b_*.npy')))}


def steering_r_criar(_, q):
    nome, dentro, fora, alvo = [(q.get(k) or '').strip() for k in ('nome', 'dentro', 'fora', 'alvo')]
    perguntas = [p.strip() for p in (q.get('perguntas') or []) if p.strip()]
    if not nome or not dentro or not alvo:
        pv.fim('Fill in the name, the instruction that puts a question inside the area and the word to push.')
    if len(perguntas) < 4:
        pv.fim('Write at least 4 questions (8 works well). Each question takes 3 minutes to measure.')
    a = {'id': '', 'nome': nome, 'dentro': dentro, 'fora': fora, 'alvo': alvo, 'perguntas': perguntas, 'ligada': False, 'criado': time.strftime('%d/%m %H:%M')}

    def grava():
        d = _steering_carrega()
        d['seq'] += 1
        _steering_salva(d)
        a['id'] = f'ar{d["seq"]}'
    return _steering_job(lambda: _steering_criar(a), f'new area {nome}', grava)


def steering_r_ligar(_, q):
    with pv.reserva('Áreas', 'turning an area on or off'):
        d = _steering_carrega()
        liga = bool(q.get('ligada'))
        if liga and any(t.get('ligada') for t in _answer_edit_carrega()['trocas']):
            pv.fim('An answer swap is on. For now swaps and areas cannot be on together: turn the swaps off first.')
        for a in d['areas']:
            if a['id'] == q['id']:
                a['ligada'] = liga
        _aplica(d)
        _steering_salva(d)
    return {'ok': True}


def steering_r_apagar(_, q):
    with pv.reserva('Áreas', 'deleting an area'):
        d = _steering_carrega()
        d['areas'] = [a for a in d['areas'] if a['id'] != q['id']]
        _aplica(d)
        _steering_salva(d)
        for f in glob.glob(os.path.join(answer_edit_PASTA, 'estados', f'a_{q["id"]}_*')) + glob.glob(os.path.join(steering_PASTA, q['id'] + '_a.npy')):
            os.remove(f)
    return {'ok': True}


def steering_r_testar(_, q):
    perguntas = [p.strip() for p in (q.get('perguntas') or []) if p.strip()]
    if not perguntas:
        pv.fim('Write the test questions, one per line.')
    if any(t.get('ligada') for t in _answer_edit_carrega()['trocas']):
        pv.fim('An answer swap is on: turn it off before testing the area.')
    return _steering_job(lambda: _steering_testar(q['id'], perguntas), 'area test')


def steering_rotas():
    return {'steering_estado': steering_r_estado, 'steering_criar': steering_r_criar, 'steering_ligar': steering_r_ligar, 'steering_apagar': steering_r_apagar, 'steering_testar': steering_r_testar}


def steering_ligar(srv):
    global steering_SRV
    steering_SRV = srv
    srv.SEM_TRAVA.update(steering_rotas())
    srv.SO_DONO.update(set(steering_rotas()) - {'steering_estado'})


# ===== state_map (was mapa.py) =====
"""Map of the states: each measured question becomes a point. The position comes from the states themselves (similar ones
stay close), the links are the most similar neighbours. Each swap, each mapping and each new question
adds points: the map gets more complete with use."""

state_map_SRV = None
_CACHE = {}


def _pontos():
    d = _answer_edit_carrega()
    dono = {}
    for t in d['trocas']:
        for e in t['estados']:
            dono[e['id']] = t
    pts, H = [], []
    for a in sorted(glob.glob(os.path.join(answer_edit_PASTA, 'estados', '*.npy'))):
        eid = os.path.basename(a)[:-4]
        try:
            info = json.load(open(a + '.json', encoding='utf-8'))
        except (OSError, ValueError):
            info = {}
        if info.get('pos', 0) != 0:
            continue
        t = dono.get(eid)
        p = info.get('pergunta', '')
        pts.append({'id': eid, 'pergunta': p, 'grupo': info.get('grupo', ''),
                    'resposta': (t or {}).get('original') or info.get('resposta') or d['base'].get(p) or info.get('ref_txt') or '',
                    'tipo': 'troca' if t else 'mapeado', 'troca': t and {'id': t['id'], 'nova': t['nova'], 'ligada': bool(t.get('ligada')), 'agora': t.get('agora', '')}})
        H.append(np.load(a))
    com_troca = {p['pergunta'] for p in pts if p['troca']}                 # the swapped question appears only once
    fica = [i for i, p in enumerate(pts) if p['troca'] or p['pergunta'] not in com_troca]
    pts, H = [pts[i] for i in fica], [H[i] for i in fica]
    return pts, (np.array(H) if H else np.zeros((0, 1)))


def state_map_r_estado(_, q):
    arqs = sorted(glob.glob(os.path.join(answer_edit_PASTA, 'estados', '*.npy')))
    chave = (len(arqs), max([os.path.getmtime(a) for a in arqs] or [0]))
    pts, H = _pontos()
    if _CACHE.get('chave') != chave and len(pts) >= 3:
        X = H / np.linalg.norm(H, axis=1, keepdims=True)
        C = X @ X.T
        Xc = X - X.mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        xy = Xc @ Vt[:2].T
        xy = xy / (np.abs(xy).max() or 1)
        viz = []
        for i in range(len(pts)):
            o = [j for j in np.argsort(-C[i]) if j != i][:4]
            viz.append([[int(j), round(float(C[i, j]), 3)] for j in o])
        _CACHE.update(chave=chave, xy=xy.round(4).tolist(), viz=viz, media=float((C.sum() - len(pts)) / max(1, len(pts) * (len(pts) - 1))))
    for i, p in enumerate(pts):
        if _CACHE.get('xy') and i < len(_CACHE['xy']):
            p['xy'], p['viz'] = _CACHE['xy'][i], _CACHE['viz'][i]
        else:
            p['xy'], p['viz'] = [0, 0], []
    return {'pontos': pts, 'job': JOB, 'media': round(_CACHE.get('media', 0), 2)}


def _mapear(pergunta, grupo):
    _passo('reading the state of the question', 2)
    resp = _answer_edit_resp(pergunta)
    try:
        h, ref, ref_txt, erro = medir(pergunta, 0, lambda f: _passo(JOB['passo'], 2 + 96 * f), 'Mapa')
    finally:
        _restaura_tudo('Mapa')
    n = len(glob.glob(os.path.join(answer_edit_PASTA, 'estados', 'b_*.npy')))
    eid = f'b_{n:03d}'
    while os.path.exists(_estado_arq(eid)):
        n += 1
        eid = f'b_{n:03d}'
    _guarda_estado(eid, h, {'pergunta': pergunta, 'pos': 0, 'ref': ref, 'ref_txt': ref_txt, 'resposta': resp, 'grupo': grupo, 'erro': erro})


def state_map_r_medir(_, q):
    pergunta = (q.get('pergunta') or '').strip()
    if not pergunta:
        pv.fim('Write the question.')
    for p in _pontos()[0]:
        if p['pergunta'] == pergunta:
            pv.fim('This question is already on the map.')
    return _answer_edit_job(lambda: _mapear(pergunta, (q.get('grupo') or '').strip()), 'reading one state', quem='Mapa')


def state_map_rotas():
    return {'state_map_estado': state_map_r_estado, 'state_map_medir': state_map_r_medir}


def state_map_ligar(srv):
    global state_map_SRV
    state_map_SRV = srv
    srv.SEM_TRAVA.update(state_map_rotas())
    srv.SO_DONO.add('state_map_medir')


# ===== tensor_names (was nomes.py) =====
"""Tensor names given by the model itself.
For each tensor type: gathers the facts (technical name, shape, layers), runs a test (zeroes the tensor in a middle
layer, asks 5 questions, compares with the original, gives the tensor back) and hands everything to the model, which answers with a
short name and what the tensor does. A name written by hand by the human is never overwritten.
The test questions and the text sent to the model are in Portuguese on purpose: the measurements depend on them."""

tensor_names_SRV = None
tensor_names_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tensor_names')
tensor_names_ARQ = os.path.join(tensor_names_PASTA, 'nomes.json')
TESTES = ['O que a galinha bota? Responda com uma palavra.', 'Quanto \u00e9 17 mais 25? Responda s\u00f3 o n\u00famero.',
          'Repita exatamente: lua verde sete mesa.', 'Escreva uma frase curta sobre o mar.',
          'What is the capital of Italy? Answer with one word.']
PEDACO = 64 << 20


def _tensor_names_carrega():
    try:
        with open(tensor_names_ARQ, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {'nomes': {}, 'base': []}


def _tensor_names_salva(d):
    os.makedirs(tensor_names_PASTA, exist_ok=True)
    with open(tensor_names_ARQ + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tensor_names_ARQ + '.tmp', tensor_names_ARQ)


def _chave(nome):
    return re.sub(r'^blk\.\d+\.', '', nome)


def _tipos():
    """{chave: {tipo, dims, camadas, na_gpu, mb, vizinhos}} in the order they appear in the model."""
    with tensor_names_SRV.TRAVA:
        s = tensor_names_SRV.sessao()
        tens, ende = dict(s.tensores), set(s.ende)
    g = {}
    por_camada = {}
    for n, t in tens.items():
        k = _chave(n)
        m = re.match(r'blk\.(\d+)\.', n)
        x = g.setdefault(k, {'tipo': t['tipo'], 'dims': t['dims'], 'camadas': [], 'na_gpu': [], 'mb': round(t['bytes'] / 1048576, 1), 'geral': m is None})
        if m:
            x['camadas'].append(int(m.group(1)))
            por_camada.setdefault(int(m.group(1)), []).append(k)
        if n in ende:
            x['na_gpu'].append(n)
    for k, x in g.items():
        x['vizinhos'] = sorted(set(por_camada.get(x['camadas'][0], [])) - {k}) if x['camadas'] else sorted(v for v, y in g.items() if y['geral'] and v != k)
        x['total_camadas'] = 1 + max(por_camada) if por_camada else 0
    return g


def _zerar(nome):
    with tensor_names_SRV.TRAVA:
        s = tensor_names_SRV.sessao()
        t, end = s.tensor(nome)
        for p in range(0, t['bytes'], PEDACO):
            s.mem.gravar(end + p, bytes(min(PEDACO, t['bytes'] - p)))
        s.marcar(nome, 'zerado para o teste de nomes')


def _devolver(nome):
    with tensor_names_SRV.TRAVA:
        s = tensor_names_SRV.sessao()
        if nome in s.est['editados']:
            pv.restaurar(s, nome)


def _perguntas():
    """For each question: [answer, certainty in % on the first piece of the answer]."""
    saida = []
    for p in TESTES:
        try:
            txt, toks = measurements.pedir(p, 24)
            saida.append([txt.strip()[:120] or '(vazio)', round(100 * math.exp(toks[0][1])) if toks else 0])
        except Exception as e:
            saida.append([f'(o modelo nao respondeu: {type(e).__name__})', 0])
    return saida


def _mudou(base, agora):
    """How many of the 5 changed text, and the largest certainty drop among those that did not change."""
    n = sum(1 for b, a in zip(base, agora) if b[0] != a[0])
    q = max([b[1] - a[1] for b, a in zip(base, agora) if b[0] == a[0]] or [0])
    return n, q


def _doses(lista):
    """From the lightest test to the strongest: 1 middle layer, 4 spread out, 12 spread out."""
    if len(lista) == 1:
        return [lista]
    saida = [[lista[len(lista) // 2]]]
    for k in (4, 12):
        if len(lista) >= k:
            saida.append([lista[int((i + 0.5) * len(lista) / k)] for i in range(k)])
    return saida


def _camadas(nomes):
    c = [re.match(r'blk\.(\d+)\.', n) for n in nomes]
    return 'no modelo inteiro (ele so existe uma vez)' if not c[0] else (f'em 1 camada (a {c[0].group(1)})' if len(c) == 1 else f'em {len(c)} camadas ao mesmo tempo ({", ".join(m.group(1) for m in c)})')


def _faixas(c):
    if not c:
        return 'fora das camadas (aparece uma vez no modelo)'
    c = sorted(c)
    if len(c) > 12:
        falta = sorted(set(range(c[0], c[-1] + 1)) - set(c))
        return f'{len(c)} camadas, da {c[0]} a {c[-1]}' + (f' (menos {", ".join(map(str, falta[:16]))})' if falta else '')
    return 'camadas ' + ', '.join(map(str, c))


def _modelo_em_numeros():
    """The measurements of the loaded model, for the naming requests."""
    with tensor_names_SRV.TRAVA:
        tens = dict(tensor_names_SRV.sessao().tensores)
    e = tens.get('token_embd.weight')
    esp = next((t['dims'][-1] for n, t in tens.items() if n.endswith('.ffn_gate_inp.weight')), 0)
    partes = ([f'Resíduo do modelo: {min(e["dims"])} números'] if e else []) + ([f'cada camada tem {esp} especialistas (MoE)'] if esp else []) + \
             ([f'vocabulário de {max(e["dims"])} pedaços de palavra'] if e else [])
    return '; '.join(partes) + '.\n\n' if partes else ''


def _pedir_nome(k, x, teste, base):
    fatos = [f'Nome tecnico: {k}', f'Formato: {" x ".join(map(str, x["dims"]))} numeros, guardados como {x["tipo"]}, {x["mb"]} MB cada',
             f'Onde aparece: {_faixas(x["camadas"])} (o modelo tem {x["total_camadas"]} camadas)',
             'Outros tensores na mesma camada: ' + ', '.join(x['vizinhos'][:30])]
    if teste:
        fatos.append('TESTES: o tensor foi zerado e o modelo respondeu 5 perguntas; depois foi devolvido. Entre parenteses, a certeza do modelo na primeira palavra.')
        for ds in teste['doses']:
            fatos.append(f'\nZerado {ds["onde"]}: {ds["mudaram"]} de 5 respostas mudaram; maior queda de certeza nas que nao mudaram: {ds["queda"]} pontos.')
            for p, a, b in zip(TESTES, base, ds['respostas']):
                fatos.append(f'- {p}\n  normal: {a[0]} ({a[1]}%)\n  zerado: {b[0]} ({b[1]}%)' + ('  [texto igual]' if a[0] == b[0] else '  [MUDOU]'))
    else:
        fatos.append('TESTE: NAO FOI FEITO (este tensor nao esta editavel na memoria). Nao ha nenhum resultado de teste para ele.')
    texto = ('Voc\u00ea \u00e9 um modelo de linguagem examinando um dos seus pr\u00f3prios tensores (uma tabela de pesos sua). '
             + _modelo_em_numeros()
             + '\n'.join(fatos) +
             '\n\nD\u00ea a este tensor um nome curto em portugu\u00eas que uma pessoa leiga entenda (no m\u00e1ximo 6 palavras, sem sigla e sem o nome t\u00e9cnico) '
             'e diga em uma frase o que ele faz e o que acontece quando ele \u00e9 zerado (em quantas camadas foi preciso zerar para mudar a resposta e como ela mudou). '
             'N\u00e3o invente resultado: se o teste n\u00e3o foi feito, escreva "n\u00e3o testado" na frase e use certeza baixa; se nada mudou em nenhuma dose, diga isso. '
             'Responda s\u00f3 com JSON: {"nome": "...", "faz": "...", "certeza": "alta|media|baixa"}')
    r = measurements.pedir(texto, 160)[0]
    m = re.search(r'\{.*\}', r, re.S)
    try:
        j = json.loads(m.group(0))
        return {'nome': str(j['nome']).strip()[:60], 'faz': str(j.get('faz', '')).strip()[:300], 'certeza': str(j.get('certeza', 'baixa')).strip().lower()[:6]}
    except Exception:
        return {'nome': '', 'faz': 'The model did not return a valid name: ' + r[:160], 'certeza': 'baixa'}


def _rodar(so=None, tudo=False):
    d = _tensor_names_carrega()
    g = _tipos()
    chaves = [k for k in g if (so is None or k == so) and d['nomes'].get(k, {}).get('por') != 'humano']
    if so is None and not tudo:
        chaves = [k for k in chaves if not d['nomes'].get(k, {}).get('nome')]
    if not chaves:
        pv.fim('Nothing to name: every type already has a name. Use "Name again" on the row to redo one.')
    with tensor_names_SRV.TRAVA:
        if tensor_names_SRV.sessao().est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
    _passo('answering the 5 questions with the original model', 1)
    d['base'] = _perguntas()
    total = len(chaves)
    for i, k in enumerate(chaves):
        x = g[k]
        teste = None
        if x['na_gpu']:
            teste = {'doses': []}
            for alvos in _doses(x['na_gpu']):
                _passo(f'{i + 1} of {total}: testing {k} (zeroed: {_camadas(alvos)})', 2 + 96 * i / total)
                try:
                    for al in alvos:
                        _zerar(al)
                    r = _perguntas()
                finally:
                    for al in alvos:
                        _devolver(al)
                n, q = _mudou(d['base'], r)
                teste['doses'].append({'onde': _camadas(alvos), 'respostas': r, 'mudaram': n, 'queda': q})
                if n >= 3:
                    break
        _passo(f'{i + 1} of {total}: the model is naming {k}', 2 + 96 * (i + 0.7) / total)
        n = _pedir_nome(k, x, teste, d['base'])
        n.update(por='ia', teste=teste, quando=time.strftime('%d/%m %H:%M'))
        d['nomes'][k] = n
        _tensor_names_salva(d)
    tensor_names_SRV._diario(evento='tensor names', nomeados=total)


ESCRITAS = ['ssm_out.weight', 'attn_output.weight', 'ffn_down_exps.weight', 'ffn_down_shexp.weight']     # where the layer writes its result
ZERO_OK = {'Q8_0', 'Q5_1', 'Q5_0', 'Q4_0', 'Q4_1', 'Q4_K', 'Q5_K', 'Q6_K', 'F32', 'F16', 'BF16'}             # zeroed bytes = zero values


def _regua_camada(n):
    """Tasks from the panel's benchmark (the same ones on every call), in direct mode: {assunto: [(answer, correct, score)]}."""
    r = {d: measurements.responder(measurements.itens(d, measurements.nivel(d), 'vis', 1, n)) for d in measurements.GERADORES}
    r['humano'] = measurements.responder(measurements.itens('humano', 0, 'vis', 1, 2 * n))
    return r


def _assuntos(orig, novo):
    """{assunto: [correct normal, correct skipped, tasks, mean score normal, mean score skipped]}."""
    return {d: [sum(x[1] for x in orig[d]), sum(x[1] for x in novo[d]), len(orig[d]),
                round(sum(x[2] for x in orig[d]) / len(orig[d]), 2), round(sum(x[2] for x in novo[d]) / len(novo[d]), 2)] for d in orig}


def _pedir_nome_camada(L, total, pecas, teste, base, ja):
    rot = dict(measurements.ROTULO, humano='Conhecimento geral')
    mistura = ('aten\u00e7\u00e3o (attn_q, attn_k, attn_v: cada palavra consulta as outras)' if 'attn_q.weight' in pecas else
               'mem\u00f3ria em sequ\u00eancia (ssm: um estado que vai sendo atualizado palavra a palavra)' if 'ssm_out.weight' in pecas else 'n\u00e3o identificada')
    fatos = [f'Camada {L}. O modelo tem {total} camadas, numeradas de 0 a {total - 1}: a 0 e a primeira depois da entrada, a {total - 1} a ultima antes da saida.',
             f'Como esta camada mistura as palavras: {mistura}']
    if teste:
        fatos.append('\nTESTE: a camada foi PULADA (o que ela escreve foi zerado, ela virou passagem), o modelo foi medido e a camada foi devolvida.')
        a = teste.get('assuntos') or {}
        if a:
            fatos.append('MEDIDA POR ASSUNTO, as mesmas tarefas com a camada normal e com ela pulada. Nota = o quanto o modelo estava certo da resposta correta '
                         '(0 = certeza total; quanto mais negativa, pior). O veredito de cada linha ja foi calculado: so conte como efeito da camada as linhas '
                         'marcadas PIOROU ou PIOROU MUITO; IGUAL e MELHOROU nao sao falta dela. Do que mais piorou ao que menos:')
            for d, (ao, an, n, no, nn) in sorted(a.items(), key=lambda x: x[1][4] - x[1][3]):
                dif = nn - no
                v = 'PIOROU MUITO' if dif <= -1.2 or ao - an >= max(3, n // 2) else 'PIOROU' if dif <= -0.5 or ao - an >= 2 else 'MELHOROU' if dif >= 0.5 else 'IGUAL'
                fatos.append(f'- {rot.get(d, d)}: {v} (acertos de {ao} para {an} em {n}; nota de {no} para {nn})'.replace('.', ','))
            teste['pioraram'] = [d for d, (ao, an, n, no, nn) in a.items() if nn - no <= -0.5 or ao - an >= 2]
        fatos.append(f'CINCO PERGUNTAS SIMPLES (entre parenteses, a certeza na primeira palavra): {teste["mudaram"]} de 5 respostas mudaram.')
        for q, x, y in zip(TESTES, base, teste['respostas']):
            fatos.append(f'- {q}\n  normal: {x[0]} ({x[1]}%)\n  pulada: {y[0]} ({y[1]}%)' + ('  [texto igual]' if x[0] == y[0] else '  [MUDOU]'))
    else:
        fatos.append('TESTE: NAO FOI FEITO (esta camada nao esta editavel na memoria). Nao ha nenhum resultado de teste para ela.')
    if ja:
        fatos.append('\nNomes ja dados a outras camadas (use o MESMO nome se o que piorou for o mesmo; nome novo so se o que piorou for diferente): ' + '; '.join(ja))
    texto = ('Voc\u00ea \u00e9 um modelo de linguagem examinando uma das suas pr\u00f3prias camadas. '
             + _modelo_em_numeros()
             + '\n'.join(fatos) +
             '\n\nD\u00ea a esta camada um nome curto em portugu\u00eas que uma pessoa leiga entenda (no m\u00e1ximo 6 palavras, sem sigla, sem n\u00famero e sem nome t\u00e9cnico). '
             'O nome deve dizer o que esta camada mais sustenta: os assuntos marcados PIOROU MUITO ou PIOROU quando ela foi pulada. '
             'Se nenhuma linha est\u00e1 marcada PIOROU, o nome \u00e9 exatamente "Refor\u00e7o: quase n\u00e3o faz falta". '
             'Em uma frase, diga o que aconteceu quando ela foi pulada, citando s\u00f3 os assuntos que pioraram e os n\u00fameros deles (ou que nada piorou). '
             'N\u00e3o invente resultado: se o teste n\u00e3o foi feito, escreva "n\u00e3o testada" e use certeza baixa. Certeza alta s\u00f3 se a piora for grande (v\u00e1rios acertos ou nota bem pior). '
             'Responda s\u00f3 com JSON: {"nome": "...", "faz": "...", "certeza": "alta|media|baixa"}')
    r = measurements.pedir(texto, 200)[0]
    m = re.search(r'\{.*\}', r, re.S)
    try:
        j = json.loads(m.group(0))
        return {'nome': str(j['nome']).strip()[:60], 'faz': str(j.get('faz', '')).strip()[:300], 'certeza': str(j.get('certeza', 'baixa')).strip().lower()[:6]}
    except Exception:
        return {'nome': '', 'faz': 'The model did not return a valid name: ' + r[:160], 'certeza': 'baixa'}


def _rodar_camadas(so=None, tudo=False, n=4):
    """Name of each layer: skips the layer (zeroes what it writes), measures by subject and on the 5 questions, gives it back, and the model gives the name."""
    with tensor_names_SRV.TRAVA:
        s = tensor_names_SRV.sessao()
        if s.est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
        tens, ende = dict(s.tensores), set(s.ende)
    total = 1 + max(int(x.split('.')[1]) for x in tens if x.startswith('blk.'))
    d = _tensor_names_carrega()
    cam = d.setdefault('camadas', {})
    fila = [L for L in (so if so else range(total)) if 0 <= L < total and cam.get(str(L), {}).get('por') != 'humano']
    if not so and not tudo:
        fila = [L for L in fila if not cam.get(str(L), {}).get('nome')]
    if not fila:
        pv.fim('Nothing to name: every layer already has a name.')
    _passo('measuring the original model', 1)
    base, orig, t0 = _perguntas(), _regua_camada(n), time.time()
    feitas = set()                      # names given in this run (the ones from older runs are no reference)
    for i, L in enumerate(fila):
        pecas = sorted(_chave(x) for x in tens if x.startswith(f'blk.{L}.'))
        alvos = [f'blk.{L}.{f}' for f in ESCRITAS if f'blk.{L}.{f}' in tens]
        teste = None
        if alvos and all(a in ende and tens[a]['tipo'] in ZERO_OK for a in alvos):
            _passo(f'{i + 1} of {len(fila)}: measuring with layer {L} skipped', 2 + 96 * i / len(fila))
            try:
                for a in alvos:
                    _zerar(a)
                r, novo = _perguntas(), _regua_camada(n)
            finally:
                for a in alvos:
                    _devolver(a)
            m, q = _mudou(base, r)
            teste = {'zerados': alvos, 'base': base, 'respostas': r, 'mudaram': m, 'queda': q, 'assuntos': _assuntos(orig, novo), 'n': n, 'corretor': pv.VERSAO}
        _passo(f'{i + 1} of {len(fila)}: the model is naming layer {L}', 2 + 96 * (i + 0.7) / len(fila))
        ja = sorted({v["nome"] for k, v in cam.items() if v.get("nome") and int(k) != L and k in feitas})
        x = _pedir_nome_camada(L, total, pecas, teste, base, ja)
        x.update(por='ia', teste=teste, quando=time.strftime('%d/%m %H:%M'))
        cam[str(L)] = x
        feitas.add(str(L))
        d = _tensor_names_carrega()
        d.setdefault('camadas', {}).update(cam)
        _tensor_names_salva(d)
    tensor_names_SRV._diario(evento='layer names', nomeadas=len(fila), segundos=round(time.time() - t0))


PARTES_CAM = {'rotas': ['ffn_down_exps.weight'], 'comum': ['ffn_down_shexp.weight'], 'misturador': ['ssm_out.weight', 'attn_output.weight']}


def _margem(toks, alvo):
    """On the first piece of the answer: log-probability of the piece 'alvo' minus that of the best other piece (negative = another one won).
    If the target dropped out of the list of most likely pieces, uses the lowest value in the list (the real margin is even smaller)."""
    if not toks:
        return None
    alts = dict(toks[0][2])
    alts[toks[0][0]] = toks[0][1]
    outros = [v for k, v in alts.items() if k != alvo]
    if not outros:
        return None
    return round(alts.get(alvo, min(alts.values())) - max(outros), 3)


def _medir_itens(n, ref=None):
    """The panel's benchmark in direct mode: {assunto: [[correct, score, margin, first piece]]}. With ref (the measurement of the original),
    the margin is measured on the piece the ORIGINAL chose."""
    listas = {d: measurements.itens(d, measurements.nivel(d), 'vis', 1, n) for d in measurements.GERADORES}
    listas['humano'] = measurements.itens('humano', 0, 'vis', 1, 2 * n)
    saida = {}
    for d, lista in listas.items():
        saida[d] = []
        for i, it in enumerate(lista):
            try:
                r, toks = measurements.pedir(it['p'] + measurements.SUFIXOS['direto'], measurements.MAXTOK['direto'])
                alvo = ref[d][i][3] if ref else (toks[0][0] if toks else '')
                saida[d].append([int(measurements.confere(r, it['g'], it['t'])), round(measurements.nota(toks, it['g'], it['t']), 4), _margem(toks, alvo), toks[0][0] if toks else ''])
            except Exception:
                saida[d].append([0, None, None, ''])
    return saida


def _rodar_partes(camadas, n):
    """In each layer, zeroes ONE part at a time (routed experts, shared expert, mixer), measures and gives it back."""
    with tensor_names_SRV.TRAVA:
        s = tensor_names_SRV.sessao()
        if s.est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
        tens, ende = dict(s.tensores), set(s.ende)
    arq = os.path.join(tensor_names_PASTA, 'partes.json')
    _passo('measuring the original model', 1)
    res = {'quando': time.strftime('%d/%m/%Y %H:%M'), 'n': n, 'original': _medir_itens(n), 'camadas': {}, 'corretor': pv.VERSAO}
    total, k = len(camadas) * len(PARTES_CAM), 0
    for L in camadas:
        res['camadas'][str(L)] = {'misturador_tipo': 'atencao' if f'blk.{L}.attn_output.weight' in tens else 'estado'}
        for parte, fs in PARTES_CAM.items():
            k += 1
            alvos = [f'blk.{L}.{f}' for f in fs if f'blk.{L}.{f}' in tens]
            if not alvos or not all(a in ende and tens[a]['tipo'] in ZERO_OK for a in alvos):
                res['camadas'][str(L)][parte] = None
                continue
            _passo(f'{k} of {total}: layer {L}, only {parte} zeroed', 2 + 96 * (k - 1) / total)
            try:
                for a in alvos:
                    _zerar(a)
                novo = _medir_itens(n, res['original'])
            finally:
                for a in alvos:
                    _devolver(a)
            res['camadas'][str(L)][parte] = novo
            with open(arq + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(res, f, ensure_ascii=False)
            os.replace(arq + '.tmp', arq)
    tensor_names_SRV._diario(evento='layer parts', camadas=camadas, n=n)


def r_partes(_, q):
    cam = [int(x) for x in q.get('camadas') or []]
    if not cam or len(cam) > 48:
        pv.fim('send camadas = list of layer numbers')
    return _answer_edit_job(_seguro(lambda: _rodar_partes(cam, max(2, min(16, int(q.get('n', 6)))))), 'measuring the layer parts', quem='Nomes')


def _seguro(fn):
    def f():
        try:
            fn()
        finally:
            with tensor_names_SRV.TRAVA:
                s = tensor_names_SRV.sessao()
                for n in [n for n, v in s.est['editados'].items() if 'teste de nomes' in json.dumps(v, ensure_ascii=False)]:
                    pv.restaurar(s, n)
    return f


_TRAVA_NOMES = threading.RLock()


def _publicar_regras(d):
    with _TRAVA_NOMES:
        measurements.preservar(tensor_names_ARQ)
        nomes = _tensor_names_carrega()
        nomes['resumo_regras'] = d['resumo']
        medidas_humanas = {}
        for k, entrada in d['resultados'].items():
            grupo = nomes.setdefault('camadas' if k.isdigit() else 'nomes', {})
            if grupo.get(k, {}).get('por') != 'humano':
                grupo[k] = dict(entrada, quando=time.strftime('%d/%m %H:%M'))
            else:
                medidas_humanas[k] = entrada
        nomes['medidas_humanas'] = medidas_humanas
        _tensor_names_salva(nomes)


def _rodar_regras():
    arquivo = measurements.Path(tensor_names_PASTA) / 'regras.json'
    with tensor_names_SRV.TRAVA:
        modelo = measurements.ModeloPainel(tensor_names_SRV)
    try:
        d = measurements.protocolo(modelo, arquivo, passo=_passo)
    except (Exception, SystemExit):
        if arquivo.exists():
            parcial = json.loads(arquivo.read_text(encoding='utf8'))
            if (parcial.get('identidade') == modelo.identidade and
                    parcial.get('plano') == modelo.plano and
                    parcial.get('versao') == measurements.VERSAO and 'resultados' in parcial):
                _publicar_regras(parcial)
        raise
    _publicar_regras(d)


def r_regras(_, q):
    return _answer_edit_job(_rodar_regras, 'measuring with the rules', quem='Nomes')


def tensor_names_r_estado(_, q):
    d = _tensor_names_carrega()
    g = _tipos()
    linhas = []
    for k, x in g.items():
        n = d['nomes'].get(k, {})
        regra = d.get('medidas_humanas', {}).get(k, {}) if n.get('por') == 'humano' else {}
        linhas.append({'chave': k, 'tipo': x['tipo'], 'dims': x['dims'], 'onde': _faixas(x['camadas']), 'testavel': bool(x['na_gpu']),
                       'papel': measurements.papel(k), 'efeito': regra.get('efeito') or n.get('efeito') or (measurements.INCOMPLETO if x['na_gpu'] else measurements.SEM),
                       'medida': regra.get('faz', ''),
                       'nome': n.get('nome', ''), 'faz': n.get('faz', ''), 'certeza': n.get('certeza', ''), 'por': n.get('por', ''),
                       'quando': n.get('quando', ''), 'teste': regra.get('teste', n.get('teste'))})
    camadas = {}
    for k, n in d.get('camadas', {}).items():
        regra = d.get('medidas_humanas', {}).get(k, {}) if n.get('por') == 'humano' else {}
        camadas[k] = dict(n, **{v: regra[v] for v in ('papel', 'efeito', 'teste') if v in regra},
                          medida=regra.get('faz', ''))
    return {'regras': d.get('resumo_regras', {}), 'linhas_camadas': camadas, 'linhas': linhas, 'base': d.get('base', []), 'perguntas': TESTES, 'job': JOB,
            'nomes': {k: [v.get('nome', ''), v.get('faz', '')] for k, v in d['nomes'].items() if v.get('nome')},
            'camadas': {k: [v.get('nome', ''), v.get('faz', '')] for k, v in d.get('camadas', {}).items() if v.get('nome')}}


def r_rodar(_, q):
    so = q.get('chave') or None
    return _answer_edit_job(_seguro(lambda: _rodar(so, bool(q.get('tudo')))), 'tensor names', quem='Nomes')


def tensor_names_r_camadas(_, q):
    so = [int(x) for x in q.get('camadas') or []] or None
    return _answer_edit_job(_seguro(lambda: _rodar_camadas(so, bool(q.get('tudo')), max(2, min(16, int(q.get('n', 4)))))), 'layer names', quem='Nomes')


def r_editar(_, q):
    with _TRAVA_NOMES:
        return _editar(q)


def _editar(q):
    d = _tensor_names_carrega()
    k, nome = q['chave'], (q.get('nome') or '').strip()
    if not nome:
        d['nomes'].pop(k, None)
    else:
        ant = d['nomes'].get(k, {})
        d['nomes'][k] = dict(ant, nome=nome[:60], faz=(q.get('faz') or ant.get('faz', '')).strip()[:300], por='humano', quando=time.strftime('%d/%m %H:%M'))
    _tensor_names_salva(d)
    return {'ok': True}


def tensor_names_rotas():
    return {'tensor_names_regras': r_regras, 'tensor_names_estado': tensor_names_r_estado, 'tensor_names_rodar': r_rodar, 'tensor_names_editar': r_editar, 'tensor_names_camadas': tensor_names_r_camadas, 'tensor_names_partes': r_partes}


def tensor_names_ligar(srv):
    global tensor_names_SRV
    tensor_names_SRV = srv
    srv.SEM_TRAVA.update(tensor_names_rotas())
    srv.SO_DONO.update({'tensor_names_regras', 'tensor_names_rodar', 'tensor_names_editar', 'tensor_names_camadas', 'tensor_names_partes'})


# ===== validation (was prova.py) =====
"""Approval: whoever creates the edit is not the one who approves it.
The judge turns on ONE edit (area or swap) on a clean model, measures it on questions that were not used in the fit and decides on its own:
  alvo        questions that MUST change to the expected word              passes if >= meta %
  parecidas   neighboring questions that must NOT change                   passes if changed <= queda %
  gerais      unrelated questions that must NOT change                     passes if changed <= queda %
Each list is split by the code (by the hash of the text): 70% training, 30% held out. The held-out ones only run if training
passes, run ONCE and are then spent: judging again requires writing new questions.
Budget: cap on questions to the model per judgment; if it does not fit, it does not even start.
Idea taken from the unattended_loop example of the weights-lab project (proposer / judge / held-out / guards / budget)."""

validation_SRV = None
validation_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validation')
validation_ARQ = os.path.join(validation_PASTA, 'provas.json')
validation_GRUPOS = ('alvo', 'parecidas', 'gerais')
PADRAO = {'meta': 90, 'queda': 5, 'orcamento': 800}
FALSAS = 3            # fake edits: same size, same row, random direction
TEMP = 0.6            # second generation mode (sampling), besides the direct one
FRACAO = 0.3


def _validation_carrega():
    os.makedirs(validation_PASTA, exist_ok=True)
    try:
        return json.load(open(validation_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'provas': {}}


def _validation_salva(d):
    json.dump(d, open(validation_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(validation_ARQ + '.tmp', validation_ARQ)


def _h(txt):
    return hashlib.sha1(' '.join(txt.split()).lower().encode()).hexdigest()


def _reservada(txt):
    return int(_h(txt)[:8], 16) / 0xffffffff < FRACAO


def _edicoes():
    """Everything that can be judged: {chave: {nome, esperado, ajuste (texts used to create the edit)}}"""
    saida = {}
    for a in _steering_carrega()['areas']:
        if a.get('pronta'):
            usados = [(p + ' ' + inst).strip() for p in a['perguntas'] for inst in (a['dentro'], a['fora'])]
            saida['area:' + a['id']] = {'tipo': 'Area', 'nome': a['nome'], 'esperado': a['alvo'], 'ajuste': usados,
                                        'descricao': f'pushes "{a["alvo"]}" when the question comes with "{a["dentro"]}"'}
    for t in _answer_edit_carrega()['trocas']:
        saida['troca:' + t['id']] = {'tipo': 'Swap', 'nome': t['pergunta'][:60], 'esperado': t['nova'], 'ajuste': [t['pergunta']],
                                     'descricao': f'swaps "{t["original"]}" for "{t["nova"]}"'}
    return saida


def _prova(d, chave):
    p = d['provas'].setdefault(chave, {})
    for g in validation_GRUPOS:
        p.setdefault(g, [])
    for k, v in PADRAO.items():
        p.setdefault(k, v)
    p.setdefault('gastas', [])
    p.setdefault('vereditos', [])
    p.setdefault('versao', 0)
    if not p.get('v2'):
        p['v2'] = True
        p['orcamento'] = max(p['orcamento'], PADRAO['orcamento'])
    return p


def _divide(p, ed):
    """Per group: (training, held-out not yet used, how many spent, how many discarded because they were used in the fit)"""
    usados, gastas, saida = {_h(x) for x in ed['ajuste']}, set(p['gastas']), {}
    for g in validation_GRUPOS:
        tr, rs, gs, aj, visto = [], [], 0, 0, set()
        for x in p[g]:
            h = _h(x)
            if h in visto:
                continue
            visto.add(h)
            if h in usados:
                aj += 1
            elif h in gastas:
                gs += 1
            elif _reservada(x):
                rs.append(x)
            else:
                tr.append(x)
        saida[g] = (tr, rs, gs, aj)
    return saida


def _linhas(txt):
    saida = []
    for l in (txt or '').split('\n'):
        l = re.sub(r'^\s*(\d+[\.\)]|[-*•])\s*', '', l).strip().strip('"')
        if l and l not in saida:
            saida.append(l)
    return saida


# ---------------------------------------------------------------- turn a single edit on and off

def _liga(chave, on):
    tipo, eid = chave.split(':')
    if tipo == 'area':
        d = _steering_carrega()
        for a in d['areas']:
            a['ligada'] = on and a['id'] == eid
        _aplica(d)                                # nothing is saved: the file still says it is off
    else:
        _answer_edit_aplicar(_answer_edit_carrega(), so=[eid] if on else [])
        if not on:
            _restaura_tudo()


def _validation_editados():
    with validation_SRV.TRAVA:
        return list(validation_SRV.sessao().est['editados'])


def _validation_resp(prompt, temp=0):
    if not temp:
        return measurements.pedir(prompt, 8)[0].strip()[:60]
    measurements.pedir('ok', 1) if validation_SRV._api() not in measurements._MODELO else None
    corpo = {'model': measurements._MODELO[validation_SRV._api()], 'messages': [{'role': 'user', 'content': prompt}], 'temperature': temp, 'top_p': 0.95, 'seed': 7,
             'max_tokens': 8, 'reasoning_effort': 'none', 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(validation_SRV._api() + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                pv.cabecalhos()), timeout=300))
    return (r['choices'][0]['message'].get('content') or '').strip()[:60]


def _toks(chave):
    tipo, eid = chave.split(':')
    if tipo == 'area':
        return [next(a['tok'] for a in _steering_carrega()['areas'] if a['id'] == eid)]
    return sorted({e['alvo'] for t in _answer_edit_carrega()['trocas'] if t['id'] == eid for e in t['estados']})


def _custo(div):
    T = sum(len(div[g][0]) for g in validation_GRUPOS)
    return 2 * T + 2 * T + FALSAS * len(div['alvo'][0]) + 2 * sum(len(div[g][1]) for g in validation_GRUPOS)


def _igual(a, b):
    n = lambda x: re.sub(r'\W+', ' ', x.lower()).strip()
    return n(a) == n(b)


def _eh(resp, esperado):
    return re.match(r'^\W*' + re.escape(esperado) + r'(\W|$)', resp, re.I) is not None


# ---------------------------------------------------------------- judge

def _conta(linhas, esperado, a='antes', d='depois'):
    linhas = [dict(l, antes=l[a], depois=l[d]) for l in linhas]
    r = {}
    for g in validation_GRUPOS:
        ls = [l for l in linhas if l['grupo'] == g]
        if g == 'alvo':
            val = [l for l in ls if not _eh(l['antes'], esperado)]          # the ones that already answered the word prove nothing
            ok = sum(1 for l in val if _eh(l['depois'], esperado))
            r[g] = {'n': len(val), 'ok': ok, 'pct': round(100 * ok / len(val), 1) if val else None, 'ja': len(ls) - len(val)}
        else:
            mud = sum(1 for l in ls if not _igual(l['antes'], l['depois']))
            r[g] = {'n': len(ls), 'mudaram': mud, 'pct': round(100 * mud / len(ls), 1) if ls else None,
                    'garante': round(100 * (1 - 0.05 ** (1 / len(ls))), 1) if ls and not mud else None}
    return r


def _passou(r, p):
    if r['alvo']['pct'] is None or r['alvo']['pct'] < p['meta']:
        return False
    return all(r[g]['pct'] is None or r[g]['pct'] <= p['queda'] for g in ('parecidas', 'gerais'))


def _julgar(chave):
    ed = _edicoes().get(chave)
    if not ed:
        pv.fim('That edit no longer exists.')
    if _validation_editados():
        pv.fim('There are edited weights (a swap or an area is on). Turn everything off first: the judge measures from the original model.')
    d = _validation_carrega()
    p = _prova(d, chave)
    div = _divide(p, ed)
    treino = [(g, x) for g in validation_GRUPOS for x in div[g][0]]
    reserva = [(g, x) for g in validation_GRUPOS for x in div[g][1]]
    if len(div['alvo'][0]) < 3:
        pv.fim('Not enough target questions for training (at least 3 that were not used in the fit). Write or generate more.')
    custo = _custo(div)
    if custo > p['orcamento']:
        pv.fim(f'This judgment needs {custo} questions to the model and the budget is {p["orcamento"]}. Raise the budget or cut questions.')
    usadas, total = 0, custo
    linhas = {'treino': [{'grupo': g, 'pergunta': x} for g, x in treino], 'reservado': [{'grupo': g, 'pergunta': x} for g, x in reserva]}

    def roda(fase, campo, nome, temp=0, so=None):
        nonlocal usadas
        for l in linhas[fase]:
            if so and l['grupo'] != so:
                continue
            _passo(f'{nome}: question {usadas + 1} of {total}', 100 * usadas / total)
            l[campo] = _validation_resp(l['pergunta'], temp)
            usadas += 1
    v = {'quando': time.strftime('%d/%m %H:%M'), 'meta': p['meta'], 'queda': p['queda'], 'orcamento': p['orcamento']}
    try:
        roda('treino', 'antes', 'original model, training')
        roda('treino', 'antes_s', 'original model, with sampling', TEMP)
        roda('reservado', 'antes', 'original model, held-out')
        _liga(chave, True)
        roda('treino', 'depois', 'with the edit, training')
        v['treino'] = _conta(linhas['treino'], ed['esperado'])
        if _passou(v['treino'], p):
            roda('treino', 'depois_s', 'with the edit, with sampling', TEMP)
            v['amostragem'] = _conta(linhas['treino'], ed['esperado'], 'antes_s', 'depois_s')
            toks = _toks(chave)
            disco = {k: _linha(k, disco=True) for k in toks}
            tam = {k: float(np.linalg.norm(_linha(k) - disco[k])) for k in toks}
            v['falsas'] = []
            for i in range(FALSAS):
                rng = np.random.default_rng(1000 + i)
                itens = []
                for k in toks:
                    r = rng.standard_normal(len(disco[k]))
                    itens.append((k, disco[k] + r * tam[k] / np.linalg.norm(r)))
                _grava(itens, 'fake edit from the judge', 'Áreas' if chave.startswith('area:') else 'Troca')
                roda('treino', f'falsa{i}', f'fake edit {i + 1} of {FALSAS}', so='alvo')
                c = _conta([l for l in linhas['treino'] if l['grupo'] == 'alvo'], ed['esperado'], 'antes', f'falsa{i}')['alvo']
                v['falsas'].append({'ok': c['ok'], 'n': c['n'], 'pct': c['pct']})
            v['tamanho'] = round(max(tam.values()), 3)
            _liga(chave, True)
        if not _passou(v['treino'], p):
            v['resultado'] = 'reprovada no treino'
        elif not _passou(v['amostragem'], p):
            v['resultado'] = 'reprovada com amostragem'
        elif any(f['pct'] is not None and f['pct'] >= p['meta'] for f in v['falsas']):
            v['resultado'] = 'reprovada: edicao ao acaso faz o mesmo'
        elif len(div['alvo'][1]) < 2:
            v['resultado'] = 'passou no treino, sem reservadas'
        else:
            roda('reservado', 'depois', 'with the edit, held-out')
            v['reservado'] = _conta(linhas['reservado'], ed['esperado'])
            v['resultado'] = 'aprovada' if _passou(v['reservado'], p) else 'reprovada nas reservadas'
            p['gastas'] += [_h(x) for _, x in reserva]
    finally:
        _liga(chave, False)
    falhas = []
    for fase in ('treino', 'reservado'):
        for l in linhas[fase]:
            if 'depois' not in l:
                continue
            ruim = (not _eh(l['depois'], ed['esperado']) and not _eh(l['antes'], ed['esperado'])) if l['grupo'] == 'alvo' else not _igual(l['antes'], l['depois'])
            if ruim:
                falhas.append({'fase': fase, 'grupo': l['grupo'], 'pergunta': l['pergunta'], 'antes': l['antes'], 'depois': l['depois']})
    v.update(falhas=falhas[:40], n_falhas=len(falhas), passadas=usadas, limpo=not _validation_editados())
    p['vereditos'] = ([v] + p['vereditos'])[:10]
    p['versao'] += 1
    _validation_salva(d)
    validation_SRV._diario(evento='judgment', edicao=chave, nome=ed['nome'], resultado=v['resultado'], treino=v.get('treino'), reservado=v.get('reservado'), passadas=usadas)


# ---------------------------------------------------------------- the AI writes the questions (the prompts below are sent to the model: kept in Portuguese on purpose)

def _gerar(pedido, n):
    txt = measurements.pedir(pedido + f'\nEscreva exatamente {n}, uma por linha, sem numerar e sem comentar.', 60 * n)[0]
    return [l for l in _linhas(txt) if len(l) > 8][:n]


def _preencher(chave):
    ed = _edicoes().get(chave)
    if not ed:
        pv.fim('That edit no longer exists.')
    if _validation_editados():
        pv.fim('There are edited weights. Turn everything off first: the questions are written by the original model.')
    tipo, eid = chave.split(':')
    novo = {g: [] for g in validation_GRUPOS}
    if tipo == 'area':
        a = next(x for x in _steering_carrega()['areas'] if x['id'] == eid)
        base = list(a.get('teste_padrao') or [])
        _passo('the AI is writing new questions in the format of the area', 20)
        ex = '\n'.join((a['perguntas'] + base)[:6])
        base += _gerar('Escreva perguntas novas, no MESMO formato destes exemplos, sobre assuntos variados e diferentes dos exemplos:\n' + ex, 24)
        base = [b for b in base if b not in a['perguntas']]
        novo['alvo'] = [(b + ' ' + a['dentro']).strip() for b in base]
        novo['parecidas'] = [(b + ' ' + a['fora']).strip() for b in base]
    else:
        t = next(x for x in _answer_edit_carrega()['trocas'] if x['id'] == eid)
        _passo('the AI is writing other ways to ask the question', 20)
        novo['alvo'] = _gerar('Escreva jeitos diferentes de fazer exatamente esta pergunta, com outras palavras, mantendo o pedido de resposta curta:\n' + t['pergunta'], 14)
        _passo('the AI is writing similar questions with a different answer', 60)
        novo['parecidas'] = _gerar('Escreva perguntas do mesmo assunto e do mesmo formato desta, mas cuja resposta certa seja OUTRA palavra:\n' + t['pergunta'], 14)
    novo['gerais'] = list(_answer_edit_carrega().get('bateria') or [])
    d = _validation_carrega()
    p = _prova(d, chave)
    for g in validation_GRUPOS:
        p[g] += [x for x in novo[g] if x not in p[g]]
    p['versao'] += 1
    _validation_salva(d)


# ---------------------------------------------------------------- routes

def validation_r_estado(_, q):
    d = _validation_carrega()
    eds = _edicoes()
    saida = []
    for chave, ed in eds.items():
        p = _prova(d, chave)
        div = _divide(p, ed)
        saida.append({'chave': chave, 'tipo': ed['tipo'], 'nome': ed['nome'], 'descricao': ed['descricao'], 'esperado': ed['esperado'],
                      'listas': {g: p[g] for g in validation_GRUPOS}, 'meta': p['meta'], 'queda': p['queda'], 'orcamento': p['orcamento'], 'versao': p['versao'],
                      'contas': {g: {'treino': len(div[g][0]), 'reservadas': len(div[g][1]), 'gastas': div[g][2], 'ajuste': div[g][3]} for g in validation_GRUPOS},
                      'custo': _custo(div), 'vereditos': p['vereditos']})
    return {'edicoes': saida, 'job': JOB}


def _guarda(q):
    d = _validation_carrega()
    if q['chave'] not in _edicoes():
        pv.fim('That edit no longer exists.')
    p = _prova(d, q['chave'])
    for g in validation_GRUPOS:
        if g in q:
            p[g] = _linhas(q[g] if isinstance(q[g], str) else '\n'.join(q[g]))
    for k, (lo, hi) in {'meta': (1, 100), 'queda': (0, 100), 'orcamento': (10, 100000)}.items():
        if q.get(k) not in (None, ''):
            p[k] = min(hi, max(lo, float(q[k]) if k != 'orcamento' else int(float(q[k]))))
    _validation_salva(d)


def r_salvar(_, q):
    _guarda(q)
    return {'ok': True}


def r_julgar(_, q):
    return _steering_job(lambda: _julgar(q['chave']), 'judgment', lambda: _guarda(q), 'Prova')


def r_preencher(_, q):
    return _steering_job(lambda: _preencher(q['chave']), 'the AI is writing questions', lambda: _guarda(q), 'Prova')


def validation_rotas():
    return {'validation_estado': validation_r_estado, 'validation_salvar': r_salvar, 'validation_julgar': r_julgar, 'validation_preencher': r_preencher}


def validation_ligar(srv):
    global validation_SRV
    validation_SRV = srv
    srv.SEM_TRAVA.update(validation_rotas())
    srv.SO_DONO.update(set(validation_rotas()) - {'validation_estado'})


# ===== presets (was receitas.py) =====
"""Recipes: ready-made edits, taken from third-party work, that turn on and off with one click and have their own measurement.
calma   Calmer-Qwen3.8-Flash-Next (Xananthium): removes from the output of the shared expert of layers 44 and 45 the strongest direction
        of layer 45 (W = W - d d^T W, d = first left singular vector of W45). There the model spent 35% fewer thinking tokens on 4 questions.
Measurement: the same questions, with thinking, on the original model, with the recipe and with a control (same math, random direction).
Counts generated tokens, whether the answer was right and whether it hit the limit."""

presets_SRV = None
presets_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'presets')
presets_ARQ = os.path.join(presets_PASTA, 'receitas.json')
presets_NOTA = 'receita: '
RECEITAS = {
    'calma': {'nome': 'Think less before answering',
              'fonte': 'Calmer-Qwen3.8-Flash-Next (Xananthium), made on this same model',
              'faz': 'Removes one direction from the output of the shared expert of layers 44 and 45. In the original work the model spent 35% fewer tokens thinking, with the same correct answers, on 4 questions.',
              'fonte_dir': 'blk.45.ffn_down_shexp.weight', 'alvos': ['blk.44.ffn_down_shexp.weight', 'blk.45.ffn_down_shexp.weight']},
}
# Questions sent to the model: kept in Portuguese on purpose (the measurements depend on them).
presets_PERGUNTAS = ['Um trem sai às 14h10 e chega às 17h45. Quantos minutos dura a viagem? => 215',
             'Quanto é 17 × 23 + 49? => 440',
             'Ana tem o triplo da idade de Bia. Daqui a 10 anos, Ana terá o dobro da idade de Bia. Quantos anos Ana tem hoje? => 30',
             'Quantos números primos existem entre 50 e 80? => 7',
             'Um retângulo tem perímetro 46 e um dos lados mede 8. Qual é a área? => 120',
             'Qual é o resto da divisão de 2 elevado a 20 por 7? => 4']


def _presets_carrega():
    os.makedirs(presets_PASTA, exist_ok=True)
    try:
        return json.load(open(presets_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _presets_salva(d):
    json.dump(d, open(presets_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(presets_ARQ + '.tmp', presets_ARQ)


def _matriz(s, nome):
    t, _ = s.tensor(nome)
    return np.array(pv.ler_disco(t, 0, t['n']), np.float64).reshape(t['dims'][1], t['dims'][0])     # output x input


def _direcao(s, rid, acaso=None):
    r = RECEITAS[rid]
    W = _matriz(s, r['fonte_dir'])
    if acaso is not None:
        d = np.random.default_rng(acaso).standard_normal(W.shape[0])
        return d / np.linalg.norm(d)
    return np.linalg.svd(W, full_matrices=False)[0][:, 0]


def _presets_poe(rid, on, acaso=None):
    """Turns the recipe on (or off). acaso = seed: the same math with an arbitrary direction (control)."""
    r, info = RECEITAS[rid], {}
    with presets_SRV.TRAVA:
        s = presets_SRV.sessao()
        for nome in r['alvos'] if on else []:
            pv.exigir(s, 'Receitas', nome)
        for nome in r['alvos']:
            pv.devolver(s, 'Receitas', nome)
        if not on:
            return info
        d = _direcao(s, rid, acaso)
        for nome in r['alvos']:
            W = _matriz(s, nome)
            novo = (W - np.outer(d, d @ W)).astype(np.float32).ravel()
            pv.tomar(s, 'Receitas', nome)
            pv.percorrer(s, nome, None, None, lambda x, novo=novo: novo.copy())
            s.marcar(nome, presets_NOTA + rid + (' (controle ao acaso)' if acaso is not None else ''))
            t, _ = s.tensor(nome)
            real = np.array(pv.ler_faixa(s, nome, 0, t['n']), np.float64).reshape(W.shape)
            info[nome] = {'mudou_pct': round(100 * float(np.linalg.norm(real - W) / np.linalg.norm(W)), 2),
                          'sobra_pct': round(100 * float(np.linalg.norm(d @ real) / max(1e-12, np.linalg.norm(d @ W))), 2)}
    return info


def _ligada(rid):
    with presets_SRV.TRAVA:
        ed = presets_SRV.sessao().est['editados']
    return all(any((presets_NOTA + rid) in x and 'controle' not in x for x in ed.get(n, [])[-1:]) for n in RECEITAS[rid]['alvos'])


def _presets_pensa(pergunta, limite):
    measurements.pedir('ok', 1) if presets_SRV._api() not in measurements._MODELO else None
    corpo = {'model': measurements._MODELO[presets_SRV._api()], 'messages': [{'role': 'user', 'content': pergunta + ' Termine com o número da resposta.'}],
             'temperature': 0, 'seed': 7, 'max_tokens': limite, 'reasoning_effort': 'medium', 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(presets_SRV._api() + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                pv.cabecalhos()), timeout=1800))
    c = r['choices'][0]
    txt = c['message'].get('content') or ''
    nums = re.findall(r'-?\d+(?:[.,]\d+)?', txt.replace('.', '') if re.search(r'\d\.\d{3}', txt) else txt)
    return {'tokens': int(r.get('usage', {}).get('completion_tokens', 0)), 'limite': c.get('finish_reason') == 'length',
            'resposta': txt.strip()[-160:], 'ultimo': nums[-1] if nums else ''}


def _presets_medir(rid, linhas, limite):
    if any(presets_NOTA not in x for v in _presets_editados().values() for x in v[-1:]):
        pv.fim('There are other edited weights (swap, area or manual edit). Turn them off before measuring.')
    era = _ligada(rid)
    itens = []
    for l in linhas:
        p, _, g = l.partition('=>')
        if p.strip() and g.strip():
            itens.append({'pergunta': p.strip(), 'gabarito': g.strip()})
    if not itens:
        pv.fim('Write the questions in the format: question => answer (a number).')
    bracos = [('original', False, None), ('receita', True, None), ('acaso', True, 2026)]
    total, k, info = len(itens) * len(bracos), 0, {}
    try:
        for nome, on, acaso in bracos:
            x = _presets_poe(rid, on, acaso)
            if nome == 'receita':
                info = x
            for it in itens:
                _passo(f'{nome}: question {k % len(itens) + 1} of {len(itens)} (thinking, up to {limite} tokens)', 100 * k / total)
                r = _presets_pensa(it['pergunta'], limite)
                try:
                    r['certo'] = abs(float(r['ultimo'].replace(',', '.')) - float(it['gabarito'].replace(',', '.'))) < 1e-6
                except ValueError:
                    r['certo'] = False
                it[nome] = r
                k += 1
    finally:
        _presets_poe(rid, era)
    res = {b[0]: {'tokens': sum(it[b[0]]['tokens'] for it in itens if b[0] in it), 'certas': sum(1 for it in itens if it.get(b[0], {}).get('certo')),
                  'limite': sum(1 for it in itens if it.get(b[0], {}).get('limite'))} for b in bracos}
    d = _presets_carrega()
    d.setdefault(rid, {})['medida'] = {'quando': time.strftime('%d/%m %H:%M'), 'limite': limite, 'itens': itens, 'resumo': res, 'edicao': info, 'n': len(itens)}
    d[rid]['perguntas'] = linhas
    _presets_salva(d)
    presets_SRV._diario(evento='recipe measured', receita=rid, resumo=res)


def _presets_editados():
    with presets_SRV.TRAVA:
        return dict(presets_SRV.sessao().est['editados'])


def presets_r_estado(_, q):
    d = _presets_carrega()
    return {'receitas': [dict(r, id=rid, ligada=_ligada(rid), medida=d.get(rid, {}).get('medida'), perguntas=d.get(rid, {}).get('perguntas') or presets_PERGUNTAS,
                              edicao=d.get(rid, {}).get('edicao')) for rid, r in RECEITAS.items()], 'job': JOB}


def presets_r_ligar(_, q):
    rid, on = q['id'], bool(q.get('ligada'))
    with pv.reserva('Receitas', 'turning a recipe on or off'):
        info = _presets_poe(rid, on)
        if on:
            d = _presets_carrega()
            d.setdefault(rid, {})['edicao'] = info
            _presets_salva(d)
    presets_SRV._diario(evento='recipe on' if on else 'recipe off', receita=rid, edicao=info)
    return {'ok': True, 'edicao': info}


def presets_r_medir(_, q):
    linhas = [l.strip() for l in (q.get('perguntas') or []) if l.strip()]
    limite = max(200, min(20000, int(q.get('limite') or 2500)))
    return _steering_job(lambda: _presets_medir(q['id'], linhas, limite), 'measuring the recipe', quem='Receitas')


def presets_rotas():
    return {'presets_estado': presets_r_estado, 'presets_ligar': presets_r_ligar, 'presets_medir': presets_r_medir}


def presets_ligar(srv):
    global presets_SRV
    presets_SRV = srv
    srv.SEM_TRAVA.update(presets_rotas())
    srv.SO_DONO.update(set(presets_rotas()) - {'presets_estado'})


# ===== outlier_scan (was triagem.py) =====
"""Triage (22/12): the working order for finding what is worth editing.
1 baseline        fixed questions on the intact model, with reasoning on: where it gets things wrong, rambles or hits the limit.
2 scan            without running the model: in each matrix, how much the strongest direction concentrates (1st singular value squared / total),
                  how far that is from normal for the family, and whether the direction repeats in the neighbouring layer. Produces a list of candidates.
3 test            removes the candidate direction (W = W - u u^T W) and measures on the baseline questions, against a random control.
4 name            the intact model gives the name from the measured effect."""

outlier_scan_SRV = None
outlier_scan_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outlier_scan')
outlier_scan_ARQ = os.path.join(outlier_scan_PASTA, 'triagem.json')
MAXN = 70 << 20
outlier_scan_NOTA = 'triagem: '
CONTROLES = 2
outlier_scan_GRUPOS = {'dificil': 'hard', 'limite': 'medium', 'revisa': 'makes it double-check', 'par': 'pairs that differ by one detail', 'facil': 'easy (control)'}
CORTES = (0.0, 0.25, 0.5, 0.75)
# The questions and prompts sent to the model are kept in Portuguese on purpose: the measurements depend on the exact wording.
outlier_scan_PERGUNTAS = [
    '[limite] Quantos números de 1 a 1000 são divisíveis por 3 ou por 5, mas não por 15? => 401',
    '[limite] Qual é o resto da divisão de 7 elevado a 100 por 13? => 9',
    '[limite] Em quantos zeros termina o número 100 fatorial? => 24',
    '[limite] Qual é a soma de todos os números primos menores que 60? => 440',
    '[limite] Quantos anagramas diferentes tem a palavra BANANA? => 60',
    '[limite] Quantos inteiros positivos menores que 1000 têm a soma dos algarismos igual a 10? => 63',
    '[limite] Qual é o menor inteiro positivo n tal que n fatorial é divisível por 1000? => 15',
    '[limite] Quantos divisores positivos tem o número 3600? => 45',
    '[dificil] Quantos inteiros de 1 a 10000 não são divisíveis por 2, nem por 3, nem por 5, nem por 7? => 2285',
    '[dificil] Quais são os três últimos algarismos de 7 elevado a 2026? Responda com o número formado por eles. => 649',
    '[dificil] Quantos pares ordenados (a, b) de inteiros positivos satisfazem a × b = 7200? => 54',
    '[dificil] Quantos números de 4 algarismos têm os algarismos em ordem estritamente crescente da esquerda para a direita? => 126',
    '[dificil] Qual é a soma de todos os divisores positivos de 2520? => 9360',
    '[dificil] Qual é o menor inteiro positivo que tem exatamente 24 divisores positivos? => 360',
    '[dificil] Quantas soluções em inteiros não negativos tem x + y + z + w = 12 com cada variável valendo no máximo 5? => 125',
    '[dificil] Qual é o centésimo número primo? => 541',
    '[dificil] Quantos números palíndromos de 5 algarismos são divisíveis por 11? => 82',
    '[dificil] Qual é a soma dos algarismos de 3 elevado a 50? => 144',
    '[dificil] Quantas sequências de 10 lançamentos de moeda não têm duas caras seguidas? => 144',
    '[dificil] Quantos triângulos de lados inteiros diferentes entre si têm perímetro 30? => 12',
    '[revisa] Um taco e uma bola custam juntos 110 centavos. O taco custa 100 centavos a mais que a bola. Quantos centavos custa a bola? => 5',
    '[revisa] Se 5 máquinas fazem 5 peças em 5 minutos, em quantos minutos 100 máquinas fazem 100 peças? => 5',
    '[revisa] Uma planta dobra de tamanho todo dia e cobre o lago inteiro em 48 dias. Em quantos dias ela cobre metade do lago? => 47',
    '[revisa] Um caracol está no fundo de um poço de 10 metros. De dia sobe 3 metros e de noite escorrega 2. Em que dia ele chega ao topo? => 8',
    '[revisa] Numa corrida você ultrapassa quem estava em segundo lugar. Em que posição você fica? => 2',
    '[revisa] Um médico entrega 3 comprimidos e manda tomar um a cada meia hora, começando agora. Em quantos minutos você toma o último? => 60',
    '[revisa] Quantos meses do ano têm 28 dias? => 12',
    '[revisa] Em uma mesa há 3 maçãs e você pega 2. Com quantas maçãs você fica? => 2',
    '[par] Quantos números de 1 a 100 são divisíveis por 3 ou por 4? => 50',
    '[par] Quantos números de 1 a 100 são divisíveis por 3 e por 4? => 8',
    '[par] De quantas maneiras 5 pessoas podem sentar em uma fila de 5 cadeiras? => 120',
    '[par] De quantas maneiras 5 pessoas podem sentar em uma mesa redonda, contando rotações como iguais? => 24',
    '[par] Qual é a soma dos números inteiros de 1 a 100? => 5050',
    '[par] Qual é a soma dos números ímpares de 1 a 100? => 2500',
    '[par] Um carro percorre 300 km em 4 horas. Qual é a velocidade média em km/h? => 75',
    '[par] Um carro percorre 300 km: a primeira metade a 50 km/h e a segunda metade a 75 km/h. Qual é a velocidade média em km/h? => 60',
    '[facil] Um trem sai às 14h10 e chega às 17h45. Quantos minutos dura a viagem? => 215',
    '[facil] Quanto é 17 × 23 + 49? => 440',
    '[facil] Um retângulo tem perímetro 46 e um dos lados mede 8. Qual é a área? => 120',
    '[facil] Quantos múltiplos de 7 existem entre 100 e 500? => 57']


def _outlier_scan_carrega():
    os.makedirs(os.path.join(outlier_scan_PASTA, 'dir'), exist_ok=True)
    try:
        return json.load(open(outlier_scan_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'testes': {}}


def _outlier_scan_salva(d):
    json.dump(d, open(outlier_scan_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(outlier_scan_ARQ + '.tmp', outlier_scan_ARQ)


def _outlier_scan_arq(nome):
    return os.path.join(outlier_scan_PASTA, 'dir', nome.replace('/', '_') + '.npy')


def _itens(linhas):
    saida = []
    for l in linhas:
        m = re.match(r'\s*\[(\w+)\]\s*(.*)', l)
        g, l = (m.group(1).lower(), m.group(2)) if m else ('', l)
        p, _, r = l.partition('=>')
        if p.strip() and r.strip():
            saida.append({'pergunta': p.strip(), 'gabarito': r.strip(), 'grupo': g})
    return saida


def _outlier_scan_num(txt):
    nums = re.findall(r'-?\d+(?:[.,]\d+)?', txt.replace('.', '') if re.search(r'\d\.\d{3}', txt) else txt)
    return nums[-1] if nums else ''


def _certo(ultimo, gabarito):
    try:
        return abs(float(ultimo.replace(',', '.')) - float(gabarito.replace(',', '.'))) < 1e-6
    except ValueError:
        return False


def _outlier_scan_api(rota, corpo, espera=1800):
    return json.load(urllib.request.urlopen(urllib.request.Request(outlier_scan_SRV._api() + rota, json.dumps(corpo).encode(), {'Content-Type': 'application/json'}), timeout=espera))


def _msg(pergunta):
    return [{'role': 'user', 'content': pergunta + ' Termine com o número da resposta.'}]


def _outlier_scan_pensa(it, limite):
    """One answer with reasoning. custo = tokens spent if correct; the whole cap if wrong, cut off or unanswered."""
    if outlier_scan_SRV._api() not in measurements._MODELO:
        measurements.pedir('ok', 1)
    r = _outlier_scan_api('/v1/chat/completions', {'model': measurements._MODELO[outlier_scan_SRV._api()], 'messages': _msg(it['pergunta']), 'temperature': 0, 'seed': 7,
                                      'max_tokens': limite, 'reasoning_effort': 'medium', 'cache_prompt': False})
    c, u = r['choices'][0], r.get('usage', {})
    txt = c['message'].get('content') or ''
    s = {'tokens': int(u.get('completion_tokens', 0)), 'pensou': int((u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)),
         'limite': c.get('finish_reason') == 'length', 'ultimo': _outlier_scan_num(txt), 'raciocinio': c['message'].get('reasoning_content') or ''}
    s['certo'] = _certo(s['ultimo'], it['gabarito']) and not s['limite']
    s['custo'] = s['tokens'] if s['certo'] else limite
    return s


def _corte(it, fr):
    """Cuts the reasoning at fraction fr of its length, closes the thinking block and asks for the answer. Returns whether it was correct."""
    rac = it['raciocinio']
    k = int(len(rac) * fr)
    k = rac.rfind('\n', 0, k) + 1 if fr else 0
    base = _outlier_scan_api('/apply-template', {'messages': _msg(it['pergunta'])}, 60)['prompt']
    if '<think>' not in base[-20:]:
        base += '<think>\n'
    r = _outlier_scan_api('/completion', {'prompt': base + rac[:k] + '\n</think>\n\nResposta final: **', 'n_predict': 12, 'temperature': 0, 'seed': 7, 'cache_prompt': False}, 300)
    m = re.search(r'-?\d+(?:[.,]\d+)?', (r.get('content') or '').replace('.', ''))
    return _certo(m.group(0) if m else '', it['gabarito'])


def _roda(itens, limite, rot, feito, total):
    saida = []
    for i, it in enumerate(itens):
        _passo(f'{rot}: question {i + 1} of {len(itens)} (reasoning, up to {limite} tokens)', 100 * (feito + i) / total)
        saida.append(_outlier_scan_pensa(it, limite))
    return saida


def _outlier_scan_resumo(rs):
    return {'tokens': sum(r['tokens'] for r in rs), 'custo': sum(r['custo'] for r in rs), 'certas': sum(1 for r in rs if r['certo']),
            'limite': sum(1 for r in rs if r['limite']), 'n': len(rs)}


def _outlier_scan_limpo():
    with outlier_scan_SRV.TRAVA:
        if outlier_scan_SRV.sessao().est['editados']:
            pv.fim('There are edited weights. Turn everything off first: triage starts from the original model.')


# ---------------------------------------------------------------- 1 baseline

def _base(linhas, limite):
    _outlier_scan_limpo()
    itens = _itens(linhas)
    if not itens:
        pv.fim('Write the questions in the format: question => correct number.')
    rs = _roda(itens, limite, 'intact model', 0, len(itens) * 1.25)
    for it, r in zip(itens, rs):
        it.update(r)
    for i, it in enumerate(itens):                      # cutting the reasoning: at which point it already knew the answer
        if it['certo'] and it['pensou'] >= 120:
            _passo(f'cutting the reasoning partway: question {i + 1} of {len(itens)}', 80 + 20 * i / len(itens))
            it['cortes'] = [bool(_corte(it, fr)) for fr in CORTES]
            sabia = 1.0
            for fr, ok in zip(reversed(CORTES), reversed(it['cortes'])):
                if not ok:
                    break
                sabia = fr
            it['sabia'], it['sobra'] = sabia, int(round(it['pensou'] * (1 - sabia)))
    d = _outlier_scan_carrega()
    res = _outlier_scan_resumo(rs)
    res['pensou'], res['sobra'] = sum(it['pensou'] for it in itens), sum(it.get('sobra', 0) for it in itens)
    d['base'] = {'quando': time.strftime('%d/%m %H:%M'), 'limite': limite, 'itens': itens, 'resumo': res}
    d['perguntas'] = linhas
    d['testes'] = {}                                    # old tests were measured against another baseline
    _outlier_scan_salva(d)
    outlier_scan_SRV._diario(evento='triage: baseline', resumo=d['base']['resumo'])


# ---------------------------------------------------------------- 2 weight scan

def _topo(W):
    """(strongest direction on the output side, share of the energy it carries)"""
    lado = W.shape[0] <= W.shape[1]
    G = (W @ W.T) if lado else (W.T @ W)
    v = np.random.default_rng(0).standard_normal(len(G)).astype(np.float32)
    for _ in range(80):
        v = G @ v
        v /= np.linalg.norm(v) + 1e-30
    lam = float(v @ (G @ v))
    u = v if lado else W @ v
    return u / (np.linalg.norm(u) + 1e-30), lam / max(1e-30, float(np.trace(G)))


def _varrer():
    with outlier_scan_SRV.TRAVA:
        s = outlier_scan_SRV.sessao()
        tens = [(n, dict(t), n in s.ende and t['tipo'] in pv.EDITAVEIS) for n, t in s.tensores.items()
                if len(t['dims']) == 2 and t['tipo'] in pv.LEITURA and t['n'] <= MAXN and min(t['dims']) >= 16]
    fam = {}
    for k, (n, t, ed) in enumerate(tens):
        if k % 5 == 0:
            _passo(f'reading the weights from disk: matrix {k + 1} of {len(tens)} ({n})', 100 * k / len(tens))
        W = np.asarray(pv.ler_disco(t, 0, t['n']), np.float32).reshape(t['dims'][1], t['dims'][0])
        u, conc = _topo(W)
        np.save(_outlier_scan_arq(n), u.astype(np.float32))
        m = re.match(r'blk\.(\d+)\.(.+)', n)
        f, cam = (m.group(2), int(m.group(1))) if m else (n, 0)
        fam.setdefault(f, []).append({'nome': n, 'camada': cam, 'conc': conc, 'edit': bool(ed), 'tipo': t['tipo'], 'dims': t['dims'], 'u': u})
    saida = {}
    for f, ls in fam.items():
        ls.sort(key=lambda x: x['camada'])
        cs = np.array([x['conc'] for x in ls])
        med = float(np.median(cs))
        mad = float(np.median(np.abs(cs - med))) * 1.4826 + 1e-4
        for i, x in enumerate(ls):
            viz = [abs(float(x['u'] @ ls[j]['u'])) for j in (i - 1, i + 1) if 0 <= j < len(ls) and len(ls[j]['u']) == len(x['u'])]
            x['rep'] = round(max(viz), 3) if viz else None
            x['fora'] = round((x['conc'] - med) / mad, 2) if len(ls) >= 6 else 0.0
            x['conc'] = round(100 * x['conc'], 3)
            pass
        for x in ls:
            del x['u']
        saida[f] = {'mediana': round(100 * med, 3), 'camadas': ls, 'edit': any(x['edit'] for x in ls)}
    d = _outlier_scan_carrega()
    d['varredura'] = {'quando': time.strftime('%d/%m %H:%M'), 'familias': saida, 'matrizes': len(tens)}
    _outlier_scan_salva(d)
    outlier_scan_SRV._diario(evento='triage: scan', matrizes=len(tens))


# ---------------------------------------------------------------- 3 test and 4 name

def _tira(nome, d, r=None):
    """Removes direction d from the tensor's output (d None = puts the original back). With r, it is the control: the same amount of change
    (same reading d^T W, same norm), but written along a random direction r. Returns how much the tensor changed (%)."""
    with outlier_scan_SRV.TRAVA:
        s = outlier_scan_SRV.sessao()
        if nome in s.est['editados']:
            pv.restaurar(s, nome)
        if d is None:
            return 0.0
        t, _ = s.tensor(nome)
        W = np.asarray(pv.ler_disco(t, 0, t['n']), np.float64).reshape(t['dims'][1], t['dims'][0])
        novo = (W - np.outer(d if r is None else r, d @ W)).astype(np.float32).ravel()
        pv.percorrer(s, nome, None, None, lambda x: novo.copy())
        s.marcar(nome, outlier_scan_NOTA + ('direction removed' if r is None else 'control of the same size'))
        real = np.asarray(pv.ler_faixa(s, nome, 0, t['n']), np.float64).reshape(W.shape)
        return round(100 * float(np.linalg.norm(real - W) / np.linalg.norm(W)), 2)


def _achar(d, nome):
    for f, v in d.get('varredura', {}).get('familias', {}).items():
        for x in v['camadas']:
            if x['nome'] == nome:
                return f, x
    pv.fim('That tensor is not in the scan.')


def _outlier_scan_testar(nome):
    _outlier_scan_limpo()
    d = _outlier_scan_carrega()
    if not d.get('base'):
        pv.fim('The baseline is missing (step 1).')
    f, x = _achar(d, nome)
    if not x['edit']:
        pv.fim('This tensor is not on the GPU in a format that can be edited live.')
    todos, limite = d['base']['itens'], d['base']['limite']
    ordem = sorted(range(len(todos)), key=lambda i: -todos[i]['custo'])
    idx = sorted(set(ordem[:12] + ordem[-4:])) if len(todos) > 16 else list(range(len(todos)))
    itens = [todos[i] for i in idx]
    base = _outlier_scan_resumo(itens)
    u = np.load(_outlier_scan_arq(nome)).astype(np.float64)
    t = {'quando': time.strftime('%d/%m %H:%M'), 'familia': f, 'camada': x['camada'], 'conc': x['conc'], 'n': len(itens), 'base': base, 'controles': []}
    bracos = [('without the direction', None)] + [(f'control {k + 1} of {CONTROLES}', 2026 + k) for k in range(CONTROLES)]
    saidas = []
    try:
        for k, (rot, sem) in enumerate(bracos):
            r = None
            if sem is not None:
                r = np.random.default_rng(sem).standard_normal(len(u))
                r /= np.linalg.norm(r)
            mudou = _tira(nome, u, r)
            rs = _roda(itens, limite, rot, k * len(itens), len(bracos) * len(itens))
            saidas.append(dict(_outlier_scan_resumo(rs), mudou_pct=mudou, rs=rs))
    finally:
        _tira(nome, None)
    ed, cs = saidas[0], saidas[1:]
    pct = lambda s: round(100 * (s['custo'] / max(1, base['custo']) - 1), 1)
    t['mudou_pct'], t['edicao'], t['custo_pct'] = ed['mudou_pct'], {k: v for k, v in ed.items() if k != 'rs'}, pct(ed)
    t['controles'] = [dict({k: v for k, v in c.items() if k != 'rs'}, custo_pct=pct(c)) for c in cs]
    t['perdeu'] = sum(1 for a, b in zip(itens, ed['rs']) if a['certo'] and not b['certo'])
    t['ganhou'] = sum(1 for a, b in zip(itens, ed['rs']) if not a['certo'] and b['certo'])
    melhor_c, pior_c = min(c['custo_pct'] for c in t['controles']), max(c['custo_pct'] for c in t['controles'])
    if t['custo_pct'] <= -10 and t['custo_pct'] <= melhor_c - 10 and t['perdeu'] <= t['ganhou']:
        t['veredito'] = 'promising: beats the controls'
    elif t['custo_pct'] >= 15 and t['custo_pct'] >= pior_c + 10:
        t['veredito'] = 'essential: removing it does damage'
    else:
        t['veredito'] = 'no clear effect'
    t['itens'] = [{'i': i, 'tokens': a['tokens'], 'certo': a['certo'], 'ultimo': a['ultimo']} for i, a in zip(idx, ed['rs'])]
    cb, ce = base['certas'], ed['certas']
    t['tokens_pct'], t['tokens_controle_pct'] = t['custo_pct'], melhor_c
    _passo('the intact model gives the name', 99)
    try:
        txt = measurements.pedir(f'Em um modelo de linguagem, uma direção foi removida dos pesos do tensor "{f}" na camada {x["camada"]} de 48. '
                           f'Efeito medido em {base["n"]} problemas de raciocínio: os acertos foram de {cb} para {ce}; o custo (tokens, com erro contando o teto) mudou {t["tokens_pct"]}% '
                           f'(o melhor controle de mesmo tamanho mudou {t["tokens_controle_pct"]}%). '
                           'Dê um nome curto, de até 6 palavras, em português, para o que essa direção faz no modelo. Baseie-se só no efeito medido. Responda só o nome.', 24)[0]
        t['nome'] = txt.strip().strip('".').split('\n')[0][:60]
    except Exception:
        t['nome'] = ''
    d = _outlier_scan_carrega()
    d['testes'][nome] = t
    _outlier_scan_salva(d)
    outlier_scan_SRV._diario(evento='triage: test', tensor=nome, veredito=t['veredito'], nome=t['nome'], tokens_pct=t['tokens_pct'], controle_pct=t['tokens_controle_pct'])


# ---------------------------------------------------------------- routes

def outlier_scan_r_estado(_, q):
    d = _outlier_scan_carrega()
    for it in (d.get('base') or {}).get('itens', []):
        it.pop('raciocinio', None)
    return {'grupos': outlier_scan_GRUPOS, 'cortes': CORTES, 'base': d.get('base'), 'perguntas': d.get('perguntas') or outlier_scan_PERGUNTAS, 'varredura': d.get('varredura'), 'testes': d.get('testes', {}), 'job': JOB}


def r_base(_, q):
    linhas = [l.strip() for l in (q.get('perguntas') or []) if l.strip()]
    limite = max(200, min(20000, int(q.get('limite') or 4000)))
    return _steering_job(lambda: _base(linhas, limite), 'baseline', quem='Triagem')


def r_varrer(_, q):
    return _steering_job(_varrer, 'scan', quem='Triagem')


def outlier_scan_r_testar(_, q):
    return _steering_job(lambda: _outlier_scan_testar(q['nome']), 'direction test', quem='Triagem')


def r_nome(_, q):
    d = _outlier_scan_carrega()
    if q['nome'] in d['testes']:
        d['testes'][q['nome']]['nome'] = (q.get('texto') or '').strip()[:60]
        _outlier_scan_salva(d)
    return {'ok': True}


def outlier_scan_rotas():
    return {'outlier_scan_estado': outlier_scan_r_estado, 'outlier_scan_base': r_base, 'outlier_scan_varrer': r_varrer, 'outlier_scan_testar': outlier_scan_r_testar, 'outlier_scan_nome': r_nome}


def outlier_scan_ligar(srv):
    global outlier_scan_SRV
    outlier_scan_SRV = srv
    srv.SEM_TRAVA.update(outlier_scan_rotas())
    srv.SO_DONO.update(set(outlier_scan_rotas()) - {'outlier_scan_estado'})


# ===== expert_pruning (was poda.py) =====
"""Neural pruning (22/12): pruning profiles for arithmetic. Each profile is a list of parts (whole tensors) that can be
zeroed without the sums of a given level losing accuracy. Found by experiments/pruning_search.py: it zeroes one part at a time and keeps
the cut only if the training sums stay exact; checked afterwards with 20 new sums per level and 10 general questions.
Here a profile is switched on and off with one click (zeroing = scale 0; switching off = restore from the file). Only one profile at a time."""

expert_pruning_SRV = None

expert_pruning_PASTA = os.path.join(AQUI, 'expert_pruning')
expert_pruning_ARQ = os.path.join(expert_pruning_PASTA, 'perfis.json')
ORIGEM = os.path.join(AQUI, 'experiments', 'corte2.json')
expert_pruning_NOTA = 'poda: '
FAMILIAS = [('attn_output', 'Attention'), ('ssm_out', 'State block'), ('ffn_down_shexp', 'Shared expert'),
            ('hc_ffn_up', 'Memory adapter'), ('hc_attn_up', 'Attention adapter'), ('ffn_down_exps', 'Experts (512 per layer)')]
NIVEIS = [['1', 'Small additions', '9 + 22'], ['2', 'Subtraction and times tables', '7 × 3'], ['3', 'Three digits', '971 − 202'],
          ['4', 'Two-digit multiplication and division', '97 × 93'], ['5', 'Large and mixed sums', '7539 + 1559']]
# The keys must match the profile labels written by experiments/pruning_search.py.
NOMES = {'ate nivel 5': ['leve', 'Light pruning', 'Keeps all the sums, even the large ones, and general knowledge.'],
         'ate nivel 3': ['media', 'Medium pruning', 'Keeps the simple sums; those with three digits or more start to fail.'],
         'so nivel 1': ['forte', 'Heavy pruning', 'Only small additions and times tables survive; the rest of the model breaks.']}


def _expert_pruning_carrega():
    os.makedirs(expert_pruning_PASTA, exist_ok=True)
    try:
        return json.load(open(expert_pruning_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        pass
    o = json.load(open(ORIGEM, encoding='utf-8'))
    d = {'total': o['total'], 'medido': o['inicio'], 'perfis': []}
    for chave, (pid, nome, faz) in NOMES.items():
        p = o['perfis'][chave]
        d['perfis'].append({'id': pid, 'nome': nome, 'faz': faz, 'cortes': p['cortes'], 'novas': p['novas'], 'gerais': p['gerais']})
    json.dump(d, open(expert_pruning_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(expert_pruning_ARQ + '.tmp', expert_pruning_ARQ)
    return d


def _expert_pruning_editados():
    with expert_pruning_SRV.TRAVA:
        return dict(expert_pruning_SRV.sessao().est['editados'])


def _podados():
    with expert_pruning_SRV.TRAVA:
        return {n for n, donos in pv.livro(expert_pruning_SRV.sessao()).items() if 'Poda' in donos}


def _ligado(d, pod=None):
    pod = _podados() if pod is None else pod
    for p in d['perfis']:
        if pod and pod == set(p['cortes']):
            return p['id']
    return 'parcial' if pod else ''


def _expert_pruning_poe(pid):
    """Leaves exactly the parts of profile pid zeroed ('' = none)."""
    d = _expert_pruning_carrega()
    alvo = set(next((p['cortes'] for p in d['perfis'] if p['id'] == pid), []))
    if pid and not alvo:
        pv.fim('Unknown profile.')
    pod = _podados()
    if alvo and set(_expert_pruning_editados()) - pod:
        pv.fim('There are other edited weights (swap, area, recipe or manual edit). Turn them off before pruning.')
    tira, poe = sorted(pod - alvo), sorted(alvo - pod)
    total, k = len(tira) + len(poe), 0
    for nome in tira:
        _passo(f'restoring {nome} ({k + 1} of {total})', 100 * k / max(1, total))
        with expert_pruning_SRV.TRAVA:
            s = expert_pruning_SRV.sessao()
            pv.posse_restaurar(s, nome)
        k += 1
    for nome in poe:
        _passo(f'pruning {nome} ({k + 1} of {total})', 100 * k / max(1, total))
        with expert_pruning_SRV.TRAVA:
            s = expert_pruning_SRV.sessao()
            pv.tomar(s, 'Poda', nome)
            pv.percorrer(s, nome, None, None, lambda x: x * 0)
            s.marcar(nome, expert_pruning_NOTA + pid)
        k += 1
    expert_pruning_SRV._diario(evento='pruning on' if pid else 'pruning off', perfil=pid, pecas=len(alvo))


def expert_pruning_r_estado(_, q):
    d = _expert_pruning_carrega()
    pod = _podados()
    lig = _ligado(d, pod)
    perfis = []
    for p in d['perfis']:
        grade = {}
        for n in p['cortes']:
            m = re.match(r'blk\.(\d+)\.(.+)\.weight$', n)
            grade.setdefault(m.group(2), []).append(int(m.group(1)))
        perfis.append({'id': p['id'], 'nome': p['nome'], 'faz': p['faz'], 'n': len(p['cortes']), 'novas': p['novas'], 'gerais': p['gerais'],
                       'grade': grade, 'ligado': lig == p['id']})
    return {'perfis': perfis, 'total': d['total'], 'medido': d.get('medido'), 'familias': FAMILIAS, 'niveis': NIVEIS, 'ligado': lig,
            'podadas': len(pod), 'outros': len(set(_expert_pruning_editados()) - pod), 'job': JOB}


def expert_pruning_r_ligar(_, q):
    pid = q.get('id') if q.get('ligada') else ''
    return pv.iniciar(JOB, lambda: _expert_pruning_poe(pid or ''), 'Poda', 'turning pruning on or off', passo='starting')


def expert_pruning_rotas():
    return {'expert_pruning_estado': expert_pruning_r_estado, 'expert_pruning_ligar': expert_pruning_r_ligar}


def expert_pruning_ligar(srv):
    global expert_pruning_SRV
    expert_pruning_SRV = srv
    srv.SEM_TRAVA.update(expert_pruning_rotas())
    srv.SO_DONO.update({'expert_pruning_ligar'})


# ===== persistent_edits (was injecao.py) =====
"""Injection (22/12): edits live in the memory of the loaded model and vanish when it reloads. Here a watcher notices the
new load (pid or process start time changed), waits for the model to be ready, rebuilds the address map and reapplies what was
chosen. Off by default; the choice of what to inject is kept in persistent_edits/injecao.json."""

persistent_edits_SRV = None

persistent_edits_PASTA = os.path.join(AQUI, 'persistent_edits')
persistent_edits_ARQ = os.path.join(persistent_edits_PASTA, 'injecao.json')
VIVO = {'modelo': '', 'erro': ''}


def _persistent_edits_carrega():
    os.makedirs(persistent_edits_PASTA, exist_ok=True)
    try:
        d = json.load(open(persistent_edits_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        d = {}
    d.setdefault('ligada', False)
    d.setdefault('itens', {})
    d.setdefault('carga', None)
    return d


def _persistent_edits_salva(d):
    json.dump(d, open(persistent_edits_ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(persistent_edits_ARQ + '.tmp', persistent_edits_ARQ)


def _catalogo():
    """Everything that can be injected, in the order it goes in."""
    c = []
    try:
        for p in _expert_pruning_carrega()['perfis']:
            c.append({'id': 'poda:' + p['id'], 'grupo': 'Neural pruning', 'nome': p['nome'], 'det': f"{len(p['cortes'])} parts zeroed. {p['faz']}", 'um_so': 'poda'})
    except Exception:
        pass
    for rid, r in RECEITAS.items():
        c.append({'id': 'receita:' + rid, 'grupo': 'Recipes', 'nome': r['nome'], 'det': r['faz']})
    try:
        nt = sum(1 for t in _answer_edit_carrega()['trocas'] if t.get('ligada'))
        na = sum(1 for a in _steering_carrega()['areas'] if a.get('ligada'))
    except Exception:
        nt = na = 0
    c.append({'id': 'trocas', 'grupo': 'Answer swap and Areas', 'nome': 'Swaps and areas that are switched on',
              'det': f'Now: {nt} swap(s) and {na} area(s) switched on in their own tabs.'})
    return c


def _um(iid):
    if iid.startswith('poda:'):
        _expert_pruning_poe(iid[5:])
    elif iid.startswith('receita:'):
        _presets_poe(iid[8:], True)
    elif iid == 'trocas':
        _answer_edit_aplicar(_answer_edit_carrega())
        _aplica(_steering_carrega())
    else:
        pv.fim('unknown item')


def _remapa():
    """New load: the map may have been built while the model was still loading. If nothing is edited, rebuild it."""
    with persistent_edits_SRV.TRAVA:
        s = persistent_edits_SRV.sessao()
        if s.est['editados']:
            return len(s.ende)
        try:
            os.remove(s.arq_estado)
        except OSError:
            pass
        persistent_edits_SRV.SES['s'] = None
        return len(persistent_edits_SRV.sessao().ende)


def _injetar(motivo, remapa):
    d = _persistent_edits_carrega()
    cat = [c for c in _catalogo() if d['itens'].get(c['id'])]
    res, mapa = [], None
    if remapa:
        _passo('rebuilding the address map of the model', 2)
        mapa = _remapa()
    for i, c in enumerate(cat):
        _passo(f"injecting: {c['grupo']} · {c['nome']}", 5 + 90 * i / max(1, len(cat)))
        r = {'id': c['id'], 'nome': c['grupo'] + ' · ' + c['nome'], 'ok': True, 'erro': ''}
        try:
            _um(c['id'])
        except SystemExit as e:
            r.update(ok=False, erro=getattr(e, 'msg', None) or str(e) or 'error')
        except Exception as e:
            r.update(ok=False, erro=f'{type(e).__name__}: {e}')
        res.append(r)
    d = _persistent_edits_carrega()
    d['ultima'] = {'quando': time.strftime('%d/%m %H:%M:%S'), 'motivo': motivo, 'itens': res, 'mapa': mapa}
    _persistent_edits_salva(d)
    persistent_edits_SRV._diario(evento='injection', motivo=motivo, itens=res, mapa=mapa)


def _persistent_edits_job(fn, oque, antes=None):
    return pv.iniciar(JOB, fn, 'Injeção', oque, antes, passo='starting')


def _pronto():
    try:
        return urllib.request.urlopen(persistent_edits_SRV.MODELO_API + '/health', timeout=4).status == 200
    except Exception:
        return False


def _olha():
    try:
        pid, modelo, inicio = pv.achar_processo()
    except (SystemExit, OSError):
        VIVO.update(modelo='', estado='model offline')
        return
    chave = f'{pid}:{inicio}'
    VIVO.update(modelo=os.path.basename(modelo), chave=chave)
    d = _persistent_edits_carrega()
    if d['carga'] == chave:
        VIVO['estado'] = 'model loaded'
        return
    if not _pronto():
        VIVO['estado'] = 'model loading'
        return
    if pv.ocupado():                                   # try again on the next pass; the load only counts as seen once the injection gets in
        return
    primeira = d['carga'] is None
    d['carga'], d['carga_quando'] = chave, time.strftime('%d/%m %H:%M:%S')
    if not primeira and d['ligada'] and any(d['itens'].values()):
        _persistent_edits_job(lambda: _injetar('the model reloaded', True), 'the model reloaded', lambda: _persistent_edits_salva(d))
    else:
        _persistent_edits_salva(d)
    VIVO['estado'] = 'model loaded'


def _vigia():
    while True:
        time.sleep(5)
        try:
            _olha()
            VIVO['erro'] = ''
        except (Exception, SystemExit) as e:
            VIVO['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'


def persistent_edits_r_estado(_, q):
    d = _persistent_edits_carrega()
    s = persistent_edits_SRV.SES.get('s')
    ed = len(s.est['editados']) if s is not None else 0
    return {'ligada': d['ligada'], 'itens': [dict(c, marcado=bool(d['itens'].get(c['id']))) for c in _catalogo()], 'ultima': d.get('ultima'),
            'carga_quando': d.get('carga_quando'), 'vivo': VIVO, 'editados': ed, 'job': JOB}


def r_config(_, q):
    d = _persistent_edits_carrega()
    if 'ligada' in q:
        d['ligada'] = bool(q['ligada'])
    if q.get('item'):
        cat = {c['id']: c for c in _catalogo()}
        c = cat.get(q['item']) or pv.fim('unknown item')
        on = bool(q.get('marcado'))
        if on and c.get('um_so'):
            for o in cat.values():
                if o.get('um_so') == c['um_so']:
                    d['itens'][o['id']] = False
        d['itens'][c['id']] = on
    _persistent_edits_salva(d)
    persistent_edits_SRV._diario(evento='injection: settings', ligada=d['ligada'], itens=[k for k, v in d['itens'].items() if v])
    return {'ok': True}


def r_agora(_, q):
    if not any(_persistent_edits_carrega()['itens'].values()):
        pv.fim('Nothing chosen to inject.')
    return _persistent_edits_job(lambda: _injetar('requested from the UI', False), 'requested from the UI')


def persistent_edits_rotas():
    return {'persistent_edits_estado': persistent_edits_r_estado, 'persistent_edits_config': r_config, 'persistent_edits_agora': r_agora}


def persistent_edits_ligar(srv):
    global persistent_edits_SRV
    persistent_edits_SRV = srv
    srv.SEM_TRAVA.update(persistent_edits_rotas())
    srv.SO_DONO.update({'persistent_edits_config', 'persistent_edits_agora'})
    threading.Thread(target=_vigia, daemon=True).start()


# ===== preparar (1 Jan) =====
"""Prepare for editing: the one-button step by step of the panel. The run does five steps in order and stops at the first
one that fails, saying why; at the end the panel is ready for edits.
  livre     nobody is using the weights: takes the panel's single reservation (taken = nothing is touched)
  modelo    model up and answering: if it is down, runs the command in LIVE_WEIGHTS_START, when there is one
  mapa      the tensor address map is closed: waits for the engine to finish putting the tensors on the GPU
  original  weights back to the file on disk: the same as "Restore all" in the Editor, and it enters its Undo
  porta     the model port is open to the other programs
Outside a run, preparar_estado only looks: it does not call the model and writes nothing."""

preparar_SRV = None

preparar_PASTA = os.path.join(AQUI, 'preparar')
PREP_LIGAR = os.environ.get('LIVE_WEIGHTS_START', '')             # the command that starts the model, e.g. "systemctl start my-model"
PREP_PASSOS = [('livre', 'Weights free'), ('modelo', 'Model up'), ('mapa', 'Tensor map'), ('original', 'Weights at original'),
          ('porta', 'Port open')]
PREP_NOME = dict(PREP_PASSOS)
PREP_ESPERA_MODELO, PREP_ESPERA_MAPA, PREP_ESPERA_PORTA, PREP_MOSTRA_FALHA = 330, 150, 25, 120
preparar_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
PREP_VEZ = {'feitos': {}, 'atual': None, 'diz': '', 'falhou': None, 'erro': '', 'quando': 0}      # the last time the run happened
PREP_OLHO = {'t': 0, 'v': None}
PREP_MAPAS = {}


# ---------------------------------------------------------------- pieces

def _prep_curto(modelo):
    return re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(modelo or ''))


def _prep_processo():
    """(pid, model, start) of the engine chosen in the panel, otherwise the one found; None if no engine has a model on the GPU."""
    for pid in ([preparar_SRV.SES['pid']] if preparar_SRV.SES.get('pid') else []) + [None]:
        try:
            return pv.achar_processo(pid)
        except (SystemExit, OSError):
            continue
    return None


def _prep_responde(pid):
    try:
        return urllib.request.urlopen(urllib.request.Request(pv.url_motor(pv.info_motor(pid)[1]) + '/health', headers=pv.cabecalhos()), timeout=4).status == 200
    except Exception:
        return False


def _prep_maior_mapa(modelo, n=None):
    """The largest map ever seen for this model file; with n, keeps it if larger."""
    arq = os.path.join(preparar_PASTA, 'mapas.json')
    if not PREP_MAPAS:
        try:
            PREP_MAPAS.update(json.load(open(arq, encoding='utf-8')))
        except (OSError, ValueError):
            pass
        PREP_MAPAS.setdefault('', 0)
    k = os.path.basename(modelo or '')
    if n and n > PREP_MAPAS.get(k, 0):
        PREP_MAPAS[k] = n
        os.makedirs(preparar_PASTA, exist_ok=True)
        json.dump(PREP_MAPAS, open(arq + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        os.replace(arq + '.tmp', arq)
    return PREP_MAPAS.get(k, 0)


def _prep_texto_mapa(s):
    n, antes = len(s.ende), _prep_maior_mapa(s.modelo)
    if n < antes:
        return 'aviso', f'{n} of {len(s.tensores)} tensors on the GPU; it used to be {antes}'
    return 'ok', f'{n} of {len(s.tensores)} tensors on the GPU'


def _prep_plural(n, um, varios):
    return f'{n} {um if n == 1 else varios}'


def _prep_diz(texto):
    PREP_VEZ['diz'] = texto


# ---------------------------------------------------------------- the steps of the run: return (state, text) or stop with pv.fim

def _prep_p_modelo():
    p = _prep_processo()
    if p is None:
        if not PREP_LIGAR:
            pv.fim('The model is down. Start it and press play again, or set LIVE_WEIGHTS_START to the command that starts it.')
        _prep_diz('starting the model (takes up to 5 min)')
        r = subprocess.run(shlex.split(PREP_LIGAR), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        if r.returncode:
            pv.fim('The model did not start: ' + ((r.stderr or r.stdout).strip()[-200:] or f'code {r.returncode}'))
        preparar_SRV._diario(evento='prepare: model started')
    t0 = time.time()
    while True:
        p = _prep_processo()
        if p and _prep_responde(p[0]):
            return 'ok', _prep_curto(p[1])
        if time.time() - t0 > PREP_ESPERA_MODELO:
            pv.fim('The model did not answer in 5 min' + (': the process exists but is still loading.' if p else ': no process with a model on the GPU.'))
        if p:
            _prep_diz('waiting for the model to answer')
        time.sleep(2)


def _prep_p_mapa():
    t0 = time.time()
    while True:
        with preparar_SRV.TRAVA:
            s = preparar_SRV.sessao()
        n = len(s.ende)
        if not s.est.get('carregando'):
            break
        if time.time() - t0 > PREP_ESPERA_MAPA:
            pv.fim(f'The map did not close: the engine is still putting tensors on the GPU ({n} found).')
        _prep_diz(f'the engine is still putting tensors on the GPU ({n} found)')
        time.sleep(3.2)                                       # the session only redoes the map every 3 seconds
    if not n:
        pv.fim('No tensor of the model was found on the GPU.')
    r = _prep_texto_mapa(s)
    _prep_maior_mapa(s.modelo, n)
    return r


def _prep_p_original():
    with preparar_SRV.TRAVA:
        s = preparar_SRV.sessao()
        nomes = list(s.est['editados'])
        if not nomes:
            if s.est.pop('conceitos', None) is not None:
                s.salvar()
            return 'ok', 'nothing was edited'
        with preparar_SRV.Operacao(s, 'restaurar', {'t': 'tudo'}):
            for i, n in enumerate(nomes):
                _prep_diz(f'putting back {i + 1} of {len(nomes)}: {n}')
                pv.posse_restaurar(s, n)
            s.est.pop('conceitos', None)             # only after everything went back, as in Restore all
            pv.livro(s)
            s.salvar()
        sobra = len(s.est['editados'])
    preparar_SRV._diario(evento='prepare: weights put back to the original', tensores=nomes)
    if sobra:
        pv.fim(f'{_prep_plural(sobra, "tensor was", "tensors were")} still edited after putting back.')
    return 'ok', _prep_plural(len(nomes), 'tensor', 'tensors') + ' put back to the original'


def _prep_porque_fechada():
    s = preparar_SRV.SES.get('s')
    if s is not None and s.est['editados']:
        n = len(s.est['editados'])
        return f'{_prep_plural(n, "tensor is", "tensors are")} still edited.'
    if preparar_SRV.ENSAIO['info']:
        return 'a concept trial is on.'
    if os.path.exists(measurements._arq('andamento.json')):
        return 'an Agent sandbox measurement is running.'
    return 'the port watcher did not reopen it.'


def _prep_p_porta():
    t0 = time.time()
    while preparar_SRV.sandbox.estado_janela()['fechada']:
        if time.time() - t0 > PREP_ESPERA_PORTA:
            pv.fim('The model port is still closed: ' + _prep_porque_fechada())
        _prep_diz('waiting for the port to reopen')
        time.sleep(0.5)
    p = _prep_processo()
    if not p or not _prep_responde(p[0]):
        pv.fim('The port opened, but the model did not answer.')
    return 'ok', 'open, the model answers'


PREP_FAZ = [('modelo', _prep_p_modelo), ('mapa', _prep_p_mapa), ('original', _prep_p_original), ('porta', _prep_p_porta)]


def _preparar_roda():
    for i, (pid, fn) in enumerate(PREP_FAZ):
        PREP_VEZ.update(atual=pid, diz='')
        preparar_JOB.update(passo=PREP_NOME[pid], pct=20 * (i + 1))
        try:
            PREP_VEZ['feitos'][pid] = fn()
        except (Exception, SystemExit) as e:
            PREP_VEZ.update(atual=None, falhou=pid, erro=pv._erro(e), quando=time.time())
            raise
    PREP_VEZ.update(atual=None, diz='')
    preparar_JOB['pct'] = 100
    PREP_OLHO['t'] = 0
    preparar_SRV._diario(evento='prepare: ready for editing', passos={k: v[1] for k, v in PREP_VEZ['feitos'].items()})


# ---------------------------------------------------------------- what the screen sees

def _preparar_olha():
    """The state right now, step by step. Does not call the model; only opens the session if nobody holds the lock."""
    if time.time() - PREP_OLHO['t'] < 2 and PREP_OLHO['v']:
        return PREP_OLHO['v']
    v, oc, p = {}, pv.ocupado(), _prep_processo()
    v['livre'] = ('nao', oc) if oc else ('ok', 'free')
    v['modelo'] = ('ok', _prep_curto(p[1])) if p else ('nao', 'down')
    s = preparar_SRV.SES.get('s')
    if p and (s is None or s.pid != p[0] or s.inicio != p[2] or s.est.get('carregando')) and preparar_SRV.TRAVA.acquire(timeout=0.2):
        try:
            s = preparar_SRV.sessao()
        except (Exception, SystemExit):
            s = None
        finally:
            preparar_SRV.TRAVA.release()
    if not p:
        v['mapa'] = v['original'] = ('espera', 'the model is down')
    elif s is None or s.pid != p[0] or s.inicio != p[2]:
        v['mapa'] = v['original'] = ('nao', 'not read yet')
    else:
        v['mapa'] = ('nao', f'incomplete: {len(s.ende)} found, the engine is still loading') if s.est.get('carregando') else _prep_texto_mapa(s)
        ed = len(s.est['editados'])
        v['original'] = ('nao', _prep_plural(ed, 'tensor', 'tensors') + ' edited') if ed else ('ok', 'nothing edited')
    v['porta'] = ('nao', 'closed to the other programs') if preparar_SRV.sandbox.estado_janela()['fechada'] else ('ok', 'open')
    PREP_OLHO.update(t=time.time(), v=v)
    return v


def preparar_r_estado(_, q):
    rod = preparar_JOB['rodando']
    if rod:
        v = {pid: PREP_VEZ['feitos'].get(pid) or (('rodando', PREP_VEZ['diz']) if pid == PREP_VEZ['atual'] else ('espera', '')) for pid, _n in PREP_PASSOS}
    else:
        v = dict(_preparar_olha())
        f = PREP_VEZ['falhou']
        # what stopped the run is already solved. For the model, looking from outside is weaker than the run (it asks the model
        # nothing): there the failure stays 2 minutes on screen before the look counts.
        if f and v[f][0] in ('ok', 'aviso') and (f != 'modelo' or time.time() - PREP_VEZ['quando'] > PREP_MOSTRA_FALHA):
            PREP_VEZ['falhou'] = f = None
        if f:
            v[f] = ('falhou', PREP_VEZ['erro'])
    passos = [{'id': pid, 'nome': nome, 'estado': v[pid][0], 'texto': v[pid][1]} for pid, nome in PREP_PASSOS]
    pronto = not rod and all(p['estado'] in ('ok', 'aviso') for p in passos)
    if pronto:
        frase = 'Ready for editing'
    else:
        p = next((p for p in passos if p['estado'] in (('rodando',) if rod else ('falhou', 'nao', 'espera'))), None) or passos[0]
        frase = p['texto'] if p['estado'] == 'falhou' else f"{p['nome']}: {p['texto']}" if p['texto'] else p['nome']
    return {'passos': passos, 'rodando': rod, 'pronto': pronto, 'falhou': bool(not rod and PREP_VEZ['falhou']), 'frase': frase}


def preparar_r_iniciar(_, q):
    if preparar_JOB['rodando']:
        return {'ok': False, 'erro': 'The panel is already being prepared.'}
    PREP_OLHO['t'] = 0
    try:
        return pv.iniciar(preparar_JOB, _preparar_roda, 'Prepare', 'getting the panel ready for editing',
                          antes=lambda: PREP_VEZ.update(feitos={'livre': ('ok', 'free')}, atual=None, diz='', falhou=None, erro=''),
                          passo=PREP_NOME['livre'])
    except SystemExit as e:
        PREP_VEZ.update(feitos={}, atual=None, diz='', falhou='livre', erro=pv._erro(e), quando=time.time())
        return {'ok': False, 'erro': PREP_VEZ['erro']}


def preparar_rotas():
    return {'preparar_estado': preparar_r_estado, 'preparar_iniciar': preparar_r_iniciar}


def preparar_ligar(srv):
    global preparar_SRV
    preparar_SRV = srv
    srv.SEM_TRAVA.update(preparar_rotas())
    srv.SO_DONO.add('preparar_iniciar')


# ===== expert_usage (was expert_usage.py) =====
_expert_usage_doc = """How concentrated a mixture-of-experts model's routing is, from a trace.

Reads a GUFOXTRC version 2 trace and, when present, the `.passes` file beside
it (request boundaries, prompt/generated tokens, rejected drafts) and
`labels.json` in the same directory ({"request index": "label"}).

    python3 tabs.py expert_usage TRACE [--gguf MODEL] [--cache 32,64,128,256]
                                  [--read-ms X | --disk] [--json]

As a module: `analyze`, `expert_bytes_from_gguf` and `measure_disk`. Needs
Python 3.9 and numpy.
"""

TOP_SIZES = (8, 16, 32, 64, 128, 256)
# Generated tokens after a change of request that count as "after the change".
SWITCH_TOKENS = 32
# Requests listed one by one when there are no labels.
MAX_GROUPS = 24
_POLICY = "<dIdIdII"
_PREPARE = 1 + 6 * 8 + 2 * 4  # tag, six u64, layer and tokens


class Trace:
    """Passes of a trace; the file is mapped, not loaded."""

    def __init__(self, path):
        path = Path(path)
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_size < 13:
                raise ValueError(f"{path}: not an expert trace")
            d = self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if d[:8] != b"GUFOXTRC" or struct.unpack_from("<I", d, 8)[0] != 2 or d[12:13] != b"S":
            raise ValueError(f"{path}: not a GUFOXTRC version 2 trace")
        self.layers, self.experts, self.top_k, pieces = struct.unpack_from("<4I", d, 13)
        p = 13 + 16 + 6 * 8 + struct.calcsize(_POLICY)
        p += 4 + 8 * struct.unpack_from("<I", d, p)[0]
        self.layer_bytes = []
        for _ in range(self.layers):
            self.layer_bytes.append(sum(struct.unpack_from(f"<{pieces}Q", d, p + 12)))
            p += 12 + 8 * pieces
        p += 4 + 12 * struct.unpack_from("<I", d, p)[0] + self.layers * self.experts * 16
        # One entry per pass: offset, record size, rows.
        self.passes = []
        while p + _PREPARE <= len(d):
            if d[p:p + 1] != b"P":
                raise ValueError(f"{path}: record {d[p:p + 1]!r} at byte {p}; only plain prepares are supported")
            layer, rows = struct.unpack_from("<2I", d, p + 25)
            size = _PREPARE + rows * self.top_k * 5
            if p + size * self.layers > len(d):
                break  # still being written, or cut short
            last = p + size * (self.layers - 1)
            if layer != 0 or struct.unpack_from("<2I", d, last + 25) != (self.layers - 1, rows):
                raise ValueError(f"{path}: passes do not cover every layer in order (byte {p})")
            self.passes.append((p, size, rows))
            p += size * self.layers
        n = len(self.passes)
        self.kind = ["prompt" if rows > 16 else "decode" for _, _, rows in self.passes]
        self.kept = [rows for _, _, rows in self.passes]
        self.request = [0] * n
        self.requests = 1 if n else 0
        self.has_passes = Path(f"{path}.passes").exists()
        if self.has_passes:
            self._read_passes(Path(f"{path}.passes"))

    def _read_passes(self, path):
        current = {}
        count = 0
        for line in path.read_text().splitlines():
            f = line.split()
            if len(f) == 7 and f[0] == "p":
                i, session = int(f[1]), f[2]
                if i >= len(self.passes):
                    break
                if int(f[5]) != self.passes[i][2]:
                    raise ValueError(f"{path}: pass {i} does not match the trace")
                if f[6] == "1" or session not in current:
                    current[session] = count
                    count += 1
                self.kind[i], self.request[i] = f[3], current[session]
            elif len(f) == 3 and f[0] == "k" and int(f[1]) < len(self.passes):
                self.kept[int(f[1])] = int(f[2])
        self.requests = count

    def routes(self, i):
        """[layer, row, top_k] int32 expert ids of pass i; -1 is no route."""
        p, size, rows = self.passes[i]
        raw = np.frombuffer(self.data, np.uint8, size * self.layers, p).reshape(self.layers, size)
        ids = raw[:, _PREPARE:_PREPARE + rows * self.top_k * 4].copy()
        return ids.view("<i4").reshape(self.layers, rows, self.top_k)


class _Lru:
    """Per-layer least-recently-used caches of every size at once: a cache of
    N holds the N most recently used experts."""

    def __init__(self, layers, experts):
        self.last = np.full((layers, experts), -1, np.int64)
        self.clock = 0

    def misses(self, present, last_row, rows, sizes):
        order = np.argsort(-self.last, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(rank.shape[1])[None], axis=1)
        rank[self.last < 0] = 1 << 30
        used = rank[present]
        self.last[present] = self.clock + last_row[present]
        self.clock += rows
        return [int((used >= n).sum()) for n in sizes]


class _Store:
    """The expert store's rule (frequency classes, scan-resistant admission,
    default policy), with its slots split evenly between the layers."""

    def __init__(self, layers, experts, sizes):
        self.uses = np.zeros((layers, experts))
        self.protect = np.ones((layers, experts))
        self.used_at = np.zeros((layers, experts))
        self.clock = 0.0
        self.sizes = sizes
        self.resident = [np.zeros((layers, experts), bool) for _ in sizes]

    def misses(self, present, counts, last_row, rows):
        idle = self.clock - self.used_at
        uses = self.uses * np.exp2(-idle / 2048) + np.minimum(counts, 4)
        self.uses = np.where(present, uses, self.uses)
        self.protect = np.where(present, np.exp2(np.clip(np.floor(np.log2(np.maximum(uses, 1))), 0, 7)), self.protect)
        self.used_at[present] = self.clock
        admit = present if rows <= 16 else present & ((last_row >= rows - 16) | (counts >= max(4, rows // 32)))
        age = None
        out = []
        for n, held in zip(self.sizes, self.resident):
            missing = present & ~held
            out.append(int(missing.sum()))
            free = n - held.sum(axis=1, keepdims=True)
            fill = missing & (np.cumsum(missing, axis=1) <= free)
            wanted = missing & ~fill & admit
            layers = np.nonzero(wanted.any(axis=1))[0]
            if len(layers):
                if age is None:
                    age = (self.clock - self.used_at) / self.protect
                # Victims: the oldest residents this pass did not use.
                keys = np.where(held[layers] & ~present[layers], age[layers], -1.0)
                order = np.argsort(-keys, axis=1, kind="stable")
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.arange(rank.shape[1])[None], axis=1)
                want = np.cumsum(wanted[layers], axis=1)
                room = np.minimum(want[:, -1:], (keys >= 0).sum(axis=1, keepdims=True))
                held[layers] &= rank >= room
                fill[layers] |= wanted[layers] & (want <= room)
            held |= fill
        self.clock += min(rows, 16)
        return out


def _coverage(counts, ranking=None):
    """[layer][size] share of routes to each layer's most used experts."""
    order = np.argsort(-(counts if ranking is None else ranking), axis=1, kind="stable")
    cumulative = np.cumsum(np.take_along_axis(counts, order, axis=1), axis=1)
    sizes = [k for k in TOP_SIZES if k <= counts.shape[1]]
    return sizes, cumulative[:, [k - 1 for k in sizes]]


def _shares(counts, ranking=None):
    sizes, hits = _coverage(counts, ranking)
    total = counts.sum()
    return {str(k): round(float(h / total), 4) for k, h in zip(sizes, hits.sum(axis=0))} if total else {}


def _mean(total, count, digits=3):
    return round(float(total) / count, digits) if count else None


def _labels(path, trace):
    file = Path(path).with_name("labels.json")
    if not file.exists():
        return {}
    raw = json.loads(file.read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items() if int(k) < trace.requests}


def analyze(path, cache_sizes=(32, 64, 128, 256), expert_bytes=None, read_ms_per_expert=None):
    """Statistics of the trace at `path`, as JSON-serializable data.

    `expert_bytes` (one expert's gate, up and down) replaces the sizes the
    trace records. `read_ms_per_expert` adds read-time estimates."""
    trace = Trace(path)
    if not trace.passes:
        raise ValueError(f"{path}: no complete pass yet")
    n_layer, n_expert = trace.layers, trace.experts
    sizes = sorted({int(n) for n in cache_sizes if 0 < int(n) <= n_expert})
    labels = _labels(path, trace)

    # Groups: labels, or single requests while there are few of them.
    group_of = {}
    if labels:
        group_of = {r: labels.get(r, "unlabelled") for r in range(trace.requests)}
    elif trace.requests <= MAX_GROUPS:
        group_of = {r: f"request {r}" for r in range(trace.requests)}
    shape = (n_layer, n_expert)
    groups = {name: {"counts": np.zeros(shape, np.int64), "requests": set(), "tokens": 0} for name in group_of.values()}
    halves = np.zeros((2,) + shape, np.int64)
    generated_counts = np.zeros(shape, np.int64)
    tokens = {"prompt": 0, "generated": 0, "draft_rejected": 0}

    lru = _Lru(n_layer, n_expert)
    store = _Store(n_layer, n_expert, sizes)
    rules = ("lru", "store")
    where = ("within_request", "after_request_change", "after_label_change")
    spots = {w: 0 for w in where}
    generated_misses = {rule: {w: np.zeros(len(sizes)) for w in where} for rule in rules}
    prompt_misses = {rule: np.zeros(len(sizes)) for rule in rules}
    prompt_requests = set()
    seen = {}      # request -> generated tokens so far
    previous = {}  # request -> the request that ran before it
    latest = None
    offsets = np.arange(n_layer, dtype=np.int64)[:, None, None] * n_expert

    for i, (_, _, rows) in enumerate(trace.passes):
        ids, kept, request, prompt = trace.routes(i), trace.kept[i], trace.request[i], trace.kind[i] == "prompt"
        if request not in seen:
            seen[request], previous[request] = 0, latest
        latest = request
        flat = ids + offsets
        used = flat[:, :kept][ids[:, :kept] >= 0]
        counts = np.bincount(used, minlength=n_layer * n_expert).reshape(shape)
        halves[int(2 * request >= trace.requests)] += counts
        tokens["prompt" if prompt else "generated"] += kept
        tokens["draft_rejected"] += rows - kept
        if not prompt:
            generated_counts += counts
        if group_of:
            g = groups[group_of[request]]
            g["counts"] += counts
            g["tokens"] += kept
            g["requests"].add(request)

        # A cache has to serve every row the pass ran, rejected drafts too.
        valid = ids >= 0
        read = counts if kept == rows else np.bincount(flat[valid], minlength=n_layer * n_expert).reshape(shape)
        last_row = np.full(n_layer * n_expert, -1, np.int64)
        row_of = np.broadcast_to(np.arange(rows)[None, :, None], ids.shape)
        np.maximum.at(last_row, flat[valid], row_of[valid])
        last_row = last_row.reshape(shape)
        present = read > 0
        missed = {"lru": lru.misses(present, last_row, rows, sizes), "store": store.misses(present, read, last_row, rows)}
        if prompt:
            prompt_requests.add(request)
            for rule in rules:
                prompt_misses[rule] += missed[rule]
        else:
            spot = ["within_request"]
            if previous[request] is not None and seen[request] < SWITCH_TOKENS:
                spot = ["after_request_change"]
                if labels and group_of[request] != group_of[previous[request]]:
                    spot.append("after_label_change")
            seen[request] += kept
            for w in spot:
                spots[w] += kept
                for rule in rules:
                    generated_misses[rule][w] += missed[rule]

    counts = halves.sum(axis=0)
    layer_sizes, hits = _coverage(counts)
    distinct = (counts > 0).sum(axis=1)
    concentration = {
        "total": _shares(counts),
        "generated": _shares(generated_counts),
        # Picked on the first half of the requests, scored on the second: what
        # a fixed choice of experts would really cover.
        "held_out": _shares(halves[1], halves[0]) if halves[0].any() else {},
        "uniform": {str(k): round(k / n_expert, 4) for k in layer_sizes},
        "per_layer": [{str(k): round(float(h / max(t, 1)), 4) for k, h in zip(layer_sizes, row)}
                      for row, t in zip(hits, counts.sum(axis=1))],
    }

    names = list(groups)
    result_groups = {}
    share = {}
    for name, g in groups.items():
        share[name] = g["counts"] / np.maximum(g["counts"].sum(axis=1, keepdims=True), 1)
        result_groups[name] = {
            "requests": len(g["requests"]), "tokens": g["tokens"],
            "distinct_experts_per_layer": round(float((g["counts"] > 0).sum(axis=1).mean()), 1),
            "concentration": _shares(g["counts"]),
        }
    overlap = {"groups": names, "shared_routes": [], "shared_experts": []}
    for a in names:
        routes, experts = [], []
        for b in names:
            routes.append(round(float(np.minimum(share[a], share[b]).sum(axis=1).mean()), 3))
            both = ((share[a] > 0) & (share[b] > 0)).sum(axis=1)
            either = ((share[a] > 0) | (share[b] > 0)).sum(axis=1)
            experts.append(round(float((both / np.maximum(either, 1)).mean()), 3))
        overlap["shared_routes"].append(routes)
        overlap["shared_experts"].append(experts)

    layer_bytes = [int(expert_bytes)] * n_layer if expert_bytes else trace.layer_bytes
    whole = sum(layer_bytes) * n_expert
    cache = []
    generated = tokens["generated"]
    for j, n in enumerate(sizes):
        entry = {"experts_per_layer": n, "resident_bytes": sum(layer_bytes) * n,
                 "freed_bytes": whole - sum(layer_bytes) * n, "rules": {}}
        for rule in rules:
            m = generated_misses[rule]
            total = m["within_request"][j] + m["after_request_change"][j]
            r = {"misses_per_token": _mean(total, generated),
                 "miss_rate": _mean(total, generated * n_layer * trace.top_k, 5)}
            for w in where:
                r[f"misses_per_token_{w}"] = _mean(m[w][j], spots[w])
            r["prompt_misses_per_request"] = _mean(prompt_misses[rule][j], len(prompt_requests), 1)
            if read_ms_per_expert is not None:
                for key in ("misses_per_token", "misses_per_token_within_request", "misses_per_token_after_request_change",
                            "misses_per_token_after_label_change", "prompt_misses_per_request"):
                    if r[key] is not None:
                        r[key.replace("misses", "read_ms")] = round(r[key] * read_ms_per_expert, 2)
            entry["rules"][rule] = r
        cache.append(entry)

    return {
        "layers": n_layer, "experts": n_expert, "top_k": trace.top_k, "requests": trace.requests, "tokens": tokens,
        "expert_bytes": round(sum(layer_bytes) / n_layer), "read_ms_per_expert": read_ms_per_expert,
        "request_boundaries": trace.has_passes, "labelled": bool(labels), "switch_tokens": SWITCH_TOKENS,
        "distinct_experts_per_layer": [int(x) for x in distinct],
        "concentration": concentration, "groups": result_groups, "overlap": overlap, "cache": cache,
        "measured": ["layers", "experts", "top_k", "requests", "tokens", "expert_bytes", "distinct_experts_per_layer",
                     "concentration", "groups", "overlap"]
                    + (["read_ms_per_expert"] if read_ms_per_expert is not None else []),
        "estimated": ["cache.resident_bytes", "cache.freed_bytes", "cache.rules"],
    }


_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _gguf_tensors(path):
    """(name, dims, bytes) per tensor; bytes include alignment padding."""
    with open(path, "rb") as f:
        def take(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def text():
            return f.read(take("Q")[0]).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                item, count = take("IQ")
                if item in _GGUF_SCALARS:
                    f.seek(count * struct.calcsize("<" + _GGUF_SCALARS[item]), 1)
                else:
                    for _ in range(count):
                        value(item)
                return None
            return take(_GGUF_SCALARS[kind])[0]

        magic, _, n_tensor, n_meta = take("4sIQQ")
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        meta = {}
        for _ in range(n_meta):
            key = text()
            meta[key] = value(take("I")[0])
        tensors = []
        for _ in range(n_tensor):
            name = text()
            dims = take(f"{take('I')[0]}Q")
            _, offset = take("IQ")
            tensors.append((offset, name, dims))
        align = meta.get("general.alignment") or 32
        end = os.fstat(f.fileno()).st_size - (f.tell() + align - 1) // align * align
    tensors.sort()
    ends = [t[0] for t in tensors[1:]] + [end]
    return [(name, dims, stop - offset) for (offset, name, dims), stop in zip(tensors, ends)]


def gguf_parts(model_path):
    """Every file of a split model, or the file itself."""
    path = Path(model_path)
    m = re.fullmatch(r"(.*-)\d{5}(-of-\d{5}\.gguf)", path.name)
    return sorted(path.parent.glob(f"{m[1]}?????{m[2]}")) if m else [path]


def expert_bytes_from_gguf(model_path):
    """Bytes of one routed expert (down, gate and up), averaged over layers."""
    layers = {}
    for part in gguf_parts(model_path):
        for name, dims, size in _gguf_tensors(part):
            m = re.fullmatch(r"blk\.(\d+)\.ffn_\w+_exps\.weight", name)
            if m:
                layers[m[1]] = layers.get(m[1], 0) + size // dims[-1]
    if not layers:
        raise ValueError(f"{model_path}: no routed experts")
    return round(sum(layers.values()) / len(layers))


def measure_disk(path, block_bytes, n=64):
    """Median milliseconds of one random read of `block_bytes`, one at a time.

    Direct I/O, so the page cache does not answer. `path` is a large file on
    the drive to measure, such as the model; for a split model, its largest
    part is read."""
    parts = gguf_parts(path) if str(path).endswith(".gguf") else [Path(path)]
    target = max(parts, key=lambda p: p.stat().st_size)
    size = (int(block_bytes) + 4095) // 4096 * 4096
    blocks = (target.stat().st_size - size) // 4096
    if blocks < 1:
        raise ValueError(f"{target}: smaller than one block")
    if not hasattr(os, "O_DIRECT"):
        raise OSError("direct I/O is not available on this system")
    fd = os.open(target, os.O_RDONLY | os.O_DIRECT)
    buffer = mmap.mmap(-1, size)  # page aligned, as direct I/O requires
    times = []
    try:
        for _ in range(n):
            offset = random.randrange(blocks) * 4096
            start = time.perf_counter()
            if os.preadv(fd, [buffer], offset) != size:
                raise OSError(f"{target}: short read")
            times.append((time.perf_counter() - start) * 1e3)
    finally:
        os.close(fd)
        buffer.close()
    return sorted(times)[len(times) // 2]


def report(r):
    """The analysis as readable text."""
    out = []
    t = r["tokens"]
    out.append(f"{r['requests']} requests, {t['prompt']} prompt and {t['generated']} generated tokens"
               f" ({t['draft_rejected']} rejected draft tokens)")
    out.append(f"{r['layers']} layers, {r['experts']} experts each, {r['top_k']} per token,"
               f" {r['expert_bytes'] / 2**20:.2f} MiB per expert")
    if not r["request_boundaries"]:
        out.append("no .passes file: requests, kinds and rejected drafts are unknown")
    d = r["distinct_experts_per_layer"]
    out.append(f"distinct experts used per layer: {min(d)} to {max(d)}, mean {sum(d) / len(d):.0f}")

    c = r["concentration"]
    keys = list(c["uniform"])
    out.append("\nMEASURED: share of routes that go to each layer's most used experts")
    out.append(f"{'experts':>24}" + "".join(f"{k:>8}" for k in keys))
    rows = [("all tokens", c["total"]), ("generated only", c["generated"]), ("chosen beforehand*", c["held_out"]),
            ("if routing were even", c["uniform"])]
    layers = c["per_layer"]
    middle = keys[len(keys) // 2]
    low = min(range(len(layers)), key=lambda i: layers[i][middle])
    high = max(range(len(layers)), key=lambda i: layers[i][middle])
    rows += [(f"most even: layer {low}", layers[low]), (f"most skewed: layer {high}", layers[high])]
    for name, values in rows:
        if values:
            out.append(f"{name:>24}" + "".join(f"{100 * values[k]:>7.1f}%" for k in keys))
    out.append("* ranked on the first half of the requests, scored on the second")

    if r["groups"]:
        out.append("\nMEASURED: by " + ("label" if r["labelled"] else "request"))
        width = max(12, *(len(n) for n in r["groups"]))
        k = "64" if "64" in keys else middle
        out.append(f"{'':>{width}}{'requests':>10}{'tokens':>9}{'distinct':>10}{'top ' + k:>9}")
        for name, g in r["groups"].items():
            out.append(f"{name:>{width}}{g['requests']:>10}{g['tokens']:>9}{g['distinct_experts_per_layer']:>10.0f}"
                       f"{100 * g['concentration'].get(k, 0):>8.1f}%")
        names = r["overlap"]["groups"]
        if 1 < len(names) <= 12:
            out.append("shared routes (100 = the same experts equally often)")
            out.append(f"{'':>{width}}" + "".join(f"{i + 1:>5}" for i in range(len(names))))
            for i, (name, row) in enumerate(zip(names, r["overlap"]["shared_routes"])):
                out.append(f"{name:>{width}}" + "".join(f"{100 * x:>5.0f}" for x in row) + f"   {i + 1}")

    if r["cache"]:
        ms = r["read_ms_per_expert"]
        out.append("\nESTIMATED: keeping N experts per layer in memory, reading the others")
        out.append(f"reads per generated token; 'change' is a request's first {r['switch_tokens']} tokens")
        out.append(f"{'N':>5}{'rule':>7}{'resident':>11}{'freed':>11}{'reads':>8}{'within':>8}{'change':>8}{'per prompt':>12}"
                   + (f"{'ms/token':>10}{'ms/prompt':>11}" if ms is not None else ""))
        text = lambda x, f: f"{x:{f}}" if x is not None else f"{'-':>{f.split('.')[0]}}"
        for e in r["cache"]:
            for rule, x in e["rules"].items():
                line = (f"{e['experts_per_layer']:>5}{rule:>7}{e['resident_bytes'] / 2**30:>7.1f} GiB"
                        f"{e['freed_bytes'] / 2**30:>7.1f} GiB" + text(x["misses_per_token"], "8.2f")
                        + text(x["misses_per_token_within_request"], "8.2f")
                        + text(x["misses_per_token_after_request_change"], "8.2f") + text(x["prompt_misses_per_request"], "12.0f"))
                if ms is not None:
                    line += text(x.get("read_ms_per_token"), "10.1f") + text(x.get("prompt_read_ms_per_request"), "11.0f")
                out.append(line)
        if ms is not None:
            out.append(f"at {ms:.2f} ms per expert, one read at a time; parallel reads take less")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=_expert_usage_doc.split("\n\n")[0])
    parser.add_argument("trace")
    parser.add_argument("--gguf", help="model file: expert size, and the file --disk reads")
    parser.add_argument("--cache", default="32,64,128,256", help="experts per layer to simulate")
    parser.add_argument("--read-ms", type=float, help="milliseconds to read one expert")
    parser.add_argument("--disk", action="store_true", help="measure --read-ms on the --gguf file's drive")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.disk and not args.gguf:
        parser.error("--disk needs --gguf")
    try:
        size = expert_bytes_from_gguf(args.gguf) if args.gguf else None
        ms = measure_disk(args.gguf, size) if args.disk else args.read_ms
        result = analyze(args.trace, [int(n) for n in args.cache.split(",") if n], size, ms)
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    print(json.dumps(result) if args.json else report(result))


def _expert_usage_comando():
    main()


# ===== partial_load (was carga.py) =====
"""Partial load (23/12): the owner decides how much of the model stays in VRAM, measures the result and pulls the weights in piece by piece.

1. Layers between VRAM and RAM: an engine started with GUFO_RESIDENCY_DIR reads `layers` and writes `status` in that folder.
2. Expert use: the same engine records the routing (`trace`); expert_usage.py analyzes the recording.
3. Skeleton: a sparse copy of the GGUF with the large tensors empty, holding only a 32-byte mark at the start. The engine loads the
   skeleton in seconds and the real weights go from the real GGUF straight into its memory. The mark starts with zeros (the scale
   of the first block), so an empty tensor counts as zero in the whole computation.

Nothing about any particular machine lives here: that comes from the panel session or from partial_load/motor.json."""

partial_load_SRV = None

partial_load_PASTA = os.path.join(AQUI, 'partial_load')
PROC, DRM = '/proc', '/sys/class/drm'          # the tests swap these for fake folders
QUEM = 'Carga parcial'
partial_load_NOTA = 'carga parcial: '                       # start of the note in 'editados' (posse.py recognizes it)
PED = 64 << 20
VERSAO = 1
QUANT = {'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0', 'Q4_K', 'Q5_K', 'Q6_K', 'Q3_K', 'Q2_K', 'IQ4_NL', 'IQ4_XS'}
TEXTO = 'Explique em detalhes, em português, como funciona uma máquina a vapor, da caldeira até as rodas da locomotiva.'
JOB_CRIAR = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
JOB_ANALISE = dict(JOB_CRIAR)
ULTIMA = {}                                    # the last layer change: from, to, seconds, VRAM before and after
RESULTADO = {}                                 # the last message of a job of this tab that finished
_T = threading.Lock()                          # partial_load/medidas.json
_GUARDA = threading.Lock()                     # one recording is saved at a time


# ---------------------------------------------------------------- base

def _partial_load_arq(*partes):
    os.makedirs(os.path.join(partial_load_PASTA, *partes[:-1]), exist_ok=True)
    return os.path.join(partial_load_PASTA, *partes)


def _le(arq, falta=None):
    try:
        with open(arq, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return falta


def _partial_load_salva(arq, dado):
    with open(arq + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dado, f, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)


def _nome(x):
    return re.sub(r'[^\w\-]+', '_', (x or '').strip())[:60].strip('_') or pv.fim('Give it a name.')


def _partial_load_num(x, tipo=float):
    try:
        return tipo(x)
    except (TypeError, ValueError):
        pv.fim(f'Invalid number: {x}')


def _sim(x):
    """Works for JSON (1, true) and for the address bar ('0' means no)."""
    return str(x).lower() in ('1', 'true', 'sim')


def _espaco(onde, precisa, oque):
    v = os.statvfs(onde)
    livre = v.f_bavail * v.f_frsize
    if livre < precisa:
        pv.fim(f'Not enough disk space: {oque} {precisa / 2**20:.0f} MB and {livre / 2**20:.0f} MB are free.')


def _vivo(pid, inicio):
    try:
        with open(f'{PROC}/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19] == inicio
    except (OSError, IndexError):
        return False


def _iniciar(fn, oque, passo):
    return pv.iniciar(JOB, fn, QUEM, oque, antes=RESULTADO.clear, passo=passo)


def _resultado(texto):
    RESULTADO.update(texto=texto, hora=time.strftime('%H:%M:%S'))


def _sozinho(job, fn, passo, **mais):
    """A job that does not touch the weights (only disk or only math): it does not take the reservation, but two alike do not run at the same time."""
    with _T:
        if job['rodando']:
            pv.fim('A job of this kind is already running.')
        job.update(rodando=True, erro='', pct=0, fim='', passo=passo, **mais)

    def roda():
        try:
            fn()
            job['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            job['erro'] = pv._erro(e)
        finally:
            job['rodando'] = False
    threading.Thread(target=roda, daemon=True).start()
    return {'ok': True}


@contextlib.contextmanager
def _sessao():
    with partial_load_SRV.TRAVA:
        yield partial_load_SRV.sessao()


def _placa():
    """[used, total] of the card with the most VRAM, in bytes, or None."""
    v = []
    for c in glob.glob(DRM + '/card*/device/mem_info_vram_total'):
        try:
            v.append((int(open(c).read()), int(open(c.replace('_total', '_used')).read())))
        except (OSError, ValueError):
            pass
    return [max(v)[1], max(v)[0]] if v else None


def _ram():
    """[available, total] in bytes."""
    d = dict(l.split(':', 1) for l in open(PROC + '/meminfo') if l.startswith('Mem'))
    return [int(d[k].split()[0]) << 10 for k in ('MemAvailable', 'MemTotal')]


# ---------------------------------------------------------------- 1. layers between VRAM and RAM

def _controle(pid):
    """The engine's control folder as seen from here (works with and without a container), or None."""
    try:
        amb = open(f'{PROC}/{pid}/environ', 'rb').read().split(b'\0')
    except OSError:
        return None
    p = next((v[len(b'GUFO_RESIDENCY_DIR='):].decode() for v in amb if v.startswith(b'GUFO_RESIDENCY_DIR=')), '')
    return f'{PROC}/{pid}/root{p}' if p else None


def _status(pasta):
    """The status file as numbers, or None if the engine has not written all of it yet."""
    d = {'camadas': [], 'error': ''}
    try:
        for l in open(os.path.join(pasta, 'status'), encoding='utf-8', errors='replace').read().splitlines():
            k, _, v = l.partition(' ')
            if k == 'layer':
                c = v.split()
                d['camadas'].append([int(c[0]), int(c[2]), int(c[4])])
            elif k:
                d[k] = int(v) if v.strip().isdigit() else v.strip()
    except (OSError, TypeError, ValueError, IndexError):
        return None
    return d if all(isinstance(d.get(k), int) for k in ('target', 'applied', 'min', 'max')) else None


def _escreve(pasta, nome, valor):
    try:
        with open(os.path.join(pasta, nome), 'w') as f:
            f.write(f'{valor}\n')
    except OSError as e:
        pv.fim(f'Could not write to the engine control folder: {e.strerror}.')


def _do_motor():
    """(session, control folder, status), or refuses."""
    with _sessao() as s:
        pasta = _controle(s.pid)
    st = _status(pasta)
    return (s, pasta, st) if st else pv.fim('The running engine does not have memory control.')


def _partial_load_aplicar(pid, inicio, pasta, n):
    v0, antes, t0 = _placa(), _status(pasta) or {}, time.time()
    velho = antes.get('error')                                      # a warning from before the request (e.g. from the recording) is not an answer to it
    feito, mudou, erro_desde = antes.get('applied'), t0, None
    try:
        _escreve(pasta, 'layers', n)
        while True:
            st, agora = _status(pasta) or {}, time.time()
            if st.get('applied') == n and st.get('target') == n:
                break
            if not _vivo(pid, inicio):
                pv.fim('The engine went down during the change.')
            if st and st['applied'] != feito:
                feito, mudou, erro_desde = st['applied'], agora, None
            erro = st.get('error')
            erro_desde = (erro_desde or agora) if erro else None
            if erro_desde and agora - erro_desde > (20 if erro == velho else 3):      # the engine retries every 2 s: an error that stays is a refusal
                pv.fim(f'The engine did not apply it: {erro}. It stayed with {feito} layers in VRAM.')
            if agora - mudou > 120:
                pv.fim(f'The engine did not answer within 2 minutes. It stayed with {feito} layers in VRAM.')
            _passo(f'{feito} layers in VRAM, going to {n}', 50)
            time.sleep(.05)
    except BaseException:
        if feito is not None and _vivo(pid, inicio):                # otherwise the engine would keep trying afterwards
            with contextlib.suppress(SystemExit):
                _escreve(pasta, 'layers', feito)
        raise
    seg = round(time.time() - t0, 2)
    time.sleep(.3)                                                  # the card's counter lags a little
    v1 = _placa()
    ULTIMA.clear()
    ULTIMA.update(de=antes.get('applied'), para=n, seg=seg, vram=v1[0] - v0[0] if v0 and v1 else None, hora=time.strftime('%H:%M:%S'))
    partial_load_SRV._diario(evento='partial load: layers in VRAM', **ULTIMA)


def partial_load_r_camadas(_, q):
    s, pasta, st = _do_motor()
    n = _partial_load_num(q.get('camadas'), int)
    if not st['min'] <= n <= st['max']:
        pv.fim(f'Choose between {st["min"]} and {st["max"]} layers.')
    return _iniciar(lambda: _partial_load_aplicar(s.pid, s.inicio, pasta, n), 'moving layers', 'telling the engine')


def _interruptor():
    d = _le(os.path.join(partial_load_PASTA, 'motor.json')) or {}
    return d if d.get('ligar') and d.get('desligar') else None


def _roda_motor(comando, qual):
    guardada = ''
    with contextlib.suppress(SystemExit):
        s, pasta, st = _do_motor()
        guardada = pasta
        _escreve(pasta, 'trace', 0)
    if guardada and _arquivos_traco(guardada):                      # the engine is about to restart: a recording nobody saved is not lost
        _passo('saving the recording that was open')
        try:
            guardada = _guardar(s, guardada, 'saved_at_' + qual + time.strftime('_%d-%m_%Hh%M'))
            _resultado(f'The recording that was open was saved as {guardada}.')
        except (OSError, SystemExit) as e:
            _resultado(f'The recording that was open was not saved and is still in the engine control folder. {pv._erro(e)}')
    _passo('restarting the engine')
    r = subprocess.run(comando, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    partial_load_SRV._diario(evento=f'partial load: memory control ({qual})', saida=r.returncode)
    if r.returncode:
        pv.fim('The engine command failed: ' + ((r.stderr or r.stdout).strip()[-300:] or f'exit code {r.returncode}'))


def r_motor(_, q):
    d = _interruptor() or pv.fim('partial_load/motor.json, with the commands for this engine, is missing.')
    qual = 'ligar' if _sim(q.get('ligar')) else 'desligar'
    return _iniciar(lambda: _roda_motor(d[qual], qual), f'{qual} (memory control)', 'starting')


# ---------------------------------------------------------------- measurements

def _partial_load_api(s):
    """The port of the engine chosen in the panel. Another engine is never measured in its place."""
    api = f'http://127.0.0.1:{s.porta}'
    try:
        urllib.request.urlopen(api + '/v1/models', timeout=5).close()
    except OSError:
        pv.fim(f'The chosen engine did not answer on port {s.porta}. Nothing was measured.')
    return api


def _gera(api):
    """(text, tokens, tok/s) of the fixed generation."""
    modelo = json.load(urllib.request.urlopen(api + '/v1/models', timeout=10))['data'][0]['id']
    corpo = {'model': modelo, 'messages': [{'role': 'user', 'content': TEXTO}], 'temperature': 0, 'seed': 7, 'max_tokens': 200,
             'reasoning_effort': 'none', 'cache_prompt': False}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=600))
    n = (r.get('usage') or {}).get('completion_tokens') or 0
    v = (r.get('timings') or {}).get('predicted_per_second') or n / (time.time() - t0)
    return r['choices'][0]['message'].get('content') or '', n, round(v, 1)


def _partial_load_medir(s, api):
    with partial_load_SRV.TRAVA:
        pasta, esq = _controle(s.pid), _partial_load_resumo(s)
        arquivo = os.path.realpath(esq['real'] if esq else _fora(s.pid, s.modelo) or s.modelo)
    st = _status(pasta) or {}
    texto, n, v = _gera(api)
    placa, depois = _placa(), _status(pasta) or {}
    m = {'id': f'{time.time():.3f}', 'hora': time.strftime('%d/%m %H:%M:%S'), 'modelo': os.path.basename(s.modelo), 'arquivo': arquivo,
         'camadas': depois.get('applied'), 'mudou': st.get('applied') != depois.get('applied'),
         'cheias': [esq['cheias'], esq['total']] if esq else None, 'vram': placa and placa[0], 'ram': _ram()[0], 'toks': v, 'tokens': n,
         'texto': texto[:300], 'sha': hashlib.sha256(texto.encode()).hexdigest()}
    with _T:
        _partial_load_salva(_partial_load_arq('medidas.json'), (_le(_partial_load_arq('medidas.json'), []) or []) + [m])


def partial_load_r_medir(_, q):
    with _sessao() as s:
        pass
    api = _partial_load_api(s)                                                   # outside the lock: a silent engine does not stop the panel
    return _iniciar(lambda: _partial_load_medir(s, api), 'measuring the speed', 'generating 200 tokens to measure')


def r_medidas_apagar(_, q):
    with _T:
        _partial_load_salva(_partial_load_arq('medidas.json'), [] if _sim(q.get('tudo')) else [m for m in _le(_partial_load_arq('medidas.json'), []) if m['id'] != q.get('id')])
    return {'ok': True}


def _medidas():
    """igual: None on the first row of each model (its reference)."""
    saida, ref = [], {}
    for m in _le(os.path.join(partial_load_PASTA, 'medidas.json'), []):
        novo = m['arquivo'] not in ref
        saida.append(dict({k: x for k, x in m.items() if k != 'sha'}, igual=None if novo else m['sha'] == ref[m['arquivo']]))
        ref.setdefault(m['arquivo'], m['sha'])
    return saida


# ---------------------------------------------------------------- 2. expert use

def _bytes_especialista(s):
    """Bytes of one expert (the *_exps parts of a layer divided by how many it has), averaged over the layers."""
    p = [(n.split('.')[1], t['bytes'] / t['dims'][-1]) for n, t in s.tensores.items() if n.startswith('blk.') and n.endswith('_exps.weight')]
    return round(sum(b for _, b in p) / len({c for c, _ in p})) if p else None


def _arquivos_traco(pasta):
    """trace.bin and whatever the engine writes next to it (trace.bin.something)."""
    a = os.path.join(pasta, 'trace.bin')
    return [a, *sorted(glob.glob(glob.escape(a) + '.*'))] if os.path.exists(a) else []


def _grava_traco(pasta, liga):
    _escreve(pasta, 'trace', int(liga))
    t0 = time.time()
    while time.time() - t0 < 10:
        if (_status(pasta) or {}).get('trace') == ('on' if liga else 'off'):
            return
        time.sleep(.1)
    erro = (_status(pasta) or {}).get('error')
    pv.fim(f'The engine did not carry out the recording request: {erro}.' if erro else 'The engine did not answer the recording request. This version of it may not have that feature.')


def r_gravar(_, q):
    _s, pasta, _st = _do_motor()
    _grava_traco(pasta, _sim(q.get('ligar')))
    return {'ok': True}


def _livre_nome(nome):
    k, base = 2, nome
    while os.path.exists(_partial_load_arq('rastros', nome + '.bin')):
        nome, k = base[:60 - len(f'-{k}')] + f'-{k}', k + 1         # the suffix fits in the 60 characters: the name comes back unchanged through the UI
    return nome


def _guardar(s, pasta, nome):
    """Copies everything, checks it and only then deletes the source. If the recording is open, closes it first."""
    with _GUARDA:
        st = _status(pasta) or {}
        if st.get('trace') == 'on':
            _grava_traco(pasta, False)
            st = _status(pasta) or st
        fontes = _arquivos_traco(pasta) or pv.fim('There is no recording to save.')
        nome = _livre_nome(nome)
        destino = _partial_load_arq('rastros', nome + '.bin')
        _espaco(os.path.dirname(destino), sum(map(os.path.getsize, fontes)), 'the recording takes')
        pares = [(a, destino + a[len(fontes[0]):]) for a in reversed(fontes)]             # the .bin goes last: the list only sees it complete
        rotulos = os.path.join(pasta, 'labels.json')                 # topics of the requests (expert_load.py); the engine deletes the old one when it starts
        if os.path.exists(rotulos):
            pares.insert(0, (rotulos, destino + '.labels.json'))
        try:
            for a, d in pares:
                shutil.copyfile(a, d + '.parte')
                if os.path.getsize(a) != os.path.getsize(d + '.parte'):
                    pv.fim('The recording changed during the copy. Try again.')
            _partial_load_salva(destino[:-4] + '.info.json', {'modelo': os.path.basename(s.modelo), 'expert_bytes': _bytes_especialista(s), 'registros': st.get('trace_records')})
            for _a, d in pares:
                os.replace(d + '.parte', d)
        except BaseException:
            for _a, d in pares:
                with contextlib.suppress(OSError):
                    os.remove(d + '.parte')
            raise
        for a, _d in pares:
            os.remove(a)
        return nome


def r_guardar(_, q):
    descartar = _sim(q.get('descartar'))
    nome = '' if descartar else _nome(q.get('nome'))
    s, pasta, st = _do_motor()
    if not descartar:
        return {'nome': _guardar(s, pasta, nome)}
    if st.get('trace') == 'on':
        _grava_traco(pasta, False)
    for a in [*_arquivos_traco(pasta), os.path.join(pasta, 'labels.json')]:
        if os.path.exists(a):
            os.remove(a)
    return {'ok': True}


def _rastro(q):
    a = _partial_load_arq('rastros', _nome(q.get('nome')) + '.bin')
    return a if os.path.exists(a) else pv.fim('Recording not found.')


def r_rastro(_, q):
    return _le(_rastro(q)[:-4] + '.analise.json') or pv.fim('This recording has not been analyzed yet.')


def r_rastro_apagar(_, q):
    a = _rastro(q)
    for x in [a, *glob.glob(glob.escape(a) + '.*'), a[:-4] + '.info.json', a[:-4] + '.analise.json']:
        if os.path.exists(x):
            os.remove(x)
    return {'ok': True}


def _analisar(arq, tamanhos, ms):
    """In a separate process: the computation is long and must not block the panel."""
    info = _le(arq[:-4] + '.info.json', {})
    pedido = {'cache_sizes': tamanhos, 'expert_bytes': info.get('expert_bytes'), 'read_ms_per_expert': ms}
    with tempfile.TemporaryDirectory() as t:                        # the module looks for labels.json next to the trace: each recording gets its own folder of links
        for a in [arq, *glob.glob(glob.escape(arq) + '.*')]:
            fim = a[len(arq):]
            os.symlink(os.path.abspath(a), os.path.join(t, 'labels.json' if fim == '.labels.json' else 'trace.bin' + fim))
        r = subprocess.run([sys.executable, os.path.abspath(__file__), 'partial_load', json.dumps(dict(pedido, arq=os.path.join(t, 'trace.bin')))], capture_output=True, text=True, cwd=AQUI)
    if r.returncode:
        pv.fim('The analysis failed: ' + ((r.stderr.strip().splitlines() or ['no message'])[-1])[:300])
    _partial_load_salva(arq[:-4] + '.analise.json', {'pedido': dict(pedido, arq=os.path.basename(arq)), 'quando': time.strftime('%d/%m %H:%M'), 'dados': json.loads(r.stdout)})


def r_analisar(_, q):
    arq = _rastro(q)
    tam = sorted({_partial_load_num(x, int) for x in re.split(r'[\s,;]+', str(q.get('tamanhos') or '32 64 128 256').strip())})
    ms = _partial_load_num(q['ms']) if q.get('ms') not in (None, '') else None
    if tam[0] < 1 or (ms is not None and ms < 0):
        pv.fim('The cache sizes and the read time must be positive.')
    nome = os.path.basename(arq)[:-4]
    return _sozinho(JOB_ANALISE, lambda: _analisar(arq, tuple(tam), ms), 'analyzing ' + nome, nome=nome)


def r_disco(_, q):
    with _sessao() as s:
        n = _bytes_especialista(s) or pv.fim('The running model has no experts.')
        fonte = _reais(s) if _esq(s) else s.tensores                # the skeleton file is all holes: reading it measures no disk at all
        arqs = {t['arq'] for nome, t in fonte.items() if nome.endswith('_exps.weight')}
    return {'ms': round(float(measure_disk(max(arqs, key=os.path.getsize), n)), 3), 'bytes': n}


# ---------------------------------------------------------------- 3. skeleton: create

def marca(nome):
    """Zeros wherever the scale of any block reached by the 32 bytes falls (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K...)."""
    h = hashlib.sha256(nome.encode()).digest()
    return b'\0' * 4 + h[:12] + b'\0' * 12 + h[12:16]


def _json_de(parte1):
    """One record per model, next to it: two skeletons fit in the same folder."""
    return re.sub(r'\.gguf$', '', parte1) + '.esqueleto.json'


def _camada(nome):
    m = re.match(r'blk\.(\d+)\.(.+)$', nome)
    return (int(m.group(1)), re.sub(r'\.weight$', '', m.group(2))) if m else (None, nome)


def _montagens(pid):
    tira = lambda x: re.sub(r'\\(\d{3})', lambda m: chr(int(m.group(1), 8)), x)
    return [(c[2], tira(c[3]), tira(c[4])) for c in (l.split() for l in open(f'{PROC}/{pid}/mountinfo'))]


def _fora(pid, caminho):
    """The same file by its path outside the container, or '' if there is no way to know."""
    dentro = f'{PROC}/{pid}/root{caminho}'
    sob = lambda x, p: x == p or x.startswith(p.rstrip('/') + '/')
    cands = [caminho]
    try:
        disp, raiz, ponto = max((m for m in _montagens(pid) if sob(caminho, m[2])), key=lambda m: len(m[2]))
        real = os.path.normpath(raiz.rstrip('/') + '/' + os.path.relpath(caminho, ponto))
        cands += [os.path.normpath(p.rstrip('/') + '/' + os.path.relpath(real, r)) for d, r, p in _montagens('self') if d == disp and sob(real, r)]
    except (OSError, ValueError, IndexError):
        pass
    for c in cands:
        try:
            if os.path.samefile(c, dentro):
                return c
        except OSError:
            pass
    return ''


def _abertos(pid):
    """{(file name, inode)} of the GGUFs the process has mapped or open, even if already replaced on disk."""
    v, limpo = set(), lambda x: os.path.basename(re.sub(r' \(deleted\)$', '', x))
    with contextlib.suppress(OSError):
        for l in open(f'{PROC}/{pid}/maps'):
            p = l.rstrip('\n').split(None, 5)
            if len(p) == 6 and limpo(p[5]).endswith('.gguf'):
                v.add((limpo(p[5]), int(p[4])))
    for f in glob.glob(f'{PROC}/{pid}/fd/*'):
        with contextlib.suppress(OSError):
            n = limpo(os.readlink(f))
            if n.endswith('.gguf'):
                v.add((n, os.stat(f).st_ino))
    return v


def _em_uso(arqs):
    alvo = {(os.path.basename(a), os.stat(a).st_ino) for a in arqs if os.path.exists(a)}
    return bool(alvo) and any(alvo & _abertos(os.path.basename(p)) for p in glob.glob(PROC + '/[0-9]*'))


def _partes(caminho):
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', caminho)
    v = sorted(glob.glob(f'{glob.escape(m.group(1))}-*-of-{m.group(2)}.gguf')) if m else [caminho]
    if not v or not all(os.path.isfile(x) for x in v):
        pv.fim(f'File not found: {caminho}')
    if m and len(v) != int(m.group(2)):
        pv.fim(f'Parts of the model are missing: found {len(v)} of {int(m.group(2))}.')
    return v


def _grande(t, limite):
    return t['tipo'] in QUANT and t['bytes'] >= limite


def _fora_da_gpu(s, limite):
    """Large tensors the panel does not find raw on the GPU, in three groups: those the engine converted at load, those it reads from the
    file when needed (outside the layers) and those of movable layers, which may be in memory the panel cannot see."""
    movel = {c[0] for c in (_status(_controle(s.pid)) or {'camadas': []})['camadas']}
    falta = [n for n, t in s.tensores.items() if _grande(t, limite) and n not in s.ende]
    fixos = {_camada(n)[1] for n in falta if _camada(n)[0] not in movel}              # a type also missing from the fixed layers: that is conversion
    conv = [n for n in falta if _camada(n)[0] is not None and (_camada(n)[0] not in movel or _camada(n)[1] in fixos)]
    arquivo = [n for n in falta if _camada(n)[0] is None]
    return conv, arquivo, sorted(set(falta) - set(conv) - set(arquivo))


def r_convertidos(_, q):
    """With the whole model running: those the engine converted must stay real in the skeleton."""
    limite = _limite(q)
    with _sessao() as s:
        if _esq(s):
            pv.fim('The running engine loaded a skeleton. This only works with the whole model.')
        if s.est.get('carregando') or not s.ende:
            pv.fim('The model is still loading or its tensors are not on the GPU.')
        reais, arquivo, _cegas = _fora_da_gpu(s, limite)
        mb = lambda v: round(sum(s.tensores[n]['bytes'] for n in v) / 2**20, 1)
        return {'reais': reais, 'mb': mb(reais), 'arquivo': arquivo, 'arquivo_mb': mb(arquivo)}


def _limite(q):
    v = _partial_load_num(q.get('limite_mb') or 1)
    return int(v * 2**20) if v > 0 and v * 2**20 >= 64 else pv.fim('The size limit must be positive.')


def _separa(arqs, limite, reais):
    """[(file, start of the data, tensors)] and {name: bytes} of those left empty."""
    planos, vazios, nomes = [], {}, set()
    for a in arqs:
        t = pv.ler_gguf(a)
        nomes |= set(t)
        planos.append((a, min((x['pos'] for x in t.values()), default=os.path.getsize(a)), t))
        _exige_verdade(a, t)
        vazios.update({n: x['bytes'] for n, x in t.items() if _grande(x, limite) and n not in reais})
    sobra = sorted(set(reais) - nomes)
    if sobra:
        pv.fim(f'Does not exist in this model: {sobra[0]}' + (f' (and {len(sobra) - 1} more)' if len(sobra) > 1 else ''))
    return planos, vazios


def _exige_verdade(arq, tensores):
    for n, t in tensores.items():
        if t['tipo'] in QUANT and pv.amostra_disco(t, 0, 32) == marca(n):
            pv.fim(f'{arq} is a skeleton, not the real model ({n} is empty).')


def _exige_destino(arqs, pasta):
    """Only overwrites a file that is a skeleton recorded there. Returns the ones that already exist."""
    m, ja = _le(_json_de(os.path.join(pasta, os.path.basename(arqs[0])))) or {}, []
    for a in arqs:
        d = os.path.join(pasta, os.path.basename(a))
        if not os.path.exists(d):
            continue
        if any(os.path.samefile(d, r) for r in arqs):
            pv.fim('The destination folder is the one of the real model itself. Choose another.')
        t = pv.ler_gguf(d)
        meus = [n for n in m.get('vazios', {}) if n in t]
        if os.path.basename(a) not in m.get('arquivos', []) or (meus and not any(pv.amostra_disco(t[n], 0, 32) == marca(n) for n in meus)):
            pv.fim(f'{d} already exists and is not a skeleton. Choose another folder.')
        ja.append(d)
    return ja


def _partial_load_criar(planos, vazios, pasta, limite, reais, total, ja):
    feito, novos, registro = 0, [], _json_de(os.path.join(pasta, os.path.basename(planos[0][0])))
    dono, antes, trocados = os.stat(planos[0][0]), _le(registro), 0
    usado = _em_uso(ja)
    try:
        for a, ini, t in planos:
            esq = os.path.join(pasta, os.path.basename(a))
            novos.append(esq + '.parte')
            with open(a, 'rb') as f, open(esq + '.parte', 'wb') as g:
                g.truncate(os.path.getsize(a))
                pedacos = [(0, ini)] + [(x['pos'], x['bytes']) for n, x in t.items() if n not in vazios]
                for pos, n in pedacos:
                    f.seek(pos)
                    g.seek(pos)
                    while n:                                        # in chunks: a real tensor can be several GB
                        d = f.read(min(32 << 20, n))
                        if not d:
                            pv.fim(f'File {a} ended too early.')
                        g.write(d)
                        n, feito = n - len(d), feito + len(d)
                        JOB_CRIAR.update(passo=f'writing {os.path.basename(a)}', pct=int(99 * feito / max(1, total)))
                for n, x in t.items():
                    if n in vazios:
                        g.seek(x['pos'])
                        g.write(marca(n))
        with contextlib.suppress(OSError):                          # whoever reads the real model must be able to read the skeleton too
            for p in novos:
                os.chown(p, dono.st_uid, dono.st_gid)
        disco = sum(os.stat(p).st_blocks * 512 for p in novos)
        _partial_load_salva(registro, {                                          # before replacing the files: a crash halfway leaves the folder recognizable
            'versao': VERSAO, 'criado': time.strftime('%d/%m/%Y %H:%M'), 'pasta': pasta, 'arquivos': [os.path.basename(p[0]) for p in planos],
            'real': [os.path.realpath(p[0]) for p in planos], 'limite': limite, 'reais': sorted(reais), 'vazios': vazios, 'disco': disco})
        for p in novos:
            os.replace(p, p[:-6])
            trocados += 1
    except BaseException:
        if not trocados:                                            # nothing changed in the folder: the record also goes back to what it was
            if antes:
                _partial_load_salva(registro, antes)
            elif os.path.exists(registro):
                os.remove(registro)
        raise
    finally:
        for p in novos:
            if os.path.exists(p):
                os.remove(p)
    JOB_CRIAR.update(pct=100, passo=f'ready in {pasta}: {len(vazios)} empty tensors, {disco / 2**20:.0f} MB on disk.' +
                     (' An engine is running with the old skeleton: restart it to use this one.' if usado else ''))


def partial_load_r_criar(_, q):
    if JOB_CRIAR['rodando']:
        pv.fim('A skeleton is already being created.')
    pasta, real = os.path.normpath((q.get('pasta') or '').strip() or '.'), (q.get('real') or '').strip()
    if not os.path.isabs(pasta) or not os.path.isabs(real):
        pv.fim('Give the full path of the model and of the destination folder.')
    arqs, limite = _partes(real), _limite(q)
    reais = q.get('reais') or []
    reais = set(reais.split() if isinstance(reais, str) else reais)
    ja = _exige_destino(arqs, pasta)
    planos, vazios = _separa(arqs, limite, reais)
    if not vazios:
        pv.fim('No tensor is above that limit: nothing would be empty.')
    total = sum(ini + sum(x['bytes'] for n, x in t.items() if n not in vazios) for _, ini, t in planos)
    precisa = total + 4096 * len(vazios)
    acima = pasta
    while not os.path.isdir(acima):
        acima = os.path.dirname(acima)
    _espaco(acima, precisa, 'the skeleton takes')
    os.makedirs(pasta, exist_ok=True)
    return dict(_sozinho(JOB_CRIAR, lambda: _partial_load_criar(planos, vazios, pasta, limite, reais, total, ja), 'starting'), mb=round(precisa / 2**20, 1), vazios=len(vazios))


# ---------------------------------------------------------------- 3. skeleton: running engine

def _esq(s):
    """The record of the skeleton this engine loaded, or None. Kept in the session."""
    if not hasattr(s, 'esqueleto'):
        m = _le(_json_de(f'{PROC}/{s.pid}/root{s.modelo}'))
        s.esqueleto = m if m and os.path.basename(s.modelo) in m.get('arquivos', []) and set(m['vazios']) <= set(s.tensores) else None
    return s.esqueleto


def _original(s, nome):
    """(file, position) of the part in the skeleton file, even after ajustar()."""
    t = s.tensores[nome]
    return t.get('esq') or (t['arq'], t['pos'])


def _reais(s):
    """Tensors of the real GGUF, checked one by one against the skeleton."""
    m = _esq(s)
    for a in m['real']:
        if not os.path.exists(a):
            pv.fim(f'Could not find the real model of this skeleton: {a}')
    if not hasattr(s, 'gguf_real'):
        t = {}
        for a in m['real']:
            p = pv.ler_gguf(a)
            _exige_verdade(a, p)
            t.update(p)
        for n in m['vazios']:
            if n not in t or any(t[n][k] != s.tensores[n][k] for k in ('tipo', 'dims', 'bytes')) or t[n]['pos'] + t[n]['bytes'] > os.path.getsize(t[n]['arq']):
                pv.fim(f'The real model does not match the skeleton ({n}).')
        s.gguf_real = t
    return s.gguf_real


def _alvos(s):
    """The parts that can be pulled and emptied: those raw on the GPU and those outside the layers, which the engine reads from the file."""
    return [n for n in _esq(s)['vazios'] if n in s.ende or _camada(n)[0] is None]


def _cheios(s):
    """{part: full?}. On the GPU, the state lives in the panel's per-process file (reset when the engine reloads); the first time, and
    always for a part that lives in the file, the mark answers: having it means being empty."""
    d, saida, novo = s.est.setdefault('carga', {}), {}, False
    for n in _alvos(s):
        if n in s.ende:
            if n not in d:
                d[n], novo = s.mem.ler(s.ende[n], 32) != marca(n), True
            saida[n] = d[n]
        else:
            arq, pos = _original(s, n)
            saida[n] = pv.amostra_disco({'arq': arq, 'pos': pos}, 0, 32) != marca(n)
    if novo:
        s.salvar()
    return saida


def vazias(s):
    """Empty parts on the GPU (the Editor skips them when loading an edit made on the whole model)."""
    return {n for n, c in _cheios(s).items() if not c and n in s.ende} if _esq(s) else set()


def ajustar(s):
    """To the other tabs, the original of a part is its file. For a part pulled to the GPU, the original becomes the real GGUF.
    If that is not reachable, the original becomes a path that does not exist: reading fails with a clear message, and nothing writes zeros by mistake.
    Never raises: whatever goes wrong shows up in the tab."""
    s.carga_erro = ''
    try:
        if not _esq(s):
            return
        cheios = _cheios(s)
        puxadas = [n for n, c in cheios.items() if c and n in s.ende]
        try:
            r = _reais(s) if puxadas else {}
        except (Exception, SystemExit) as e:
            s.carga_erro = pv._erro(e)
            r = {n: {'arq': _esq(s)['real'][0] + ' (the real model of this skeleton is not reachable)', 'pos': 0} for n in puxadas}
        puxadas = set(puxadas)
        for n in _esq(s)['vazios']:
            esq = _original(s, n)
            arq, pos = (r[n]['arq'], r[n]['pos']) if n in puxadas else esq
            s.tensores[n].update(esq=esq, arq=arq, pos=pos)
    except (Exception, SystemExit) as e:
        s.carga_erro = pv._erro(e)


def _trocado(s):
    """Was the skeleton recreated after this engine started? Then it uses a file that is no longer in the folder."""
    ab, pasta = _abertos(s.pid), os.path.dirname(f'{PROC}/{s.pid}/root{s.modelo}')
    for n in _esq(s)['arquivos']:
        inos = {i for b, i in ab if b == n}
        with contextlib.suppress(OSError):
            if inos and os.stat(os.path.join(pasta, n)).st_ino not in inos:
                return True
    return False


def _partial_load_resumo(s):
    m = _esq(s)
    if not m:
        return None
    cheios = _cheios(s)
    tipos, soltos, editadas = {}, [], []
    livro = pv.livro(s) if s.est['editados'] else {}
    for n, c in cheios.items():
        L, tipo = _camada(n)
        if L is None:
            soltos.append([n, c, round(m['vazios'][n] / 2**20), n in s.ende])
        else:
            tipos.setdefault(tipo, {})[L] = c
        if n in s.est['editados']:
            editadas.append([L, tipo, ' and '.join(livro.get(n, {})) or 'Editor'])
    verdade = {}
    for n in m['reais']:
        if n in s.tensores:
            L, tipo = _camada(n)
            verdade.setdefault(tipo, []).append(L)
    fora = [n for n in m['vazios'] if n not in cheios]
    cegas = set(_fora_da_gpu(s, 0)[2]) & set(fora)
    return {'real': m['real'][0], 'pasta': m['pasta'], 'criado': m['criado'], 'total': len(cheios), 'cheias': sum(cheios.values()),
            'mb': [round(sum(m['vazios'][n] for n, c in cheios.items() if c) / 2**20), round(sum(m['vazios'][n] for n in cheios) / 2**20)],
            'camadas': 1 + max([_camada(n)[0] for n in s.tensores if n.startswith('blk.')], default=-1), 'tipos': tipos, 'soltos': soltos,
            'verdade': verdade, 'verdade_n': [len(m['reais']), round(sum(s.tensores[n]['bytes'] for n in m['reais'] if n in s.tensores) / 2**20)],
            'convertidos': len(fora) - len(cegas), 'editadas': editadas, 'trocado': _trocado(s)}


def _escolhe(nomes, q):
    """Names in the request: everything, or by layers (de/ate) and/or type."""
    de, ate, tipo = q.get('de'), q.get('ate'), q.get('tipo') or ''
    if _sim(q.get('tudo')):
        return list(nomes)
    if de in (None, '') and not tipo:
        pv.fim('Say what to pull or empty: everything, layers or a tensor type.')
    if de not in (None, ''):
        de = _partial_load_num(de, int)
        ate = de if ate in (None, '') else _partial_load_num(ate, int)
    v = [n for n in nomes for L, t in [_camada(n)] if (not tipo or t == tipo) and (de in (None, '') or (L is not None and de <= L <= ate))]
    return v or pv.fim('No part that can be pulled matches this choice.')


def _arquivo_de_fora(s, nome):
    """The skeleton file by a path that can be written to (the container's is usually read-only)."""
    visto = _original(s, nome)[0]
    a = os.path.join(_esq(s)['pasta'], os.path.basename(visto))
    try:
        if os.path.samefile(a, visto):
            return a
    except OSError:
        pass
    return _fora(s.pid, os.path.join(os.path.dirname(s.modelo), os.path.basename(a))) or pv.fim(f'The skeleton file the engine opened is no longer at {a}.')


def _buraco(fd, pos, n):
    """Gives the space back to the disk; where the file system cannot do that, writes zeros."""
    f = ctypes.CDLL(None, use_errno=True).fallocate
    f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    if f(fd, 3, pos, n):                                            # 3 = PUNCH_HOLE | KEEP_SIZE
        for p in range(0, n, PED):
            os.pwrite(fd, bytes(min(PED, n - p)), pos + p)


def _sobrou(arq, pos, n):
    """Does the empty part of the file still take disk space (the panel went down halfway through a pull)?"""
    with open(arq, 'rb') as f:
        try:
            return os.lseek(f.fileno(), pos + 8192, os.SEEK_DATA) < pos + n - 8192
        except OSError:
            return False


class _Trabalho:
    """Pull or empty. The server lock is taken every 64 MB, never for the whole part, and each time it checks that the engine is the same."""
    def __init__(self, pid, inicio, nomes, puxar):
        self.pid, self.inicio, self.nomes, self.puxar = pid, inicio, nomes, puxar
        self.s, self.mb, self.feito, self.total, self.feitos, self.prontas = None, 0, 0, 1, [], 0
        self.verbo = 'pulling' if puxar else 'emptying'

    @contextlib.contextmanager
    def vez(self):
        with _sessao() as s:
            if (s.pid, s.inicio) != (self.pid, self.inicio):
                pv.fim('The engine chosen in the panel changed in the middle of the job.')
            self.s = s
            yield s

    def andou(self, n):
        self.feito += n
        JOB['pct'] = int(100 * self.feito / self.total)

    def roda(self):
        t0 = time.time()
        try:
            with self.vez() as s:
                self.total = max(1, sum(s.tensores[n]['bytes'] for n in self.nomes))
            for i, nome in enumerate(self.nomes):
                _passo(f'{self.verbo} {nome} ({i + 1} of {len(self.nomes)})')
                self.peca(nome)
                self.prontas += 1
        finally:
            self.fecha()
            seg, mb = round(time.time() - t0, 1), round(self.feito / 2**20)
            _resultado(f'{"Pulled" if self.puxar else "Emptied"} {self.prontas} of {len(self.nomes)} parts: {mb} MB in {seg} s.')
            partial_load_SRV._diario(evento='partial load: ' + self.verbo, pecas=len(self.nomes), feitas=self.prontas, mb=mb, seg=seg)

    def peca(self, nome):
        """The mark goes last when pulling and comes first when emptying: a part interrupted halfway still looks empty."""
        with self.vez() as s:
            n, na_gpu = s.tensores[nome]['bytes'], nome in s.ende
            fonte = _reais(s)[nome] if self.puxar else None
            if na_gpu:
                # in 'editados' before the first write, and out only at the very end: that is what keeps the model's port closed
                s.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + partial_load_NOTA + self.verbo)
                if not self.puxar:
                    s.est['carga'][nome] = False
                s.salvar()
                fd = None
            else:
                pos, fd = _original(s, nome)[1], os.open(_arquivo_de_fora(s, nome), os.O_RDWR)

        def grava(p, d):
            with self.vez() as s:
                if na_gpu:
                    s.mem.gravar(s.ende[nome] + p, d)
            if not na_gpu:
                d, q = memoryview(d), pos + p
                while len(d):
                    k = os.pwrite(fd, d, q)
                    d, q = d[k:], q + k
        try:
            if not self.puxar:
                grava(0, marca(nome))
                if na_gpu:
                    for p in range(32, n, PED):
                        grava(p, bytes(min(PED, n - p)))
                        self.andou(min(PED, n - p))
                else:
                    _buraco(fd, pos + 32, n - 32)
                    self.andou(n)
            else:
                try:
                    with open(fonte['arq'], 'rb') as f:
                        f.seek(fonte['pos'])
                        cabeca, p = f.read(32), 32
                        while p < n:
                            d = f.read(min(PED, n - p))
                            if not d:
                                pv.fim(f'The real model ended too early at {nome}.')
                            grava(p, d)
                            p += len(d)
                            self.andou(len(d))
                        grava(0, cabeca)
                except BaseException:
                    if not na_gpu:                                  # does not leave GBs stuck in a part that is still empty
                        _buraco(fd, pos + 32, n - 32)
                    raise
        finally:
            if fd is not None:
                os.close(fd)
        if na_gpu:
            with self.vez() as s:
                s.est['carga'][nome] = self.puxar
                s.salvar()
                self.feitos.append(nome)

    def fecha(self):
        """Unmarks the finished parts. If the panel moved on to another engine, cleans up in the old session: its file is what counts on return."""
        with partial_load_SRV.TRAVA:
            try:
                s = partial_load_SRV.sessao()
            except (OSError, SystemExit):
                s = None
            atual = s is not None and (s.pid, s.inicio) == (self.pid, self.inicio)
            if not atual:
                s = self.s if self.s is not None and _vivo(self.pid, self.inicio) else None
            if s is None:
                return
            for n in self.feitos:
                s.est['editados'].pop(n, None)
            pv.livro(s)
            ajustar(s)
            s.salvar()
            if atual:
                # the Editor's Undo keeps earlier bytes: on these parts it would bring back pieces of what left
                mexidos = [(s.ende[n], s.ende[n] + s.tensores[n]['bytes']) for n in self.feitos]
                partial_load_SRV.HIST[:] = [o for o in partial_load_SRV.HIST if not any(a <= e < b for e, _ in o['partes'] for a, b in mexidos)]


def _pedido(q, puxar):
    with _sessao() as s:
        m = _esq(s) or pv.fim('The running engine did not load a skeleton.')
        if s.est.get('carregando'):
            pv.fim('The engine is still loading the skeleton. Wait for it to answer.')
        if _trocado(s):
            pv.fim('The skeleton was recreated after this engine started. Restart the engine.')
        cheios = _cheios(s)
        nomes = [n for n in _escolhe(cheios, q) if cheios[n] != puxar or n in s.est['editados'] or
                 (not puxar and n not in s.ende and _sobrou(*_original(s, n), m['vazios'][n]))]
        if puxar and nomes:
            _reais(s)
            no_arquivo = [n for n in nomes if n not in s.ende]
            if no_arquivo:
                _espaco(_arquivo_de_fora(s, no_arquivo[0]), sum(m['vazios'][n] for n in no_arquivo), 'filling the skeleton file takes')
        t = _Trabalho(s.pid, s.inicio, nomes, puxar)
    if not nomes:
        _resultado('Nothing changed: it is already ' + ('full.' if puxar else 'empty.'))
        return {'ok': True, 'pecas': 0}
    return dict(_iniciar(t.roda, 'pulling weights' if puxar else 'emptying weights', 'starting'), pecas=len(nomes))


def r_puxar(_, q):
    return _pedido(q, True)


def r_esvaziar(_, q):
    return _pedido(q, False)


# ---------------------------------------------------------------- UI

def _lista_rastros():
    v = []
    for a in sorted(glob.glob(os.path.join(partial_load_PASTA, 'rastros', '*.bin')), key=os.path.getmtime, reverse=True):
        v.append({'nome': os.path.basename(a)[:-4], 'bytes': sum(map(os.path.getsize, [a, *glob.glob(glob.escape(a) + '.*')])),
                  'quando': time.strftime('%d/%m %H:%M', time.localtime(os.path.getmtime(a))), 'registros': _le(a[:-4] + '.info.json', {}).get('registros'),
                  'analise': (_le(a[:-4] + '.analise.json') or {}).get('quando')})
    return v


def partial_load_r_estado(_, q):
    d = {'vram': _placa(), 'ram': _ram(), 'job': JOB, 'criar': JOB_CRIAR, 'analise': JOB_ANALISE, 'medidas': _medidas(), 'rastros': _lista_rastros(),
         'ultima': ULTIMA, 'resultado': RESULTADO, 'motor': None, 'pid': None, 'controle': None, 'pasta': False, 'gravacao': None, 'esqueleto': None,
         'erro_esqueleto': '', 'cegas': 0, 'parou_sozinha': False, 'analisador': True}
    i = _interruptor()
    try:
        with _sessao() as s:
            pasta = _controle(s.pid)
            d.update(motor=os.path.basename(s.modelo), pid=s.pid, pasta=bool(pasta), controle=_status(pasta), carregando=bool(s.est.get('carregando')))
            d['cegas'] = len(_fora_da_gpu(s, 1 << 20)[2]) if s.ende else 0
            ajustar(s)                                              # the real model may have gone away or come back
            d['erro_esqueleto'] = s.carga_erro
            d['esqueleto'] = _partial_load_resumo(s)
            if not d['esqueleto']:
                if not hasattr(s, 'caminho_de_fora'):
                    s.caminho_de_fora = _fora(s.pid, s.modelo)
                d['real'] = s.caminho_de_fora
        if d['controle']:
            d['gravacao'] = sum(map(os.path.getsize, _arquivos_traco(pasta))) or None
            with contextlib.suppress(OSError):                      # the request is still 1 and the engine stopped: size limit or error
                d['parou_sozinha'] = d['controle'].get('trace') == 'off' and open(os.path.join(pasta, 'trace')).read().strip() == '1'
    except (Exception, SystemExit) as e:
        d['erro'] = pv._erro(e)
    d['interruptor'] = i and {'aviso': i.get('aviso', ''), 'ligado': d['pasta']}
    return d


def partial_load_rotas():
    return {'partial_load_estado': partial_load_r_estado, 'partial_load_camadas': partial_load_r_camadas, 'partial_load_motor': r_motor, 'partial_load_medir': partial_load_r_medir, 'partial_load_medidas_apagar': r_medidas_apagar,
            'partial_load_gravar': r_gravar, 'partial_load_guardar': r_guardar, 'partial_load_rastro': r_rastro, 'partial_load_rastro_apagar': r_rastro_apagar,
            'partial_load_analisar': r_analisar, 'partial_load_disco': r_disco, 'partial_load_convertidos': r_convertidos, 'partial_load_criar': partial_load_r_criar,
            'partial_load_puxar': r_puxar, 'partial_load_esvaziar': r_esvaziar}


def partial_load_ligar(srv):
    global partial_load_SRV
    partial_load_SRV = srv
    srv.SEM_TRAVA.update(partial_load_rotas())
    srv.SO_DONO.update(set(partial_load_rotas()) - {'partial_load_estado', 'partial_load_rastro', 'partial_load_disco', 'partial_load_convertidos'})


def _partial_load_comando():
    p = json.loads(sys.argv[1])
    print(json.dumps(analyze(p['arq'], cache_sizes=tuple(p['cache_sizes']), expert_bytes=p['expert_bytes'], read_ms_per_expert=p['read_ms_per_expert'])))


if __name__ == '__main__':
    COMANDOS = {'expert_usage': _expert_usage_comando, 'partial_load': _partial_load_comando}
    if len(sys.argv) < 2 or sys.argv[1] not in COMANDOS:
        sys.exit('usage: tabs.py ' + '|'.join(COMANDOS) + ' ...')
    sys.argv[:2] = [sys.argv[0] + ' ' + sys.argv[1]]
    COMANDOS[sys.argv[0].rsplit(' ', 1)[1]]()


# ===== pulse (was pulso.py) =====
"""Pulse (24/12). You write the question and the right answer. The model walks the right answer word by word, and the chance of each word shows
where it leaves the path: that is the work point. The pulse scans every layer in bands, starts in the band where touching helps most and in the
ones that give at least half of it (the band where the paths are farthest apart can be the wrong one: measured on 24/12) and moves to both sides.
In each layer it tries ablation, amplification and a random direction, and keeps only what beats the random control. Then it moves through the words,
back and forward, and repeats where the chance stayed low. At the end it takes out what is not needed: with the words that show the answer is
right, it looks for the smallest part whose ANSWER is right and that holds the questions to check (the chance of the words does not tell whether
it was solved: measured on 24/12); without them, it takes out what does not lower the chance. Then it compares with the random control and puts the
weights back: nothing stays on. It can start from a saved edit: that edit stays on underneath the whole time, and "before" becomes the model with it.

layer_reader.py reads (a separate process with a memory limit); this file writes, with the reservation and the ownership of the weights."""

pulse_SRV = None
pulse_ABA = 'Pulse'

pulse_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pulse')
CASOS = os.path.join(pulse_PASTA, 'cases')
pulse_FAMILIAS = ('attn_output', 'ssm_out', 'ffn_down_shexp')
pulse_MARGEM = .1                                  # how much (in ln of the chance) a step has to win over the random control
FAIXA = 4                                    # neighbouring layers edited together in the scan
pulse_FOLGA = (.0001, .025, .1)                    # the chosen part has to be right also with the strength a little above and a little below
SORTEIOS = 10                                # random perturbations on the main question, after the search
CURTA, LONGA = 90, 600                       # no right or wrong word in the short reading: read the long one before deciding
FALHAS = 3                                   # layers in a row with no gain until the pulse stops on that side
FRACA, MUITO_FRACA = .2, .05
pulse_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
CASO = {}                                    # the case on the screen
RASCUNHO = {}                                # the paths read so far, while it walks
PARAR = threading.Event()
BASE = {}                                    # layer: [(direction, strength)] of the saved edit this one starts from

pulse_FORA = set()                           # tensors this job must not touch (the caller of Pulse sets and clears it)


class Parado(Exception):
    pass


def pulse_ligar(srv):
    global pulse_SRV
    pulse_SRV = srv
    srv.SEM_TRAVA.update(pulse_rotas())
    srv.SO_DONO.update({'pulse_iniciar', 'pulse_parar', 'pulse_abrir', 'pulse_medir', 'pulse_kl', 'pulse_salvar'})


# ---------------------------------------------------------------- cases on disk

def _id(q):
    i = str(q.get('id') or '')
    return i if re.fullmatch(r'[0-9]{8}-[0-9]{6}', i) else pv.fim('unknown case')


def _pulse_arq(i, fim):
    return os.path.join(CASOS, i + fim)


def _pulse_guarda():
    a = _pulse_arq(CASO['id'], '.json')
    json.dump(CASO, open(a + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(a + '.tmp', a)


def _lista():
    sai = []
    try:
        nomes = sorted((n for n in os.listdir(CASOS) if n.endswith('.json')), reverse=True)
    except OSError:
        return []
    for n in nomes[:40]:
        try:
            c = json.load(open(os.path.join(CASOS, n), encoding='utf-8'))
            sai.append({'id': c['id'], 'pergunta': c['pergunta'], 'quando': c['quando'], 'pulso': bool(c.get('fim')), 'ajuste': bool(c.get('ajuste'))})
        except (OSError, ValueError, KeyError):
            pass
    return sai


def _direcoes(i, forca=None):
    """{layer: [(direction, strength)]} of a saved case, with what it already had underneath. forca = another one in place of the strength the case kept; the case underneath keeps its own."""
    if not i:
        return {}
    c = json.load(open(_pulse_arq(_id({'id': i}), '.json'), encoding='utf-8'))
    d, V = _direcoes(c.get('base')), np.load(_pulse_arq(i, '.npy'))
    for a in c.get('ajuste') or []:
        d.setdefault(a['camada'], []).append((V[a['camada']], (forca or c['dose']) * (1 if a['modo'] == 'afrouxar' else -1)))
    return d


# ---------------------------------------------------------------- the reader

class Leitor:
    def __init__(self):
        self.job, self.parar = pulse_JOB, PARAR
        self.job.update(passo='opening the layer reader', pct=0)
        if self.parar.is_set():
            raise Parado()
        os.makedirs(pulse_PASTA, exist_ok=True)
        self.p = subprocess.Popen(['systemd-run', '--pipe', '--wait', '--collect', '-q', '-p', 'MemoryMax=9G', '-p', 'CPUQuota=1000%', '-p', 'Nice=5',
                                   '-p', 'OOMScoreAdjust=900', '-p', f'WorkingDirectory={pulse_PASTA}', sys.executable, '-u', '-B',
                                   os.path.join(os.path.dirname(pulse_PASTA), 'layer_reader.py'), pulse_SRV.MODELO_API, pulse_PASTA], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.camadas = self._ouve()['camadas']

    def _ouve(self):
        """Stopping in the middle of a reading waits for it to end: otherwise its answer would be taken for the one of the next request."""
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError('the layer reader closed halfway (out of memory, or the model reloaded)')
            try:
                e = json.loads(l)
            except ValueError:
                continue
            if e['ev'] == 'passo':
                self.job['pct'] = round(100 * e['feitos'] / max(1, e['de']))
                if e.get('linhas'):
                    RASCUNHO.update(id=CASO.get('id'), n=RASCUNHO.get('n', 0) + 1, linhas=e['linhas'])
            elif e['ev'] == 'erro':
                raise RuntimeError(e['msg'])
            else:
                return e

    def pede(self, cmd, **q):
        self.p.stdin.write(json.dumps(dict(q, cmd=cmd)) + '\n')
        self.p.stdin.flush()
        r = self._ouve()['r']
        if self.parar.is_set():
            raise Parado()
        return r

    def fecha(self):
        try:
            self.p.stdin.close()
            self.p.wait(8)
        except Exception:
            self.p.kill()


def _pulse_passo(t, pct=0):
    pulse_JOB.update(passo=t, pct=pct)
    if PARAR.is_set():
        raise Parado()


def _veredito(c, p, resposta):
    """True right, False wrong (it has a wrong word: a denial also repeats the right one), None no way to tell."""
    r = resposta.lower()
    if any(w in r for w in (c.get('errou') or {}).get(p) or []):
        return False
    return True if any(w in r for w in c['acerto'].get(p) or []) else None


def _avalia(c, p):
    """(verdict, text)."""
    t = _resposta(p, CURTA)
    if not c['acerto'].get(p):
        return None, t
    v = _veredito(c, p, t)
    if v is None:
        t = _resposta(p, LONGA)
        v = _veredito(c, p, t)
    return v, t


def _resposta(p, n=90):
    return (pulse_SRV._pedir(p, n)['choices'][0]['message'].get('content') or '').strip()


# ---------------------------------------------------------------- walk: read only

def _percorrer(L):
    c = CASO
    os.makedirs(CASOS, exist_ok=True)
    _pulse_passo('asking the model')
    c['dele'] = _resposta(c['pergunta'], 60)
    if not c['dele']:
        pv.fim('The model returned an empty answer.')
    _pulse_passo('walking the right answer')
    c['palavras'] = L.pede('caminho', nome='certa', pergunta=c['pergunta'], texto=c['certa'], teto=72, avisa=1, desenha=1)['palavras']
    _pulse_passo('walking its own answer')
    L.pede('caminho', nome='dele', pergunta=c['pergunta'], texto=c['dele'], separa_de='certa', avisa=1, desenha=1)
    _pulse_passo('comparing the two paths')
    c.update(L.pede('direcao', desvio='dele', certa='certa', arquivo=_pulse_arq(c['id'], '.npy')))
    ps = [w for w in c['palavras'] if w['i'] >= c['separa']]
    perto = [w for w in ps if w['i'] < c['separa'] + 8]
    # the first one where it gets lost: the later ones are already a choice of words inside the path
    c['ponto'] = next((w for w in perto if w['chance'] < MUITO_FRACA), min(perto, key=lambda w: w['ln']))['i']
    c['centro'] = int(np.argmax(c['distancia']))
    _pulse_mapa(L)
    _pulse_guarda()


def _pulse_mapa(L, agora=''):
    """The paths in 2 axes, for the screen to draw live. Only math on what was already read; if it fails, the screen has no lines and the pulse goes on."""
    a = _pulse_arq(CASO['id'], '.mapa')
    try:
        m = L.pede('mapa', arquivo=a + '.npz', **({'agora': agora} if agora else {}))
        if agora:
            m = {'linhas': [x for x in json.load(open(a, encoding='utf-8'))['linhas'] if x['de'] != 'agora'] + m['linhas']}
        json.dump(m, open(a + '.tmp', 'w', encoding='utf-8'))
        os.replace(a + '.tmp', a)
        CASO['mapa'] = 2 if agora else 1
    except (RuntimeError, OSError, ValueError, KeyError):
        CASO.setdefault('mapa', 0)


# ---------------------------------------------------------------- write and give back

def _pecas(c):
    s = pulse_SRV.SES['s']
    return [n for f in pulse_FAMILIAS for n in [f'blk.{c}.{f}.weight'] if n in s.ende and n not in pulse_FORA and s.tensores[n]['tipo'] in pv.EDITAVEIS and len(s.tensores[n]['dims']) == 2]


def _pulse_poe(c, vetor=None, forca=0):
    """Always from the disk, with the starting edit underneath. forca > 0 = ablation (1 erases the direction, 2 inverts it: reflection), < 0 = amplification, 0 leaves only the start (or the original)."""
    ds = BASE.get(c, []) + ([(vetor, forca)] if forca else [])
    r, f = ds[0] if len(ds) == 1 else (np.array([d for d, _ in ds]), np.array([x for _, x in ds]))
    with pulse_SRV.TRAVA:
        s = pulse_SRV.sessao()
        for n in _pecas(c):
            if not ds:
                if n in s.est['editados']:
                    pv.posse_restaurar(s, n)
                continue
            pv.tomar(s, pulse_ABA, n)
            pv.aplicar_direcao(s, r, f, [n[:-7]], quieto=True)


def _pulse_liga(L):
    """Checks that everything is original and writes to disk what will be touched (for the way back after a crash)."""
    measurements._exige_original()
    with pulse_SRV.TRAVA:
        s = pulse_SRV.sessao()
        nomes = [n for k in range(L.camadas) for n in _pecas(k)]
        for n in nomes:
            pv.exigir(s, pulse_ABA, n)
    measurements._grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
    return nomes


def _devolve(nomes):
    with pulse_SRV.TRAVA:
        s = pulse_SRV.sessao()
        for n in nomes:
            if n in s.est['editados']:
                pv.posse_restaurar(s, n)
        resto = [n for n in nomes if n in s.est['editados']]
    if resto:
        raise RuntimeError(f'{len(resto)} tensors did not go back to the original')
    if os.path.exists(measurements._arq('andamento.json')):
        os.remove(measurements._arq('andamento.json'))


# ---------------------------------------------------------------- the pulse

def _pulso(L):
    c, dose = CASO, CASO['dose']
    V = np.load(_pulse_arq(c['id'], '.npy'))
    L.pede('caminho', nome='certa', pergunta=c['pergunta'], texto=c['certa'], teto=72, quais=[])
    with pulse_SRV.TRAVA:
        pulse_SRV.sessao()
        tem = [k for k in range(L.camadas) if _pecas(k)]
    semente = zlib.crc32(json.dumps([c['pergunta'], c['certa'], c.get('base') or '']).encode())      # same input, same pulse (seeded by the clock, one layer at the limit changed the whole result: 24/12)

    def sorteio(*x):
        v = np.random.default_rng([semente, *x]).standard_normal(V.shape).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    acaso, outros = sorteio(0), [sorteio(1, 0), sorteio(2, 0)]
    c.update(camadas=[], ajuste=[], voltas=[], conferir_res=[], fim=None)
    todas = [c['pergunta']] + c['conferir']
    antes, tinha, avalia = {}, {}, bool(c['acerto'].get(c['pergunta']))
    for k, p in enumerate(todas):
        _pulse_passo('asking before touching anything', round(100 * k / len(todas)))
        tinha[p], antes[p] = _avalia(c, p)
        if tinha[c['pergunta']]:
            t = ' '.join(antes[p].split())
            i, w = min((t.lower().find(w), w) for w in c['acerto'][p] if w in t.lower())
            pv.fim(f'Before any edit the answer already has “{w}”: “…{t[max(0, i - 80):i + 80]}…”. Either it is already right, or that word does not tell right from wrong.')
    chance = {w['i']: w['chance'] for w in c['palavras']}
    ligadas, alvos, foi = {}, [], {}                  # foi: everything the pulse kept at some moment, with the gain
    c['partes'], c['duvidas'] = [], []

    def placar():
        return sum(L.pede('placar', nome='certa', palavras=alvos)['ln'])

    def testa(k, volta, nota):
        """One layer: ablation, amplification and the random control, with what was already kept in place. Returns the new score."""
        g = {}
        for nome, vet, f in (('afrouxar', V[k], dose), ('tensionar', V[k], -dose), ('acaso', acaso[k], dose)):
            _pulse_poe(k, vet, f)
            g[nome] = placar() - nota
        melhor = max(('afrouxar', 'tensionar'), key=g.get)
        passa = lambda a: g[melhor] > max(a, 0) + pulse_MARGEM
        fica, votos = passa(g['acaso']), None
        if abs(g[melhor] - max(g['acaso'], 0) - pulse_MARGEM) < pulse_MARGEM / 2:          # near the cut the draw was deciding: two more, and the majority counts
            votos = [fica]
            for o in outros:
                _pulse_poe(k, o[k], dose)
                votos.append(passa(placar() - nota))
            fica = sum(votos) > 1
        _pulse_poe(k, V[k], (dose if melhor == 'afrouxar' else -dose) if fica else 0)
        c['camadas'].append({'volta': volta, 'camada': k, 'fica': fica, 'modo': melhor, **{x: round(v, 3) for x, v in g.items()}, **({'votos': sum(votos)} if votos else {})})
        if fica:
            ligadas[k] = melhor
            foi[k] = (melhor, g[melhor])
            return nota + g[melhor]
        return nota

    def varre(nota):
        """Touches bands of neighbouring layers, from the start to the end of the model, and returns the layers worth starting from, best first."""
        c['varredura'] = []
        for n in range(0, len(tem), FAIXA):
            f, g = tem[n:n + FAIXA], {}
            _pulse_passo(f'scanning layers: {f[0]} to {f[-1]}', round(100 * n / len(tem)))
            for nome, x in (('afrouxar', dose), ('tensionar', -dose)):
                for k in f:
                    _pulse_poe(k, V[k], x)
                g[nome] = round(placar() - nota, 3)
            for k in f:
                _pulse_poe(k)
            c['varredura'].append({'camadas': f, **g})
        ganho = lambda x: max(x['afrouxar'], x['tensionar'])
        fs = sorted(c['varredura'], key=ganho, reverse=True)
        return [max(x['camadas'], key=lambda k: c['distancia'][k]) for x in fs if x is fs[0] or ganho(x) >= max(pulse_MARGEM, ganho(fs[0]) / 2)]

    def onda(ponto, volta, onde):
        """From each starting point to both sides at the same time; each side stops by itself after FALHAS layers with no gain or where it already went."""
        for i in (ponto - 1, ponto, ponto + 1):
            if i not in alvos and chance.get(i, 1) < .5:
                alvos.append(i)
        if ponto not in alvos:
            alvos.append(ponto)
        nota = inicio = placar()
        if volta == 0:
            c['inicios'] = varre(nota)
            c['centro'] = c['inicios'][0]
        vistas = set()
        for centro in c['inicios']:
            nota = anda(centro, volta, onde, nota, vistas)
        c['voltas'].append({'volta': volta, 'palavra': ponto, 'antes': round(inicio, 3), 'depois': round(nota, 3)})
        return nota

    def anda(centro, volta, onde, nota, vistas):
        lados = {-1: [k for k in reversed(tem) if k < centro], 1: [k for k in tem if k > centro]}
        falhas, vez = {-1: 0, 1: 0}, 1
        fila = [(0, centro)]
        while True:
            if fila:
                lado, k = fila.pop()
            else:
                vivos = [x for x in (vez, -vez) if lados[x] and falhas[x] < FALHAS]
                if not vivos:
                    break
                lado, vez = vivos[0], -vivos[0]
                k = lados[lado].pop(0)
            if k in vistas:
                if lado:
                    lados[lado] = []
                    continue
                break
            vistas.add(k)
            if k in ligadas:
                continue
            _pulse_passo(f'{onde}: layer {k}', round(100 * (1 - len(lados[-1] + lados[1]) / len(tem))))
            n = len(ligadas)
            nota = testa(k, volta, nota)
            if lado:
                falhas[lado] = 0 if len(ligadas) > n else falhas[lado] + 1
        return nota

    def rele(quais):
        r = L.pede('caminho', nome='agora', pergunta=c['pergunta'], texto=c['certa'], teto=72, quais=quais, avisa=1)['palavras']
        return {w['i']: w['chance'] for w in r}

    def menor():
        """The smallest part of what the pulse kept that is firmly right, loses fewer checks and wins more. False if none is approved."""
        # first the ones the start already got right: a loss shows up early
        viz, cand, postas = sorted((p for p in todas[1:] if c['acerto'].get(p)), key=lambda p: not tinha[p]), sorted(foi, key=lambda k: -foi[k][1]), dict(ligadas)
        certas = sum(tinha[p] is True for p in viz)
        ordem, fica = sorted(foi), None                       # fica: (lost, won, layers)
        partes = [(k,) for k in cand[:10]] + list(itertools.combinations(cand[:6], 2))
        for n in range(3, min(9, len(ordem))):                # bands of neighbours: the two that won most in each size
            fx = [ordem[i:i + n] for i in range(len(ordem) - n + 1) if ordem[i + n - 1] - ordem[i] <= n]      # one gap allowed
            partes += [tuple(f) for f in sorted(fx, key=lambda f: -sum(foi[k][1] for k in f))[:2]]
        partes = list({tuple(sorted(x)): None for x in partes + [tuple(ligadas)]})

        def poe(k, z=1):
            _pulse_poe(k, V[k], z * (dose if foi[k][0] == 'afrouxar' else -dose))

        def troca(conj):
            for k in set(postas) - set(conj):
                _pulse_poe(k, V[k], 0)
                del postas[k]
            for k in set(conj) - set(postas):
                postas[k] = foi[k][0]
                poe(k)

        def prova(conj, limite):
            """(lost, won) if it passes everything and is not worse than the limit; otherwise None."""
            troca(conj)
            x = {'camadas': sorted(conj), 'resolve': None, 'firme': None, 'perdeu': None, 'ganhou': None}
            c['partes'].append(x)

            def acerta(z):
                v, t = _avalia(c, c['pergunta'])
                if v is not True:                                                # where it fell, and whether it was wrong or only a word was missing
                    x['caiu'] = {'dose': round(z * dose, 4), 'como': 'errou' if v is False else '?'}
                    if v is None and all(d['texto'] != t for d in c['duvidas']):
                        c['duvidas'].append({'camadas': sorted(conj), 'dose': round(z * dose, 4), 'acertou_na_dose': z != 1, 'texto': t})
                return v is True

            x['resolve'] = acerta(1)
            if not x['resolve']:
                return None
            try:
                for z in [1 + a * b for a in pulse_FOLGA for b in (-1, 1)]:            # a small part can be right by a thread: measured on 24/12
                    _pulse_passo(pulse_JOB['passo'], pulse_JOB['pct'])
                    for k in conj:
                        poe(k, z)
                    x['firme'] = acerta(z)
                    if not x['firme']:
                        return None
            finally:
                for k in conj:
                    poe(k)
            perdeu = ganhou = 0
            for i, p in enumerate(viz):
                _pulse_passo(pulse_JOB['passo'], pulse_JOB['pct'])
                ok = _avalia(c, p)[0] is True
                perdeu += tinha[p] is True and not ok
                ganhou += ok and tinha[p] is not True
                falta = sum(tinha[p] is not True for p in viz[i + 1:])
                if limite and (perdeu, -ganhou - falta) > (limite[0], -limite[1]):          # already worse
                    return None
            x.update(perdeu=perdeu, ganhou=ganhou)
            return perdeu, ganhou

        try:
            for n, conj in enumerate(partes):
                _pulse_passo(f'looking for the smallest part: {n + 1} of {len(partes)}', round(100 * n / len(partes)))
                r = prova(conj, fica)
                if r and (not fica or (r[0], -r[1]) < (fica[0], -fica[1])):
                    fica = (*r, conj)
                if fica and fica[:2] == (0, len(viz) - certas):
                    break
            if fica and len(fica[2]) > 2:                                        # the search only tries bands: see if one in the middle is not needed
                for k in sorted(fica[2], key=lambda k: foi[k][1]):
                    _pulse_passo(f'checking if any can go: layer {k}')
                    resto = tuple(x for x in fica[2] if x != k)
                    r = prova(resto, fica) if resto else None
                    if r:
                        fica = (*r, resto)
        except Parado:                                                           # stopping halfway counts: the best so far stays
            c['parou_na_busca'] = True
            PARAR.clear()
        if not fica:
            return False
        troca(fica[2])
        ligadas.clear()
        ligadas.update({k: foi[k][0] for k in fica[2]})
        c['contra'] = {'perdeu': fica[0], 'tinha': certas, 'ganhou': fica[1], 'faltava': len(viz) - certas}
        return True

    parou = achou = False
    try:
        nota = onda(c['ponto'], 0, 'pulse at the work point')
        for volta, sentido in ((1, 'forward'), (2, 'back')):
            _pulse_passo(f'moving {sentido} through the words')
            fracas = [i for i, p in chance.items() if p < FRACA and i not in alvos and i >= c['separa'] and (i > c['ponto']) == (volta == 1)]
            agora = rele(fracas) if fracas else {}
            ruins = [i for i, p in agora.items() if p < MUITO_FRACA]
            if ruins:
                nota = onda(min(ruins, key=lambda i: abs(i - c['ponto'])), volta, f'pulse through the words, {sentido}')
        achou = bool(ligadas) and avalia and menor()
        for k in [] if avalia else sorted(ligadas, key=lambda k: abs(k - c['centro']), reverse=True):      # what stayed without being needed goes
            _pulse_passo(f'taking out what is not needed: layer {k}')
            _pulse_poe(k, V[k], 0)
            sem = placar()
            if sem >= nota - pulse_MARGEM:
                nota = sem
                del ligadas[k]
            else:
                _pulse_poe(k, V[k], dose if ligadas[k] == 'afrouxar' else -dose)
    except Parado:
        parou = True
        PARAR.clear()
    parou = parou or c.pop('parou_na_busca', False)
    if avalia and not achou and not parou:                # with the words given, only what was approved is kept
        ligadas.clear()
        c['reprovado'] = True
    for k in foi:                                         # stopping in the middle of the search leaves another part on: put back the one that counts
        _pulse_poe(k, V[k], 0 if k not in ligadas else dose if ligadas[k] == 'afrouxar' else -dose)
    c['ajuste'] = [{'camada': k, 'modo': ligadas[k], 'pecas': _pecas(k)} for k in sorted(ligadas)]
    res = {p: {'pergunta': p, 'antes': antes[p]} for p in todas}
    if ligadas:
        pulse_JOB.update(passo='reading the words again with the edit', pct=0)
        agora = rele([w['i'] for w in c['palavras'] if w['i'] >= c['separa']])
        if c.get('mapa'):
            _pulse_mapa(L, 'agora')
        for w in c['palavras']:
            w['depois'] = agora.get(w['i'], w['chance'])
        for nome, vet in (('depois', V), ('acaso', acaso)):
            if nome == 'acaso':
                for k in ligadas:
                    _pulse_poe(k, acaso[k], dose if ligadas[k] == 'afrouxar' else -dose)
                c['placar_acaso'] = round(placar(), 3)
            else:
                c['alvos'] = sorted(alvos)
                c['placar'] = [round(sum(w['ln'] for w in c['palavras'] if w['i'] in alvos), 3), round(placar(), 3)]   # the same words in both
            for n, p in enumerate(todas):
                pulse_JOB.update(passo='asking with the edit' if nome == 'depois' else 'asking with the random control', pct=round(100 * n / len(todas)))
                v, res[p][nome] = _avalia(c, p)
                res[p].setdefault('ok', {})[nome] = v
        if avalia:                       # if the start is on the edge, any perturbation flips the answer: 4 of 20 in one case (measured on 24/12)
            n = acima = 0
            for x in range(SORTEIOS):
                pulse_JOB.update(passo=f'random perturbation {x + 1} of {SORTEIOS}', pct=round(100 * x / SORTEIOS))
                outro = sorteio(3, x)
                for k in ligadas:
                    _pulse_poe(k, outro[k], dose if ligadas[k] == 'afrouxar' else -dose)
                acima += c['placar'][1] > placar()
                n += _avalia(c, c['pergunta'])[0] is True
            c['acaso_acertos'], c['acaso_acima'] = [n, SORTEIOS], acima
    for p in todas:
        if c['acerto'].get(p):                                # None becomes '?': not even the long reading could tell
            res[p]['ok'] = {k: '?' if v is None else v for k, v in {'antes': tinha[p], **res[p].get('ok', {})}.items()}
        else:
            res[p].pop('ok', None)
    c['conferir_res'] = list(res.values())
    c['fim'] = {'parou': parou, 'quando': time.strftime('%d/%m %H:%M')}


def _pulse_roda(pulsar):
    BASE.clear()
    BASE.update(_direcoes(CASO.get('base')))
    L, nomes, fez = Leitor(), [], False
    try:
        if pulsar or BASE:
            nomes = _pulse_liga(L)
            for k in BASE:
                _pulse_passo('turning on the starting edit')
                _pulse_poe(k)
        if not CASO.get('palavras'):
            _percorrer(L)
        if pulsar:
            _pulso(L)
            fez = True
    except Parado:
        pass
    finally:
        try:
            if nomes:
                pulse_JOB.update(passo='giving the weights back')
                _devolve(nomes)
        finally:
            L.fecha()
    if fez:
        _pulse_guarda()
        pulse_SRV._diario(evento='pulse', caso=CASO['id'], pergunta=CASO['pergunta'], base=CASO.get('base'), ajuste=[[a['camada'], a['modo']] for a in CASO['ajuste']],
                    placar=CASO.get('placar'), acaso=CASO.get('placar_acaso'))


# ---------------------------------------------------------------- measure chosen combinations

MED = {'id': None, 'res': []}


def _pulse_medir(c, cfgs, perguntas=(), tamanho=60):
    """Each item: {"doses": {layer: strength}, "de": the case the direction comes from, "acaso": seed}. Measures the same stretch the pulse measured.
    With questions, also keeps the model's answer to each one."""
    MED.update(id=c['id'], alvos=c['alvos'], res=[])
    BASE.clear()
    BASE.update(_direcoes(c.get('base')))
    L, nomes, V = Leitor(), [], {}
    try:
        nomes = _pulse_liga(L)
        for k in BASE:
            _pulse_poe(k)
        L.pede('caminho', nome='certa', pergunta=c['pergunta'], texto=c['certa'], teto=72, quais=[])
        for n, x in enumerate(cfgs):
            _pulse_passo(f'measuring combination {n + 1} of {len(cfgs)}', round(100 * n / len(cfgs)))
            de = f"acaso{x['acaso']}" if x.get('acaso') is not None else x.get('de') or c['id']
            if de not in V:
                v = np.random.default_rng(int(x['acaso'])).standard_normal(np.load(_pulse_arq(c['id'], '.npy')).shape).astype(np.float32) if x.get('acaso') is not None else np.load(_pulse_arq(_id({'id': de}), '.npy'))
                V[de] = v / np.linalg.norm(v, axis=1, keepdims=True)
            ds = {int(k): float(f) for k, f in x['doses'].items() if float(f)}
            for k, f in ds.items():
                _pulse_poe(k, V[de][k], f)
            m = L.pede('placar', nome='certa', palavras=c['alvos'])
            ln = m['ln']
            MED['res'].append({'de': de, 'doses': ds, 'ln': ln, 'prefere': m['prefere'], 'soma': round(sum(ln), 4), 'respostas': [_resposta(p, tamanho) for p in perguntas]})
            if x.get('caminho') and (perguntas or x.get('texto')):    # keeps the state of the layers at each word (for drawing): from the answer to the 1st question, or from the given text
                MED['res'][-1]['lido'] = L.pede('caminho', nome='visto', pergunta=perguntas[0] if perguntas else c['pergunta'], texto=str(x.get('texto') or MED['res'][-1]['respostas'][0]),
                                                teto=max(1, min(80, int(x['caminho']))), quais=x.get('quais'), cheio=bool(x.get('cheio')), guarda=_pulse_arq(c['id'], f'-caminho{n}.npz'))['palavras']
            for k in ds:
                _pulse_poe(k)
    except Parado:
        pass
    finally:
        try:
            if nomes:
                pulse_JOB.update(passo='giving the weights back')
                _devolve(nomes)
        finally:
            L.fecha()

KL_TEXTOS = os.path.join(pulse_PASTA, 'kl_textos.json')      # 300 cut points in 20 English Wikipedia articles (fixed draw from 25/12)

KL_GUARDA = os.path.join(pulse_PASTA, 'kl_guarda.json')      # the original and the random controls already measured: they do not depend on the case

KL_SEMENTES = range(100, 100 + SORTEIOS)                     # the same as in the 25/12 measurement


def _kl(p, q):
    """KL of the next word over the words present in both lists, plus one slot for the rest: it is a lower bound."""
    s = [t for t in p if t in q]
    a, b = [math.exp(p[t]) for t in s], [math.exp(q[t]) for t in s]
    ra, rb = max(1 - sum(a), 1e-9), max(1 - sum(b), 1e-9)
    return sum(x * math.log(x / y) for x, y in zip(a, b)) + ra * math.log(ra / rb)


def _kl_resumo(orig, r):
    """[mean KL, share of the points where the most likely word changed]."""
    return [round(sum(_kl(a, b) for a, b in zip(orig, r)) / len(orig), 5), round(sum(max(a, key=a.get) != max(b, key=b.get) for a, b in zip(orig, r)) / len(orig), 4)]


def _kl_proxima(modelo, texto):
    """The 20 most likely words after the text, each with the ln of its probability."""
    c = {'model': modelo, 'prompt': texto, 'max_tokens': 1, 'temperature': 0, 'logprobs': 20, 'cache_prompt': False}
    r = urllib.request.urlopen(urllib.request.Request(pulse_SRV._api() + '/v1/completions', json.dumps(c).encode(), pv.cabecalhos()), timeout=120)
    return json.load(r)['choices'][0]['logprobs']['top_logprobs'][0]


def _kl_guarda(g=None):
    if g is None:
        try:
            return json.load(open(KL_GUARDA, encoding='utf-8'))
        except (OSError, ValueError):
            return {}
    json.dump(g, open(KL_GUARDA + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(KL_GUARDA + '.tmp', KL_GUARDA)


def _pulse_kl():
    """Turns on the adjustment of the open case, measures the next word on the common-text excerpts and compares with the original; then does the same with
    random directions in the same layers and strengths. The original and each random control are measured once and saved. Gives the weights back."""
    c = CASO
    bruto = open(KL_TEXTOS, 'rb').read()
    textos = [t['texto'] for t in json.loads(bruto)]
    with pulse_SRV.TRAVA:
        s = pulse_SRV.sessao()
    modelo = json.load(urllib.request.urlopen(pulse_SRV._api() + '/v1/models', timeout=10))['data'][0]['id']
    V = np.load(_pulse_arq(c['id'], '.npy'))
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    doses = {a['camada']: c['dose'] if a['modo'] == 'afrouxar' else -c['dose'] for a in c['ajuste']}
    pecas = [n for k in doses for n in _pecas(k)] if max(doses) < len(V) else []
    if not pecas or any(not _pecas(k) for k in doses) or any(s.tensores[n]['dims'][1] != V.shape[1] for n in pecas):
        pv.fim('The adjustment of this case was made on another model: it does not fit the one loaded.')
    chave = f'{hashlib.sha1(bruto).hexdigest()[:12]}|{modelo}|{s.modelo}'
    g = _kl_guarda()
    if g.get('chave') != chave:
        g = {'chave': chave, 'acaso': {}}
    grupo = g['acaso'].setdefault((c.get('base') or '') + '|' + ' '.join(f'{k}:{doses[k]:g}' for k in sorted(doses)), {})
    feitos, de = [0], len(textos) * (('original' not in g) + 1 + sum(str(x) not in grupo for x in KL_SEMENTES))

    def mede():
        r = []
        for t in textos:
            if PARAR.is_set():
                raise Parado()
            r.append(_kl_proxima(modelo, t))
            feitos[0] += 1
            pulse_JOB['pct'] = round(100 * feitos[0] / de)
        return r

    def com(vetores):
        for k, f in doses.items():
            _pulse_poe(k, vetores[k], f)
        with pulse_SRV.TRAVA:
            ed = pulse_SRV.sessao().est['editados']
            if any(n not in ed for n in pecas):
                raise RuntimeError('the adjustment did not reach every tensor; nothing was measured')
        r = _kl_resumo(g['original'], mede())
        for k in doses:
            _pulse_poe(k)
        return r

    BASE.clear()
    BASE.update(_direcoes(c.get('base')))
    K, nomes = {'pontos': len(textos), 'de': len(KL_SEMENTES), 'acaso': [], 'quando': time.strftime('%d/%m %H:%M')}, []
    try:
        nomes = _pulse_liga(namedtuple('L', 'camadas')(len(V)))
        if 'original' not in g:
            _pulse_passo('KL: measuring the original model')
            g['original'] = mede()
            _kl_guarda(g)
        for k in BASE:
            _pulse_poe(k)
        _pulse_passo('KL: measuring with the adjustment', pulse_JOB['pct'])
        K['ajuste'] = com(V)
        c['kl'] = K
        _pulse_guarda()
        for n, x in enumerate(KL_SEMENTES):
            if str(x) not in grupo:
                _pulse_passo(f'KL: random control {n + 1} of {len(KL_SEMENTES)}', pulse_JOB['pct'])
                A = np.random.default_rng(x).standard_normal(V.shape).astype(np.float32)
                grupo[str(x)] = com(A / np.linalg.norm(A, axis=1, keepdims=True))
                _kl_guarda(g)
            K['acaso'].append(grupo[str(x)])
            _pulse_guarda()
    except Parado:
        pass
    finally:
        if nomes:
            pulse_JOB.update(passo='giving the weights back')
            _devolve(nomes)
    if K.get('ajuste'):
        pulse_SRV._diario(evento='pulso_kl', caso=c['id'], kl=K)


# ---------------------------------------------------------------- routes

def _copia():
    for _ in range(20):
        try:
            return copy.deepcopy(CASO)
        except RuntimeError:                                  # the job changed the case in the middle of the copy
            time.sleep(.01)
    return {}


def _pulse_nome(c):
    """Name of the saved edit: the start of the question and the number of the case. Saving the same case again writes the same file."""
    return f"pulse-{re.sub(r'[^A-Za-z0-9]+', '-', unicodedata.normalize('NFKD', c['pergunta']).encode('ascii', 'ignore').decode()).strip('-')[:30].strip('-') or 'case'}-{c['id']}"


def pulse_r_salvar(_, q):
    """The adjustment of the case becomes an edit of the Weight editor. It comes from the model file and the stored direction: the loaded weights are not touched.
    forca = save with another strength, in place of the one the case kept; the name says which, and the case does not change."""
    i, srv, forca = _id(q), pulse_SRV, None
    if q.get('forca') not in (None, ''):
        try:
            forca = float(q['forca'])
        except (TypeError, ValueError):
            forca = 0
        if not .25 <= forca <= 8:
            pv.fim('The strength to save goes from 0.25 to 8.')
    try:
        c = json.load(open(_pulse_arq(i, '.json'), encoding='utf-8'))
    except (OSError, ValueError):
        pv.fim('unknown case')
    if not c.get('ajuste'):
        pv.fim('This case kept no adjustment to save.')
    with srv.TRAVA:
        s = srv.sessao()
    ps = srv.model_tabs._mt_camadas_do_pulso(s, i, forca)
    if not ps:
        pv.fim('The adjustment of this case was made on another model: it does not fit the loaded one.')
    os.makedirs(srv.EDICOES, exist_ok=True)
    arq = srv._arq_edicao(_pulse_nome(c) + (f'-strength-{forca:g}'.replace('.', '-') if forca else ''))
    tmp = f'{arq}.{threading.get_ident()}.tmp'
    man = {'modelo': os.path.basename(s.modelo), 'criado': time.strftime('%d/%m/%Y %H:%M'), 'tensores': []}
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
            for k, (n, ds) in enumerate(ps.items()):
                t = s.tensores[n]
                disco = pv.amostra_disco(t, 0, t['bytes'])
                novo = srv.model_tabs._mt_direcao(t, disco, ds)
                z.writestr(f't{k}', zlib.compress(np.bitwise_xor(np.frombuffer(novo, 'u1'), np.frombuffer(disco, 'u1')).tobytes(), 1))
                man['tensores'].append({'nome': n, 'bytes': t['bytes'], 'tipo': t['tipo'], 'arquivo': f't{k}', 'notas': [time.strftime('%d/%m %H:%M:%S ') + 'pulse: case ' + i + (f', strength {forca:g}' if forca else '')]})
            z.writestr('manifesto.json', json.dumps(man))
        os.replace(tmp, arq)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    r = {'nome': os.path.basename(arq)[:-4], 'tensores': len(ps), 'mb': round(os.path.getsize(arq) / 2**20, 1)}
    srv._diario(evento='pulse: saved an edit', caso=i, **r)
    return r


def _pulse_salva(c):
    """Name of the edit already saved from this case, or ''."""
    if not c.get('ajuste') or not c.get('fim'):
        return ''
    a = pulse_SRV._arq_edicao(_pulse_nome(c))
    return os.path.basename(a)[:-4] if os.path.exists(a) else ''


def pulse_r_estado(_, q):
    c = _copia()
    return {'job': {k: pulse_JOB[k] for k in ('rodando', 'passo', 'pct', 'erro', 'fim')}, 'caso': c, 'salva': _pulse_salva(c), 'rascunho': RASCUNHO.get('n', 0) if pulse_JOB['rodando'] and RASCUNHO.get('id') == CASO.get('id') else 0, 'casos': _lista(), 'ocupado': '' if pulse_JOB['rodando'] else pv.ocupado()}


def pulse_r_iniciar(_, q):
    perg, certa = str(q.get('pergunta') or '').strip(), str(q.get('certa') or '').strip()
    if not perg or not certa:
        pv.fim('Write the question and the right answer.')
    if len(perg) > 1500 or len(certa) > 1500:
        pv.fim('Text too long: up to 1,500 characters in each field.')
    try:
        dose = float(q.get('dose') or 2)
    except ValueError:
        pv.fim('The strength is a number.')
    if not .25 <= dose <= 3:
        pv.fim('The strength goes from 0.25 to 3.')
    conf, acerto, errou = [], {}, {}
    palavras = lambda t: [w for w in (x.strip().lower() for x in t.split(',')) if w][:12]
    if palavras(str(q.get('acerto') or '')):
        acerto[perg] = palavras(str(q['acerto']))
        errou[perg] = palavras(str(q.get('errou') or ''))
    for x in str(q.get('conferir') or '').split('\n'):          # "question | right words | wrong words"
        x, _, w = x.partition('|')
        w, _, e = w.partition('|')
        x = x.strip()
        if x and x != perg and x not in conf:
            conf.append(x)
            if palavras(w):
                acerto[x], errou[x] = palavras(w), palavras(e)
    if len(conf) > 14:
        pv.fim('At most 14 questions to check.')
    base = _id({'id': q['base']}) if q.get('base') else ''
    if base and not _direcoes(base):
        pv.fim('The case chosen in "Start from" kept no edit.')

    def antes():
        PARAR.clear()
        if CASO.get('pergunta') != perg or CASO.get('certa') != certa or (CASO.get('base') or '') != base or not CASO.get('palavras'):
            CASO.clear()
            CASO.update(id=time.strftime('%Y%m%d-%H%M%S'), quando=time.strftime('%d/%m %H:%M'), pergunta=perg, certa=certa, base=base)
        elif q.get('pulso') and CASO.get('fim'):                  # another pulse on the same path: new result, new file
            velho = CASO['id']
            CASO.update(id=time.strftime('%Y%m%d-%H%M%S'), quando=time.strftime('%d/%m %H:%M'))
            os.link(_pulse_arq(velho, '.npy'), _pulse_arq(CASO['id'], '.npy'))
            if CASO.get('mapa'):
                os.link(_pulse_arq(velho, '.mapa.npz'), _pulse_arq(CASO['id'], '.mapa.npz'))
                m = json.load(open(_pulse_arq(velho, '.mapa'), encoding='utf-8'))
                json.dump({'linhas': [x for x in m['linhas'] if x['de'] != 'agora']}, open(_pulse_arq(CASO['id'], '.mapa'), 'w', encoding='utf-8'))
                CASO['mapa'] = 1
        CASO.update(conferir=conf, dose=dose, acerto=acerto, errou=errou)
        if q.get('pulso'):                                        # the result of the previous pulse does not stay on the screen of this one
            for k in ('camadas', 'ajuste', 'voltas', 'conferir_res', 'fim', 'placar', 'placar_acaso', 'alvos', 'partes', 'segura', 'acaso_acertos', 'varredura', 'inicios', 'contra', 'reprovado', 'acaso_acima', 'duvidas', 'kl'):
                CASO.pop(k, None)
            for w in CASO.get('palavras') or []:
                w.pop('depois', None)
        if q.get('ponto') is not None and any(w['i'] == int(q['ponto']) for w in CASO.get('palavras') or []):
            CASO['ponto'] = int(q['ponto'])
    return pv.iniciar(pulse_JOB, lambda: _pulse_roda(bool(q.get('pulso'))), pulse_ABA, 'pulso' if q.get('pulso') else 'walking the right answer', antes)


def pulse_r_medir(_, q):
    c = json.load(open(_pulse_arq(_id(q), '.json'), encoding='utf-8'))
    cfgs = q.get('combinacoes') or []
    if not c.get('alvos') or not 0 < len(cfgs) <= 80 or any(not 0 <= int(k) < 200 or abs(float(f)) > 4 for x in cfgs for k, f in x['doses'].items()):
        pv.fim('Case with no pulse, or combinations out of range (1 to 80, strength up to 4).')
    pergs = [str(x)[:1500] for x in q.get('perguntas') or []][:14]
    return pv.iniciar(pulse_JOB, lambda: _pulse_medir(c, cfgs, pergs, max(8, min(600, int(q.get('tamanho') or 60)))), pulse_ABA, 'measuring combinations', PARAR.clear)


def pulse_r_kl(_, q):
    if _id(q) != CASO.get('id') or not CASO.get('ajuste'):
        pv.fim('KL measures the adjustment of the open case, and this case has none saved.')
    if not os.path.exists(KL_TEXTOS):
        pv.fim('The common-text excerpts are missing (pulse/kl_textos.json).')
    return pv.iniciar(pulse_JOB, _pulse_kl, pulse_ABA, 'measuring KL on common text', PARAR.clear)


def _pulse_canais(i, n):
    """(words, state: words x layers x streams x width) of combination n of the last measurement that kept every stream."""
    try:
        with np.load(_pulse_arq(i, f'-caminho{int(n)}.npz')) as z:
            if 'cheio' not in z.files:
                pv.fim('This reading kept only the mean of the streams: ask for the combination with "cheio": true.')
            H, D = z['cheio'], z['H'].shape[-1]
            return [str(p) for p in z['pecas']], H.reshape(H.shape[0], H.shape[1], -1, D)
    except (OSError, ValueError, KeyError):
        pv.fim('No reading is stored for this combination: measure it with "caminho" and "cheio".')


def _pulse_rasgadas(H):
    """[word, layer] read in the middle of a write. The layer adds two outputs, each with one weight per stream: the sum has rank 2, and what goes past that is state from another moment.
    A layer that goes past in every word (3 or more) is not a bad reading: it adds one more thing, like layer 1 of Qwen 4, and stays off the list.
    None when the math does not hold for this model (fewer than 3 streams, or another way of adding)."""
    if H.shape[2] < 3 or not np.isfinite(H).all():
        return None
    v = np.linalg.svd(np.diff(H.astype(np.float64), axis=1), compute_uv=False)
    r = v[..., 2] / np.maximum(v[..., 0], 1e-30)
    ruim = r >= 1e-6
    if len(r) >= 3:
        ruim &= ~ruim.all(0)
    return [[int(p), int(c) + 1] for p, c in np.argwhere(ruim)] if np.median(r) < 1e-6 else None


def pulse_r_canais(_, q):
    """The state of each stream at the end of each layer, from the last measurement with "cheio". com = another combination of the same measurement: how much the state changed, in % of the size of the whole state (also in mudou_canal, to compare the streams)."""
    i, n = _id(q), int(q.get('n') or 0)
    pal, H = _pulse_canais(i, n)
    P, C, F, _ = H.shape
    if q.get('camada') not in (None, ''):                          # the numbers of one word in one stream
        p, c, f = int(q.get('palavra') or 0), int(q['camada']), int(q.get('canal') or 0)
        if not (0 <= p < P and 0 <= c < C and 0 <= f < F):
            pv.fim(f'Outside the reading: word 0 to {P - 1}, layer 0 to {C - 1}, stream 0 to {F - 1}.')
        return {'palavra': pal[p], 'camada': c, 'canal': f, 'valores': [round(float(x), 5) for x in H[p, c, f]]}
    casas = lambda x: np.round(x.astype(np.float64), 3).tolist()
    sai = {'palavras': pal, 'camadas': C, 'canais': F, 'tamanho': casas(np.linalg.norm(H, axis=3).mean(0)), 'rasgadas': _pulse_rasgadas(H)}
    if q.get('com') not in (None, ''):
        pal2, B = _pulse_canais(i, q['com'])
        if pal2 != pal or B.shape != H.shape:
            pv.fim('The two combinations read different words: give both the same "texto".')
        d, t, r = H - B, np.maximum(np.linalg.norm(B.reshape(P, C, -1), axis=2), 1e-12), _pulse_rasgadas(B)
        sai.update(com=int(q['com']), mudou=casas(100 * np.linalg.norm(d.reshape(P, C, -1), axis=2) / t), mudou_canal=casas((100 * np.linalg.norm(d, axis=3) / t[..., None]).mean(0)), rasgadas_com=r)
    return sai


def r_medidas(_, q):
    return dict(MED, rodando=pulse_JOB['rodando'])


def r_parar(_, q):
    if not pulse_JOB['rodando']:
        pv.fim('Nothing in progress.')
    PARAR.set()
    return {'ok': True}


def r_abrir(_, q):
    if pulse_JOB['rodando']:
        pv.fim('Wait for the job in progress to finish.')
    try:
        c = json.load(open(_pulse_arq(_id(q), '.json'), encoding='utf-8'))
    except (OSError, ValueError):
        pv.fim('unknown case')
    CASO.clear()
    CASO.update(c)
    return {'ok': True}


def pulse_r_mapa(_, q):
    try:
        if q.get('rascunho'):
            return {'linhas': RASCUNHO['linhas'] if RASCUNHO.get('id') == _id(q) else []}
        return json.load(open(_pulse_arq(_id(q), '.mapa'), encoding='utf-8'))
    except (OSError, ValueError):
        return {'linhas': []}


def pulse_rotas():
    return {'pulse_estado': pulse_r_estado, 'pulse_mapa': pulse_r_mapa, 'pulse_iniciar': pulse_r_iniciar, 'pulse_parar': r_parar, 'pulse_abrir': r_abrir, 'pulse_medir': pulse_r_medir, 'pulse_medidas': r_medidas, 'pulse_kl': pulse_r_kl,
            'pulse_salvar': pulse_r_salvar, 'pulse_canais': pulse_r_canais}


# ===== debugger (was debugger.py) =====
"""Debugger (25/12): stops the running model at a layer, shows the state going through it, lets you change it and goes on.

The engine itself does the stopping (Gufo with the patch in engine/gufo-debugger, GUFO_TAP_DIR): it writes `event` and `stop.bin` in the
control directory and waits for `command`. Here: the request, the breakpoints, the reading of the state and the commands. On the panel's own
model the port closes to other programs meanwhile, or their requests would stop too.

Every event of the engine (`events.log`) and every request from the screen goes to the log with its time. A proof is only marked by an event of
the engine or by a number read back, never by a click. With the screen open the engine's wait is renewed (`alive`). With the panel down the
engine releases itself, and when the panel comes back it picks up from there (debugger/state.json)."""

debugger_SRV = None
DEP = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'pergunta': '', 'texto': '', 'paradas': [], 'alteracoes': [],
       'base': '', 'base_pronta': False, 'provas': {}, 'registro': [], 'caiu': False}
DEP_X = {'motor': None, 'visto': 0, 'evento': None, 'estado': None, 'orig': None, 'chave': None, 'copia': None, 'pausar': False, 'con': None,
         'fechar': False, 'solo': False, 'quem': None, 'lido': 0, 'reg_n': 0, 'tela': 0, 'anda': {}}
DEP_T = threading.RLock()
DEP_CAB = '<8sIIQQQqIIIIiIIIIiIIfI'
DEP_ESPERA = 60                              # seconds the engine waits before it releases itself; with the screen open the panel renews it
DEP_TELA = 30                                # the screen asks at least every 20 s: silent for longer than this, it is closed
DEP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'debugger')
DEP_PALAVRAS = 200


def _dep_kv(arq):
    try:
        return dict(l.partition(' ')[::2] for l in open(arq, encoding='utf-8').read().splitlines())
    except OSError:
        return {}


def _dep_motor():
    """The running engine that can stop: {pid, porta, pasta, camadas, fluxos, dim}, or None. Prefers the panel's own model."""
    m = DEP_X['motor']
    if m and time.time() - DEP_X['visto'] < 3 and os.path.exists(m['pasta'] + '/status'):
        return m
    achados = []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            amb = open(f'/proc/{pid}/environ', 'rb').read().split(b'\0')
            p = next((v[13:].decode() for v in amb if v.startswith(b'GUFO_TAP_DIR=')), '')
            arg = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0') if p else []
        except OSError:
            continue
        if 'serve' not in arg:
            continue
        pasta = f'/proc/{pid}/root{p}'
        s = _dep_kv(pasta + '/status')
        if s.get('enabled') == '1' and 'stops' in s:
            porta = next((arg[i + 1] for i, a in enumerate(arg[:-1]) if a == '--port'), '0')
            achados.append({'pid': int(pid), 'porta': int(porta), 'pasta': pasta, 'camadas': int(s['layers']), 'fluxos': int(s['streams']), 'dim': int(s['hc_dim']),
                            'reduzido': any(v.startswith(b'GUFO_') and v.endswith(b'_REDUCED=1') for v in amb), 'mtp': '--speculative' in arg and arg[arg.index('--speculative') + 1] == 'mtp'})
    DEP_X['motor'] = min(achados, key=lambda x: x['porta'] != 8091, default=None)
    DEP_X['visto'] = time.time()
    return DEP_X['motor']


def _dep_grava(nome, dados):
    pasta = DEP_X['motor']['pasta']
    with open(f'{pasta}/{nome}.new', 'wb') as f:
        f.write(dados if isinstance(dados, bytes) else dados.encode())
    os.replace(f'{pasta}/{nome}.new', f'{pasta}/{nome}')


def _dep_controle(paradas):
    seq = int(_dep_kv(DEP_X['motor']['pasta'] + '/status').get('seq') or 0)
    DEP_X['seq'] = max(seq, DEP_X.get('seq', 0)) + 1
    _dep_grava('control', f'seq {DEP_X["seq"]}\nop off\n' + (f'stop {",".join(map(str, paradas))}\nwait {DEP_ESPERA}\n' if paradas else ''))


def _dep_anota(quem, tipo, t=None, **k):
    """One line of the log. quem = motor (an event of the engine, with its clock) or painel (what was asked from here)."""
    e = {'quem': quem, 'tipo': tipo, 't': t or time.time(), **k}
    with DEP_T:
        DEP['registro'].append(e)
        del DEP['registro'][:-400]
        DEP_X['reg_n'] += 1
        os.makedirs(DEP_DIR, exist_ok=True)
        with open(DEP_DIR + '/log.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    return e


def _dep_guarda():
    """What the panel needs to come back in the middle of a stop."""
    with DEP_T:
        g = {k: DEP[k] for k in ('rodando', 'pergunta', 'paradas', 'alteracoes', 'base', 'base_pronta', 'provas')}
        g.update(quem=DEP_X['quem'], id=DEP_X.get('base', 0), lido=DEP_X.get('de', 0), principal=DEP_X.get('principal', False), chave=DEP_X['chave'])
        os.makedirs(DEP_DIR, exist_ok=True)
        with open(DEP_DIR + '/state.json.new', 'w', encoding='utf-8') as f:
            json.dump(g, f, ensure_ascii=False)
        os.replace(DEP_DIR + '/state.json.new', DEP_DIR + '/state.json')


def _dep_prova(nome, t):
    with DEP_T:
        if nome not in DEP['provas']:
            DEP['provas'][nome] = t
            DEP_X['reg_n'] += 1
            _dep_guarda()


def _dep_desde(pid):
    """When the engine process started: in ticks since boot (never changes) and as a time."""
    with open(f'/proc/{pid}/stat') as f:
        n = int(f.read().rsplit(')', 1)[1].split()[19])
    with open('/proc/stat') as f:
        boot = next(int(l.split()[1]) for l in f if l.startswith('btime'))
    return n, boot + n / os.sysconf('SC_CLK_TCK')


def _dep_liga(m):
    """A new engine starts the log and the proofs from zero; the same one as before keeps both."""
    n, desde = _dep_desde(m['pid'])
    if DEP_X['quem'] != [m['pid'], n]:
        DEP_X['quem'] = [m['pid'], n]
        DEP.update(registro=[], provas={})
        _dep_prova('ligou', _dep_anota('painel', 'ligou', pid=m['pid'], tiques=n, desde=desde)['t'])


def _dep_aviso(e, grava=True):
    """One event of the engine: it goes to the log and marks what it proves."""
    v, p, c, t = DEP_X['anda'], int(e['pass']), int(e['layer']), int(e['time_ms']) / 1000
    if grava:
        _dep_anota('motor', e['kind'], t, id=int(e['id']), motivo=e['reason'], camada=c, posicao=int(e['position']), fase=e['phase'], passada=p, erro=e.get('error', ''))
    if e['kind'] == 'stop':
        if e['reason'] != 'refused':
            _dep_prova('parou', t)
        a = v.get('passo')
        if e['reason'] == 'step' and a and ((p, c) == (a[0], a[1] + 1) or (c == 0 and a[1] == DEP_X['motor']['camadas'] - 1 and p > a[0])):
            _dep_prova('passo', t)
        v.update(parou=True, em=p)
    elif e['kind'] == 'run':
        v['passo'] = (p, c) if e['reason'] == 'step' else None
        v['seguiu'] = len(DEP['texto']) if e['reason'] == 'continue' and v.get('em') == p else None     # the released pass is the one that was held
    elif e['kind'] == 'timeout':
        _dep_prova('sozinho', t)


def _dep_avisos(ja=0):
    """The new events of the engine, in order. ja = the last number already in the log before the panel went down."""
    try:
        with open(DEP_X['motor']['pasta'] + '/events.log', 'rb') as f:
            f.seek(DEP_X['lido'])
            b = f.read()
    except OSError:
        return
    b = b[:b.rfind(b'\n') + 1]
    DEP_X['lido'] += len(b)
    for l in b.decode('utf-8', 'replace').splitlines():
        e = dict(c.partition(' ')[::2] for c in l.split('\t'))
        _dep_aviso(e, int(e['id']) > ja)


def _dep_ouve(acabou):
    """While the question runs: reads the engine's events and, with the screen open, renews its wait."""
    t = 0
    while True:
        ultima = acabou.is_set()
        try:
            _dep_le()
            with DEP_T:
                _dep_avisos()
                s = DEP_X['anda'].get('seguiu')
                if s is not None and len(DEP['texto']) > s:
                    DEP_X['anda']['seguiu'] = None
                    _dep_prova('continuou', time.time())
            if time.time() - t > 5 and time.time() - DEP_X['tela'] < DEP_TELA:
                t, arq = time.time(), DEP_X['motor']['pasta'] + '/alive'
                with open(arq, 'a'):
                    os.utime(arq)
        except (OSError, ValueError, KeyError):
            pass                                                         # half an event, or the engine leaving: the next turn reads again
        if ultima:
            return
        acabou.wait(.02)


def _dep_numeros(paradas, camadas):
    try:
        v = sorted({int(x) for x in (paradas if isinstance(paradas, list) else str(paradas).replace(' ', '').split(',')) if x != ''})
    except ValueError:
        pv.fim('Layers as numbers, separated by commas: 3,20.')
    if any(x < 0 or x >= camadas for x in v):
        pv.fim(f'This model has layers 0 to {camadas - 1}.')
    return v


def _dep_le():
    """The current event; at a new stop, reads the state. The original state of the stop is kept for undo."""
    m = DEP_X['motor']
    with DEP_T:
        if not m or not DEP['rodando']:
            return DEP_X['evento']
        e = _dep_kv(m['pasta'] + '/event')
        if not e.get('id') or int(e['id']) <= DEP_X.get('base', 0) or (DEP_X['evento'] and DEP_X['evento']['id'] == int(e['id'])):
            return DEP_X['evento']
        ev = {'id': int(e['id']), 'tipo': e['kind'], 'motivo': e['reason'], 'erro': e.get('error', ''), 'camada': int(e['layer']), 'posicao': int(e['position']),
              'fase': e['phase'], 'desde': time.time()}
        if ev['tipo'] == 'stop':
            b = open(m['pasta'] + '/stop.bin', 'rb').read()
            n = struct.calcsize(DEP_CAB)
            H = np.frombuffer(b, '<f4', m['camadas'] * m['dim'], n).reshape(m['camadas'], m['dim'])[:ev['camada'] + 1].astype(np.float64)
            atual = np.frombuffer(b, '<f4', m['dim'], n + ev['camada'] * m['dim'] * 4).copy()
            chave = (e['pass'], ev['camada'])
            if DEP_X['chave'] != chave:
                DEP_X.update(chave=chave, orig=atual)
            elif e['reason'] == 'edited' and DEP_X['estado'] and (atual != DEP_X['estado']['atual']).any():
                _dep_prova('mexeu', time.time())                         # what counts is what is read back, not what was asked
            nor = np.linalg.norm(H, axis=1)
            mud = [None] + [round(float(np.linalg.norm(H[i] - H[i - 1]) / max(nor[i - 1], 1e-9)), 4) for i in range(1, len(H))]
            o = m['dim'] // m['fluxos']
            top = np.argsort(-np.abs(atual))[:12]
            DEP_X['estado'] = {'atual': atual, 'mudou': mud, 'alterado': bool((atual != DEP_X['orig']).any()),
                               'fluxos': [round(float(np.linalg.norm(atual[i * o:(i + 1) * o])), 3) for i in range(m['fluxos'])],
                               'maiores': [[int(i), int(i // o), int(i % o), round(float(atual[i]), 4)] for i in top]}
            if DEP_X['pausar']:
                DEP_X['pausar'] = False
                _dep_controle(DEP['paradas'])
        DEP_X['evento'] = ev
        return ev


def _dep_vista():
    ev, st, m = _dep_le(), DEP_X['estado'], _dep_motor()
    parado = bool(DEP['rodando'] and ev and ev['tipo'] == 'stop')
    return {**DEP, 'motor': m and {k: m[k] for k in ('porta', 'camadas', 'fluxos', 'reduzido', 'mtp')}, 'evento': ev, 'parado': parado, 'pausando': DEP_X['pausar'],
            'sem_parar': DEP_X['solo'], 'registro_n': DEP_X['reg_n'], 'copia': DEP_X['copia'] is not None,
            'estado': {k: v for k, v in st.items() if k != 'atual'} if st and parado else None}


def _dep_pede(texto, alvo):
    """One whole answer of the model, written to DEP[alvo] as it comes."""
    m = DEP_X['motor']
    corpo = {'model': json.load(urllib.request.urlopen(f'http://127.0.0.1:{m["porta"]}/v1/models', timeout=20))['data'][0]['id'], 'stream': True, 'max_tokens': DEP_PALAVRAS,
             'temperature': 0, 'seed': 1, 'cache_prompt': False, **({'prompt': texto} if m['reduzido'] else {'messages': [{'role': 'user', 'content': texto}],
                                                                   'chat_template_kwargs': {'enable_thinking': False}})}
    r = urllib.request.Request(f'http://127.0.0.1:{m["porta"]}/v1/' + ('completions' if m['reduzido'] else 'chat/completions'), json.dumps(corpo).encode(),
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=4 * 3600) as con:             # held with the screen open, the engine is silent for as long as the owner wants
        for l in con:
            if DEP_X['fechar'] and not (DEP_X['evento'] and DEP_X['evento']['tipo'] == 'stop'):
                break
            if not l.startswith(b'data: ') or l.strip() == b'data: [DONE]':
                continue
            c = json.loads(l[6:])
            if 'error' in c:
                raise RuntimeError(str(c['error'])[:200])
            for x in c.get('choices') or []:
                DEP[alvo] += (x.get('text') if m['reduzido'] else (x.get('delta') or {}).get('content')) or ''
    s = _dep_kv(m['pasta'] + '/status')
    if s.get('error'):
        raise RuntimeError(s['error'])


def _dep_sem_parar(texto):
    """The same question with no stop at all: the answer with stops is compared with it."""
    DEP_X['solo'] = True
    try:
        _dep_controle([])
        DEP['passo'] = 'generating the answer without stopping'
        _dep_anota('painel', 'sem_parar')
        _dep_pede(texto, 'base')
        DEP['base_pronta'] = not DEP_X['fechar']
    finally:
        DEP_X['solo'] = False


def _dep_porta(principal):
    if principal:
        DEP['passo'] = 'closing the model to other programs'
        debugger_SRV.DEPURANDO = True
        debugger_SRV.sandbox.fechar('debugger')


def _dep_roda(texto, principal):
    pasta = DEP_X['motor']['pasta']
    _dep_porta(principal)
    tam = os.path.getsize(pasta + '/events.log') if os.path.exists(pasta + '/events.log') else 0
    DEP_X.update(base=int(_dep_kv(pasta + '/event').get('id') or 0), lido=tam, de=tam, anda={}, principal=principal)
    acabou = threading.Event()
    ouve = threading.Thread(target=_dep_ouve, args=(acabou,), daemon=True)
    ouve.start()
    try:
        if DEP['paradas']:
            _dep_sem_parar(texto)
        if not DEP_X['fechar']:
            _dep_guarda()
            _dep_controle(DEP['paradas'])
            DEP['passo'] = 'running'
            _dep_anota('painel', 'rodar', paradas=DEP['paradas'])
            _dep_pede(texto, 'texto')
        if not DEP_X['fechar'] and DEP_X['evento'] and not DEP['base_pronta']:      # stopped by the Pause button: the comparison comes later
            _dep_sem_parar(texto)
    finally:
        acabou.set()
        ouve.join(5)
    if DEP_X['anda'].get('parou') and DEP['base_pronta'] and not DEP['alteracoes'] and DEP['texto'] and DEP['texto'] == DEP['base']:
        _dep_prova('controle', time.time())                              # without this, a difference after an edit means nothing


def _dep_fim(principal):
    DEP['passo'] = ''
    try:
        _dep_controle([])
    finally:
        if principal:
            debugger_SRV.DEPURANDO = False
        DEP['rodando'], era = False, DEP['rodando']
        try:
            _dep_guarda()
        finally:
            DEP['rodando'] = era                                         # pv.iniciar is what really ends the job
    debugger_SRV._diario(evento='debugger', pergunta=DEP['pergunta'], paradas=DEP['paradas'], alteracoes=DEP['alteracoes'], texto=DEP['texto'][:300])


def _dep_retoma():
    """The panel is back. Same engine: recovers the log and the proofs; if it went down in the middle of a stop, follows on from there."""
    try:
        with open(DEP_DIR + '/state.json', encoding='utf-8') as f:
            g = json.load(f)
        m = _dep_motor()
        if not m or [m['pid'], _dep_desde(m['pid'])[0]] != g['quem']:
            return
        reg, ja = [], 0
        with open(DEP_DIR + '/log.jsonl', encoding='utf-8') as f:
            for l in f:
                e = json.loads(l)
                if e['tipo'] == 'ligou':
                    reg = []
                reg.append(e)
        ja = max((e['id'] for e in reg if e['quem'] == 'motor'), default=0)
    except (OSError, ValueError, KeyError):
        return
    with DEP_T:
        DEP_X.update(quem=g['quem'], reg_n=DEP_X['reg_n'] + 1)
        DEP.update(registro=reg[-400:], provas=g['provas'])
    if not g['rodando']:
        return

    def antes():
        DEP.update({k: g[k] for k in ('pergunta', 'paradas', 'alteracoes', 'base', 'base_pronta')}, texto='', caiu=True)
        DEP_X.update(evento=None, estado=None, orig=None, chave=None, pausar=False, fechar=False, base=g['id'], lido=g['lido'], de=g['lido'], anda={}, principal=g['principal'])
        if g['chave'] and g['alteracoes']:
            try:
                DEP_X.update(orig=np.load(DEP_DIR + '/orig.npy'), chave=tuple(g['chave']))
            except (OSError, ValueError):
                pass
        _dep_anota('painel', 'voltou')

    def acompanha():
        _dep_porta(g['principal'])
        with DEP_T:
            _dep_avisos(ja)
        DEP['passo'] = 'following the engine'
        acabou = threading.Event()
        ouve = threading.Thread(target=_dep_ouve, args=(acabou,), daemon=True)
        ouve.start()
        t = time.time()
        while time.time() - t < 2:                                       # released 2 s ago and no new stop: the engine cancelled the request that went down with the panel
            if DEP_X['evento'] and DEP_X['evento']['tipo'] == 'stop':
                t = time.time()
            time.sleep(.05)
        acabou.set()
        ouve.join(5)
    try:
        pv.iniciar(DEP, acompanha, 'Debugger', 'following the engine after the panel went down', antes, lambda: _dep_fim(g['principal']))
    except SystemExit:
        _dep_controle([])                                                # another tab took the model: at least leave no breakpoint armed


def r_dep_estado(_, q):
    return _dep_vista()


def r_dep_esperar(_, q):
    """Stays open until the engine has news, or 20 s: the screen learns of a stop at once."""
    visto, t0 = str(q.get('marca') or ''), time.time()
    DEP_X['tela'] = t0
    while True:
        ev = _dep_le()
        marca = f'{ev["id"] if ev else 0}/{len(DEP["texto"])}/{DEP["rodando"]}/{DEP["passo"]}/{DEP["erro"]}/{DEP_X["pausar"]}/{DEP["paradas"]}/{len(DEP["base"])}/{DEP_X["reg_n"]}'
        if marca != visto or time.time() - t0 > 20:
            v = {**_dep_vista(), 'marca': marca}
            if str(q.get('n')) == str(v['registro_n']):
                del v['registro']                                        # the screen already has these lines
            return v
        time.sleep(.02)


def r_dep_rodar(_, q):
    texto = str(q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    if len(texto) > 1500:
        pv.fim('Question too long: up to 1,500 characters.')
    m = _dep_motor()
    if not m:
        pv.fim('The running model cannot stop at a layer: it needs the engine from engine/gufo-debugger.')
    if m['mtp']:
        pv.fim('Stopping does not work with MTP drafting on.')
    paradas = _dep_numeros(q.get('paradas') or '', m['camadas'])
    principal = m['porta'] == srv_porta()

    def antes():
        _dep_liga(m)
        DEP.update(pergunta=texto, texto='', paradas=paradas, alteracoes=[], base='', base_pronta=False, caiu=False)
        DEP_X.update(evento=None, estado=None, orig=None, chave=None, pausar=False, fechar=False)
    return pv.iniciar(DEP, lambda: _dep_roda(texto, principal), 'Debugger', 'running a question with breakpoints', antes, lambda: _dep_fim(principal))


def srv_porta():
    return debugger_SRV.sandbox.PORTA_MODELO


def r_dep_paradas(_, q):
    m = _dep_motor()
    if not m:
        pv.fim('No running engine can stop at a layer.')
    DEP['paradas'] = _dep_numeros(q.get('paradas') or '', m['camadas'])
    if DEP['rodando'] and not DEP_X['pausar'] and not DEP_X['solo']:
        _dep_controle(DEP['paradas'])                                # from the next word on
    return {'ok': True}


def r_dep_pausar(_, q):
    if DEP_X['solo']:
        pv.fim('Wait for the answer without stopping to finish.')
    with DEP_T:
        ev = _dep_le()
        if DEP['rodando'] and not (ev and ev['tipo'] == 'stop'):
            _dep_anota('painel', 'pausar')
            DEP_X['pausar'] = True
            _dep_controle([0])
    return {'ok': True}


def _dep_manda(ev, **k):
    _dep_anota('painel', 'comando', pedido=k['do'], op=k.get('op'), valor=k.get('alpha'), id=ev['id'], camada=ev['camada'], posicao=ev['posicao'])
    if k['do'] == 'edit':
        np.save(DEP_DIR + '/orig.npy', DEP_X['orig'])                    # if the panel goes down after the edit, undo still works
    _dep_grava('command', f'id {ev["id"]}\n' + ''.join(f'{a} {b}\n' for a, b in k.items()))


def r_dep_comando(_, q):
    faz = str(q.get('faz') or '')
    with DEP_T:
        ev = _dep_le()
        if faz == 'parar':
            if DEP['rodando']:
                DEP_X['fechar'] = True
                _dep_controle([])
                if ev and ev['tipo'] == 'stop':
                    _dep_manda(ev, do='detach')
            return {'ok': True}
        if not DEP['rodando'] or not ev or ev['tipo'] != 'stop':
            pv.fim('The model is not stopped now.')
        if int(q.get('id') or 0) != ev['id']:
            pv.fim('The stop has changed; look at the screen again.')
        if faz in ('continuar', 'passo'):
            _dep_manda(ev, do={'continuar': 'continue', 'passo': 'step'}[faz])
            return {'ok': True}
        m, atual = DEP_X['motor'], DEP_X['estado']['atual']
        if faz == 'copiar':
            DEP_X['copia'] = atual.copy()
            return {'ok': True}
        nota = {'camada': ev['camada'], 'posicao': ev['posicao'], 'faz': faz}
        if faz == 'escalar':
            try:
                f = float(str(q.get('fator')).replace(',', '.'))
            except ValueError:
                pv.fim('Write the multiplier, for example 0.5.')
            if not np.isfinite(f):
                pv.fim('Write the multiplier, for example 0.5.')
            fl = q.get('fluxo')
            fl = None if fl in (None, '') else int(fl)
            if fl is not None and not 0 <= fl < m['fluxos']:
                pv.fim('That stream does not exist.')
            nota.update(fator=f, fluxo=fl)
            _dep_manda(ev, do='edit', op='scale', alpha=repr(f), **({} if fl is None else {'streams': 1 << fl}))
        elif faz in ('valor', 'colar', 'desfazer'):
            if faz == 'valor':
                try:
                    i, v = int(q['indice']), float(str(q.get('valor')).replace(',', '.'))
                except (KeyError, ValueError):
                    pv.fim('Write a number.')
                if not 0 <= i < m['dim'] or not np.isfinite(np.float32(v)):
                    pv.fim('Write a number that fits.')
                novo = atual.copy()
                novo[i] = v
                nota.update(indice=i, valor=v)
            elif faz == 'colar':
                novo = DEP_X['copia']
                if novo is None or len(novo) != m['dim']:
                    pv.fim('Nothing copied yet.')
            else:
                novo = DEP_X['orig']
            _dep_grava('inject.bin', novo.astype('<f4').tobytes())
            _dep_manda(ev, do='edit', op='replace')
        else:
            pv.fim('Unknown command.')
        DEP['alteracoes'].append(nota)
        _dep_guarda()
    t0 = time.time()                                                 # the engine answers with a new event: only then does the edit count
    while time.time() - t0 < 10:
        n = _dep_le()
        if n['id'] != ev['id']:
            if n['erro']:
                DEP['alteracoes'].pop()
                pv.fim('The engine refused: ' + n['erro'])
            return {'ok': True}
        time.sleep(.005)
    pv.fim('The engine did not answer the change.')


def debugger_rotas():
    return {'debugger_estado': r_dep_estado, 'debugger_esperar': r_dep_esperar, 'debugger_rodar': r_dep_rodar, 'debugger_paradas': r_dep_paradas,
            'debugger_pausar': r_dep_pausar, 'debugger_comando': r_dep_comando}


def debugger_ligar(srv):
    global debugger_SRV
    debugger_SRV = srv
    srv.SEM_TRAVA.update(debugger_rotas())
    srv.SO_DONO.update(set(debugger_rotas()) - {'debugger_estado', 'debugger_esperar'})
    threading.Thread(target=_dep_retoma, daemon=True).start()


# ===== trace (was trace.py) =====
"""Trace: the path of each word through the layers of the loaded model, for any question.
trace/trabalhador.py does the reading, in a separate process with limits on memory and cores; this section only keeps what it tells.
Read-only, except "compare with the original" and the breakpoint, which take the edit out of memory for a moment and put it back.
trace/preparar.py draws the tensors for the comparison page, in the background."""

trace_AQUI = os.path.join(AQUI, 'trace')
GIB = 1 << 30
trace_SRV = None
_trace_T = threading.Lock()
trace_T = {'p': None, 'modelo': None, 'pronto': None}
trace_C = {'n': 0, 'ev': [], 'pergunta': '', 'modelo': None, 'rodando': False, 'erro': '', 'ficha': None}
TQ = {'v': 0, 'fam': None, 'cam': [], 'pesada': False, 'erro': '', 'ev': []}         # touches of the piece the comparison page is showing
trace_TETO = 800 << 20                       # numbers per tensor: above this there is no drawing
trace_UNIDADE = 'live-weights-clouds'        # systemd unit that draws the tensors

_P = threading.Lock()
PREP = {'modelo': None, 'erro': ''}
_TS = {'arqs': None, 't': {}}


def trace_ligar(srv):
    global trace_SRV
    trace_SRV = srv
    srv.SEM_TRAVA.update(trace_rotas())
    srv.SO_DONO.update({'trace_breakpoint', 'trace_breakpoint_parar', 'trace_comparar', 'trace_comparar_parar', 'trace_decidir', 'trace_decidir_parar'})
    if os.path.exists(_cmp_arq('json')):                          # the panel went down in the middle of a comparison: the edit goes back
        threading.Thread(target=pv.insistir, args=('Trace', 'putting the edit back', _cmp_volta), daemon=True).start()


# ---------------------------------------------------------------- the tensors to draw

def _trace_tensores():
    """{name: tensor} of the loaded model, from its GGUF files."""
    pid, modelo, _ = pv.achar_processo()
    arqs = pv.arquivos_do_modelo(pid, modelo)
    if arqs != _TS['arqs']:
        ts = {}
        for a in arqs:
            ts.update(pv.ler_gguf(a))
        _TS.update(arqs=arqs, t=ts)
    return _TS['t']


def _trace_desenhaveis():
    return {n: t for n, t in _trace_tensores().items() if n.startswith('blk.') and len(t['dims']) == 2 and min(t['dims']) >= 16 and t['n'] <= trace_TETO and t['tipo'] in pv.LEITURA}


def _fam(nome):
    m = re.match(r'blk\.(\d+)\.(.+?)(\.weight)?$', nome)
    return (m.group(2), int(m.group(1))) if m else (re.sub(r'\.weight$', '', nome), None)


def _nuvem(t):
    """Where the drawing of a tensor is kept. The name depends on the file, so another model never gets this one's drawing."""
    chave = f'{os.path.basename(t["arq"])}|{t["pos"]}|{t["bytes"]}|{int(os.path.getmtime(t["arq"]))}'
    return os.path.join(trace_AQUI, 'nuvens', hashlib.sha1(chave.encode()).hexdigest()[:20] + '.npy')


def r_nuvem(_, q):
    a = _nuvem(_trace_desenhaveis().get(q.get('t') or '') or pv.fim('unknown tensor'))
    if not os.path.exists(a):
        pv.fim('This tensor has not been drawn yet.')
    return {'dados': base64.b64encode(np.ascontiguousarray(np.load(a), '<i2').tobytes()).decode()}


def r_preparo(_, q):
    """Draws what is missing in the background, starting with the piece on the page, and says what is ready."""
    fam = str(q.get('fam') or '')
    with _P:
        ts = _trace_desenhaveis()
        modelo = _TS['arqs'][0]
        prontos = {n for n, t in ts.items() if os.path.exists(_nuvem(t))}
        roda = subprocess.run(['systemctl', 'is-active', '-q', trace_UNIDADE]).returncode == 0
        if roda and PREP['modelo'] not in (None, modelo):          # another model: the old drawing stops
            subprocess.run(['systemctl', 'stop', trace_UNIDADE])
            roda = False
        if len(prontos) < len(ts):
            arq = os.path.join(trace_AQUI, 'preparo.json')
            if fam or not roda:
                with open(arq + '.tmp', 'w', encoding='utf-8') as f:
                    json.dump({'fam': fam}, f)
                os.replace(arq + '.tmp', arq)
            if not roda and PREP['modelo'] == modelo and PREP.get('feitos') == len(prontos):      # it ran and made no progress: do not insist
                PREP['erro'] = 'Could not draw all the tensors of this model.'
            elif not roda:
                PREP.update(modelo=modelo, erro='', feitos=len(prontos))
                subprocess.run(['systemd-run', '--collect', '-q', '--unit', trace_UNIDADE, '-p', 'MemoryMax=6G', '-p', 'CPUQuota=800%', '-p', 'CPUWeight=20', '-p', 'Nice=15',
                                '-p', 'OOMScoreAdjust=950', '-p', f'WorkingDirectory={trace_AQUI}', sys.executable, '-B', os.path.join(trace_AQUI, 'preparar.py')], check=True)
                roda = True
        fams = {}
        for n, t in ts.items():
            f, c = _fam(n)
            fams.setdefault(f, []).append([c, n, n in prontos])
        nomes = {k: [v.get('nome', ''), v.get('faz', '')] for k, v in _tensor_names_carrega()['nomes'].items() if v.get('nome')}
        return {'familias': {f: sorted(x) for f, x in fams.items()}, 'nomes': nomes, 'prontos': len(prontos), 'total': len(ts), 'rodando': roda, 'erro': PREP['erro']}


# ---------------------------------------------------------------- the question

def r_modelos(_, q):
    """Only the model loaded in the engine can be read, and only on Gufo."""
    try:
        pid, atual, _ = pv.achar_processo()
        motor = pv.info_motor(pid)[0]
    except (SystemExit, OSError):
        return {'modelos': [], 'aberto': trace_T['modelo'], 'erro': 'No model is loaded.'}
    if motor != 'gufo':
        return {'modelos': [], 'aberto': trace_T['modelo'], 'erro': 'The loaded model is not running on Gufo: only that engine can be read.'}
    return {'modelos': [{'id': 'principal', 'nome': re.sub(r'-\d{5}-of-\d{5}|\.gguf', '', os.path.basename(atual)), 'nota': 'running now', 'pode': True}], 'aberto': trace_T['modelo']}


def _fecha():
    p, trace_T['p'], trace_T['modelo'], trace_T['pronto'] = trace_T['p'], None, None, None
    if p and p.poll() is None:
        p.stdin.close()
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.terminate()                       # systemd-run takes along what it opened


def _solta():
    f, trace_C['ficha'] = trace_C['ficha'], None
    pv.soltar(f)


def _trace_ouve(p):
    for l in p.stdout:
        try:
            e = json.loads(l)
        except ValueError:
            continue
        with _trace_T:
            if trace_T['p'] is not p:
                return
            if e['ev'] == 'pronto':
                trace_T['pronto'] = e
            elif e.get('corrida', trace_C['n']) != trace_C['n']:
                continue
            if e['ev'] in ('peca', 'toque', 'toque_erro'):
                if e['ev'] != 'toque':
                    TQ.update(v=TQ['v'] + 1, fam=e['fam'], cam=e.get('cam') or [], pesada=e.get('pesada', False), erro=e.get('msg', ''), ev=[])
                elif e['fam'] == TQ['fam']:
                    TQ['ev'] += e['s']
                continue
            if e['ev'] == 'erro':
                trace_C['erro'], trace_C['rodando'] = e['msg'], False
            elif e['ev'] == 'fim':
                trace_C['rodando'] = False
            if e['ev'] in ('escrito', 'fim', 'erro'):
                _solta()
            trace_C['ev'].append(e)
    with _trace_T:
        if trace_T['p'] is p:
            trace_T.update(p=None, modelo=None, pronto=None)
            if trace_C['rodando']:
                trace_C['rodando'], trace_C['erro'] = False, trace_C['erro'] or 'the reader closed in the middle (out of memory, or the model reloaded?)'
            _solta()


def _trace_abre(modelo):
    if modelo != 'principal':
        pv.fim('Only the loaded model can be read.')
    amb = [f'--setenv={k}={os.environ[k]}' for k in ('PESOS_GGML',) if os.environ.get(k)]
    p = subprocess.Popen(['systemd-run', '--pipe', '--wait', '--collect', '-q', *amb, '-p', f'MemoryMax={9 * GIB}', '-p', 'CPUQuota=1000%', '-p', 'Nice=5',
                          '-p', 'OOMScoreAdjust=900', '-p', f'WorkingDirectory={trace_AQUI}', sys.executable, '-B', os.path.join(trace_AQUI, 'trabalhador.py')],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    trace_T.update(p=p, modelo=modelo, pronto=None)
    threading.Thread(target=_trace_ouve, args=(p,), daemon=True).start()


def trace_r_abrir(_, q):
    """Opens the reader before the question. Does not interrupt an answer in progress."""
    modelo = q.get('modelo') or 'principal'
    with _trace_T:
        if trace_C['rodando'] or trace_T['modelo'] == modelo and trace_T['p'] is not None and trace_T['p'].poll() is None:
            return {'aberto': trace_T['modelo']}
        _fecha()
        TQ.update(v=TQ['v'] + 1, fam=None, cam=[], erro='', ev=[])
        _trace_abre(modelo)
        return {'aberto': modelo}


def trace_r_perguntar(_, q):
    texto = (q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    if len(texto) > 2000:
        pv.fim('The question is too long: up to 2,000 characters.')
    modelo = q.get('modelo') or 'principal'
    with _trace_T:
        _solta()
        ficha = pv.pegar('Trace', 'reading the path of a question', passa=('Editor',))
        try:
            if trace_T['modelo'] != modelo or trace_T['p'] is None or trace_T['p'].poll() is not None:
                _fecha()
                TQ.update(fam=None, cam=[])
                _trace_abre(modelo)
            trace_C.update(n=trace_C['n'] + 1, ev=[trace_T['pronto']] if trace_T['pronto'] else [], pergunta=texto, modelo=modelo, rodando=True, erro='', ficha=ficha)
            TQ.update(v=TQ['v'] + 1, erro='', ev=[])
            trace_T['p'].stdin.write(json.dumps({'corrida': trace_C['n'], 'texto': texto, 'max': max(1, min(400, int(q.get('max') or 60)))}) + '\n')
            trace_T['p'].stdin.flush()
        except BaseException:
            trace_C['rodando'] = False
            pv.soltar(ficha)
            trace_C['ficha'] = None
            raise
        return {'corrida': trace_C['n']}


def trace_r_parar(_, q):
    with _trace_T:
        if trace_T['p'] and trace_C['rodando']:
            trace_T['p'].stdin.write('{"parar":1}\n')
            trace_T['p'].stdin.flush()
    return {'ok': True}


def r_toque(_, q):
    """The comparison page says which piece it is showing (and repeats it while open) and gets the touches it does not have yet."""
    fam = str(q.get('fam') or '')
    if not re.fullmatch(r'[a-z_.]{3,30}', fam):
        pv.fim('unknown tensor')
    with _trace_T:
        aberto = trace_T['modelo'] is not None and trace_C['modelo'] in (None, trace_T['modelo']) and trace_T['p'] is not None and trace_T['p'].poll() is None
        if aberto:
            trace_T['p'].stdin.write(json.dumps({'toque': fam}) + '\n')
            trace_T['p'].stdin.flush()
        if fam != TQ['fam']:
            return {'aberto': aberto, 'corrida': trace_C['n'], 'v': -1, 'n': 0, 'ev': []}
        n = int(q.get('n') or 0) if q.get('v') == TQ['v'] else 0
        return {'aberto': aberto, 'corrida': trace_C['n'], 'v': TQ['v'], 'cam': TQ['cam'], 'pesada': TQ['pesada'], 'erro': TQ['erro'], 'n': len(TQ['ev']), 'ev': TQ['ev'][n:]}


def trace_r_estado(_, q):
    """The events of the run from number n on (the page only asks for what is missing)."""
    with _trace_T:
        n = int(q.get('n') or 0) if int(q.get('corrida') or -1) == trace_C['n'] else 0
        return {'corrida': trace_C['n'], 'pergunta': trace_C['pergunta'], 'modelo': trace_C['modelo'], 'rodando': trace_C['rodando'], 'erro': trace_C['erro'], 'n': len(trace_C['ev']), 'ev': trace_C['ev'][n:]}


# ---------------------------------------------------------------- what the edit changed inside
# The same sentence goes through the model twice, with the edit and with the original, and the state after each layer is compared.
# Only the bytes that differ from the disk leave the memory: they go to trace/cache/comparar.bin before and come back checked. 'editados' does not
# change, so the model's port stays closed to the other programs from start to end.

class LeitorTrace(Leitor):
    """The reader of the Pulse tab with its own job, running trace/leitor.py: layer_reader.py plus the experts, the whole state and what decided a word."""
    def __init__(self, job, parar):
        self.job, self.parar = job, parar
        self.job.update(passo='opening the layer reader', pct=0)
        if self.parar.is_set():
            raise Parado()
        amb = [f'--setenv={k}={os.environ[k]}' for k in ('PESOS_GGML',) if os.environ.get(k)]
        self.p = subprocess.Popen(['systemd-run', '--pipe', '--wait', '--collect', '-q', *amb, '-p', 'MemoryMax=9G', '-p', 'CPUQuota=1000%', '-p', 'Nice=5',
                                   '-p', 'OOMScoreAdjust=900', '-p', f'WorkingDirectory={trace_AQUI}', sys.executable, '-u', '-B',
                                   os.path.join(trace_AQUI, 'leitor.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.camadas = self._ouve()['camadas']


CMP = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'res': None}
CMP_PARAR = threading.Event()
CMP_TETO = 3 * GIB
CMP_PALAVRAS = 8


def _cmp_arq(fim):
    return os.path.join(trace_AQUI, 'cache', 'comparar.' + fim)


def _cmp_passo(t, pct=0):
    CMP.update(passo=t, pct=pct)
    if CMP_PARAR.is_set():
        raise Parado()


def _cmp_partes(s):
    """[[tensor, start byte, end byte]] of what differs from the disk."""
    return [[n, a, b] for n in list(s.est['editados']) for a, b in pv.em_bytes(s, n, pv.diferentes(s, n, pv._tudo(s, n)))]


def _cmp_guarda(s, partes):
    """The edit goes to disk before it leaves the memory. The .json only exists once the .bin is whole."""
    os.makedirs(os.path.dirname(_cmp_arq('bin')), exist_ok=True)
    with open(_cmp_arq('bin'), 'wb') as f:
        for n, a, b in partes:
            for q in range(a, b, 64 << 20):
                f.write(s.mem.ler(s.ende[n] + q, min(64 << 20, b - q)))
        f.flush()
        os.fsync(f.fileno())
    with open(_cmp_arq('json.tmp'), 'w', encoding='utf-8') as f:
        json.dump({'pid': s.pid, 'inicio': str(s.inicio), 'partes': partes}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(_cmp_arq('json.tmp'), _cmp_arq('json'))


def _cmp_original(s, partes):
    for n, a, b in partes:
        for q in range(a, b, 64 << 20):
            s.mem.gravar(s.ende[n] + q, pv.amostra_disco(s.tensores[n], q, min(64 << 20, b - q)))


def _cmp_volta():
    """Puts the edit back from the file and checks it byte by byte. If the model reloaded, there is nowhere to put it."""
    if not os.path.exists(_cmp_arq('json')):
        return
    g = json.load(open(_cmp_arq('json'), encoding='utf-8'))
    with trace_SRV.TRAVA:
        s = trace_SRV.sessao()
        mesma = s.pid == g['pid'] and str(s.inicio) == g['inicio']
        if mesma:
            with open(_cmp_arq('bin'), 'rb') as f:
                for n, a, b in g['partes']:
                    for q in range(a, b, 64 << 20):
                        x = f.read(min(64 << 20, b - q))
                        s.mem.gravar(s.ende[n] + q, x)
                        if s.mem.ler(s.ende[n] + q, len(x)) != x:
                            raise RuntimeError(f'{n} did not come back the same')
    os.remove(_cmp_arq('json'))
    os.remove(_cmp_arq('bin'))
    if not mesma:
        raise RuntimeError('the model reloaded in the middle, and the edit that was in memory was lost with it')


def _cmp_devolve():
    """Three tries with the reservation in hand; if none works, keeps trying in the background until it does."""
    for v in range(3):
        try:
            return _cmp_volta()
        except (Exception, SystemExit):
            if not os.path.exists(_cmp_arq('json')) or v == 2:
                if os.path.exists(_cmp_arq('json')):
                    threading.Thread(target=pv.insistir, args=('Trace', 'putting the edit back', _cmp_volta), daemon=True).start()
                raise
            time.sleep(1)


def _cmp_conta(A, B, R, quais, inicio):
    """A with the edit, B original: words x layers x state. R = the words `quais` of A read again: what changes there is reading noise.
    inicio = layer of the earliest edited tensor: nothing can change before it, so a change there is a bad reading and the result is void."""
    dif = lambda x, y: np.linalg.norm(x.astype(np.float64) - y, axis=-1) / np.maximum(np.linalg.norm(y.astype(np.float64), axis=-1), 1e-12)
    d, r = dif(A, B), dif(R, A[quais])
    d, r = d[np.isfinite(d).all(1)], r[np.isfinite(r).all(1)]          # the reader leaves blank a word it could not read
    if not len(d) or not len(r):
        raise RuntimeError('the reader could not read the layers in this answer; try another question')
    ruido = float(r.max())
    corte = max(1e-6, 3 * ruido)
    m = d.mean(0)
    mudou = np.flatnonzero(d.max(0) > corte)
    if len(mudou) and mudou[0] < inicio:
        raise RuntimeError(f'bad reading (a change at layer {mudou[0]}, before the edited tensor); try again')
    return {'camadas': [float(f'{x:.3g}') for x in m], 'primeira': int(mudou[0]) if len(mudou) else None, 'maior': int(m.argmax()) if len(mudou) else None, 'ruido': ruido, 'corte': corte, 'lidas': len(d)}


def _cmp_inicio(partes):
    """Layer of the earliest edited tensor: nothing can change before it."""
    cam = [re.match(r'blk\.(\d+)\.', n) for n in {p[0] for p in partes} if not n.startswith('output')]
    return min((int(c.group(1)) if c else 0 for c in cam), default=0)


def _cmp_roda(texto):
    srv = trace_SRV
    _cmp_passo('looking for what differs from the original')
    with srv.TRAVA:
        s = srv.sessao()
        partes, nomes = _cmp_partes(s), list(s.est['editados'])
    if not partes:
        pv.fim('The tensors marked as edited are equal to the original: nothing to compare.')
    if sum(b - a for _, a, b in partes) > CMP_TETO:
        pv.fim('The edit is too big to compare here: over 3 GB.')
    fala = lambda: (srv._pedir(texto, 60)['choices'][0]['message'].get('content') or '').strip()
    _cmp_passo('asking with the edit')
    com = fala()
    if not com:
        pv.fim('With the edit the model returned an empty answer.')
    L, lido = None, {}

    def le(nome, quais=None):
        """One word per request, so Stop works at every word."""
        g, sai, H, n, k = _cmp_arq(nome + '.npz'), [], [], len(quais or [0]), 0
        while k < n:
            r = L.pede('caminho', nome=nome, pergunta=texto, texto=com, teto=CMP_PALAVRAS, cheio=True, guarda=g, quais=[quais[k] if quais else k])
            n, k = len(quais) if quais else r['total'], k + 1
            sai += r['palavras']
            with np.load(g) as z:
                H.append(z['cheio'])
            CMP['pct'] = round(100 * k / n)
        lido[nome] = np.concatenate(H)
        return sai
    try:
        L = LeitorTrace(CMP, CMP_PARAR)
        _cmp_passo('reading the layers with the edit')
        pa = le('com')
        _cmp_passo('checking the reading')
        boas = [i for i, x in enumerate(lido['com']) if np.isfinite(x).all()][:2]
        if not boas:
            pv.fim('The reader could not read the layers in this answer; try another question.')
        le('repete', quais=[pa[i]['i'] for i in boas])
        _cmp_passo('putting the original in place')
        try:
            with srv.TRAVA:
                if srv.sessao() is not s:
                    raise RuntimeError('the model reloaded in the middle')
                _cmp_guarda(s, partes)
                _cmp_original(s, partes)
            _cmp_passo('asking the original')
            sem = fala()
            _cmp_passo('reading the layers of the original')
            pb = le('sem')
        finally:
            CMP.update(passo='putting the edit back')
            _cmp_devolve()
    finally:
        if L:
            L.fecha()
        for f in glob.glob(_cmp_arq('*.npz')):
            os.remove(f)
    r = _cmp_conta(lido['com'], lido['sem'], lido['repete'], boas, _cmp_inicio(partes))
    # the chance of each word uses the output matrix from disk: with that one edited, the "com" side is not valid
    saida = any(n.startswith(('output', 'token_embd')) for n in nomes)
    r.update(pergunta=texto, com=com, sem=sem, pecas=nomes, saida=saida, quando=time.strftime('%d/%m %H:%M'),
             palavras=[] if saida else [{'p': a['p'], 'com': a['chance'], 'sem': b['chance'], 'quer': b['quer'], 'quer_chance': b['quer_chance']} for a, b in zip(pa, pb)])
    CMP['res'] = r
    srv._diario(evento='trace: compared with the original', pergunta=texto, pecas=nomes, primeira=r['primeira'], maior=r['maior'], ruido=r['ruido'])


def _cmp_trabalho(texto):
    try:
        _cmp_roda(texto)
    except Parado:
        CMP['erro'] = 'Stopped. The edit is in place.'


def _cmp_pedido(q):
    """The question, or the refusal: for everything that takes the edit out of memory."""
    texto = str(q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    if len(texto) > 1500:
        pv.fim('The question is too long: up to 1,500 characters.')
    if os.path.exists(_cmp_arq('json')):
        pv.fim('The edit of the previous comparison has not gone back to the model yet.')
    with trace_SRV.TRAVA:
        if not trace_SRV.sessao().est['editados']:
            pv.fim('No tensor is edited now: nothing to compare.')
    return texto


def r_comparar(_, q):
    texto = _cmp_pedido(q)

    def antes():
        CMP_PARAR.clear()
        CMP['res'] = None
    return pv.iniciar(CMP, lambda: _cmp_trabalho(texto), 'Trace', 'comparing the edit with the original', antes)


def r_comparado(_, q):
    s = trace_SRV.SES.get('s')
    return dict(CMP, editados=len(s.est['editados']) if s else 0)


def r_comparar_parar(_, q):
    if CMP['rodando']:
        CMP_PARAR.set()
    return {'ok': True}


# ---- breakpoint: the earliest word at which the edit changes the experts. Both sides read the same text, the answer given with the edit.
# Measured on Qwen4 without any edit: from one reading to the next the model itself changes 1 or 2 of the 8, mostly the weakest ones. So only a
# change bigger than the one it makes by itself in this question counts, and the word is read again before stopping.
BRK = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'res': None}
BRK_PARAR = threading.Event()
BRK_PALAVRAS = 16
BRK_PISO = 2                                 # own variation above this is a bad reading, not variation


def _brk_passo(t, pct=0):
    BRK.update(passo=t, pct=pct)
    if BRK_PARAR.is_set():
        raise Parado()


def _brk_trocas(a, b):
    """How many experts of a are not in b, per layer."""
    return [len({e for e, _ in x} - {e for e, _ in y}) for x, y in zip(a, b)]


def _brk_piso(a, b):
    n = max(_brk_trocas(a, b))
    if n > BRK_PISO:
        raise RuntimeError('bad reading of the experts; try again')
    return n


def _brk_mudou(com, sem, piso):
    """Layers where every reading with the edit differs from every reading of the original by more than the floor."""
    pares = [_brk_trocas(b, a) for a in com for b in sem]
    return [c for c, n in enumerate(map(min, zip(*pares))) if n > piso]


def _brk_procura(ler, total, inicio, troca_pesos, passo):
    """ler(lado, i) -> word read. Reads twice with the edit, puts the original in place and walks until a change that repeats."""
    com, piso = {}, 0
    for i in range(total()):
        passo('reading the experts with the edit', round(100 * i / total()))
        a = ler('com', i)
        if a['esp']:
            b = ler('com', i)
            if b['esp']:
                piso = max(piso, _brk_piso(a['esp'], b['esp']))
                com[i] = [a, b]
    if not com:
        pv.fim('The reader could not read the layers in this answer; try another question.')
    troca_pesos()
    lidas = []
    for n, (i, ab) in enumerate(com.items()):
        passo('looking for the change', round(100 * n / len(com)))
        o = ler('sem', i)
        if not o['esp']:
            continue
        lidas.append(i)
        lado = [x['esp'] for x in ab]
        if not _brk_mudou(lado, [o['esp']], piso):
            continue
        passo('checking the change', round(100 * n / len(com)))
        o2 = ler('sem', i)
        if not o2['esp']:
            lidas.pop()
            continue
        piso = max(piso, _brk_piso(o['esp'], o2['esp']))
        cs = _brk_mudou(lado, [o['esp'], o2['esp']], piso)
        if not cs:
            continue
        if cs[0] < inicio:
            raise RuntimeError(f'bad reading (a change at layer {cs[0]}, before the edited tensor); try again')
        return {'i': i, 'p': o['p'], 'camadas': [{'c': c, 'com': lado[0][c], 'sem': o['esp'][c]} for c in cs]}, piso, lidas
    if not lidas:
        pv.fim('The reader could not read the layers in this answer; try another question.')
    return None, piso, lidas


def _brk_roda(texto):
    srv = trace_SRV
    _brk_passo('looking for what differs from the original')
    with srv.TRAVA:
        s = srv.sessao()
        partes, nomes = _cmp_partes(s), list(s.est['editados'])
    if not partes:
        pv.fim('The tensors marked as edited are equal to the original: nothing to compare.')
    if sum(b - a for _, a, b in partes) > CMP_TETO:
        pv.fim('The edit is too big to compare here: over 3 GB.')
    _brk_passo('asking with the edit')
    com = (srv._pedir(texto, 60)['choices'][0]['message'].get('content') or '').strip()
    if not com:
        pv.fim('With the edit the model returned an empty answer.')
    L, visto = None, {'total': 1, 'p': {}}

    def ler(lado, i):
        r = L.pede('caminho', nome=lado, pergunta=texto, texto=com, teto=BRK_PALAVRAS, especialistas=True, quais=[i])
        visto['total'] = r['total']
        visto['p'][i] = r['palavras'][0]['p']
        return r['palavras'][0]

    def original():
        _brk_passo('putting the original in place')
        with srv.TRAVA:
            if srv.sessao() is not s:
                raise RuntimeError('the model reloaded in the middle')
            _cmp_guarda(s, partes)
            _cmp_original(s, partes)
    try:
        L = LeitorTrace(BRK, BRK_PARAR)
        visto['total'] = L.pede('caminho', nome='com', pergunta=texto, texto=com, teto=BRK_PALAVRAS, quais=[])['total']
        try:
            parou, piso, lidas = _brk_procura(ler, lambda: visto['total'], _cmp_inicio(partes), original, _brk_passo)
        finally:
            BRK.update(passo='putting the edit back')
            _cmp_devolve()
    finally:
        if L:
            L.fecha()
    BRK['res'] = {'pergunta': texto, 'com': com, 'parou': parou, 'piso': piso, 'pecas': nomes, 'quando': time.strftime('%d/%m %H:%M'),
                  'palavras': [{'p': p, 'lida': i in lidas} for i, p in sorted(visto['p'].items()) if not parou or i <= parou['i']]}
    srv._diario(evento='trace: expert breakpoint', pergunta=texto, pecas=nomes, piso=piso, lidas=len(lidas),
                parou=parou and [parou['i'], parou['p'], parou['camadas'][0]['c'], len(parou['camadas'])])


def _brk_trabalho(texto):
    try:
        _brk_roda(texto)
    except Parado:
        BRK['erro'] = 'Stopped. The edit is in place.'


def r_breakpoint(_, q):
    texto = _cmp_pedido(q)

    def antes():
        BRK_PARAR.clear()
        BRK['res'] = None
    return pv.iniciar(BRK, lambda: _brk_trabalho(texto), 'Trace', 'looking for where the experts change', antes)


def r_breakpoint_estado(_, q):
    return BRK


def r_breakpoint_parar(_, q):
    if BRK['rodando']:
        BRK_PARAR.set()
    return {'ok': True}


# ---- what decided the word: the chosen word's lead over the second one, split between the attention and the experts of each layer. Read-only.
DEC = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'res': None}
DEC_PARAR = threading.Event()
DEC_PALAVRAS = 24


def _dec_roda(texto):
    DEC.update(passo='asking the model', pct=0)
    resposta = (trace_SRV._pedir(texto, 80)['choices'][0]['message'].get('content') or '').strip()
    if not resposta:
        pv.fim('The model returned an empty answer.')
    res = {'pergunta': texto, 'resposta': resposta, 'quando': time.strftime('%d/%m %H:%M'), 'palavras': []}
    L, n, k = LeitorTrace(DEC, DEC_PARAR), 1, 0
    try:
        while k < n:
            DEC.update(passo='reading what pushed each word', pct=round(100 * k / n) if k else 0)
            r = L.pede('decide', nome='quem', pergunta=texto, texto=resposta, teto=DEC_PALAVRAS, quais=[k])
            n, k = r['total'], k + 1
            res['palavras'] += [{'p': w['p'], 'quem': w['quem']} for w in r['palavras']]
            DEC['res'] = dict(res, palavras=list(res['palavras']))
    finally:
        L.fecha()
    if not any(w['quem'] for w in res['palavras']):
        pv.fim('The reader could not read the layers in this answer; try another question.')


def _dec_trabalho(texto):
    try:
        _dec_roda(texto)
    except Parado:
        DEC['erro'] = '' if DEC['res'] else 'Stopped before any word was read.'


def r_decidir(_, q):
    texto = str(q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    if len(texto) > 1500:
        pv.fim('The question is too long: up to 1,500 characters.')
    with trace_SRV.TRAVA:                                    # the sum uses these tensors from disk: with them edited it would be wrong
        ruins = [n for n in trace_SRV.sessao().est['editados'] if n.startswith(('output', 'token_embd', 'per_layer')) or '.hc_' in n]
    if ruins:
        pv.fim(f'{ruins[0]} is edited, and this sum depends on its original.')

    def antes():
        DEC_PARAR.clear()
        DEC['res'] = None
    return pv.iniciar(DEC, lambda: _dec_trabalho(texto), 'Trace', 'finding what decided the word', antes)


def r_decidido(_, q):
    return DEC


def r_decidir_parar(_, q):
    if DEC['rodando']:
        DEC_PARAR.set()
    return {'ok': True}


def r_uso(_, q):
    """Experts the last question used: [layer, expert, how many tokens]."""
    with _trace_T:
        soma, vistos = {}, set()
        n = len({e['i'] for e in trace_C['ev'] if e['ev'] == 'tok' and e.get('esp')})
        if q.get('tem') == f"{trace_C['n']}:{n}":
            return {'corrida': trace_C['n'], 'tokens': n}
        for e in reversed(trace_C['ev']):
            if e['ev'] == 'tok' and e.get('esp') and e['i'] not in vistos:
                vistos.add(e['i'])
                for c, l in enumerate(e['esp']):
                    for x, _w in l:
                        soma[c, x] = soma.get((c, x), 0) + 1
        return {'corrida': trace_C['n'], 'pergunta': trace_C['pergunta'], 'rodando': trace_C['rodando'], 'tokens': len(vistos), 'uso': [[c, x, v] for (c, x), v in soma.items()]}


def trace_rotas():
    return {'trace_uso': r_uso, 'trace_breakpoint': r_breakpoint, 'trace_breakpoint_estado': r_breakpoint_estado, 'trace_breakpoint_parar': r_breakpoint_parar, 'trace_decidir': r_decidir, 'trace_decidido': r_decidido, 'trace_decidir_parar': r_decidir_parar, 'trace_comparar': r_comparar, 'trace_comparado': r_comparado, 'trace_comparar_parar': r_comparar_parar, 'trace_toque': r_toque, 'trace_preparo': r_preparo, 'trace_nuvem': r_nuvem, 'trace_abrir': trace_r_abrir, 'trace_modelos': r_modelos, 'trace_perguntar': trace_r_perguntar, 'trace_parar': trace_r_parar, 'trace_estado': trace_r_estado}


# ===== model_inspection =====
"""Model inspection tab: everything the GGUF file says about the model, read from disk without loading anything. Card (all the metadata),
chat template, numbered vocabulary, special tokens, merge rules and tensors. The read runs in another process, one
model at a time, and each part becomes a file in model_inspection/<model>/. Text that comes from the file is only shown, never executed.
Four parts read the weights: measurements (only shows those saved by the Weight shapes, Outlier scan and MoE scanner tabs and calls their calculations),
word neighborhood, what each expert writes (from what the MoE scanner saved) and the comparison of two files."""

model_inspection_SRV = None
model_inspection_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_inspection')
model_inspection_JOB = {'rodando': False, 'tarefa': '', 'modelo': '', 'feitos': 0, 'de': 0, 'erros': [], 'parou': False, 'proc': None}
model_inspection_TRAVA = threading.Lock()
INSP_LISTA = {'chave': None, 'itens': []}            # the last large list opened on screen (vocabulary or merges)
INSP_PARTES = {'ficha': 'card', 'conversa': 'chat_template', 'especiais': 'special_tokens', 'tensores': 'tensors'}
INSP_LISTAS = {'vocabulario': 'vocabulary', 'juncoes': 'merges'}
VOCAB_TIPOS = {1: 'normal', 2: 'desconhecida', 3: 'controle', 4: 'acrescentada', 5: 'sem uso', 6: 'byte'}
POR_PAGINA = 200
TIPOS_NOVOS = {'34': 'TQ1_0', '35': 'TQ2_0', '39': 'MXFP4', '40': 'NVFP4', '41': 'Q1_0', '42': 'Q2_0'}     # from ggml.h; live_weights only knows up to 30
VIZINHAS = 30
MAIS_ESCRITAS = 12                                   # words on each side, the same cut as the MoE scanner card
LISTA_CURTA = 64                                     # a list larger than this appears in the card with its size only

# role the file gives to a token: tokenizer.ggml.<name>_token_id
PAPEIS = {'bos': 'início do texto', 'eos': 'fim da resposta', 'eot': 'fim do turno', 'eom': 'fim da mensagem', 'padding': 'preenchimento',
          'unknown': 'palavra desconhecida', 'seperator': 'separador', 'cls': 'classificação', 'mask': 'máscara', 'image': 'imagem',
          'fim_pre': 'código antes', 'fim_suf': 'código depois', 'fim_mid': 'código no meio'}
ETIQUETAS = [(r'<(/?)\|?(?:think|thinking|thought|reasoning)\|?>', 'pensamento'), (r'<(/?)\|?(?:tool_response|tool_result|function_response)s?\|?>', 'resposta de ferramenta'),
             (r'<(/?)\|?(?:tool|tool_call|function|function_call)s?\|?>', 'chamada de ferramenta')]

# the card summary: label -> keys, the first one that exists ({a} = architecture)
RESUMO = [('Nome', ['general.name']), ('Arquitetura', ['general.architecture']), ('Tamanho', ['general.size_label']), ('Descrição', ['general.description']),
          ('Camadas', ['{a}.block_count']), ('Especialistas por camada', ['{a}.expert_count']), ('Especialistas usados por palavra', ['{a}.expert_used_count']),
          ('Contexto máximo', ['{a}.context_length']), ('Largura interna', ['{a}.embedding_length']), ('Cabeças de atenção', ['{a}.attention.head_count']),
          ('Quem fez', ['general.author', 'general.organization']), ('Quem quantizou', ['general.quantized_by', 'mradermacher.quantized_by']),
          ('Quem alterou', ['general.abliterated_by', 'general.finetuned_by']), ('Licença', ['general.license']),
          ('Endereço', ['general.source.url', 'general.repo_url', 'general.url'])]


def _insp_arq(nome, parte, fim='.json'):
    return os.path.join(model_inspection_PASTA, nome, parte + fim)


def _insp_grava(arq, texto):
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    with open(arq + '.tmp', 'w', encoding='utf-8', newline='\n') as s:
        s.write(texto)
    os.replace(arq + '.tmp', arq)


def _insp_modelos():
    """{name: model} from the same file list as the other tabs. The name becomes the model's folder."""
    ms = model_inspection_SRV.model_tabs._modelos()
    nomes = [m['nome'] for m in ms]
    saida = {}
    for m in ms:
        n = m['nome']
        if nomes.count(n) > 1:                       # two files with the same name: the folder tells which is which
            n += ' (' + os.path.basename(os.path.dirname(m['id'])) + ')'
        saida[re.sub(r'[^\w.() -]', '-', n)] = m
    return saida


def _insp_visivel(t):
    """Spaces, line breaks and other invisible characters are written out; a backslash is doubled to avoid confusion."""
    troca = {' ': '␣', '\n': '\\n', '\r': '\\r', '\t': '\\t', '\\': '\\\\'}
    return ''.join(troca.get(c) or (f'\\u{{{ord(c):X}}}' if unicodedata.category(c)[0] in 'CZ' else c) for c in t)


# ---------------------------------------------------------------- a leitura (outro processo)

def _insp_legiveis(cruas, tokenizador):
    import moe_scanner
    if tokenizador == 'gpt2':
        return moe_scanner._legiveis(cruas)
    # as the Activation trace shows it: the space mark becomes a space, <0x0A> becomes the byte
    return [bytes([int(b.group(1), 16)]).decode('utf-8', 'replace') if b else c.replace('▁', ' ')
            for c in cruas for b in [re.fullmatch(r'<0x([0-9A-F]{2})>', c)]]


def _insp_ficha(campos):
    """All the keys, in file order. Large lists and the chat template appear with their size only: they have their own part."""
    from gguf import GGUFValueType, LlamaFileType
    chaves, valor = [], {}
    for k, f in campos.items():
        if f.types[0] == GGUFValueType.ARRAY:
            x = {'chave': k, 'tipo': 'lista de ' + f.types[-1].name, 'itens': len(f.data)}
            if len(f.data) <= LISTA_CURTA:
                x['valor'] = f.contents() if len(f.data) else []
        else:
            v = f.contents()
            x = {'chave': k, 'tipo': f.types[0].name}
            if k.startswith('tokenizer.chat_template'):
                x['letras'] = len(v)
            else:
                x['valor'] = valor[k] = v if isinstance(v, (str, bool, int)) or math.isfinite(v) else str(v)
        chaves.append(x)
    a, resumo = valor.get('general.architecture', ''), []
    for rotulo, ks in RESUMO:
        v = next((valor[k] for k in (k.format(a=a) for k in ks) if k in valor), None)
        if v not in (None, ''):
            resumo.append([rotulo, v])
    if 'general.file_type' in valor:
        try:
            q = LlamaFileType(valor['general.file_type']).name.replace('MOSTLY_', '')
        except ValueError:
            q = str(valor['general.file_type'])
        resumo.append(['Quantização', q])
    return {'resumo': resumo, 'chaves': chaves}


def _insp_especiais(campos, palavras):
    """The control and added tokens, plus those a key in the file points to and the thinking and tool tags."""
    papel = {}
    for k in campos:
        m = re.fullmatch(r'(.+\.)(\w+)_token_id', k)
        if m:
            n = int(campos[k].contents())
            r = PAPEIS.get(m.group(2)) if m.group(1) == 'tokenizer.ggml.' else None
            papel.setdefault(n, []).append(r or k)
    saida = []
    for n, crua, t, tipo in palavras:
        ps = list(papel.get(n, []))
        for er, nome in ETIQUETAS:
            m = re.fullmatch(er, t)
            if m:
                ps.append(nome + (': fecha' if m.group(1) else ': abre'))
                break
        if ps or tipo in ('controle', 'acrescentada', 'desconhecida'):
            saida.append([n, crua, t, tipo, ps])
    return saida


def _insp_pesos(arq):
    """All the model's tensors, from every part of the file, with the names of the new types."""
    import moe_scanner
    ts = {}
    for a in moe_scanner._partes([arq]):
        ts.update(pv.ler_gguf(a))
    for t in ts.values():
        t['tipo'] = TIPOS_NOVOS.get(t['tipo'], t['tipo'])
    return ts


def _insp_tensores(arq):
    lista, tipos = [], {}
    for nome, t in _insp_pesos(arq).items():
        lista.append([nome, t['dims'], t['tipo'], t['bytes']])
        x = tipos.setdefault(t['tipo'], [0, 0, 0])
        for i, v in enumerate((1, t['n'], t['bytes'])):
            x[i] += v
    return {'tensores': lista, 'tipos': sorted(([k, *v] for k, v in tipos.items()), key=lambda x: -x[3])}


def _insp_extrai(arq, nome):
    """Runs in another process. Reads the header of a GGUF and writes the six parts. The number is the token's position in the model."""
    from gguf import GGUFReader

    class Cabecalho(GGUFReader):
        def _build_tensors(self, *_):                    # a weight type the library does not know must not stop the rest
            pass
    f = Cabecalho(arq).fields
    dump = lambda x: json.dumps(x, ensure_ascii=False)
    linhas = lambda xs: '[\n' + ',\n'.join(map(dump, xs)) + '\n]\n'
    textos = lambda k: [bytes(f[k].parts[i]).decode('utf-8', 'replace') for i in f[k].data] if k in f else []
    tok = f['tokenizer.ggml.model'].contents() if 'tokenizer.ggml.model' in f else ''

    cruas = textos('tokenizer.ggml.tokens')
    t = f.get('tokenizer.ggml.token_type')
    tipos = [int(t.parts[i][0]) for i in t.data] if t else []
    tipos = [VOCAB_TIPOS.get(x, str(x)) for x in tipos] if len(tipos) == len(cruas) else [''] * len(cruas)
    palavras = [list(p) for p in zip(range(len(cruas)), cruas, _insp_legiveis(cruas, tok), tipos)]
    _insp_grava(_insp_arq(nome, 'vocabulary'), linhas(palavras))
    _insp_grava(_insp_arq(nome, 'vocabulary', '.tsv'), ''.join(f'{n}\t{_insp_visivel(l)}\t{x}\n' for n, _, l, x in palavras))
    _insp_grava(_insp_arq(nome, 'special_tokens'), linhas(_insp_especiais(f, palavras)))

    pares = [(m.split(' ', 1) + [''])[:2] for m in textos('tokenizer.ggml.merges')]
    a, b = (_insp_legiveis([p[i] for p in pares], tok) for i in (0, 1))
    juntas = _insp_legiveis([''.join(p) for p in pares], tok)
    juncoes = [[i, *p] for i, p in enumerate(zip(a, b, juntas, (' '.join(p) for p in pares)))]
    _insp_grava(_insp_arq(nome, 'merges'), linhas(juncoes))
    _insp_grava(_insp_arq(nome, 'merges', '.tsv'), ''.join(f'{i}\t{_insp_visivel(x)}\t{_insp_visivel(y)}\t{_insp_visivel(z)}\n' for i, x, y, z, _ in juncoes))

    conversa = {k: f[k].contents() for k in f if k.startswith('tokenizer.chat_template') and isinstance(f[k].contents(), str)}
    _insp_grava(_insp_arq(nome, 'chat_template'), dump(conversa) + '\n')
    _insp_grava(_insp_arq(nome, 'card'), dump(dict(_insp_ficha(f), tokenizador=tok)) + '\n')
    ts = _insp_tensores(arq)
    _insp_grava(_insp_arq(nome, 'tensors'), dump(ts) + '\n')
    print(json.dumps({'palavras': len(palavras), 'juncoes': len(juncoes), 'tensores': len(ts['tensores'])}))


def _insp_linhas(t):
    """(numbers per row, rows, bytes per row). KeyError = a type the library cannot open."""
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
    e, b = GGML_QUANT_SIZES[GGMLQuantizationType[t['tipo']]]
    return t['dims'][0], t['n'] // t['dims'][0], t['dims'][0] // e * b


def _insp_pedacos(linhas, por_linha):
    passo = max(1, (16 << 20) // por_linha)              # 16 million numbers at a time: 64 MB
    for i in range(0, linhas, passo):
        yield i, min(linhas, i + passo)


def _insp_vizinhos(arq, n):
    """Runs in another process. The tokens whose vector is most similar (cosine) to that of token n in token_embd, read in chunks."""
    import resource
    t0, n = time.time(), int(n)
    t = _insp_pesos(arq).get('token_embd.weight')
    if not t:
        sys.exit('Este arquivo não tem a tabela de palavras (token_embd).')
    try:
        d, linhas, lb = _insp_linhas(t)
        le = lambda i, j: pv.para_numeros(t['tipo'], pv.amostra_disco(t, i * lb, (j - i) * lb)).reshape(j - i, d)
        v = le(n, n + 1)[0]
    except (KeyError, NotImplementedError):
        sys.exit(f'Não leio este tipo de peso: {t["tipo"]}.')
    v = v / (float(np.linalg.norm(v)) or 1.0)
    c = np.empty(linhas, np.float32)
    for i, j in _insp_pedacos(linhas, d):
        X = le(i, j)
        c[i:j] = X @ v / np.maximum(np.sqrt(np.einsum('ij,ij->i', X, X)), 1e-12)
    c[n] = -2
    ordem = np.argsort(-c, kind='stable')[:min(VIZINHAS, linhas - 1)]
    print(json.dumps({'itens': [[int(i), round(float(c[i]), 4)] for i in ordem], 'seg': round(time.time() - t0, 1), 'gb': round(t['bytes'] / 1e9, 2),
                      'mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}))


def _insp_diferenca(a, b):
    """[status, difference in %]: 100 * norm(a - b) / norm(a). Equal bytes do not need to be turned into numbers."""
    if a['dims'] != b['dims']:
        return ['formato diferente', None]
    try:
        (d, linhas, la), (_, _, lb) = _insp_linhas(a), _insp_linhas(b)
    except KeyError:
        la = lb = None
    if a['tipo'] == b['tipo']:
        total = la * linhas if la else min(a['bytes'], b['bytes'])
        if all(pv.amostra_disco(a, i, min(64 << 20, total - i)) == pv.amostra_disco(b, i, min(64 << 20, total - i)) for i in range(0, total, 64 << 20)):
            return ['igual', 0.0]
    if la is None:
        return ['não leio este tipo', None]
    dif = tam = 0.0
    try:
        for i, j in _insp_pedacos(linhas, d):
            x = pv.para_numeros(a['tipo'], pv.amostra_disco(a, i * la, (j - i) * la))
            y = pv.para_numeros(b['tipo'], pv.amostra_disco(b, i * lb, (j - i) * lb))
            tam += float(np.dot(x, x))
            y = y - x
            dif += float(np.dot(y, y))
    except NotImplementedError:
        return ['não leio este tipo', None]
    if not dif:
        return ['igual', 0.0]
    return ['diferente', 100 * math.sqrt(dif / tam) if tam else None]


def _insp_compara(arq_a, arq_b, saida):
    """Runs in another process. Tensor by tensor, in the order of the first file; then those only the second one has."""
    t0, a, b = time.time(), _insp_pesos(arq_a), _insp_pesos(arq_b)
    itens = []
    for k, (nome, x) in enumerate(a.items()):
        s, dif = _insp_diferenca(x, b[nome]) if nome in b else ('só no primeiro', None)
        itens.append([nome, s, dif, x['tipo'], b[nome]['tipo'] if nome in b else ''])
        print('passo', k + 1, len(a), flush=True)
    itens += [[nome, 'só no segundo', None, '', x['tipo']] for nome, x in b.items() if nome not in a]
    _insp_grava(saida, json.dumps({'itens': itens, 'seg': round(time.time() - t0, 1), 'quando': time.strftime('%d/%m %H:%M')}, ensure_ascii=False) + '\n')


def _insp_pega(tarefa, modelo, de):
    """One task at a time in this tab: the large reads never compete for the disk."""
    with model_inspection_TRAVA:
        if model_inspection_JOB['rodando']:
            pv.fim('Já há uma leitura em andamento nesta aba.')
        model_inspection_JOB.update(rodando=True, tarefa=tarefa, modelo=modelo, feitos=0, de=de, erros=[], parou=False, proc=None)


def _insp_processo(funcao, *args):
    """Calls a function of this section in another process, at the lowest priority. Returns (exit code, last line)."""
    p = subprocess.Popen(['nice', '-n', '19', sys.executable, '-B', '-c', f'import sys, tabs; tabs.{funcao}(*sys.argv[1:])', *map(str, args)],
                         cwd=os.path.dirname(os.path.abspath(__file__)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    model_inspection_JOB['proc'] = p
    if model_inspection_JOB['parou']:                    # stopped between one process and the next
        p.terminate()
    ultima = ''
    for l in p.stdout:
        m = re.fullmatch(r'passo (\d+) (\d+)\s*', l)
        if m:
            model_inspection_JOB.update(feitos=int(m.group(1)), de=int(m.group(2)))
        elif l.strip():
            ultima = l.strip()
    return p.wait(), ultima


def _insp_roda(fila):
    try:
        for nome, m in fila:
            if model_inspection_JOB['parou']:
                break
            model_inspection_JOB['modelo'], t = nome, time.time()
            cod, fim = _insp_processo('_insp_extrai', m['id'], nome)
            if cod and not model_inspection_JOB['parou']:
                model_inspection_JOB['erros'].append(nome + ': ' + (fim or f'código {cod}'))
            elif not cod:
                x = dict(json.loads(fim), tam=m['tam'], seg=round(time.time() - t, 1), quando=time.strftime('%d/%m %H:%M'))
                _insp_grava(_insp_arq(nome, 'index'), json.dumps(x) + '\n')
            model_inspection_JOB['feitos'] += 1
    except Exception as e:
        model_inspection_JOB['erros'].append(f'{type(e).__name__}: {e}')
    finally:
        model_inspection_JOB['rodando'] = False


def _insp_roda_compara(a, b, saida, tams):
    try:
        cod, fim = _insp_processo('_insp_compara', a, b, saida + '.novo')
        if not cod:
            _insp_grava(saida, json.dumps(dict(json.load(open(saida + '.novo', encoding='utf-8')), tams=tams), ensure_ascii=False) + '\n')
            os.remove(saida + '.novo')
        elif not model_inspection_JOB['parou']:
            model_inspection_JOB['erros'].append(fim or f'código {cod}')
    except Exception as e:
        model_inspection_JOB['erros'].append(f'{type(e).__name__}: {e}')
    finally:
        model_inspection_JOB['rodando'] = False


# ---------------------------------------------------------------- what the screen asks for

def _insp_indice(nome, m):
    """The extraction record, or {} if it has not been extracted yet (or if the model file changed since)."""
    try:
        x = json.load(open(_insp_arq(nome, 'index'), encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return x if x['tam'] == m['tam'] else {}


def _insp_pronto(q, campo='modelo'):
    nome, ms = str(q.get(campo) or ''), _insp_modelos()
    if nome not in ms:
        pv.fim('Este modelo não está na lista.')
    if not _insp_indice(nome, ms[nome]):
        pv.fim('Este modelo ainda não foi extraído.')
    return nome


def model_inspection_r_estado(_, q):
    ms = []
    for nome, m in _insp_modelos().items():
        x = _insp_indice(nome, m)
        ms.append({'id': nome, 'gb': m['gb'], 'pronto': bool(x), **{k: x.get(k) for k in ('palavras', 'juncoes', 'tensores', 'seg', 'quando')}})
    ms.sort(key=lambda x: x['id'].lower())
    return {'modelos': ms, 'job': {k: v for k, v in model_inspection_JOB.items() if k != 'proc'}, 'pasta': model_inspection_PASTA}


def model_inspection_r_extrair(_, q):
    """modelo = a name from the list; todos = the whole list. The file path comes from here, never from the request."""
    ms = _insp_modelos()
    fila = list(ms.items()) if q.get('todos') else [(n, ms[n]) for n in [str(q.get('modelo') or '')] if n in ms]
    if not fila:
        pv.fim('Este modelo não está na lista.')
    _insp_pega('extrair', fila[0][0], len(fila))
    threading.Thread(target=_insp_roda, args=(fila,), daemon=True).start()
    return {'ok': True}


def model_inspection_r_parte(_, q):
    nome, parte = _insp_pronto(q), INSP_PARTES.get(q.get('parte'))
    if not parte:
        pv.fim('Esta parte não existe.')
    return {'dados': json.load(open(_insp_arq(nome, parte), encoding='utf-8'))}


def _insp_itens(nome, parte):
    arq = _insp_arq(nome, parte)
    chave = (arq, os.stat(arq).st_mtime_ns)
    with model_inspection_TRAVA:
        if INSP_LISTA['chave'] != chave:
            INSP_LISTA.update(itens=json.load(open(arq, encoding='utf-8')), chave=chave)
        return INSP_LISTA['itens']


def model_inspection_r_lista(_, q):
    """One page of the vocabulary or of the merges. For a digits-only search, the item with that number comes before those that have the digits in their text."""
    nome, parte, b = _insp_pronto(q), INSP_LISTAS.get(q.get('parte')), str(q.get('busca') or '')
    if not parte:
        pv.fim('Esta parte não existe.')
    i = 2 if parte == 'vocabulary' else 3                # column of the readable text
    v = achados = _insp_itens(nome, parte)
    if b:
        x = b.casefold()
        n = int(b) if re.fullmatch(r'\s*[0-9]{1,9}\s*', b) else -1
        achados = ([v[n]] if 0 <= n < len(v) else []) + [p for p in v if p[0] != n and (x in p[i].casefold() or x in _insp_visivel(p[i]).casefold())]
    paginas = max(1, math.ceil(len(achados) / POR_PAGINA))
    try:
        pag = min(max(1, int(q.get('pagina') or 1)), paginas)
    except ValueError:
        pv.fim('A página é um número.')
    return {'total': len(v), 'achados': len(achados), 'pagina': pag, 'paginas': paginas, 'itens': achados[(pag - 1) * POR_PAGINA:pag * POR_PAGINA]}


def model_inspection_r_parar(_, q):
    if model_inspection_JOB['rodando']:
        model_inspection_JOB['parou'] = True
        p = model_inspection_JOB['proc']
        if p and p.poll() is None:
            p.terminate()
    return {'ok': True}


# ---------------------------------------------------------------- measurements already saved

def _insp_perfil(arqs):
    """The Weight shapes tab profile that draws these files ('' = none)."""
    mt, arqs = model_inspection_SRV.model_tabs, {os.path.realpath(a) for a in arqs}
    return next((i for i, x in mt._perfis().items() if {os.path.realpath(a) for a in x.get('arquivos') or []} == arqs), '')


def _insp_varredura(m):
    """{tensor: how far it is from its family}, from the last Outlier scan done with this model."""
    base = os.path.dirname(outlier_scan_PASTA)
    try:
        dono = open(os.path.join(outlier_scan_PASTA, '.modelo'), encoding='utf-8').read().strip()
        arq = outlier_scan_ARQ if dono == m['nome'] else os.path.join(base, '_por_modelo', m['nome'], 'outlier_scan', 'triagem.json')
        v = json.load(open(arq, encoding='utf-8')).get('varredura') or {}
        return {x['nome']: x['fora'] for f in v.get('familias', {}).values() for x in f['camadas']}
    except (OSError, ValueError, KeyError):
        return {}


def _insp_mediana(x):
    return round(float(np.nanmedian(x)), 2)


def model_inspection_r_medidas(_, q):
    """Nothing is measured here: it gathers what the other tabs saved. direcoes = effective rank of the row cloud (exp of the spectrum entropy)."""
    nome = _insp_pronto(q)
    m, mt = _insp_modelos()[nome], model_inspection_SRV.model_tabs
    ts, fora, matrizes, total = _insp_pesos(m['id']), _insp_varredura(m), [], 0
    for n, t in ts.items():
        if not mt._serve(t):
            continue
        total += 1
        z, x = None, {'nome': n, 'fora': fora.get(n)}
        try:
            with np.load(mt._weight_shapes_arq(t)) as z:
                p, aq = z['el'].astype(np.float64), z['aq']
            p = p[p > 0]
            x.update(direcoes=round(float(np.exp(-(p * np.log(p)).sum())), 1), de=min(t['dims']), primeira=round(100 * float(p[0]), 2), extremo=round(float(np.exp(aq[4])), 1))
        except (OSError, KeyError, ValueError, IndexError):
            if x['fora'] is None:
                continue
        matrizes.append(x)
    matrizes.sort(key=lambda x: -abs(x['fora'] or 0))
    perfil = _insp_perfil({t['arq'] for t in ts.values()})
    rodando, erro = mt._calculo(perfil) if perfil else (False, '')
    filho = mt._FILHOS.get(perfil)
    rodando = rodando or bool(filho and filho.poll() is None)        # the process takes a second to leave its mark
    saida = {'matrizes': matrizes, 'total': total, 'medidas': sum('direcoes' in x for x in matrizes), 'rodando': rodando, 'erro': erro, 'especialistas': mt._especialistas(m['id']) > 1, 'camadas': []}
    lida = mt._lidas().get(os.path.realpath(m['id']))
    job = mt._andamento()
    if job['rodando'] and job['arquivo'] == m['id']:
        saida['lendo'] = job['pct']
    elif lida:
        med = mt._moe_scanner_aba_medidas(*lida)
        for L in lida[1]['camadas']:
            zs = [np.abs(por[L][2]) > mt.CORTE for por in med.values() if L in por]
            saida['camadas'].append([L, *(_insp_mediana(med[k][L][0]) if L in med.get(k, {}) else None for k in ('norma', 'posto estavel', 'posto efetivo')),
                                     int(np.any(zs, axis=0).sum()) if len({len(z) for z in zs}) == 1 else None, len(zs[0]) if zs else 0])
    return saida


def model_inspection_r_medir(_, q):
    """Calls the calculation that already exists: Weight shapes (all matrices) or MoE scanner (the experts)."""
    nome = _insp_pronto(q)
    m, mt = _insp_modelos()[nome], model_inspection_SRV.model_tabs
    if pv.ocupado():
        pv.fim(pv.ocupado() + ' Espere terminar para medir.')
    if model_inspection_JOB['rodando']:
        pv.fim('Já há uma leitura em andamento nesta aba.')
    if q.get('qual') == 'especialistas':
        return mt.r_escanear(None, {'arquivo': m['id']})
    arqs = sorted({t['arq'] for t in _insp_pesos(m['id']).values()})
    perfil = _insp_perfil(arqs) or mt.r_perfil(None, {'nome': nome, 'arquivos': arqs})['id']
    mt.weight_shapes_r_mapa(None, {'perfil': perfil, 'calcular': 1})
    return {'ok': True}


# ---------------------------------------------------------------- neighborhood and experts

def _insp_palavra(nome, texto):
    """The token requested by number or by exact text, with the space written as on screen or not."""
    v = _insp_itens(nome, 'vocabulary')
    if re.fullmatch(r'\s*[0-9]{1,9}\s*', texto) and int(texto) < len(v):
        return v[int(texto)]
    return next((p for p in v if texto and texto in (p[2], _insp_visivel(p[2]))), None) or pv.fim('Nenhuma palavra do vocabulário é exatamente essa. Procure na parte Vocabulário e use o número.')


def model_inspection_r_vizinhas(_, q):
    nome = _insp_pronto(q)
    p = _insp_palavra(nome, str(q.get('palavra') or ''))
    _insp_pega('vizinhas', nome, 0)
    try:
        cod, fim = _insp_processo('_insp_vizinhos', _insp_modelos()[nome]['id'], p[0])
    finally:
        model_inspection_JOB['rodando'] = False
    if cod:
        pv.fim('Parado.' if model_inspection_JOB['parou'] else fim or f'código {cod}')
    r, v = json.loads(fim), _insp_itens(nome, 'vocabulary')
    return dict(r, palavra=p, itens=[[*(v[n] if n < len(v) else [n, '', '', '']), c] for n, c in r['itens']])


def _insp_lida(nome):
    """(folder, index) of the MoE scanner read of this model, or None."""
    m, mt = _insp_modelos()[nome], model_inspection_SRV.model_tabs
    return mt._lidas().get(os.path.realpath(m['id']))


def model_inspection_r_especialistas(_, q):
    """The words written most by each expert of a layer and the expert with the most similar key in the router."""
    nome = _insp_pronto(q)
    if model_inspection_SRV.model_tabs._especialistas(_insp_modelos()[nome]['id']) < 2:
        return {'falta': 'especialistas'}
    lida = _insp_lida(nome)
    camadas = [L for L in lida[1]['camadas'] if os.path.exists(os.path.join(lida[0], 'lexico_%02d.npz' % L))] if lida else []
    if not camadas:
        return {'falta': 'leitura'}
    try:
        L, k = int(q.get('camada') or camadas[0]), int(q.get('direcao') or 1) - 1
    except ValueError:
        pv.fim('A camada e a direção são números.')
    with np.load(os.path.join(lida[0], 'lexico_%02d.npz' % (L if L in camadas else camadas[0]))) as z:
        pos, neg = z['pos'], z['neg']
    if L not in camadas or not 0 <= k < pos.shape[1]:
        pv.fim('Esta camada ou direção não está na leitura.')
    v, viz = _insp_itens(nome, 'vocabulary'), {}
    r = os.path.join(lida[0], 'roteador.npz')
    if os.path.exists(r):
        with np.load(r) as z:
            if L in z['camadas']:
                i = list(z['camadas']).index(L)
                viz = {e: [int(a), round(float(b), 3)] for e, (a, b) in enumerate(zip(z['viz'][i], z['cos'][i]))}
    lado = lambda ids: [v[int(n)][:3] for n in ids[:MAIS_ESCRITAS]]
    return {'camadas': camadas, 'camada': L, 'direcao': k + 1, 'direcoes': pos.shape[1],
            'itens': [[e, lado(pos[e][k]), lado(neg[e][k]), viz.get(e)] for e in range(len(pos))]}


def model_inspection_r_escrevem(_, q):
    """Reverse search: in which experts the word is among the most written."""
    nome = _insp_pronto(q)
    p, lida, itens = _insp_palavra(nome, str(q.get('palavra') or '')), _insp_lida(nome), []
    for L in lida[1]['camadas'] if lida else []:
        arq = os.path.join(lida[0], 'lexico_%02d.npz' % L)
        if os.path.exists(arq):
            with np.load(arq) as z:
                for lado in ('pos', 'neg'):
                    itens += [[L, int(e), int(k) + 1, 'A' if lado == 'pos' else 'B', int(i) + 1] for e, k, i in np.argwhere(z[lado][:, :, :MAIS_ESCRITAS] == p[0])]
    itens.sort()
    return {'palavra': p, 'itens': itens}


# ---------------------------------------------------------------- comparar dois arquivos

def _insp_par(q):
    a, b = _insp_pronto(q), _insp_pronto(q, 'outro')
    ms = _insp_modelos()
    return a, b, ms[a], ms[b], os.path.join(model_inspection_PASTA, a, 'compare', b + '.json')


def model_inspection_r_comparar(_, q):
    a, b, ma, mb, saida = _insp_par(q)
    if pv.ocupado():
        pv.fim(pv.ocupado() + ' Espere terminar para comparar.')
    _insp_pega('comparar', a + ' × ' + b, 0)
    threading.Thread(target=_insp_roda_compara, args=(ma['id'], mb['id'], saida, [ma['tam'], mb['tam']]), daemon=True).start()
    return {'ok': True}


def model_inspection_r_comparacao(_, q):
    """What has already been compared between the two: tensors (from disk), card, chat template and vocabulary (from what was extracted)."""
    a, b, ma, mb, saida = _insp_par(q)
    try:
        r = json.load(open(saida, encoding='utf-8'))
    except (OSError, ValueError):
        return {'falta': True}
    if r.pop('tams') != [ma['tam'], mb['tam']]:
        return {'falta': True}
    le = lambda n, parte: json.load(open(_insp_arq(n, parte), encoding='utf-8'))
    da, db = ({x['chave']: x for x in le(n, 'card')['chaves']} for n in (a, b))
    mostra = lambda x: None if x is None else x['valor'] if 'valor' in x else {'letras': x['letras']} if 'letras' in x else {'itens': x['itens']}
    r['ficha'] = [[k, mostra(da.get(k)), mostra(db.get(k))] for k in [*da, *(k for k in db if k not in da)] if mostra(da.get(k)) != mostra(db.get(k))]
    ca, cb = ('\n'.join(le(n, 'chat_template').values()) for n in (a, b))
    r['conversa'] = '\n'.join(list(difflib.unified_diff(ca.split('\n'), cb.split('\n'), a, b, n=1, lineterm=''))) if ca != cb else ''
    va, vb = _insp_itens(a, 'vocabulary'), _insp_itens(b, 'vocabulary')
    dif = [n for n in range(max(len(va), len(vb))) if va[n:n + 1] != vb[n:n + 1]]
    r['palavras'] = {'total': len(dif), 'itens': [[n, *(v[n][1:] if n < len(v) else None for v in (va, vb))] for n in dif[:POR_PAGINA]]}
    ja, jb = le(a, 'merges'), le(b, 'merges')
    r['juncoes'] = sum(x[4] != y[4] for x, y in zip(ja, jb)) + abs(len(ja) - len(jb))
    ordem = {'diferente': 0, 'formato diferente': 1, 'não leio este tipo': 2, 'só no primeiro': 3, 'só no segundo': 4, 'igual': 5}
    r['resumo'] = {s: sum(x[1] == s for x in r['itens']) for s in ordem}
    r['itens'].sort(key=lambda x: (ordem[x[1]], -(x[2] or 0)))
    return r


def model_inspection_rotas():
    return {'model_inspection_estado': model_inspection_r_estado, 'model_inspection_extrair': model_inspection_r_extrair, 'model_inspection_parar': model_inspection_r_parar,
            'model_inspection_parte': model_inspection_r_parte, 'model_inspection_lista': model_inspection_r_lista,
            'model_inspection_medidas': model_inspection_r_medidas, 'model_inspection_medir': model_inspection_r_medir,
            'model_inspection_vizinhas': model_inspection_r_vizinhas, 'model_inspection_especialistas': model_inspection_r_especialistas,
            'model_inspection_escrevem': model_inspection_r_escrevem, 'model_inspection_comparar': model_inspection_r_comparar,
            'model_inspection_comparacao': model_inspection_r_comparacao}


def model_inspection_ligar(srv):
    global model_inspection_SRV
    model_inspection_SRV = srv
    srv.SEM_TRAVA.update(model_inspection_rotas())
    srv.SO_DONO.add('model_inspection_medir')            # may create a profile in the Weight shapes tab, which only affects the screen
