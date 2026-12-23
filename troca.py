"""Answer swap: the owner writes a question and the new answer; the code reads the model's final state
on that question, edits rows of the output matrix so the answer becomes the new one, and measures what else changed.

How it reads the state (h, the vector that multiplies output.weight): the API only returns the 20 most likely tokens, so 17
rare tokens get their row overwritten with "row of the top token + a step in one dimension"; the log-prob difference
between them gives one equation per dimension. The borrowed rows are given back at the end.

The edit is "clean": it raises the new word in the state of the question and stays at zero in the other known states
(library + swaps that are off), so it does not leak. Everything that is on is recomputed together at each change.
"""
import glob
import json
import os
import time
import urllib.request

import numpy as np

import medida
import pesos_vivo as pv
import posse
import trabalho

SRV = None
T = 'output.weight'
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'troca')
ARQ = os.path.join(PASTA, 'trocas.json')
JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
FILA = trabalho.Fila('Troca')                # alias for the panel's single reservation (trabalho.py)
MARGEM = 6.0
PASSO = 0.25


# ---------------------------------------------------------------- basics

def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    if os.path.exists(ARQ):
        return json.load(open(ARQ, encoding='utf-8'))
    return {'trocas': [], 'bateria': [], 'base': {}, 'agora': {}, 'seq': 0}


def _salva(d):
    tmp = ARQ + '.tmp'
    json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, ARQ)


def _linha(tok, disco=False):
    with SRV.TRAVA:
        s = SRV.sessao()
        t, _ = s.tensor(T)
        ini, cnt = pv.faixa(t, int(tok), 0)
        x = pv.ler_disco(t, ini, cnt) if disco else pv.ler_faixa(s, T, ini, cnt)
        return np.array(x, np.float64)


def _grava(itens, nota=None, aba='Troca'):
    """itens: [(token, vector)] writes the whole row, which then belongs to the tab (refused if it belongs to another one)."""
    with SRV.TRAVA:
        s = SRV.sessao()
        posse.tomar(s, aba, T, posse.trechos(int(tok) for tok, _ in itens))
        for tok, v in itens:
            v = np.asarray(v, np.float32)
            pv.percorrer(s, T, int(tok), 0, lambda x, v=v: v.copy())
        if nota:
            s.marcar(T, nota)


def _exige(toks, aba='Troca'):
    with SRV.TRAVA:
        posse.exigir(SRV.sessao(), aba, T, posse.trechos(toks))


def _volta(aba, so=None, menos=(), solta=True):
    """Puts the tab's rows back to what is on disk (see posse.devolver)."""
    with SRV.TRAVA:
        posse.devolver(SRV.sessao(), aba, T, None if so is None else posse.trechos(so), posse.trechos(menos), solta)


def _restaura_tudo(aba='Troca'):
    """Everything that belongs to the tab goes back to disk; what belongs to another one stays."""
    _volta(aba)


def _tok(texto):
    r = urllib.request.Request(SRV._api() + '/tokenize', json.dumps({'content': texto}).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=30))['tokens']


def _resp(texto, n=12):
    return medida.pedir(texto, n)[0].strip()


def _sondas():
    arq = os.path.join(PASTA, 'sondas.json')
    if os.path.exists(arq):
        return [tuple(x) for x in json.load(open(arq))]
    voc = os.path.join(PASTA, 'vocab.json')
    if not os.path.exists(voc):
        pv.fim("troca/vocab.json (the model's token list) is missing; it is needed to choose the probes.")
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
    txt, toks = medida.pedir(prompt, pos + 1)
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
            t2 = dict(medida.pedir(prompt, pos + 1)[1][pos][2])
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
    return os.path.join(PASTA, 'estados', eid + '.npy')


def _guarda_estado(eid, h, info):
    os.makedirs(os.path.join(PASTA, 'estados'), exist_ok=True)
    np.save(_estado_arq(eid), h)
    json.dump(info, open(_estado_arq(eid) + '.json', 'w', encoding='utf-8'), ensure_ascii=False)


def _biblioteca():
    """States that belong to no swap: they serve as 'do not touch here'."""
    out = []
    for a in sorted(glob.glob(os.path.join(PASTA, 'estados', 'b_*.npy'))):
        out.append(np.load(a))
    return out


# ---------------------------------------------------------------- apply

def _aplicar(d, so=None, margem=None):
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
    d[chave] = {p: _resp(p) for p in d['bateria']}
    for t in d['trocas']:
        d[chave]['T:' + t['id']] = _resp(t['pergunta'])


def _passo(txt, pct=None):
    JOB['passo'] = txt
    if pct is not None:
        JOB['pct'] = int(pct)


def _reaplica():
    try:
        _aplicar(_carrega())                                 # never leave a row half done
    finally:
        _passo('')


def _job(fn, oque, antes=None, quem='Troca'):
    return trabalho.iniciar(JOB, fn, quem, oque, antes, _reaplica)


def _base_se_falta(d):
    falta = [p for p in d['bateria'] if p not in d['base']] + [t for t in d['trocas'] if 'T:' + t['id'] not in d['base']]
    if falta:
        _passo('measuring the original answers of the control set')
        _aplicar(d, so=[])
        _bateria_agora(d, 'base')
        _salva(d)


def _criar(pergunta, nova):
    d = _carrega()
    _passo('turning the swaps off to measure the original model', 1)
    _aplicar(d, so=[])
    original = _resp(pergunta)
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
        txt, toks = medida.pedir(pergunta, p + 1)
        ids = _tok(txt)
        if ultimo:
            inteiro = medida.pedir(pergunta, len(alvo) + 6)[0]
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
        _salva(d)
        _aplicar(d, so=[tr['id']])
    _passo('applying all the swaps that are on and measuring the control set', 96)
    _aplicar(d)
    tr['agora'] = _resp(pergunta)
    if tr['agora'] != nova and tr['estados']:
        _aplicar(d, margem=MARGEM * 2)
        tr['agora'] = _resp(pergunta)
        tr['margem2'] = True
    _bateria_agora(d, 'agora')
    _salva(d)
    SRV._diario(evento='answer swap', pergunta=pergunta, original=original, nova=nova, ficou=tr['agora'],
                estados=len(tr['estados']))


def _reaplicar():
    d = _carrega()
    _base_se_falta(d)
    _passo('applying the swaps that are on', 30)
    _aplicar(d)
    _passo('measuring the control set', 60)
    _bateria_agora(d, 'agora')
    for t in d['trocas']:
        t['agora'] = d['agora'].get('T:' + t['id'], '')
    _salva(d)


# ---------------------------------------------------------------- routes

def r_estado(_, q):
    d = _carrega()
    with SRV.TRAVA:
        s = SRV.sessao()
        editado, minha = T in s.est['editados'], posse.de(s, 'Troca', T)
    if not minha and not JOB['rodando'] and any(t.get('ligada') for t in d['trocas']):
        for t in d['trocas']:                                # someone restored the weights from outside
            t['ligada'] = False
        _salva(d)
    linhas = []
    trocadas = {t['pergunta'] for t in d['trocas'] if t.get('ligada')}
    for p in d['bateria']:
        b, a = d['base'].get(p), d['agora'].get(p)
        linhas.append({'pergunta': p, 'base': b, 'agora': a, 'trocada': p in trocadas,
                       'mudou': p not in trocadas and b is not None and a is not None and a != b})
    return {'trocas': d['trocas'], 'bateria': linhas, 'job': JOB, 'porta_fechada': editado,
            'biblioteca': len(glob.glob(os.path.join(PASTA, 'estados', 'b_*.npy')))}


def r_criar(_, q):
    pergunta, nova = (q.get('pergunta') or '').strip(), (q.get('nova') or '').strip()
    if not pergunta or not nova:
        pv.fim('Write the question and the new answer.')
    return _job(lambda: _criar(pergunta, nova), 'new answer swap')


def r_ligar(_, q):
    def grava():
        _exige(())                                          # ownership record up to date BEFORE the file changes: in an old state it is rebuilt from what is on
        d = _carrega()
        for t in d['trocas']:
            if t['id'] == q['id'] or q['id'] == 'todas':
                t['ligada'] = str(q.get('ligada')).lower() in ('1', 'true', 'sim')
                if t['ligada']:
                    _exige(e['alvo'] for e in t['estados'])
        _salva(d)
    return _job(_reaplicar, 'turning swaps on or off', grava)


def r_apagar(_, q):
    def grava():
        _exige(())
        d = _carrega()
        d['trocas'] = [t for t in d['trocas'] if t['id'] != q['id']]
        _salva(d)
    return _job(_reaplicar, 'deleting a swap', grava)


def r_perguntar(_, q):
    """The same question with the swaps on and without them."""
    texto = (q.get('texto') or '').strip()
    if not texto:
        pv.fim('Write the question.')
    with trabalho.reserva('Troca', 'question with and without the swaps'):
        d = _carrega()
        com = _resp(texto, 40)
        if any(t.get('ligada') for t in d['trocas']):
            _aplicar(d, so=[])
            try:
                sem = _resp(texto, 40)
            finally:
                _aplicar(d)
        else:
            sem = com
        return {'com': com, 'sem': sem, 'mudou': com != sem}


def r_bateria(_, q):
    texto = (q.get('texto') or '').strip()

    def grava():
        d = _carrega()
        if q.get('tirar'):
            d['bateria'] = [p for p in d['bateria'] if p != q['tirar']]
        elif texto and texto not in d['bateria']:
            d['bateria'].append(texto)
        _salva(d)
    return _job(_reaplicar, 'measuring the control set', grava)


def rotas():
    return {'troca_estado': r_estado, 'troca_criar': r_criar, 'troca_ligar': r_ligar, 'troca_apagar': r_apagar,
            'troca_perguntar': r_perguntar, 'troca_bateria': r_bateria}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'troca_estado'})
