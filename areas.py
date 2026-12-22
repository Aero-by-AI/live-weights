"""Areas: instead of editing one question, edit a REGION of the state space.
The owner gives pairs of questions (the same question with the instruction that puts it inside the area and with the one that leaves it outside).
The code reads the final states, finds the direction of the area, and computes ONE edit in the output matrix that pushes a word only inside it:
    a = (K K^T + lam C)^-1 K y      (K = measured states, y = 1 inside and 0 outside, C = states to protect, shrunk)
    row(word) += beta * a
Tested: 8 measured pairs, 30 of 30 new pairs changed inside, 0 of 30 outside."""
import glob
import json
import os
import threading
import time

import numpy as np

import medida
import pesos_vivo as pv
import troca

SRV = None
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'areas')
ARQ = os.path.join(PASTA, 'areas.json')
LAM, RHO = 0.1, 0.3


def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'areas': [], 'seq': 0}


def _salva(d):
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)


def _vetor(a):
    return np.load(os.path.join(PASTA, a['id'] + '_a.npy'))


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
    return np.array([np.load(f) for f in sorted(glob.glob(os.path.join(troca.PASTA, 'estados', 'b_*.npy')))])


def _ver(prompt, alvo_txt):
    """(first word of the answer, lead of the top token over the target word, or None if it is not in the top 20)"""
    txt, toks = medida.pedir(prompt, 6)
    if not toks:
        return '', None
    top = dict(toks[0][2])
    top.setdefault(toks[0][0], toks[0][1])
    return txt.strip()[:40], (max(top.values()) - top[alvo_txt]) if alvo_txt in top else None


# ---------------------------------------------------------------- apply what is on

def _aplica(d):
    """Sets the rows of the target words to exactly disk + sum of the areas that are on."""
    soma, toks = {}, set()
    for a in d['areas']:
        if not a.get('pronta'):
            continue
        toks.add(a['tok'])
        if a.get('ligada'):
            soma[a['tok']] = soma.get(a['tok'], 0) + a['beta'] * _vetor(a)
    tr = troca._carrega()
    if not soma and not any(t.get('ligada') for t in tr['trocas']):
        troca._restaura_tudo()
        return
    itens = [(t, troca._linha(t, disco=True) + soma.get(t, 0)) for t in toks]
    if itens:
        troca._grava(itens, 'areas on: ' + ', '.join(a['nome'] for a in d['areas'] if a.get('ligada')) if soma else None)


def _ligada_de_verdade(a):
    """Checks in memory: does the row of the word really carry the edit of this area?"""
    v = a['beta'] * _vetor(a)
    dif = troca._linha(a['tok']) - troca._linha(a['tok'], disco=True)
    return float(dif @ v) / float(v @ v) > 0.5


def _job(fn):
    def roda():
        with troca.FILA:
            troca.JOB.update(rodando=True, erro='', pct=0, fim='')
            try:
                fn()
                troca.JOB['fim'] = time.strftime('%H:%M:%S')
            except SystemExit as e:
                troca.JOB['erro'] = getattr(e, 'msg', None) or str(e) or 'error'
            except Exception as e:
                troca.JOB['erro'] = f'{type(e).__name__}: {e}'
            finally:
                try:
                    _aplica(_carrega())
                except Exception as e:
                    troca.JOB['erro'] = (troca.JOB['erro'] + ' | ' if troca.JOB['erro'] else '') + f'while reapplying: {e}'
                troca.JOB['rodando'] = False
                troca._passo('')
    if troca.JOB['rodando']:
        pv.fim('A job is already running; wait for it to finish.')
    threading.Thread(target=roda, daemon=True).start()
    return {'ok': True}


def _limpo():
    with SRV.TRAVA:
        if SRV.sessao().est['editados']:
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
    np.save(os.path.join(PASTA, a['id'] + '_a.npy'), vet)
    mg = max([x for x in margens if x is not None] or [12.0])
    a['beta'] = 1.5 * mg / max(0.05, min(dentro))
    cos = lambda X, Y: float(np.mean([(x @ y) / np.linalg.norm(x) / np.linalg.norm(y) for x in X for y in Y]))
    a['medidas'] = {'pares': n, 'fronteira': f'{acertos} of {2 * n}', 'dentro_min': round(min(dentro), 2), 'dentro_media': round(float(np.mean(dentro)), 2),
                    'fora_max': round(max(abs(x) for x in fora), 2), 'fundo_max': round(float(np.abs(fundo @ vet).max()) if len(fundo) else 0, 3),
                    'semelhanca_dentro_fora': round(cos(HD, HF), 2), 'semelhanca_dentro': round(cos(HD, HD), 2), 'vantagem_max': round(mg, 1)}
    a['pronta'] = True


def _criar(a):
    _limpo()
    d = _carrega()
    alvo = troca._tok(a['alvo'])
    a['tok'], a['alvo_txt'] = int(alvo[0]), a['alvo']
    if len(alvo) != 1:
        pv.fim(f'The word "{a["alvo"]}" has {len(alvo)} tokens; use a single-token word (e.g. B, Yes, House, Rome).')
    HD, HF, margens = [], [], []
    total = 2 * len(a['perguntas'])
    for i, p in enumerate(a['perguntas']):
        for lado, inst, H in ((1, a['dentro'], HD), (0, a['fora'], HF)):
            k = 2 * i + (1 - lado)
            prompt = (p + ' ' + inst).strip()
            troca._passo(f'reading state {k + 1} of {total}: {prompt[:70]}', 100 * k / total)
            resp, mg = _ver(prompt, a['alvo'])
            if lado:
                margens.append(mg)
            h, ref, ref_txt, erro = troca.medir(prompt, 0, lambda f, k=k: troca._passo(troca.JOB['passo'], 100 * (k + f) / total))
            eid = f'a_{a["id"]}_{i}_{"d" if lado else "f"}'
            troca._guarda_estado(eid, h, {'pergunta': prompt, 'pos': 0, 'ref_txt': ref_txt, 'resposta': resp, 'grupo': a['nome'] + (': inside' if lado else ': outside')})
            H.append(h)
    troca._passo('computing the edit of the area', 99)
    _ajusta(a, np.array(HD), np.array(HF), margens)
    d = _carrega()
    d['areas'].append(a)
    _salva(d)
    SRV._diario(evento='area created', nome=a['nome'], medidas=a['medidas'])


def _testar(aid, perguntas):
    d = _carrega()
    a = next(x for x in d['areas'] if x['id'] == aid)
    era = {x['id']: x.get('ligada') for x in d['areas']}
    linhas = []

    def passada(chave, ini):
        for i, p in enumerate(perguntas):
            troca._passo(f'{chave}: question {i + 1} of {len(perguntas)}', ini + 50 * i / len(perguntas))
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
        d = _carrega()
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
        _salva(d)


# ---------------------------------------------------------------- routes

def r_estado(_, q):
    d = _carrega()
    mudou = False
    for a in d['areas']:
        if a.get('pronta') and not troca.JOB['rodando']:
            try:
                real = _ligada_de_verdade(a)
            except BaseException:
                continue
            if bool(a.get('ligada')) != real:
                a['ligada'], mudou = real, True
    if mudou:
        _salva(d)
    return {'areas': d['areas'], 'job': troca.JOB, 'fundo': len(glob.glob(os.path.join(troca.PASTA, 'estados', 'b_*.npy')))}


def r_criar(_, q):
    nome, dentro, fora, alvo = [(q.get(k) or '').strip() for k in ('nome', 'dentro', 'fora', 'alvo')]
    perguntas = [p.strip() for p in (q.get('perguntas') or []) if p.strip()]
    if not nome or not dentro or not alvo:
        pv.fim('Fill in the name, the instruction that puts a question inside the area and the word to push.')
    if len(perguntas) < 4:
        pv.fim('Write at least 4 questions (8 works well). Each question takes 3 minutes to measure.')
    d = _carrega()
    d['seq'] += 1
    _salva(d)
    a = {'id': f'ar{d["seq"]}', 'nome': nome, 'dentro': dentro, 'fora': fora, 'alvo': alvo, 'perguntas': perguntas, 'ligada': False, 'criado': time.strftime('%d/%m %H:%M')}
    return _job(lambda: _criar(a))


def r_ligar(_, q):
    if troca.JOB['rodando']:
        pv.fim('A job is running; wait for it to finish.')
    d = _carrega()
    liga = bool(q.get('ligada'))
    if liga and any(t.get('ligada') for t in troca._carrega()['trocas']):
        pv.fim('An answer swap is on. For now swaps and areas cannot be on together: turn the swaps off first.')
    for a in d['areas']:
        if a['id'] == q['id']:
            a['ligada'] = liga
    with troca.FILA:
        _aplica(d)
    _salva(d)
    return {'ok': True}


def r_apagar(_, q):
    if troca.JOB['rodando']:
        pv.fim('A job is running; wait for it to finish.')
    d = _carrega()
    d['areas'] = [a for a in d['areas'] if a['id'] != q['id']]
    with troca.FILA:
        _aplica(d)
    _salva(d)
    for f in glob.glob(os.path.join(troca.PASTA, 'estados', f'a_{q["id"]}_*')) + glob.glob(os.path.join(PASTA, q['id'] + '_a.npy')):
        os.remove(f)
    return {'ok': True}


def r_testar(_, q):
    perguntas = [p.strip() for p in (q.get('perguntas') or []) if p.strip()]
    if not perguntas:
        pv.fim('Write the test questions, one per line.')
    if any(t.get('ligada') for t in troca._carrega()['trocas']):
        pv.fim('An answer swap is on: turn it off before testing the area.')
    return _job(lambda: _testar(q['id'], perguntas))


def rotas():
    return {'areas_estado': r_estado, 'areas_criar': r_criar, 'areas_ligar': r_ligar, 'areas_apagar': r_apagar, 'areas_testar': r_testar}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'areas_estado'})
