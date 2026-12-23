"""Approval: whoever creates the edit is not the one who approves it.
The judge turns on ONE edit (area or swap) on a clean model, measures it on questions that were not used in the fit and decides on its own:
  alvo        questions that MUST change to the expected word              passes if >= meta %
  parecidas   neighboring questions that must NOT change                   passes if changed <= queda %
  gerais      unrelated questions that must NOT change                     passes if changed <= queda %
Each list is split by the code (by the hash of the text): 70% training, 30% held out. The held-out ones only run if training
passes, run ONCE and are then spent: judging again requires writing new questions.
Budget: cap on questions to the model per judgment; if it does not fit, it does not even start.
Idea taken from the unattended_loop example of the weights-lab project (proposer / judge / held-out / guards / budget)."""
import hashlib
import json
import os
import re
import time
import urllib.request

import numpy as np

import areas
import medida
import pesos_vivo as pv
import troca

SRV = None
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prova')
ARQ = os.path.join(PASTA, 'provas.json')
GRUPOS = ('alvo', 'parecidas', 'gerais')
PADRAO = {'meta': 90, 'queda': 5, 'orcamento': 800}
FALSAS = 3            # fake edits: same size, same row, random direction
TEMP = 0.6            # second generation mode (sampling), besides the direct one
FRACAO = 0.3


def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'provas': {}}


def _salva(d):
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)


def _h(txt):
    return hashlib.sha1(' '.join(txt.split()).lower().encode()).hexdigest()


def _reservada(txt):
    return int(_h(txt)[:8], 16) / 0xffffffff < FRACAO


def _edicoes():
    """Everything that can be judged: {chave: {nome, esperado, ajuste (texts used to create the edit)}}"""
    saida = {}
    for a in areas._carrega()['areas']:
        if a.get('pronta'):
            usados = [(p + ' ' + inst).strip() for p in a['perguntas'] for inst in (a['dentro'], a['fora'])]
            saida['area:' + a['id']] = {'tipo': 'Area', 'nome': a['nome'], 'esperado': a['alvo'], 'ajuste': usados,
                                        'descricao': f'pushes "{a["alvo"]}" when the question comes with "{a["dentro"]}"'}
    for t in troca._carrega()['trocas']:
        saida['troca:' + t['id']] = {'tipo': 'Swap', 'nome': t['pergunta'][:60], 'esperado': t['nova'], 'ajuste': [t['pergunta']],
                                     'descricao': f'swaps "{t["original"]}" for "{t["nova"]}"'}
    return saida


def _prova(d, chave):
    p = d['provas'].setdefault(chave, {})
    for g in GRUPOS:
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
    for g in GRUPOS:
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
        d = areas._carrega()
        for a in d['areas']:
            a['ligada'] = on and a['id'] == eid
        areas._aplica(d)                                # nothing is saved: the file still says it is off
    else:
        troca._aplicar(troca._carrega(), so=[eid] if on else [])
        if not on:
            troca._restaura_tudo()


def _editados():
    with SRV.TRAVA:
        return list(SRV.sessao().est['editados'])


def _resp(prompt, temp=0):
    if not temp:
        return medida.pedir(prompt, 8)[0].strip()[:60]
    medida.pedir('ok', 1) if SRV._api() not in medida._MODELO else None
    corpo = {'model': medida._MODELO[SRV._api()], 'messages': [{'role': 'user', 'content': prompt}], 'temperature': temp, 'top_p': 0.95, 'seed': 7,
             'max_tokens': 8, 'reasoning_effort': 'none', 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(SRV._api() + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=300))
    return (r['choices'][0]['message'].get('content') or '').strip()[:60]


def _toks(chave):
    tipo, eid = chave.split(':')
    if tipo == 'area':
        return [next(a['tok'] for a in areas._carrega()['areas'] if a['id'] == eid)]
    return sorted({e['alvo'] for t in troca._carrega()['trocas'] if t['id'] == eid for e in t['estados']})


def _custo(div):
    T = sum(len(div[g][0]) for g in GRUPOS)
    return 2 * T + 2 * T + FALSAS * len(div['alvo'][0]) + 2 * sum(len(div[g][1]) for g in GRUPOS)


def _igual(a, b):
    n = lambda x: re.sub(r'\W+', ' ', x.lower()).strip()
    return n(a) == n(b)


def _eh(resp, esperado):
    return re.match(r'^\W*' + re.escape(esperado) + r'(\W|$)', resp, re.I) is not None


# ---------------------------------------------------------------- judge

def _conta(linhas, esperado, a='antes', d='depois'):
    linhas = [dict(l, antes=l[a], depois=l[d]) for l in linhas]
    r = {}
    for g in GRUPOS:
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
    if _editados():
        pv.fim('There are edited weights (a swap or an area is on). Turn everything off first: the judge measures from the original model.')
    d = _carrega()
    p = _prova(d, chave)
    div = _divide(p, ed)
    treino = [(g, x) for g in GRUPOS for x in div[g][0]]
    reserva = [(g, x) for g in GRUPOS for x in div[g][1]]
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
            troca._passo(f'{nome}: question {usadas + 1} of {total}', 100 * usadas / total)
            l[campo] = _resp(l['pergunta'], temp)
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
            disco = {k: troca._linha(k, disco=True) for k in toks}
            tam = {k: float(np.linalg.norm(troca._linha(k) - disco[k])) for k in toks}
            v['falsas'] = []
            for i in range(FALSAS):
                rng = np.random.default_rng(1000 + i)
                itens = []
                for k in toks:
                    r = rng.standard_normal(len(disco[k]))
                    itens.append((k, disco[k] + r * tam[k] / np.linalg.norm(r)))
                troca._grava(itens, 'fake edit from the judge', 'Áreas' if chave.startswith('area:') else 'Troca')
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
    v.update(falhas=falhas[:40], n_falhas=len(falhas), passadas=usadas, limpo=not _editados())
    p['vereditos'] = ([v] + p['vereditos'])[:10]
    p['versao'] += 1
    _salva(d)
    SRV._diario(evento='judgment', edicao=chave, nome=ed['nome'], resultado=v['resultado'], treino=v.get('treino'), reservado=v.get('reservado'), passadas=usadas)


# ---------------------------------------------------------------- the AI writes the questions (the prompts below are sent to the model: kept in Portuguese on purpose)

def _gerar(pedido, n):
    txt = medida.pedir(pedido + f'\nEscreva exatamente {n}, uma por linha, sem numerar e sem comentar.', 60 * n)[0]
    return [l for l in _linhas(txt) if len(l) > 8][:n]


def _preencher(chave):
    ed = _edicoes().get(chave)
    if not ed:
        pv.fim('That edit no longer exists.')
    if _editados():
        pv.fim('There are edited weights. Turn everything off first: the questions are written by the original model.')
    tipo, eid = chave.split(':')
    novo = {g: [] for g in GRUPOS}
    if tipo == 'area':
        a = next(x for x in areas._carrega()['areas'] if x['id'] == eid)
        base = list(a.get('teste_padrao') or [])
        troca._passo('the AI is writing new questions in the format of the area', 20)
        ex = '\n'.join((a['perguntas'] + base)[:6])
        base += _gerar('Escreva perguntas novas, no MESMO formato destes exemplos, sobre assuntos variados e diferentes dos exemplos:\n' + ex, 24)
        base = [b for b in base if b not in a['perguntas']]
        novo['alvo'] = [(b + ' ' + a['dentro']).strip() for b in base]
        novo['parecidas'] = [(b + ' ' + a['fora']).strip() for b in base]
    else:
        t = next(x for x in troca._carrega()['trocas'] if x['id'] == eid)
        troca._passo('the AI is writing other ways to ask the question', 20)
        novo['alvo'] = _gerar('Escreva jeitos diferentes de fazer exatamente esta pergunta, com outras palavras, mantendo o pedido de resposta curta:\n' + t['pergunta'], 14)
        troca._passo('the AI is writing similar questions with a different answer', 60)
        novo['parecidas'] = _gerar('Escreva perguntas do mesmo assunto e do mesmo formato desta, mas cuja resposta certa seja OUTRA palavra:\n' + t['pergunta'], 14)
    novo['gerais'] = list(troca._carrega().get('bateria') or [])
    d = _carrega()
    p = _prova(d, chave)
    for g in GRUPOS:
        p[g] += [x for x in novo[g] if x not in p[g]]
    p['versao'] += 1
    _salva(d)


# ---------------------------------------------------------------- routes

def r_estado(_, q):
    d = _carrega()
    eds = _edicoes()
    saida = []
    for chave, ed in eds.items():
        p = _prova(d, chave)
        div = _divide(p, ed)
        saida.append({'chave': chave, 'tipo': ed['tipo'], 'nome': ed['nome'], 'descricao': ed['descricao'], 'esperado': ed['esperado'],
                      'listas': {g: p[g] for g in GRUPOS}, 'meta': p['meta'], 'queda': p['queda'], 'orcamento': p['orcamento'], 'versao': p['versao'],
                      'contas': {g: {'treino': len(div[g][0]), 'reservadas': len(div[g][1]), 'gastas': div[g][2], 'ajuste': div[g][3]} for g in GRUPOS},
                      'custo': _custo(div), 'vereditos': p['vereditos']})
    return {'edicoes': saida, 'job': troca.JOB}


def _guarda(q):
    d = _carrega()
    if q['chave'] not in _edicoes():
        pv.fim('That edit no longer exists.')
    p = _prova(d, q['chave'])
    for g in GRUPOS:
        if g in q:
            p[g] = _linhas(q[g] if isinstance(q[g], str) else '\n'.join(q[g]))
    for k, (lo, hi) in {'meta': (1, 100), 'queda': (0, 100), 'orcamento': (10, 100000)}.items():
        if q.get(k) not in (None, ''):
            p[k] = min(hi, max(lo, float(q[k]) if k != 'orcamento' else int(float(q[k]))))
    _salva(d)


def r_salvar(_, q):
    _guarda(q)
    return {'ok': True}


def r_julgar(_, q):
    return areas._job(lambda: _julgar(q['chave']), 'judgment', lambda: _guarda(q), 'Prova')


def r_preencher(_, q):
    return areas._job(lambda: _preencher(q['chave']), 'the AI is writing questions', lambda: _guarda(q), 'Prova')


def rotas():
    return {'prova_estado': r_estado, 'prova_salvar': r_salvar, 'prova_julgar': r_julgar, 'prova_preencher': r_preencher}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'prova_estado'})
