"""Recipes: ready-made edits, taken from third-party work, that turn on and off with one click and have their own measurement.
calma   Calmer-Qwen3.8-Flash-Next (Xananthium): removes from the output of the shared expert of layers 44 and 45 the strongest direction
        of layer 45 (W = W - d d^T W, d = first left singular vector of W45). There the model spent 35% fewer thinking tokens on 4 questions.
Measurement: the same questions, with thinking, on the original model, with the recipe and with a control (same math, random direction).
Counts generated tokens, whether the answer was right and whether it hit the limit."""
import json
import os
import re
import time
import urllib.request

import numpy as np

import areas
import medida
import pesos_vivo as pv
import posse
import trabalho
import troca

SRV = None
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'receitas')
ARQ = os.path.join(PASTA, 'receitas.json')
NOTA = 'receita: '
RECEITAS = {
    'calma': {'nome': 'Think less before answering',
              'fonte': 'Calmer-Qwen3.8-Flash-Next (Xananthium), made on this same model',
              'faz': 'Removes one direction from the output of the shared expert of layers 44 and 45. In the original work the model spent 35% fewer tokens thinking, with the same correct answers, on 4 questions.',
              'fonte_dir': 'blk.45.ffn_down_shexp.weight', 'alvos': ['blk.44.ffn_down_shexp.weight', 'blk.45.ffn_down_shexp.weight']},
}
# Questions sent to the model: kept in Portuguese on purpose (the measurements depend on them).
PERGUNTAS = ['Um trem sai às 14h10 e chega às 17h45. Quantos minutos dura a viagem? => 215',
             'Quanto é 17 × 23 + 49? => 440',
             'Ana tem o triplo da idade de Bia. Daqui a 10 anos, Ana terá o dobro da idade de Bia. Quantos anos Ana tem hoje? => 30',
             'Quantos números primos existem entre 50 e 80? => 7',
             'Um retângulo tem perímetro 46 e um dos lados mede 8. Qual é a área? => 120',
             'Qual é o resto da divisão de 2 elevado a 20 por 7? => 4']


def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _salva(d):
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)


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


def _poe(rid, on, acaso=None):
    """Turns the recipe on (or off). acaso = seed: the same math with an arbitrary direction (control)."""
    r, info = RECEITAS[rid], {}
    with SRV.TRAVA:
        s = SRV.sessao()
        for nome in r['alvos'] if on else []:
            posse.exigir(s, 'Receitas', nome)
        for nome in r['alvos']:
            posse.devolver(s, 'Receitas', nome)
        if not on:
            return info
        d = _direcao(s, rid, acaso)
        for nome in r['alvos']:
            W = _matriz(s, nome)
            novo = (W - np.outer(d, d @ W)).astype(np.float32).ravel()
            posse.tomar(s, 'Receitas', nome)
            pv.percorrer(s, nome, None, None, lambda x, novo=novo: novo.copy())
            s.marcar(nome, NOTA + rid + (' (controle ao acaso)' if acaso is not None else ''))
            t, _ = s.tensor(nome)
            real = np.array(pv.ler_faixa(s, nome, 0, t['n']), np.float64).reshape(W.shape)
            info[nome] = {'mudou_pct': round(100 * float(np.linalg.norm(real - W) / np.linalg.norm(W)), 2),
                          'sobra_pct': round(100 * float(np.linalg.norm(d @ real) / max(1e-12, np.linalg.norm(d @ W))), 2)}
    return info


def _ligada(rid):
    with SRV.TRAVA:
        ed = SRV.sessao().est['editados']
    return all(any((NOTA + rid) in x and 'controle' not in x for x in ed.get(n, [])[-1:]) for n in RECEITAS[rid]['alvos'])


def _pensa(pergunta, limite):
    medida.pedir('ok', 1) if SRV._api() not in medida._MODELO else None
    corpo = {'model': medida._MODELO[SRV._api()], 'messages': [{'role': 'user', 'content': pergunta + ' Termine com o número da resposta.'}],
             'temperature': 0, 'seed': 7, 'max_tokens': limite, 'reasoning_effort': 'medium', 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(SRV._api() + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=1800))
    c = r['choices'][0]
    txt = c['message'].get('content') or ''
    nums = re.findall(r'-?\d+(?:[.,]\d+)?', txt.replace('.', '') if re.search(r'\d\.\d{3}', txt) else txt)
    return {'tokens': int(r.get('usage', {}).get('completion_tokens', 0)), 'limite': c.get('finish_reason') == 'length',
            'resposta': txt.strip()[-160:], 'ultimo': nums[-1] if nums else ''}


def _medir(rid, linhas, limite):
    if any(NOTA not in x for v in _editados().values() for x in v[-1:]):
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
            x = _poe(rid, on, acaso)
            if nome == 'receita':
                info = x
            for it in itens:
                troca._passo(f'{nome}: question {k % len(itens) + 1} of {len(itens)} (thinking, up to {limite} tokens)', 100 * k / total)
                r = _pensa(it['pergunta'], limite)
                try:
                    r['certo'] = abs(float(r['ultimo'].replace(',', '.')) - float(it['gabarito'].replace(',', '.'))) < 1e-6
                except ValueError:
                    r['certo'] = False
                it[nome] = r
                k += 1
    finally:
        _poe(rid, era)
    res = {b[0]: {'tokens': sum(it[b[0]]['tokens'] for it in itens if b[0] in it), 'certas': sum(1 for it in itens if it.get(b[0], {}).get('certo')),
                  'limite': sum(1 for it in itens if it.get(b[0], {}).get('limite'))} for b in bracos}
    d = _carrega()
    d.setdefault(rid, {})['medida'] = {'quando': time.strftime('%d/%m %H:%M'), 'limite': limite, 'itens': itens, 'resumo': res, 'edicao': info, 'n': len(itens)}
    d[rid]['perguntas'] = linhas
    _salva(d)
    SRV._diario(evento='recipe measured', receita=rid, resumo=res)


def _editados():
    with SRV.TRAVA:
        return dict(SRV.sessao().est['editados'])


def r_estado(_, q):
    d = _carrega()
    return {'receitas': [dict(r, id=rid, ligada=_ligada(rid), medida=d.get(rid, {}).get('medida'), perguntas=d.get(rid, {}).get('perguntas') or PERGUNTAS,
                              edicao=d.get(rid, {}).get('edicao')) for rid, r in RECEITAS.items()], 'job': troca.JOB}


def r_ligar(_, q):
    rid, on = q['id'], bool(q.get('ligada'))
    with trabalho.reserva('Receitas', 'turning a recipe on or off'):
        info = _poe(rid, on)
        if on:
            d = _carrega()
            d.setdefault(rid, {})['edicao'] = info
            _salva(d)
    SRV._diario(evento='recipe on' if on else 'recipe off', receita=rid, edicao=info)
    return {'ok': True, 'edicao': info}


def r_medir(_, q):
    linhas = [l.strip() for l in (q.get('perguntas') or []) if l.strip()]
    limite = max(200, min(20000, int(q.get('limite') or 2500)))
    return areas._job(lambda: _medir(q['id'], linhas, limite), 'measuring the recipe', quem='Receitas')


def rotas():
    return {'receitas_estado': r_estado, 'receitas_ligar': r_ligar, 'receitas_medir': r_medir}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'receitas_estado'})
