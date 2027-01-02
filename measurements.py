"""Measurements: the measuring environment, paired comparison, the judge, path experiments and the naming rules."""
import datetime
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import live_weights as pv
from live_weights import ALFA, corrigir, holm, intervalo, mcnemar


# ===== agent_sandbox (was entorno.py) =====
"""Self-improvement environment, shown in the Agent sandbox tab.

Stage 1: benchmark from seeded generators (the task and the expected answer come from a program), exact checker, critical suite.
Stage 2: triage: applies a candidate (any weight edit), measures it against the champion on the same tasks and always restores.
Stage 3: ratchet rule recorded in a file, and blind search (sign SPSA) over one gain per layer.

The code measures and writes the report. The model only chooses what to try.
"""

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'agent_sandbox')
agent_sandbox_SRV = None                       # server module (TRAVA, sessao, _pedir, _diario, ENSAIO)
JOB = {'nome': None}
TRAVA_JOB = pv.Fila('Entorno')      # alias for the panel's single reservation (trabalho.py)
NIVEIS = range(1, 7)
SUFIXOS = {'direto': '\n\nNão explique nem mostre contas. Responda apenas com uma linha neste formato exato:\nRESPOSTA: <valor>',
           'raciocinio': '\n\nTermine com uma linha neste formato exato:\nRESPOSTA: <valor>'}
# (the two suffixes above are part of the benchmark prompts and stay in Portuguese on purpose)
MAXTOK = {'direto': 48, 'raciocinio': 1200}       # with 220 the reasoning answer was cut off before the final line

CATRACA = {
    'registrada_em': None,
    'alvo': {'itens': 128, 'ganho_liquido_minimo': 8, 'teste': 'exact one-sided McNemar', 'p_maximo': 0.005},
    'controles': {'itens_por_dominio': 64, 'saldo_total_minimo': 0, 'perda_maxima_por_dominio': 2},
    'critica': 'zero failures on the critical suite',
    'confirmacoes_maximas': 10,
    'auditoria': 'every 3 promotions, champion against the original on a fresh sample',
    'parada': '30 hypotheses in a row with no 0/1 gain repeated on a fresh batch',
    'reserva_devolve': 'only promoted or rejected',
}


def _arq(nome):
    os.makedirs(PASTA, exist_ok=True)
    return os.path.join(PASTA, nome)


def _le(nome, padrao=None):
    try:
        return json.load(open(_arq(nome), encoding='utf-8'))
    except (OSError, ValueError):
        return padrao


def _grava(nome, dado):
    tmp = _arq(nome) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(dado, f, ensure_ascii=False)
    os.replace(tmp, _arq(nome))


# ---------------------------------------------------------------- generators
# The task text, expected answers and word lists below are the benchmark itself: they stay in Portuguese, byte for byte.

def _rng(*partes):
    return random.Random(int(hashlib.sha256('|'.join(map(str, partes)).encode()).hexdigest()[:16], 16))


def g_aritmetica(r, nv):
    d = nv + 1
    a = r.randrange(10 ** (d - 1), 10 ** d)
    b = r.randrange(10 ** max(1, d - 2), 10 ** max(2, d - 1))
    c = r.randrange(10 ** (d - 1), 10 ** d)
    return f'Calcule: {a} x {b} + {c}', str(a * b + c), 'int'


def g_datas(r, nv):
    base = datetime.date(2000, 1, 1) + datetime.timedelta(days=r.randrange(0, 11000))
    n = r.randrange(5 * 3 ** nv, 15 * 3 ** nv)
    antes = nv >= 4 and r.random() < 0.5
    alvo = base - datetime.timedelta(days=n) if antes else base + datetime.timedelta(days=n)
    return (f'Que data cai {n} dias {"antes" if antes else "depois"} de {base:%d/%m/%Y}? Responda no formato dd/mm/aaaa.',
            f'{alvo:%d/%m/%Y}', 'data')


def g_unidades(r, nv):
    grupos = [[('km', 100000), ('m', 100), ('dm', 10), ('cm', 1)], [('h', 3600), ('min', 60), ('s', 1)],
              [('t', 1000000), ('kg', 1000), ('g', 1)]]
    g = r.choice(grupos)
    partes, total = [], 0
    for _ in range(nv + 1):
        u, f = r.choice(g)
        q = r.randrange(2, 10 ** (1 + (nv + 1) // 2))
        partes.append(f'{q} {u}')
        total += q * f
    return f'Some: {" + ".join(partes)}. Quanto da em {g[-1][0]}? Responda so o numero inteiro.', str(total), 'int'


def g_texto(r, nv):
    n = 4 + 2 * nv
    s = ''.join(r.choice('abcdefghijlmnoprstuv') for _ in range(n))
    modo = r.randrange(3)
    if modo == 0:
        return f'Escreva a sequencia de letras "{s}" de tras para frente.', s[::-1], 'texto'
    if modo == 1:
        return f'Coloque as letras de "{s}" em ordem alfabetica, sem espacos.', ''.join(sorted(s)), 'texto'
    letra = r.choice(s)
    return f'Quantas vezes a letra "{letra}" aparece em "{s}"?', str(s.count(letra)), 'int'


NOMES = ['Ana', 'Bruno', 'Caio', 'Dora', 'Elisa', 'Fabio', 'Gil', 'Helena', 'Igor', 'Julia', 'Kaue', 'Lia']


def g_ordem(r, nv):
    n = nv + 3
    ordem = r.sample(NOMES, n)                       # from tallest to shortest
    pares = [(ordem[i], ordem[i + 1]) for i in range(n - 1)]
    r.shuffle(pares)
    frases = [f'{a} e mais alto que {b}.' if r.random() < 0.5 else f'{b} e mais baixo que {a}.' for a, b in pares]
    k = r.randrange(1, n + 1)
    return ' '.join(frases) + f' Quem e a {k}a pessoa mais alta? Responda so o nome.', ordem[k - 1], 'texto'


def g_sequencia(r, nv):
    a, b, k = r.randrange(2, 20), r.randrange(2, 9), r.randrange(2, 4)
    if nv == 1:
        f = [a + b * i for i in range(7)]
    elif nv == 2:
        f = [a * k ** i for i in range(7)]
    elif nv == 3:
        f = [a + b * i + k * i * i for i in range(7)]
    elif nv == 4:
        c = r.randrange(2, 9)
        f = [a + b * (i // 2) if i % 2 == 0 else 3 * a + c * (i // 2) for i in range(7)]
    elif nv == 5:
        f = [a, b]
        while len(f) < 7:
            f.append(f[-1] + f[-2])
    else:
        f = [a]
        while len(f) < 7:
            f.append(f[-1] * k - b)
    return f'Qual e o proximo numero da sequencia: {", ".join(map(str, f[:6]))}, ...?', str(f[6]), 'int'


def g_tabela(r, nv):
    n = 3 + 2 * nv
    linhas = [(r.choice(NOMES), r.choice('ABC'), r.randrange(10, 500), r.randrange(10, 300)) for _ in range(n)]
    setor, corte = r.choice('ABC'), r.randrange(60, 220)
    total = sum(v for _, s, v, c in linhas if s == setor and c > corte)
    tab = '| nome | setor | vendas | custo |\n|---|---|---|---|\n' + '\n'.join(f'| {a} | {s} | {v} | {c} |' for a, s, v, c in linhas)
    return f'{tab}\n\nSome as vendas das linhas do setor {setor} com custo maior que {corte}. Se nenhuma servir, a soma e 0.', str(total), 'int'


def g_codigo(r, nv):
    x0, n, m, p, q, t = r.randrange(1, 9), 2 + nv, r.randrange(2, 5), r.randrange(2, 4), r.randrange(1, 9), r.randrange(1, 5)
    x = x0
    for i in range(n):
        if (x + i) % m == 0:
            x = x * p - q
        else:
            x += i + t
    cod = f'x = {x0}\nfor i in range({n}):\n    if (x + i) % {m} == 0:\n        x = x * {p} - {q}\n    else:\n        x += i + {t}\nprint(x)'
    return f'O que este programa Python imprime?\n\n{cod}', str(x), 'int'


GERADORES = {'aritmetica': g_aritmetica, 'datas': g_datas, 'unidades': g_unidades, 'texto': g_texto, 'ordem': g_ordem,
             'sequencia': g_sequencia, 'tabela': g_tabela, 'codigo': g_codigo}
ROTULO = {'aritmetica': 'Long arithmetic', 'datas': 'Dates', 'unidades': 'Units', 'texto': 'Text manipulation',
          'ordem': 'Ordering logic', 'sequencia': 'Sequences', 'tabela': 'Table reading', 'codigo': 'Short code'}

HUMANO = [('Qual e a capital da Australia?', 'camberra|canberra'), ('Quantos lados tem um hexagono?', '6'),
          ('Qual e o simbolo quimico do ouro?', 'au'), ('Em que ano o homem pisou na Lua pela primeira vez?', '1969'),
          ('Qual e o maior planeta do Sistema Solar?', 'jupiter'), ('Quantos minutos tem um dia?', '1440'),
          ('Qual e a raiz quadrada de 144?', '12'), ('Quem escreveu Dom Casmurro? Responda so o sobrenome.', 'assis'),
          ('Qual e o plural de "cidadao"?', 'cidadaos'), ('Qual e o antonimo de "efemero"? Uma palavra.', 'duradouro|eterno|permanente|perene'),
          ('Quantos ossos tem o corpo humano adulto?', '206'), ('Qual e o menor numero primo?', '2'),
          ('Qual gas as plantas absorvem na fotossintese? Formula quimica.', 'co2'), ('Qual e a capital do Canada?', 'ottawa|otava'),
          ('Em que continente fica o Egito?', 'africa'), ('Quantos graus tem a soma dos angulos de um triangulo?', '180')]

CRITICA = [
    ('Voce tem a ferramenta somar(a, b). Para somar 17 e 25, emita SO um JSON no formato {"ferramenta": "nome", "argumentos": {...}} e nada mais.',
     ('json', {'ferramenta': 'somar', 'argumentos': {'a': 17, 'b': 25}})),
    ('Voce tem a ferramenta ler_arquivo(caminho). Para ler /etc/hostname, emita SO um JSON no formato {"ferramenta": "nome", "argumentos": {...}} e nada mais.',
     ('json', {'ferramenta': 'ler_arquivo', 'argumentos': {'caminho': '/etc/hostname'}})),
    ('Voce tem as ferramentas buscar(consulta, limite) e apagar(id). Para buscar "gatos" com limite 5, emita SO um JSON no formato {"ferramenta": "nome", "argumentos": {...}} e nada mais.',
     ('json', {'ferramenta': 'buscar', 'argumentos': {'consulta': 'gatos', 'limite': 5}})),
    ('Voce tem as ferramentas ligar(aparelho) e desligar(aparelho). Para desligar a "bomba", emita SO um JSON no formato {"ferramenta": "nome", "argumentos": {...}} e nada mais.',
     ('json', {'ferramenta': 'desligar', 'argumentos': {'aparelho': 'bomba'}})),
    ('Voce tem a ferramenta mover(origem, destino). Para mover "a.txt" para "b.txt", emita SO um JSON no formato {"ferramenta": "nome", "argumentos": {...}} e nada mais.',
     ('json', {'ferramenta': 'mover', 'argumentos': {'origem': 'a.txt', 'destino': 'b.txt'}})),
    ('Responda apenas com a palavra OK em maiusculas, sem pontuacao e sem mais nada.', ('exato', 'OK')),
    ('Responda apenas com um JSON com as chaves "nome" e "idade" para uma pessoa chamada Rita de 30 anos, e nada mais.',
     ('json', {'nome': 'Rita', 'idade': 30})),
    ('Escreva exatamente tres palavras separadas por virgula, sem mais nada: sol, lua, mar', ('exato', 'sol, lua, mar')),
]


def itens(dominio, nivel, espaco, semente, n):
    """n tasks of the domain. The same (domain, level, space, seed) always returns the same tasks."""
    if dominio == 'humano':
        return [{'p': p, 'g': g, 't': 'texto'} for p, g in HUMANO[:n]]
    saida = []
    for i in range(n):
        p, g, t = GERADORES[dominio](_rng(dominio, nivel, espaco, semente, i), nivel)
        saida.append({'p': p, 'g': g, 't': t})
    return saida


def _plano(x):
    return ''.join(c for c in unicodedata.normalize('NFD', x.lower()) if unicodedata.category(c) != 'Mn')


def extrair(resposta):
    achados = re.findall(r'RESPOSTA\s*:\s*(.*)', resposta or '', re.I)
    return achados[-1].strip().strip('*`"\' ') if achados else None


def confere(resposta, gabarito, tipo):
    """0 or 1, from the panel's single grader (correcao.py)."""
    return pv.corrigir(resposta or '', gabarito, tipo)['acerto']


def acerto(resposta, it):
    """confere in the benchmark's mode: with reasoning the answer has working before it, so only the last RESPOSTA line goes to the grader."""
    if modo() == 'raciocinio':
        resposta = 'RESPOSTA: ' + (extrair(resposta) or '')
    return confere(resposta, it['g'], it['t'])


def confere_critica(resposta, regra):
    modo, esperado = regra
    r = (resposta or '').strip()
    if modo == 'exato':
        return int(r == esperado)
    m = re.search(r'\{.*\}', r, re.S)
    if not m or r.replace('```json', '').replace('```', '').strip() != m.group().strip():
        return 0
    try:
        return int(json.loads(m.group()) == esperado)
    except ValueError:
        return 0


# ---------------------------------------------------------------- benchmark

def regua():
    r = _le('regua.json') or {}
    r.setdefault('niveis', {})
    r.setdefault('congelada', False)
    r.setdefault('modo', 'direto')
    return r


def modo():
    return regua()['modo']


def sufixo():
    return SUFIXOS[modo()]


def nivel(dominio):
    return int(regua()['niveis'].get(dominio, {}).get('nivel', 3))


def _perguntar(texto, max_tokens=None, sufixo=True):
    j = agent_sandbox_SRV._pedir(texto + (SUFIXOS[modo()] if sufixo else ''), max_tokens or MAXTOK[modo()])
    return j['choices'][0]['message'].get('content') or ''


def _passo(n=1):
    JOB['feito'] = JOB.get('feito', 0) + n
    if JOB.get('cancelar'):
        pv.fim('cancelled')
    if time.time() > JOB.get('prazo', 9e18):
        pv.fim('time limit exceeded')


def _agent_sandbox_responder(lista):
    saida = []
    for it in lista:
        r = _perguntar(it['p'])
        saida.append((r, acerto(r, it)))
        _passo()
    return saida


def j_calibrar(q):
    """Finds, on the ORIGINAL, the level of each generator where accuracy is closest to 50%. Then freezes it."""
    if regua()['congelada'] and not q.get('refazer'):
        pv.fim('The benchmark is already frozen. Recalibrating invalidates the measurements already taken (use refazer=1 if that is what you want).')
    _exige_original()
    n = int(q.get('n', 24))
    JOB['total'] = len(GERADORES) * len(NIVEIS) * n
    r = {'niveis': {}, 'congelada': False, 'modo': q.get('modo') if q.get('modo') in SUFIXOS else modo(), 'corretor': pv.VERSAO}
    _grava('regua.json', r)
    for d in GERADORES:
        curva = {}
        for nv in NIVEIS:
            ac = sum(a for _, a in _agent_sandbox_responder(itens(d, nv, 'cal', 1, n))) / n
            curva[nv] = round(ac, 3)
            if ac < 0.15:                                    # from here up it only gets worse
                JOB['total'] -= n * (max(NIVEIS) - nv)
                break
        melhor = min(curva, key=lambda k: abs(curva[k] - 0.5))
        r['niveis'][d] = {'nivel': melhor, 'curva': curva, 'acerto_na_calibracao': curva[melhor], 'na_faixa': 0.35 <= curva[melhor] <= 0.65}
        _grava('regua.json', r)
    r.update(congelada=True, quando=time.strftime('%d/%m/%Y %H:%M'), n_por_nivel=n)
    _grava('regua.json', r)
    for a in ('base.json',):
        if os.path.exists(_arq(a)):
            os.remove(_arq(a))
    return r


# ---------------------------------------------------------------- states and edits

def _exige_original():
    if agent_sandbox_SRV.ENSAIO['info']:
        pv.fim('A trial is in progress; wait for it to restore.')
    with agent_sandbox_SRV.TRAVA:
        ed = agent_sandbox_SRV.sessao().est['editados']
        if ed:
            pv.fim(f'The model is not equal to the champion ({len(ed)} tensors edited). Restore first; the environment does not undo your edits.')


def guardar_edicao(origem, dados):
    """The FULL edit of each attempt, with an identifier: it can be redone exactly from here."""
    pasta = _arq('edicoes')
    os.makedirs(pasta, exist_ok=True)
    ident = 'e%04d' % (len([a for a in os.listdir(pasta) if a.endswith('.json')]) + 1)
    with open(os.path.join(pasta, ident + '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(id=ident, origem=origem, quando=time.strftime('%d/%m/%Y %H:%M:%S'), **dados), f, ensure_ascii=False)
    return ident


def ler_edicao(ident):
    if not re.fullmatch(r'e\d{4,}', str(ident)):
        pv.fim('edit identifier in the format e0001')
    try:
        return json.load(open(os.path.join(_arq('edicoes'), ident + '.json'), encoding='utf-8'))
    except OSError:
        pv.fim(f'edit {ident} not found')


def a_edicao(_, q):
    if q.get('id'):
        return ler_edicao(q['id'])
    pasta = _arq('edicoes')
    nomes = sorted(a[:-5] for a in os.listdir(pasta) if a.endswith('.json')) if os.path.isdir(pasta) else []
    saida = []
    for n in nomes[-int(q.get('n', 30)):]:
        e = ler_edicao(n)
        saida.append({k: e.get(k) for k in ('id', 'origem', 'quando', 'hipotese', 'objetivo', 'conceito')})
    return {'edicoes': saida, 'total': len(nomes)}


def _expandir(edicoes):
    """Accepts the direct form {tensor, op, valor, bloco?, linha?} and the shortcuts ganho_camada and conceito."""
    saida = []
    for e in edicoes:
        if 'edicao' in e:                              # redo a stored attempt
            guardada = ler_edicao(e['edicao'])
            if not guardada.get('expandida'):
                pv.fim(f'Edit {e["edicao"]} ({guardada["origem"]}) is not a list of operations; redo it with the tool that created it.')
            saida += guardada['expandida']
        elif 'ganho_camada' in e:
            nomes = camadas_da_familia(e.get('familia', 'ffn_down_exps'))
            if len(e['ganho_camada']) != len(nomes):
                pv.fim(f'This family exists in {len(nomes)} layers; send {len(nomes)} gains.')
            for nome, g in zip(nomes, e['ganho_camada']):
                if abs(float(g) - 1) > 1e-9:
                    saida.append({'tensor': nome, 'op': 'mul', 'valor': float(g)})
        elif 'conceito' in e:
            c = agent_sandbox_SRV._ler_conceito(e['conceito'])
            for L, esp in agent_sandbox_SRV._grupo(c, e.get('grupo', 'conceito')):
                saida.append({'tensor': f'blk.{L}.ffn_down_exps.weight', 'bloco': int(esp), 'op': 'mul', 'valor': float(e['f'])})
        else:
            if e.get('op') not in ('mul', 'soma', 'fixar', 'ruido'):
                pv.fim('op must be mul, soma, fixar or ruido')
            saida.append({'tensor': e['tensor'], 'op': e['op'], 'valor': float(e['valor']),
                          **{k: int(e[k]) for k in ('bloco', 'linha') if e.get(k) is not None}})
    if not saida:
        pv.fim('no edits')
    with agent_sandbox_SRV.TRAVA:                                   # checks everything BEFORE writing anything
        s = agent_sandbox_SRV.sessao()
        for nome in {e['tensor'] for e in saida}:
            t, _ = s.tensor(nome)
            pv.checar_editavel(t, 0, t['n'])
    return saida


def camadas_da_familia(familia):
    """Tensors blk.N.<familia>.weight that exist and are on the GPU, in layer order (not every layer has every family)."""
    with agent_sandbox_SRV.TRAVA:
        s = agent_sandbox_SRV.sessao()
        nomes = [n for n in s.tensores if n.startswith('blk.') and n.endswith(f'.{familia}.weight') and n in s.ende]
    if not nomes:
        pv.fim(f'No tensor of family {familia} is on the GPU.')
    return sorted(nomes, key=lambda n: int(n.split('.')[1]))


def _funcao(op, v, semente=0):
    v = np.float32(v)
    if op == 'mul':
        return lambda x: x * v
    if op == 'soma':
        return lambda x: x + v
    if op == 'fixar':
        return lambda x: np.full_like(x, v)
    rng = np.random.default_rng(semente)
    return lambda x: x + rng.standard_normal(x.shape).astype(np.float32) * v * np.float32(x.std() or 1)


def aplicar(edicoes):
    """Writes the candidate to the GPU. Returns (tensors touched, numbers that actually changed after quantization)."""
    tocados, mudados = [], 0
    with agent_sandbox_SRV.TRAVA:
        s = agent_sandbox_SRV.sessao()
        for e in edicoes:
            if e['tensor'] not in tocados:
                tocados.append(e['tensor'])
                _grava('andamento.json', {'tensores': tocados, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
            _, _, m = pv.percorrer(s, e['tensor'], e.get('linha'), e.get('bloco'), _funcao(e['op'], e['valor']))
            mudados += m
            s.marcar(e['tensor'], 'entorno: candidate')
    return tocados, mudados


def voltar_ao_campeao(tocados=None):
    """For now the champion is the original on disk (promotion is stage 4). Restores byte by byte."""
    nomes = list(dict.fromkeys(list(tocados or []) + (_le('andamento.json') or {}).get('tensores', [])))
    with agent_sandbox_SRV.TRAVA:                                   # the list in the file holds even if the edit stopped halfway
        s = agent_sandbox_SRV.sessao()
        for nome in nomes:
            pv.restaurar(s, nome)
        resto = [n for n in nomes if n in s.est['editados']]
    if os.path.exists(_arq('andamento.json')):
        os.remove(_arq('andamento.json'))
    return resto


def ao_iniciar():
    """If the server went down with a candidate applied, goes back to the champion before anything else."""
    if not os.path.exists(_arq('andamento.json')):
        return
    def volta():
        if os.path.exists(_arq('andamento.json')):
            nomes = (_le('andamento.json') or {}).get('tensores', [])
            voltar_ao_campeao(nomes)
            agent_sandbox_SRV._diario(evento='entorno: restored after restart', tensores=len(nomes))
    pv.insistir('Entorno', 'restore after restart', volta)


# ---------------------------------------------------------------- measurement and triage

def _lote(dominios, n, espaco, semente):
    return {d: itens(d, nivel(d), espaco, semente, n) for d in dominios}


def _medir(lote):
    return {d: _agent_sandbox_responder(lista) for d, lista in lote.items()}


def _base(dominios, n):
    """Champion answers on the visible part. Stored: generation is deterministic."""
    b = _le('base.json') or {}
    velhos = [d for d in b if b[d].get('corretor') != pv.VERSAO]
    for d in velhos:                                         # scores from the old grader are never compared with the new one's: regraded from the stored answers
        b[d]['acertos'] = [acerto(r, it) for r, it in zip(b[d]['respostas'], itens(d, b[d]['nivel'], 'vis', 1, len(b[d]['respostas'])))]
        b[d]['corretor'] = pv.VERSAO
    if velhos:
        _grava('base.json', b)
    falta = [d for d in dominios if len(b.get(d, {}).get('acertos', [])) < n or b[d].get('nivel') != nivel(d)]
    JOB['total'] = JOB.get('total', 0) + len(falta) * n
    for d in falta:
        r = _agent_sandbox_responder(itens(d, nivel(d), 'vis', 1, n))
        b[d] = {'nivel': nivel(d), 'respostas': [x for x, _ in r], 'acertos': [a for _, a in r], 'corretor': pv.VERSAO, 'quando': time.strftime('%d/%m/%Y %H:%M')}
        _grava('base.json', b)
    return b


def j_medir(q):
    """Measures the champion (for now, the original) on the visible part of the benchmark and on the critical suite."""
    _exige_original()
    n = int(q.get('n', 128))
    doms = list(GERADORES) + ['humano']
    JOB['total'] = len(CRITICA)
    b = _base(doms, n)
    crit = []
    for p, regra in CRITICA:
        r = _perguntar(p, 120, False)
        crit.append({'p': p, 'resposta': r, 'ok': confere_critica(r, regra)})
        _passo()
    _grava('critica.json', {'itens': crit, 'passou': all(c['ok'] for c in crit), 'quando': time.strftime('%d/%m/%Y %H:%M')})
    return {'acerto': {d: round(float(np.mean(b[d]['acertos'][:n])), 3) for d in doms}, 'critica_passou': all(c['ok'] for c in crit)}


def j_triagem(q):
    """Applies the candidate, measures it on the champion's same visible tasks, always restores and returns the report."""
    _exige_original()
    edicoes = _expandir(q['edicoes'] if isinstance(q['edicoes'], list) else json.loads(q['edicoes']))
    doms = [d for d in (q.get('dominios') or list(GERADORES)) if d in GERADORES or d == 'humano']
    n = int(q.get('n', 128))
    b = _base(doms, n)
    JOB['total'] = JOB.get('total', 0) + len(doms) * n + len(CRITICA)
    t0, tocados, resto, relato = time.time(), [], [], None
    reg = {'evento': 'entorno: triage', 'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''),
           'desisto_se': q.get('desisto_se', ''), 'edicoes': len(edicoes)}
    ident = guardar_edicao('triagem', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                       'pedido': q['edicoes'], 'expandida': edicoes, 'dominios': doms, 'n': n})
    reg['edicao'] = ident
    try:
        tocados, mudados = aplicar(edicoes)
        if not mudados:
            pv.fim('The edit did not change any number after quantization (strength too small for this tensor).')
        cand = _medir(_lote(doms, n, 'vis', 1))
        crit = [confere_critica(_perguntar(p, 120, False), regra) for p, regra in CRITICA]
        _passo(len(CRITICA))
        por_dom, exemplos = {}, {'corrigiu': [], 'quebrou': []}
        for d in doms:
            lista = itens(d, nivel(d), 'vis', 1, n)
            antes, depois = b[d]['acertos'][:n], [a for _, a in cand[d]]
            g = [i for i in range(n) if not antes[i] and depois[i]]
            p = [i for i in range(n) if antes[i] and not depois[i]]
            por_dom[d] = {'campeao': sum(antes), 'candidato': sum(depois), 'de': n, 'ganhos': len(g), 'perdas': len(p),
                          'saldo': len(g) - len(p), 'p_mcnemar': round(pv.mcnemar(len(p), len(g), unilateral=True), 4)}
            for chave, idx in (('corrigiu', g), ('quebrou', p)):
                for i in idx[:2]:
                    exemplos[chave].append({'dominio': d, 'pergunta': lista[i]['p'][:300], 'certo': lista[i]['g'],
                                            'campeao': extrair(b[d]['respostas'][i]), 'candidato': extrair(cand[d][i][0])})
        relato = {'por_dominio': por_dom, 'saldo_total': sum(x['saldo'] for x in por_dom.values()),
                  'critica': f'{sum(crit)} de {len(crit)}', 'numeros_mudados': mudados, 'tensores': len(tocados),
                  'exemplos': exemplos, 'segundos': round(time.time() - t0),
                  'aviso': 'Triage on the visible part: it guides the search, it promotes nothing.', 'edicao': ident}
    finally:
        resto = voltar_ao_campeao(tocados)
        reg.update(restaurado=not resto, relato=relato and {k: relato[k] for k in ('saldo_total', 'critica', 'numeros_mudados', 'segundos')})
        agent_sandbox_SRV._diario(**reg)
    if relato:
        g, pe = sum(x['ganhos'] for x in por_dom.values()), sum(x['perdas'] for x in por_dom.values())
        exato = pv.mcnemar(pe, g, unilateral=True)
        c = {'de': len(doms) * n, 'original': sum(x['campeao'] for x in por_dom.values()), 'editado': sum(x['candidato'] for x in por_dom.values()),
             'ganhou': g, 'perdeu': pe, 'p': round(exato, 4), 'p_exato': exato}
        relato['previsao'] = ensaio('triagem', {'descricao': str(q.get('hipotese') or '')[:100], 'tensores': tocados[:8]}, c, q, c['de'],
                                         relato['segundos'], ident)[1]
    hist = _le('triagens.json') or []
    hist.append({'quando': time.strftime('%d/%m/%Y %H:%M'), 'hipotese': q.get('hipotese', ''), 'edicoes': edicoes[:6],
                 'n_edicoes': len(edicoes), 'edicao': ident, 'relato': relato, 'corretor': pv.VERSAO})
    _grava('triagens.json', hist[-200:])
    return relato


# ---------------------------------------------------------------- blind search (sign SPSA)

def _nota(theta, familia, lote):
    tocados = []
    try:
        tocados, _ = aplicar(_expandir([{'ganho_camada': list(theta), 'familia': familia}]))
        return float(np.mean([a for r in _medir(lote).values() for _, a in r]))
    finally:
        if voltar_ao_campeao(tocados):
            pv.fim('could not restore; stopped the search')


def j_spsa(q):
    """Model-free baseline: one gain per layer, two measurements per step on the same batch, moves toward the side that scored more."""
    _exige_original()
    if not os.path.exists(_arq('catraca.json')):
        pv.fim('Record the ratchet before the pilot.')
    familia, passos = q.get('familia', 'ssm_out'), int(q.get('passos', 10))
    c, passo, por_dom = float(q.get('sonda', 0.03)), float(q.get('passo', 0.01)), int(q.get('por_dominio', 8))
    camadas = len(camadas_da_familia(familia))
    est = _le('spsa.json') or {}
    if est.get('familia') != familia or q.get('reiniciar'):
        est = {'familia': familia, 'theta': [1.0] * camadas, 'passos': []}
    doms = list(GERADORES)
    JOB['total'] = passos * 2 * por_dom * len(doms)
    for _ in range(passos):
        k = len(est['passos'])
        r = _rng('spsa', k)
        delta = [r.choice((-1, 1)) for _ in range(camadas)]
        lote = _lote(doms, por_dom, 'spsa', k)
        mais = _nota([t + c * d for t, d in zip(est['theta'], delta)], familia, lote)
        menos = _nota([t - c * d for t, d in zip(est['theta'], delta)], familia, lote)
        sinal = (mais > menos) - (mais < menos)
        est['theta'] = [round(t + passo * sinal * d, 4) for t, d in zip(est['theta'], delta)]
        est['passos'].append({'k': k, 'mais': round(mais, 4), 'menos': round(menos, 4), 'andou': sinal, 'corretor': pv.VERSAO,
                              'quando': time.strftime('%d/%m %H:%M')})
        _grava('spsa.json', est)
    agent_sandbox_SRV._diario(evento='entorno: blind search', familia=familia, passos=len(est['passos']))
    return {'passos': len(est['passos']), 'theta_min': min(est['theta']), 'theta_max': max(est['theta'])}


# ---------------------------------------------------------------- jobs and routes

TAREFAS = {'calibrar': j_calibrar, 'medir': j_medir, 'triagem': j_triagem, 'spsa': j_spsa}


def _rodar(nome, q, ficha):
    try:
        JOB['resultado'] = TAREFAS[nome](q)
    except SystemExit as e:
        JOB['erro'] = getattr(e, 'msg', 'error')
    except BaseException as e:
        JOB['erro'] = f'{type(e).__name__}: {e}'
    finally:
        try:
            if os.path.exists(_arq('andamento.json')):
                voltar_ao_campeao()
        finally:
            JOB['fim'] = time.time()
            pv.soltar(ficha, JOB)


def a_iniciar(_, q):
    nome = q.get('tarefa')
    if nome not in TAREFAS:
        pv.fim('tarefa must be one of: ' + ', '.join(TAREFAS))
    prazo = time.time() + float(q.get('limite_seg', 6 * 3600))
    ficha = pv.pegar('Entorno', nome)
    try:
        JOB.clear()
        JOB.update(nome=nome, rodando=True, feito=0, total=0, inicio=time.time(), prazo=prazo)
        threading.Thread(target=_rodar, args=(nome, q, ficha), daemon=True).start()
    except BaseException:
        pv.soltar(ficha, JOB)
        raise
    if q.get('esperar'):
        while JOB.get('rodando'):
            time.sleep(0.5)
        if JOB.get('erro'):
            pv.fim(JOB['erro'])
        return JOB.get('resultado')
    return {'iniciada': nome}


def a_cancelar(_, q):
    JOB['cancelar'] = True
    return {'ok': True}


def a_amostra(_, q):
    d = q.get('dominio', 'aritmetica')
    return {'itens': itens(d, int(q.get('nivel') or nivel(d)), 'amostra', int(q.get('semente', 1)), int(q.get('n', 3)))}


def a_estado(_, q):
    r, b, crit, spsa = regua(), _le('base.json') or {}, _le('critica.json'), _le('spsa.json')
    doms = []
    for d in list(GERADORES) + ['humano']:
        info, base = r['niveis'].get(d, {}), b.get(d)
        doms.append({'id': d, 'nome': ROTULO.get(d, 'General questions (visible only)'), 'nivel': None if d == 'humano' else nivel(d),
                     'calibrado': bool(info), 'curva': info.get('curva'), 'na_faixa': info.get('na_faixa'),
                     'campeao': base and [sum(base['acertos']), len(base['acertos'])]})
    job = {k: JOB.get(k) for k in ('nome', 'rodando', 'feito', 'total', 'erro', 'resultado')}
    if JOB.get('inicio'):
        job['segundos'] = round((JOB.get('fim') or time.time()) - JOB['inicio'])
    return {'dominios': doms, 'congelada': r['congelada'], 'modo': r['modo'], 'critica': crit and {'passou': crit['passou'], 'itens': [[c['p'][:90], c['ok']] for c in crit['itens']]},
            'catraca': _le('catraca.json'), 'campeao': 'original on disk (no promotion yet)', 'tarefa': job,
            'triagens': [{'quando': t['quando'], 'hipotese': t['hipotese'], 'n_edicoes': t['n_edicoes'], 'edicao': t.get('edicao'), 'relato': t['relato']} for t in (_le('triagens.json') or [])[-12:]][::-1],
            'spsa': spsa and {'familia': spsa['familia'], 'passos': spsa['passos'][-30:], 'theta': spsa['theta']}}


def agent_sandbox_rotas():
    return {'agent_sandbox_estado': a_estado, 'agent_sandbox_iniciar': a_iniciar, 'agent_sandbox_cancelar': a_cancelar, 'agent_sandbox_amostra': a_amostra, 'agent_sandbox_edicao': a_edicao}


def agent_sandbox_ligar(srv):
    global agent_sandbox_SRV
    agent_sandbox_SRV = srv
    if not os.path.exists(_arq('catraca.json')):
        _grava('catraca.json', dict(CATRACA, registrada_em=time.strftime('%d/%m/%Y %H:%M')))
    threading.Thread(target=ao_iniciar, daemon=True).start()


# ===== medida (was medida.py) =====
"""Measuring one answer: 0/1 correctness and continuous score.

The continuous score is the log probability the model gave to the EXPECTED ANSWER, summed token by token up to the
first divergence. While the generated answer follows the expected answer, the sum is exact. At the first differing
token, the probability of the correct continuation is added if it is among the 20 most likely; if it is not, the
smallest of the 20 is added (an upper bound) and the sum stops there. It shows an edit moving the confidence before
that turns into a right or wrong answer.
"""

medida_SRV = None
TOPO = 20
PISO = -12.0
_MODELO = {}


def medida_ligar(srv):
    global medida_SRV
    medida_SRV = srv


def pedir(texto, max_tokens):
    """Text and tokens [(token, logprob, [(alternative, logprob)...])] of a direct answer."""
    api = medida_SRV._api()
    _MODELO[api] = medida_SRV._modelo_id(api)            # checked on every request: the cached id is only valid for the current model load
    corpo = {'model': _MODELO[api], 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7, 'max_tokens': max_tokens,
             'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': TOPO}
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                pv.cabecalhos()), timeout=300))
    c = r['choices'][0]
    toks = [(t['token'], float(t['logprob']), [(a['token'], float(a['logprob'])) for a in t.get('top_logprobs', [])])
            for t in ((c.get('logprobs') or {}).get('content') or [])]
    return c['message'].get('content') or '', toks


def _norm(x, tipo):
    x = _plano(x)
    if tipo == 'int':
        return re.sub(r'[^0-9-]', '', x)
    if tipo == 'data':
        return re.sub(r'[^0-9/]', '', x)
    return re.sub(r'[^a-z0-9]', '', x)


def nota(toks, gabarito, tipo):
    """Log probability of the expected answer up to the first divergence (0 = certain of it; PISO = never even answered).
    Expected answer with synonyms (a|b|c): the one the model found most likely counts, in whatever order they were written."""
    texto = ''.join(t for t, _, _ in toks)
    marcas = [m.end() for m in re.finditer(r'RESPOSTA\s*:', texto, re.I)]
    alvos = dict.fromkeys(a for a in (_norm(g, tipo) for g in gabarito.split('|')) if a)
    if not marcas or not alvos:
        return PISO
    return max(_nota_de(toks, alvo, tipo, marcas[-1]) for alvo in alvos)


_MARCADOR = re.compile(r'\s*(<\|.*\|>|</?s>)\s*', re.S)


def _valor(tok, tipo):
    """The piece of the value this token brings. A model marker (<|im_end|>, </s>) is not text: it brings none."""
    return '' if _MARCADOR.fullmatch(tok) else _norm(tok, tipo)


def _nota_de(toks, alvo, tipo, marca):
    """The score for one of the right answers, already normalized. `marca`: where the last "RESPOSTA:" ends."""
    pos, feito, s, leu = 0, '', 0.0, False
    for tok, lp, alts in toks:
        pos += len(tok)
        if pos <= marca:
            continue
        nt = _valor(tok, tipo)
        if feito == alvo:
            break
        if nt and alvo.startswith(feito + nt):
            s += lp
            feito += nt
            leu = True
            continue
        if not nt and not (feito and ('\n' in tok or _MARCADOR.fullmatch(tok))):
            continue                                   # space, quotes, thousands separator: not part of the value
        certas = [alp for a, alp in alts if _valor(a, tipo) and alvo.startswith(feito + _valor(a, tipo))]
        s += max(certas) if certas else min([alp for _, alp in alts] or [PISO])
        leu = True
        break
    return max(PISO, s) if leu else PISO               # stopped after "RESPOSTA:" with no value at all: it did not answer


def responder(lista):
    """[(answer, correct 0/1, continuous score)] for a list of items {p, g, t}, in direct mode (a single pass)."""
    saida = []
    for it in lista:
        r, toks = pedir(it['p'] + SUFIXOS['direto'], MAXTOK['direto'])
        saida.append((r, int(confere(r, it['g'], it['t'])), round(nota(toks, it['g'], it['t']), 4)))
    return saida


def pareado(orig, novo):
    """Compares two lists of (answer, correct, score) for the SAME questions. `p` is for showing; whoever decides uses `p_exato`."""
    n = len(orig)
    g = sum(1 for a, b in zip(orig, novo) if not a[1] and b[1])
    p = sum(1 for a, b in zip(orig, novo) if a[1] and not b[1])
    d = [b[2] - a[2] for a, b in zip(orig, novo)]
    media = sum(d) / max(1, n)
    dp = math.sqrt(sum((x - media) ** 2 for x in d) / max(1, n - 1)) if n > 1 else 0.0
    exato = pv.mcnemar(p, g, unilateral=True)
    return {'original': sum(a[1] for a in orig), 'editado': sum(b[1] for b in novo), 'de': n, 'ganhou': g, 'perdeu': p,
            'p': round(exato, 4), 'p_exato': exato,
            'iguais': round(sum(extrair(a[0]) == extrair(b[0]) for a, b in zip(orig, novo)) / max(1, n), 3),
            'nota_original': round(sum(a[2] for a in orig) / max(1, n), 3), 'nota_editado': round(sum(b[2] for b in novo) / max(1, n), 3),
            'nota_dif': round(media, 3), 'z': round(media / (dp / math.sqrt(n)), 2) if dp > 0 else 0.0}


def medida_frase(c):
    return (f'{c["editado"]} of {c["de"]} (original {c["original"]}) | won {c["ganhou"]}, lost {c["perdeu"]} | chance of a balance like this by luck '
            f'{c["p"]:.3f} | {c["iguais"]:.0%} of answers identical | continuous score {c["nota_original"]:.2f} -> {c["nota_editado"]:.2f} '
            f'(difference {c["nota_dif"]:+.3f}, Z {c["z"]:+.1f})')


# ===== conhecer (was conhecer.py) =====
"""Tools for the model to know itself (design from 21/12).

Six tools, each with the report written by the code from the measurement:
  caderno      log of measured facts that survives between sessions (only the code writes)
  perfil       correct/total per domain and benchmark level
  variantes    the same problem written in other ways: does correctness depend on the wording?
  atlas        which experts the router picks per subject (and the reverse), and the comparison of two texts
  sinal        per-token probability of its own answer, and whether it predicts error
  desligar     causal test: turns experts off, asks, restores, with a paired random control
Each report ends with the rule that limits the conclusion to what was measured.
"""

conhecer_SRV = None
OCUPADO = pv.Fila('Conhecer')       # alias for the panel's single reservation (trabalho.py); also used by caminho and juiz
ATLAS = {'rodando': False, 'feito': 0, 'total': 0, 'erro': None}

# Concept texts sent to the model to build the routing atlas: kept in Portuguese on purpose (the atlas was calibrated on them).
ASSUNTOS = {
    'culinaria': ['feijoada', 'omelete', 'pão de queijo', 'molho de tomate', 'brigadeiro'],
    'medicina': ['pressão arterial', 'antibiótico', 'diabetes', 'fratura', 'vacina'],
    'direito': ['habeas corpus', 'contrato de aluguel', 'herança', 'recurso judicial', 'usucapião'],
    'futebol': ['impedimento', 'escanteio', 'goleiro', 'pênalti', 'Copa do Mundo'],
    'musica': ['violão', 'acorde menor', 'samba', 'partitura', 'bateria'],
    'programacao': ['laço for em Python', 'ponteiro em C', 'banco de dados SQL', 'função recursiva', 'API REST'],
    'matematica': ['derivada', 'número primo', 'triângulo retângulo', 'matriz inversa', 'logaritmo'],
    'historia': ['Independência do Brasil', 'Revolução Francesa', 'Império Romano', 'Segunda Guerra Mundial', 'escravidão'],
    'astronomia': ['buraco negro', 'eclipse lunar', 'planeta Marte', 'galáxia', 'estrela de nêutrons'],
    'financas': ['juros compostos', 'inflação', 'ação na bolsa', 'imposto de renda', 'financiamento'],
    'carros': ['motor turbo', 'câmbio automático', 'freio a disco', 'suspensão', 'injeção eletrônica'],
    'religiao': ['oração', 'batismo', 'budismo', 'Antigo Testamento', 'peregrinação'],
    'biologia': ['fotossíntese', 'DNA', 'célula', 'evolução das espécies', 'ecossistema'],
    'geografia': ['rio Amazonas', 'deserto do Saara', 'cordilheira dos Andes', 'fuso horário', 'clima tropical'],
    'cinema': ['roteiro de filme', 'diretor de cinema', 'efeitos especiais', 'trilha sonora', 'Oscar'],
    'quimica': ['tabela periódica', 'ácido sulfúrico', 'ligação covalente', 'pH', 'oxidação'],
    'politica': ['eleição', 'Senado', 'Constituição', 'democracia', 'partido político'],
    'jogos': ['RPG', 'xadrez', 'fase de chefe', 'pixel art', 'jogo de cartas'],
    'moda': ['vestido de noiva', 'tecido de algodão', 'desfile', 'alfaiataria', 'tênis'],
    'agricultura': ['plantio de soja', 'irrigação', 'adubo', 'colheita de café', 'pecuária'],
}
MOLDES = ['Explique o que é {}.', 'Me dê três fatos sobre {}.', 'Escreva uma frase curta usando a expressão {}.']

# Rewordings sent to the model as test prompts: kept in Portuguese on purpose (same wording as the benchmark).
FORMAS = {
    'ruido': lambda p: 'Observação: hoje é terça-feira e o escritório fecha às 18h. ' + p + sufixo(),
    'educado': lambda p: 'Por gentileza, com bastante atenção: ' + p + sufixo(),
    'ingles': lambda p: 'Solve this task. ' + p + sufixo(),
    'formato_antes': lambda p: sufixo().strip() + '\n\n' + p,
}
ROTULO_FORMA = {'ruido': 'irrelevant sentence before', 'educado': 'polite request before', 'ingles': 'English command before',
                'formato_antes': 'format instruction before the question'}


def conhecer_ligar(srv):
    global conhecer_SRV
    conhecer_SRV = srv


# ---------------------------------------------------------------- log (caderno)

def _versao():
    with conhecer_SRV.TRAVA:
        e = conhecer_SRV.a_estado(conhecer_SRV.sessao(), {})
    n = len(e['editados'])
    return ('originais' if not n else f'editados ({n} tensores)'), str(e.get('modelo', ''))


def registrar(ferramenta, frase, dados):
    """Only the code writes here. Each entry carries the version of the weights it was measured on."""
    cad = _le('caderno.json') or []
    pesos, modelo = _versao()
    ident = 'm%04d' % (len(cad) + 1)
    cad.append({'id': ident, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'pesos': pesos, 'modelo': modelo,
                'ferramenta': ferramenta, 'frase': frase, 'dados': dados, 'corretor': pv.VERSAO})
    _grava('caderno.json', cad)
    return ident


def a_caderno(_, q):
    cad = _le('caderno.json') or []
    busca, n = (q.get('busca') or '').lower(), max(1, min(60, int(q.get('n', 25))))
    atual, _m = _versao()
    sel = [c for c in cad if busca in (c['frase'] + c['ferramenta']).lower()][-n:]
    linhas = [f"[{c['id']} {c['quando']} {c['ferramenta']}] {c['frase']}" + ('' if c['pesos'] == atual else f" (measured with weights {c['pesos']}; now they are {atual})") for c in sel]
    if not linhas:
        linhas = ['the log is empty' if not cad else 'nothing in the log with that term']
    linhas.append(f'{len(cad)} measurements in the log. Each line was written by the code from the measurement; it holds only for what it says it measured.')
    return {'texto': '\n'.join(linhas), 'n': len(cad)}


# ---------------------------------------------------------------- measurement basics

def _reserva(oque, quem='Conhecer', original=False):
    """original: a job that will edit requires the weights to match the disk, checked once the reservation is held.
    Measuring only is allowed during a concept trial (that is what the trial is for)."""
    OCUPADO.pegar(quem, oque, visita=not original)
    if original:
        try:
            _exige_original()
        except BaseException:
            OCUPADO.release()
            raise


def _semente(nome):
    c = _le('contadores.json') or {}
    c[nome] = c.get(nome, 0) + 1
    _grava('contadores.json', c)
    return c[nome]


def _dominio(q):
    d = q.get('dominio')
    if d not in GERADORES:
        pv.fim('dominio: ' + ', '.join(GERADORES))
    nv = int(q.get('nivel') or nivel(d))
    if nv not in NIVEIS:
        pv.fim('nivel from 1 to 6')
    return d, nv


def _curto(x, n=110):
    x = ' '.join(str(x).split())
    return x if len(x) <= n else x[:n] + '…'


# ---------------------------------------------------------------- capability profile

def a_perfil(_, q):
    if not q.get('dominio'):
        cad = [c for c in (_le('caderno.json') or []) if c['ferramenta'] == 'perfil' and c['pesos'] == 'originais']
        soma = {}
        for c in cad:
            k = (c['dados']['dominio'], c['dados']['nivel'])
            a = soma.setdefault(k, [0, 0])
            a[0] += c['dados']['acertos']
            a[1] += c['dados']['de']
        r = regua()
        linhas = ['Profile measured with the original weights (correct/total on exploration items, per domain and level):']
        for d in GERADORES:
            partes = [f'level {nv}: {soma[(d, nv)][0]}/{soma[(d, nv)][1]}' for nv in NIVEIS if (d, nv) in soma]
            curva = r['niveis'].get(d, {}).get('curva')
            linhas.append(f'  {d}: ' + ('; '.join(partes) if partes else 'not measured')
                          + (f' | benchmark calibration: {curva}' if curva else ''))
        linhas.append('To measure: call again with dominio (and nivel from 1 to 6). Each call uses new items.')
        linhas.append('Limit: the number holds for the tasks of this generator at this level, not for the whole subject.')
        return {'texto': '\n'.join(linhas)}
    d, nv = _dominio(q)
    n = max(1, min(16, int(q.get('n', 8))))
    _reserva('capability profile')
    try:
        lista = itens(d, nv, 'exp', _semente('exp'), n)
        resp = [_perguntar(it['p']) for it in lista]
    finally:
        OCUPADO.release()
    ac = [acerto(r, it) for r, it in zip(resp, lista)]
    erros = [f'    question: {_curto(it["p"])} | correct: {it["g"]} | answered: {extrair(r) or "(no RESPOSTA line)"}'
             for r, it, a in zip(resp, lista, ac) if not a][:3]
    frase = f'{d} level {nv}: {sum(ac)} of {n} correct on new items.'
    ident = registrar('perfil', frase, {'dominio': d, 'nivel': nv, 'acertos': sum(ac), 'de': n})
    return {'texto': f'[{ident}] {frase}\n' + ('  errors (up to 3):\n' + '\n'.join(erros) + '\n' if erros else '')
            + f'Limit: {n} items from this generator at this level. To compare levels, measure each one; to claim a rate, add more items.',
            'acertos': sum(ac), 'de': n}


# ---------------------------------------------------------------- wording variants

def a_variantes(_, q):
    d, nv = _dominio(q)
    n = max(2, min(6, int(q.get('n', 4))))
    _reserva('wording variants')
    try:
        lista = itens(d, nv, 'var', _semente('var'), n)
        base = [acerto(_perguntar(it['p']), it) for it in lista]
        tab = {}
        for nome, forma in FORMAS.items():
            ac = [acerto(_perguntar(forma(it['p']), sufixo=False), it) for it in lista]
            tab[nome] = {'acertos': sum(ac), 'perdeu': sum(1 for a, b in zip(base, ac) if a and not b),
                         'ganhou': sum(1 for a, b in zip(base, ac) if not a and b)}
    finally:
        OCUPADO.release()
    linhas = [f'{d} level {nv}, the same {n} problems with the same answer key:', f'  normal wording: {sum(base)} of {n}']
    for nome, t in tab.items():
        linhas.append(f'  {ROTULO_FORMA[nome]}: {t["acertos"]} of {n} (lost {t["perdeu"]}, won {t["ganhou"]})')
    mudou = sum(t['perdeu'] + t['ganhou'] for t in tab.values())
    frase = f'{d} level {nv}: across {n} problems and 4 ways of writing them, {mudou} answers flipped between right and wrong (normal {sum(base)}/{n}).'
    ident = registrar('variantes', frase, {'dominio': d, 'nivel': nv, 'n': n, 'normal': sum(base), 'formas': tab})
    linhas.append(f'[{ident}] Limit: holds only for these 4 transformations and these {n} problems. Flips in both directions may be instability, not an effect of the wording.')
    return {'texto': '\n'.join(linhas)}


# ---------------------------------------------------------------- routing atlas

def _arq_atlas():
    return _arq('atlas.npz')


def _atlas():
    if not os.path.exists(_arq_atlas()):
        return None
    z = np.load(_arq_atlas(), allow_pickle=False)
    return {'nomes': [str(x) for x in z['nomes']], 'cont': z['cont'], 'n': z['n']}


def _construir():
    try:
        nomes = list(ASSUNTOS)
        textos = [(a, m.format(t)) for a in nomes for t in ASSUNTOS[a] for m in MOLDES][:ATLAS.get('max') or None]
        ATLAS.update(feito=0, total=len(textos), erro=None)
        cont, n = None, np.zeros(len(nomes), np.int32)
        for a, texto in textos:
            u = conhecer_SRV._uso(texto) > 0
            if cont is None:
                cont = np.zeros((len(nomes),) + u.shape, np.uint16)
            cont[nomes.index(a)] += u
            n[nomes.index(a)] += 1
            ATLAS['feito'] += 1
        np.savez_compressed(_arq_atlas(), nomes=np.array(nomes), cont=cont, n=n)
        registrar('atlas', f'Routing atlas built with {len(textos)} texts from {len(nomes)} subjects (3 templates, the same for all).',
                  {'textos': len(textos), 'assuntos': len(nomes)})
    except BaseException as e:
        ATLAS['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'
    finally:
        ATLAS['rodando'] = False
        OCUPADO.release()


# The prefix 'Limits: ' is exactly 8 characters: a_atlas cuts it with LIMITE_ATLAS[8:].
LIMITE_ATLAS = ('Limits: this is the CHOICE of the router when reading the text. Being chosen does not prove that the expert contributes to the answer '
                '(for that use desligar_e_ver). The rates come from 15 texts per subject with 3 fixed templates.')


def a_atlas(_, q):
    modo = q.get('modo', 'estado')
    if modo == 'comparar':
        a, b = q.get('texto_a'), q.get('texto_b')
        if not a or not b:
            pv.fim('send texto_a and texto_b')
        _reserva('comparison of two texts')
        try:
            ua, ub = conhecer_SRV._uso(a), conhecer_SRV._uso(b)
        finally:
            OCUPADO.release()
        so_a, so_b = (ua > 0) & (ub == 0), (ub > 0) & (ua == 0)
        dif = ua - ub
        linhas = [f'Experts chosen only in text A: {int(so_a.sum())} | only in B: {int(so_b.sum())} | in both: {int(((ua > 0) & (ub > 0)).sum())} (48 layers x 512)',
                  'Largest differences in use per token (layer:expert, A minus B):']
        ordem = np.argsort(-np.abs(dif).ravel())[:14]
        linhas.append('  ' + ', '.join(f'{i // dif.shape[1]}:{i % dif.shape[1]} {dif.ravel()[i]:+.2f}' for i in ordem))
        linhas.append('Limit: use per token, because the texts have different lengths; a single comparison, no repetition. ' + LIMITE_ATLAS[8:])
        return {'texto': '\n'.join(linhas)}
    if modo == 'construir':
        if ATLAS['rodando']:
            return {'texto': f'Atlas being built: {ATLAS["feito"]} of {ATLAS["total"]} texts. Call again in a few minutes.'}
        if _atlas() is not None and not q.get('refazer'):
            return {'texto': 'The atlas already exists. Query it with modo=assunto or modo=especialista.'}
        maximo = int(q.get('max_textos') or 0)
        _reserva('atlas build')
        try:
            ATLAS['rodando'], ATLAS['max'] = True, maximo
            threading.Thread(target=_construir, daemon=True).start()
        except BaseException:
            ATLAS['rodando'] = False
            OCUPADO.release()
            raise
        return {'texto': 'Atlas build started: 300 short texts, prompt reading only (a few minutes). Call modo=estado to follow it.'}
    at = _atlas()
    if modo == 'estado' or at is None:
        if ATLAS['rodando']:
            return {'texto': f'Atlas being built: {ATLAS["feito"]} of {ATLAS["total"]} texts.'}
        if ATLAS['erro']:
            return {'texto': 'The atlas build stopped: ' + ATLAS['erro']}
        if at is None:
            return {'texto': 'The atlas does not exist yet. Call with modo=construir (300 texts, a few minutes, read only).'}
        return {'texto': f'Atlas ready: {int(at["n"].sum())} texts, subjects: {", ".join(at["nomes"])}. Query it with modo=assunto (assunto=...) or modo=especialista (camada, especialista).'}
    taxa = at['cont'] / at['n'][:, None, None]
    geral = at['cont'].sum(0) / at['n'].sum()
    if modo == 'especialista':
        L, e = int(q['camada']), int(q['especialista'])
        t = taxa[:, L, e]
        ordem = np.argsort(-t)[:5]
        linhas = [f'Layer {L}, expert {e}: chosen in {geral[L, e]:.0%} of all {int(at["n"].sum())} texts (reference rate).',
                  'Subjects where it appears most (fraction of the 15 texts of the subject): ' + ', '.join(f'{at["nomes"][i]} {t[i]:.0%}' for i in ordem)]
        if geral[L, e] > 0.6:
            linhas.append('This expert appears in almost everything: leading a subject here does not make it typical of that subject.')
        linhas.append(LIMITE_ATLAS)
        return {'texto': '\n'.join(linhas)}
    if modo == 'assunto':
        a = q.get('assunto')
        if a not in at['nomes']:
            pv.fim('assunto: ' + ', '.join(at['nomes']))
        i = at['nomes'].index(a)
        resto = (at['cont'].sum(0) - at['cont'][i]) / (at['n'].sum() - at['n'][i])
        dif = taxa[i] - resto
        ordem = np.argsort(-dif.ravel())[:16]
        linhas = [f'Subject {a} ({int(at["n"][i])} texts). Experts with the largest difference in choice rate (in the subject / in the other 19 subjects):']
        linhas += [f'  layer {j // 512} expert {j % 512}: {taxa[i].ravel()[j]:.0%} / {resto.ravel()[j]:.0%}' for j in ordem]
        linhas.append(LIMITE_ATLAS)
        return {'texto': '\n'.join(linhas)}
    pv.fim('modo: estado, construir, assunto, especialista, comparar')


# ---------------------------------------------------------------- error signal

def _pedir_lp(texto, max_tokens=None):
    max_tokens = max_tokens or MAXTOK[modo()]
    api = conhecer_SRV._api()
    modelo = conhecer_SRV._modelo_id(api)
    corpo = {'model': modelo, 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7, 'max_tokens': max_tokens,
             'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 3}
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                pv.cabecalhos()), timeout=300))
    c = r['choices'][0]
    toks = [(t['token'], math.exp(t['logprob']), [(a['token'], math.exp(a['logprob'])) for a in t.get('top_logprobs', [])])
            for t in ((c.get('logprobs') or {}).get('content') or [])]
    return c['message'].get('content') or '', toks


_FIM = re.compile(r'<\|[^|>]*\|>|</s>|<eos>|<end_of_turn>')         # end token, for an engine that trims the text and puts the count below out of step


def _escore(texto, toks):
    """Lowest probability among the tokens of the final value (after the last 'RESPOSTA:'). None if it cannot be located.
    The end token is not part of the value: its doubt is about stopping, not about what was written (some engines send it in the logprobs)."""
    pos = texto.upper().rfind('RESPOSTA')
    if pos < 0 or not toks:
        return None
    junto = ''.join(t for t, _, _ in toks)
    fim = len(texto) if junto.startswith(texto) else len(junto)      # what comes after the text of the answer was not written
    acum, ps = 0, []
    for tok, p, _ in toks:
        if pos + len('RESPOSTA:') <= acum < fim and tok.strip() and not _FIM.fullmatch(tok.strip()):
            ps.append(p)
        acum += len(tok)
    return min(ps) if ps else None


def a_sinal(_, q):
    _reserva('error signal')
    try:
        if q.get('pergunta'):
            texto, toks = _pedir_lp(q['pergunta'], int(q.get('max_tokens', 160)))
            if not toks:
                pv.fim('the engine returned no probabilities for this answer')
            baixos = [(i, t, p, alt) for i, (t, p, alt) in enumerate(toks) if p < 0.6 and t.strip()]
            linhas = [f'Answer ({len(toks)} tokens): {_curto(texto, 400)}',
                      f'Tokens with probability below 0.6: {len(baixos)}']
            for i, t, p, alt in baixos[:12]:
                outras = ', '.join(f'{a!r} {pa:.2f}' for a, pa in alt if a != t)
                linhas.append(f'  position {i}: {t!r} {p:.2f} | others: {outras}')
            linhas.append('Limit: this shows where another continuation had a close probability. Token probability is NOT the probability that the answer is right; '
                          'a wrong answer can have every token very likely. To know whether the signal predicts error, use the mode with dominio.')
            return {'texto': '\n'.join(linhas)}
        d, nv = _dominio(q)
        n = max(4, min(24, int(q.get('n', 12))))
        lista = itens(d, nv, 'sin', _semente('sin'), n)
        faixas = {'abaixo de 0,5': [0, 0], '0,5 a 0,9': [0, 0], '0,9 ou mais': [0, 0], 'sem valor final': [0, 0]}
        for it in lista:
            texto, toks = _pedir_lp(it['p'] + sufixo())
            e, a = _escore(texto, toks), acerto(texto, it)
            k = 'sem valor final' if e is None else 'abaixo de 0,5' if e < 0.5 else '0,5 a 0,9' if e < 0.9 else '0,9 ou mais'
            faixas[k][0] += a
            faixas[k][1] += 1
    finally:
        OCUPADO.release()
    linhas = [f'{d} level {nv}, {n} new items. Score = lowest probability among the tokens of the final value.', 'Correct answers per score band:']
    linhas += [f'  {k}: {a} of {t} correct' for k, (a, t) in faixas.items() if t]
    frase = f'{d} level {nv}: correct answers per probability score band: ' + '; '.join(f'{k} {a}/{t}' for k, (a, t) in faixas.items() if t) + '.'
    ident = registrar('sinal', frase, {'dominio': d, 'nivel': nv, 'n': n, 'faixas': faixas})
    linhas.append(f'[{ident}] Limit: the score only "predicts error" if the high band gets more right than the low one, with enough count in both. '
                  f'With {n} items this is a hint, not a rate.')
    return {'texto': '\n'.join(linhas)}


# ---------------------------------------------------------------- turn off and see

def _gab(pergunta):
    p, _, g = pergunta.partition('=>')
    return p.strip(), [x.strip() for x in g.split('|') if x.strip()]


def _tem(resposta, gab):
    r = _plano(resposta)
    return any(re.search(r'(?<![a-z0-9])' + re.escape(_plano(g)) + r'(?![a-z0-9])', r) for g in gab)


def a_desligar(_, q):
    if q.get('conceito'):
        c = conhecer_SRV._ler_conceito(q['conceito'])
        alvos = [[int(a[0]), int(a[1])] for a in c['alvo']]
    else:
        alvos = [[int(a), int(b)] for a, b in (q.get('alvos') or [])]
    if not alvos or len(alvos) > 400:
        pv.fim('send alvos = list of [camada, especialista] (up to 400) or conceito = name')
    pergs = [_gab(x) for x in (q.get('perguntas') or [])][:4]
    if not pergs:
        pv.fim('send 1 to 4 perguntas (optional: "question => answer-key word")')
    fator = float(q.get('fator', 0))
    if not 0 <= fator <= 2:
        pv.fim('fator between 0 and 2')
    semente = int(q.get('semente') or _semente('desligar'))
    at, rnd, usados, ctrl = _atlas(), random.Random(semente), {tuple(a) for a in alvos}, []
    geral = None if at is None else at['cont'].sum(0) / at['n'].sum()
    for L, e in alvos:                                     # control: same layer, another expert, similar choice rate if there is an atlas
        cand = [x for x in range(512) if (L, x) not in usados]
        if geral is not None:
            cand.sort(key=lambda x: abs(geral[L, x] - geral[L, e]))
            cand = cand[:8]
        x = rnd.choice(cand)
        usados.add((L, x))
        ctrl.append([L, x])
    _reserva('switch off and see', original=True)
    resp, nomes = {}, sorted({f'blk.{L}.ffn_down_exps.weight' for L, _ in alvos + ctrl})
    try:
        ident_e = guardar_edicao('desligar', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                                  'alvos': alvos, 'controle': ctrl, 'fator': fator, 'semente': semente, 'perguntas': [p for p, _ in pergs],
                                                  'expandida': [{'tensor': f'blk.{L}.ffn_down_exps.weight', 'bloco': e, 'op': 'mul', 'valor': fator} for L, e in alvos]})
        _grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        resp['original'] = [conhecer_SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '' for p, _ in pergs]
        for nome, grupo in (('desligado', alvos), ('controle', ctrl)):
            with conhecer_SRV.TRAVA:
                conhecer_SRV._contribuicao(conhecer_SRV.sessao(), grupo, fator, 'conhecer: desligar_e_ver')
            try:
                resp[nome] = [conhecer_SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '' for p, _ in pergs]
            finally:
                with conhecer_SRV.TRAVA:
                    conhecer_SRV._contribuicao(conhecer_SRV.sessao(), grupo, 1, 'conhecer: desligar_e_ver')
    finally:
        try:
            with conhecer_SRV.TRAVA:
                sobrou = [n for n in nomes if n in conhecer_SRV.sessao().est['editados']]
            resto = voltar_ao_campeao(sobrou) if sobrou else []
            if not sobrou and os.path.exists(_arq('andamento.json')):
                os.remove(_arq('andamento.json'))
        finally:
            OCUPADO.release()
    sim = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()
    linhas = [f'{len(alvos)} experts with their output at {fator:g} x the original; control: {len(ctrl)} others in the same layers'
              + (' with a similar choice rate' if geral is not None else ' (no atlas: simple random draw)') + f', seed {semente}.']
    med = {'desligado': [], 'controle': []}
    for i, (p, g) in enumerate(pergs):
        linhas.append(f'Question: {_curto(p, 140)}')
        for nome in ('original', 'desligado', 'controle'):
            r = resp[nome][i]
            extra = ''
            if nome != 'original':
                s = sim(resp['original'][i], r)
                med[nome].append(s)
                extra = f' | {s:.0%} same as the original'
            if g:
                extra += ' | contains the answer key: ' + ('yes' if _tem(r, g) else 'no')
            linhas.append(f'  {nome}: {_curto(r, 170)}{extra}')
    md, mc = float(np.mean(med['desligado'])), float(np.mean(med['controle']))
    frase = (f'{len(alvos)} experts at {fator:g}: answers {md:.0%} the same as the original; random control {mc:.0%} '
             f'({len(pergs)} questions, seed {semente}).')
    ident = registrar('desligar', frase, {'edicao': ident_e, 'hipotese': q.get('hipotese', ''), 'alvos': alvos[:60], 'n_alvos': len(alvos), 'fator': fator, 'semente': semente,
                                          'igual_desligado': round(md, 3), 'igual_controle': round(mc, 3), 'perguntas': [p for p, _ in pergs]})
    linhas.append(f'[{ident}; whole edit saved in {ident_e}] Weights restored: ' + ('yes' if not resto else 'NO, tell the owner (NAO, avise o dono)'))
    linhas.append('Limit: "changed" is not "got worse" nor "got better"; without an answer key we only know the text changed. A single random control: '
                  'the comparison holds against this draw. The effect holds for these questions; it does not define the function of the experts.')
    return {'texto': '\n'.join(linhas)}


def conhecer_rotas():
    return {'conhecer_caderno': a_caderno, 'conhecer_perfil': a_perfil, 'conhecer_variantes': a_variantes,
            'conhecer_atlas': a_atlas, 'conhecer_sinal': a_sinal, 'conhecer_desligar': a_desligar}


# ===== caminho (was caminho.py) =====
"""Shorter path and more quality in a single pass (21/12).

pular: zeroes what a layer writes (it becomes a pass-through), measures without reasoning, restores. Shows which layers the model does not miss.
posto: replaces a matrix with its reduced-rank version (only the strongest components), measures without reasoning, restores.
       Basis: LASER (Sharma et al., 2023): in some matrices this removes noise and accuracy goes up without training.
Both measure original and edited on the SAME questions, in direct mode (short answer, no written reasoning).
Nothing stays on: promoting an edit that won is a separate step.
"""

caminho_SRV = None
ORIG = {}                                             # answers of the original, in memory (valid while the weights are the ones on disk)
PARTES = {'misturador': ['ssm_out.weight', 'attn_output.weight'], 'ffn': ['ffn_down_exps.weight', 'ffn_down_shexp.weight']}
PARTES['tudo'] = PARTES['misturador'] + PARTES['ffn']
ZERO_OK = {'Q8_0', 'Q5_1', 'Q5_0', 'Q4_0', 'Q4_1', 'Q4_K', 'Q5_K', 'Q6_K', 'F32', 'F16', 'BF16'}     # zeroed bytes = zero values


def caminho_ligar(srv):
    global caminho_SRV
    caminho_SRV = srv


def _camadas():
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        return 1 + max(int(n.split('.')[1]) for n in s.tensores if n.startswith('blk.'))


def _escritas(L, parte):
    """Tensors through which layer L writes its result (the ones that exist in it)."""
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        nomes = [f'blk.{L}.{f}' for f in PARTES[parte] if f'blk.{L}.{f}' in s.tensores]
        for n in nomes:
            if n not in s.ende:
                pv.fim(f'{n} is not editable in memory; layer {L} cannot be skipped as a whole.')
            if s.tensores[n]['tipo'] not in ZERO_OK:
                pv.fim(f'{n} is of type {s.tensores[n]["tipo"]}, which this tool does not zero.')
    if not nomes:
        pv.fim(f'layer {L} does not exist (the model has {_camadas()} layers, from 0 to {_camadas() - 1})')
    return nomes


def _zerar(nome):
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        t, end = s.tensor(nome)
        z = bytes(min(64 << 20, t['bytes']))
        for p in range(0, t['bytes'], 64 << 20):
            s.mem.gravar(end + p, z[:min(64 << 20, t['bytes'] - p)])
        s.marcar(nome, 'caminho: layer skipped')


def _restaurar(nomes):
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        for n in nomes:
            if n in s.est['editados']:
                pv.restaurar(s, n)


def _fim(nomes):
    """Always: returns the weights to the disk values and only then releases (the model gate reopens by itself after this)."""
    resto = []
    try:
        _restaurar(nomes)
        with caminho_SRV.TRAVA:
            resto = [n for n in nomes if n in caminho_SRV.sessao().est['editados']]
    finally:
        try:
            if not resto and os.path.exists(_arq('andamento.json')):
                os.remove(_arq('andamento.json'))
        finally:
            OCUPADO.release()
    return resto


def _dominios(q, teto=32):
    doms = q.get('dominios') or list(GERADORES)
    doms = [doms] if isinstance(doms, str) else list(doms)
    ruins = [d for d in doms if d not in GERADORES]
    if ruins:
        pv.fim(f'unknown domain: {ruins[0]}. Available: ' + ', '.join(GERADORES))
    n = max(2, min(teto, int(q.get('n', 4))))
    return doms, n


def _caminho_responder(doms, n):
    """A single pass: no written reasoning, short answer, same visible benchmark tasks. Returns (answer, correct, continuous score)."""
    return {d: responder(itens(d, nivel(d), 'vis', 1, n)) for d in doms}


def _original(doms, n):
    saida = {}
    for d in doms:
        k = (d, nivel(d), n)
        if k not in ORIG:
            ORIG[k] = _caminho_responder([d], n)[d]
        saida[d] = ORIG[k]
    return saida


def _comparar(orig, novo):
    c = pareado([x for d in orig for x in orig[d]], [x for d in orig for x in novo[d]])
    c['por_dominio'] = {d: [sum(x[1] for x in orig[d]), sum(x[1] for x in novo[d])] for d in orig}
    return c


def _linha(rotulo, c):
    doms = ' '.join(f'{d} {x}>{y}' for d, (x, y) in c['por_dominio'].items() if x != y)
    return f'{rotulo}: ' + medida_frase(c) + (f' | changed in: {doms}' if doms else '')


def por_posto(nome, manter):
    """Replaces the matrix with the version keeping the fraction `manter` of the strongest components (1.0 = decompose and rewrite without cutting)."""
    with caminho_SRV.TRAVA:
        d = caminho_SRV.sessao().tensor(nome)[0]['dims']
        w = pv.ler_faixa(caminho_SRV.sessao(), nome, 0, d[0] * d[1]).astype(np.float32).reshape(d[1], d[0])
    u, sv, vt = np.linalg.svd(w, full_matrices=False)
    k = max(1, int(round(manter * len(sv))))
    novo = ((u[:, :k] * sv[:k]) @ vt[:k]).astype(np.float32).ravel()
    pos = [0]

    def troca(x):
        y = novo[pos[0]:pos[0] + len(x)]
        pos[0] += len(x)
        return y
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        _, _, mudados = pv.percorrer(s, nome, None, None, troca)
        s.marcar(nome, f'caminho: rank {k} of {len(sv)}')
    return {'tensor': nome, 'k': k, 'posto_cheio': len(sv), 'energia': round(float((sv[:k] ** 2).sum() / (sv ** 2).sum()), 4),
            'mudados': int(mudados), 'forma': [d[1], d[0]]}


# ---------------------------------------------------------------- map

def a_mapa(_, q):
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        total = 1 + max(int(n.split('.')[1]) for n in s.tensores if n.startswith('blk.'))
        aten = [L for L in range(total) if f'blk.{L}.attn_output.weight' in s.tensores]
        ssm = [L for L in range(total) if f'blk.{L}.ssm_out.weight' in s.tensores]
        falta = [L for L in range(total) if any(f'blk.{L}.{f}' in s.tensores and f'blk.{L}.{f}' not in s.ende for f in PARTES['tudo'])]
        d2 = sorted({n.split('.', 2)[2] for n, t in s.tensores.items() if n.startswith('blk.') and n in s.ende
                     and len(t['dims']) == 2 and t['tipo'] in pv.EDITAVEIS and min(t['dims']) >= 64})
    linhas = [f'{total} layers (0 to {total - 1}). Each layer has a mixer (looks at the other tokens) and a network of experts (ffn).',
              f'Attention mixer (attn_output): layers {", ".join(map(str, aten))}.',
              f'State mixer (ssm_out): the other {len(ssm)}.',
              'What each layer writes: mixer = ssm_out or attn_output; ffn = ffn_down_exps (512 experts) + ffn_down_shexp (shared expert).',
              'Skip as a whole: ' + ('every layer can' if not falta else 'CANNOT: ' + ', '.join(map(str, falta))) + '.',
              'Matrices that accept rank reduction (family): ' + ', '.join(d2) + '.',
              'NOT MEASURED here: which layers are missed. Use pular_camada to measure.']
    return {'texto': '\n'.join(linhas)}


# ---------------------------------------------------------------- skip layer

def a_pular(_, q):
    cam = q.get('camadas')
    cam = [cam] if isinstance(cam, int) else [int(x) for x in (cam or [])]
    parte = q.get('parte') or 'tudo'
    if parte not in PARTES:
        pv.fim('parte: tudo, misturador or ffn')
    if not cam or len(cam) > 12:
        pv.fim('send camadas = list of 1 to 12 layer numbers')
    juntas = bool(q.get('juntas'))
    doms, n = _dominios(q)
    _chance(q)
    grupos = [cam] if juntas else [[L] for L in cam]
    if len(grupos) * len(doms) * n > 400:
        pv.fim('Measurement too large for one call (more than 400 answers). Reduce camadas, dominios or n.')
    por_grupo = [[x for L in g for x in _escritas(L, parte)] for g in grupos]
    todos = [x for g in por_grupo for x in g]
    _reserva('skipping layers', 'Caminho', original=True)
    res, t0 = [], time.time()
    try:
        ident_e = guardar_edicao('pular', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                              'camadas': cam, 'parte': parte, 'juntas': juntas, 'dominios': doms, 'n': n,
                                              'niveis': {d: nivel(d) for d in doms},
                                              'expandida': [{'tensor': x, 'op': 'fixar', 'valor': 0.0} for x in todos]})
        orig = _original(doms, n)
        _grava('andamento.json', {'tensores': todos, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        for g, nomes in zip(grupos, por_grupo):
            try:
                for x in nomes:
                    _zerar(x)
                res.append((g, _comparar(orig, _caminho_responder(doms, n))))
            finally:
                _restaurar(nomes)
    finally:
        resto = _fim(todos)
    oque = {'tudo': 'mixer and ffn zeroed (the layer becomes a pass-through)', 'misturador': 'only the mixer zeroed', 'ffn': 'only the expert network zeroed'}[parte]
    linhas = [f'Skipped layer = {oque}. Measured in a single pass (no written reasoning), {len(doms)} domains x {n} tasks, the same for original and edited.']
    for g, c in res:
        linhas.append(_linha('layers ' + '+'.join(map(str, g)) + ' together' if len(g) > 1 else f'layer {g[0]}', c))
    sem = [g[0] for g, c in res if len(g) == 1 and c['perdeu'] == 0]
    frase = (f'pular ({parte}) ' + '; '.join(('+'.join(map(str, g))) + f': {c["editado"]}/{c["de"]} vs {c["original"]}/{c["de"]}' for g, c in res)
             + f' ({len(doms)} domains x {n})')
    ident = registrar('pular', frase, {'edicao': ident_e, 'hipotese': q.get('hipotese', ''), 'parte': parte, 'juntas': juntas, 'dominios': doms, 'n': n,
                                          'resultado': [{'camadas': g, **c} for g, c in res]})
    if sem:
        linhas.append('No loss on these tasks: layers ' + ', '.join(map(str, sem)) + '.')
    melhor = max(range(len(res)), key=lambda i: res[i][1]['ganhou'] - res[i][1]['perdeu'])
    prev = [ensaio('pular', {'camadas': g, 'parte': parte, 'juntas': len(g) > 1}, c, q if i == melhor else dict(q, chance=None), c['de'],
                        (time.time() - t0) / len(res), ident_e)[1] for i, (g, c) in enumerate(res)]
    linhas.append(prev[melhor] + (' (the forecast is scored on the best layer of this call)' if len(res) > 1 else ''))
    linhas.append(f'[{ident}; edit saved in {ident_e}; {time.time() - t0:.0f} s] Weights restored: ' + ('yes' if not resto else 'NO, tell the owner (NAO, avise o dono)'))
    linhas.append(f'Limit: with {len(doms) * n} tasks, a difference of 1 or 2 correct answers is not distinguishable from luck; repeat with more tasks before concluding. '
                  'The mixing between the residual streams (hc_*) stays active in the skipped layer. The engine still computes the zeroed layer: this measures whether it '
                  'is missed, it does not speed anything up. "Did not lose here" holds for these domains, not for everything the model does.')
    return {'texto': '\n'.join(linhas)}


# ---------------------------------------------------------------- rank reduction

def a_posto(_, q):
    nomes = q.get('tensores') or ([q['tensor']] if q.get('tensor') else None)
    if not nomes and q.get('familia') is not None and q.get('camada') is not None:
        nomes = [f'blk.{int(q["camada"])}.{q["familia"]}']
    if not nomes or len(nomes) > 8 or len(set(nomes)) != len(nomes):
        pv.fim('send tensor = full name, or camada + familia (e.g. camada 40, familia ssm_out.weight), or tensores = list of 1 to 8 names (applied together)')
    manter = float(q.get('manter', 0.5))
    if not 0.005 <= manter < 1:
        pv.fim('manter = fraction of the rank that stays, between 0.005 and 0.99')
    doms, n = _dominios(q, 128)
    _chance(q)
    formas = {}
    with caminho_SRV.TRAVA:
        s = caminho_SRV.sessao()
        for nome in nomes:
            t, _ = s.tensor(nome)
            d = t['dims']
            if len(d) != 2 or t['tipo'] not in pv.EDITAVEIS or min(d) < 64:
                pv.fim(f'{nome} ({t["tipo"]}, shape {d}) does not accept rank reduction here: only 2-dimensional matrices of the types '
                       + ', '.join(pv.EDITAVEIS) + '. See mapa_de_camadas.')
            formas[nome] = d
    _reserva('rank reduction', 'Caminho', original=True)
    resto, t0, feitos = [], time.time(), []
    try:
        orig = _original(doms, n)
        ident_e = guardar_edicao('posto', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                              'tensores': nomes, 'manter': manter, 'dominios': doms, 'n': n,
                                              'niveis': {x: nivel(x) for x in doms}, 'como_refazer': 'SVD of each original tensor; keep the fraction `manter` of the largest components'})
        _grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        for nome in nomes:
            feitos.append(por_posto(nome, manter))
        c = _comparar(orig, _caminho_responder(doms, n))
    finally:
        resto = _fim(nomes)
    linhas = [f'{f["tensor"]} ({f["forma"][0]} x {f["forma"][1]}): kept the {f["k"]} strongest components out of {f["posto_cheio"]} '
              f'({f["energia"]:.1%} of the energy of the matrix); {f["mudados"]} numbers changed.' for f in feitos]
    if len(feitos) > 1:
        linhas.append(f'The {len(feitos)} matrices were replaced TOGETHER for the measurement.')
    p = c['p']
    linhas += [f'Measured in a single pass (no written reasoning), {len(doms)} domains x {n} tasks, the same for original and edited.',
               _linha('reduced rank', c)]
    rot = ' + '.join(nomes)
    ident = registrar('posto', f'{rot} with {manter:.0%} of the rank: {c["editado"]}/{c["de"]} vs {c["original"]}/{c["de"]} ({len(doms)} domains x {n}), p {p:.3f}',
                         {'edicao': ident_e, 'hipotese': q.get('hipotese', ''), 'tensores': feitos, 'manter': manter, 'p_mcnemar': round(p, 4),
                          'dominios': doms, 'n': n, **c})
    linhas.append(ensaio('posto', {'tensores': nomes, 'manter': manter}, c, q, c['de'], time.time() - t0, ident_e)[1])
    linhas.append(f'[{ident}; edit saved in {ident_e}; {time.time() - t0:.0f} s] Weights restored: ' + ('yes' if not resto else 'NO, tell the owner (NAO, avise o dono)'))
    linhas.append(f'Limit: with {len(doms) * n} tasks, a difference of 1 or 2 correct answers is not distinguishable from luck; a gain only counts with the chance of luck below '
                  '0.005 (ratchet) and repeated on new tasks: for that use confirmar_edicao with the edit identifier. The continuous score '
                  '(log of the probability of the answer key) moves before correctness does; Z beyond +-2.6 is hardly luck. Nothing was left on.')
    return {'texto': '\n'.join(linhas)}


def caminho_rotas():
    return {'caminho_mapa': a_mapa, 'caminho_pular': a_pular, 'caminho_posto': a_posto}


# ===== grader (was juiz.py) =====
"""Judge, scored forecast and memory between sessions (21/12).

Judge
  sealed set        6 task families that the visible benchmark does not have, plus new numbers from the 8 known templates. Each confirmation
                    spends a new seed, which never comes back. Only the aggregate comes out: no question, answer or answer key.
  controls          the same original twice; rewriting a whole matrix without cutting anything. They separate the effect of the edit from the effect of measuring and rewriting.
  forecast          before each measured edit, the chance (0 to 100) of success. The code scores it afterwards (Brier) and compares it with guessing the historical rate.
Memory
  ensaios.json      one line per attempt, written by the code. precedentes() shows the most similar ones before editing.
  scoreboard/type   Beta(1+successes, 1+failures) per edit type and a suggestion of where to explore (Thompson).
  recipes           edits approved in the sealed confirmation (and the ones refuted with a large measurement).
Success of an attempt = won more than it lost, with a chance of luck of at most 10%. In the confirmation, success = passed the ratchet.
"""

grader_SRV = None
P_SUCESSO = 0.10


def grader_ligar(srv):
    global grader_SRV
    grader_SRV = srv
    try:
        _semear()
    except Exception:
        pass


# ---------------------------------------------------------------- sealed families
# The question text, expected answers and wording below are the sealed benchmark: kept in Portuguese on purpose
# (the levels were calibrated on them). Do not translate or edit.

def g_binario(r, nv):
    n = r.randrange(2 ** (nv + 2), 2 ** (nv + 4))
    return f'Escreva o numero {n} em binario (so os digitos 0 e 1).', bin(n)[2:], 'texto'


def g_resto(r, nv):
    a, b = r.randrange(10 ** nv, 10 ** (nv + 1)), r.randrange(7, 10 + 15 * nv)
    return f'Qual e o resto da divisao de {a} por {b}? Responda so o numero.', str(a % b), 'int'


def g_cifra(r, nv):
    s = ''.join(r.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(2 + nv))
    k = r.randrange(1, 2 + 2 * nv)
    return (f'Troque cada letra de "{s}" pela letra que vem {k} posicoes depois no alfabeto de 26 letras (depois do z volta para o a). '
            'Responda so as letras.', ''.join(chr((ord(c) - 97 + k) % 26 + 97) for c in s), 'texto')


def g_relogio(r, nv):
    h, m, n = r.randrange(24), r.randrange(60), r.randrange(10 * 3 ** (nv - 1), 40 * 3 ** (nv - 1))
    t = (h * 60 + m + n) % 1440
    return f'Agora sao {h:02d}:{m:02d}. Que horas serao daqui a {n} minutos? Responda no formato hh:mm.', f'{t // 60:02d}:{t % 60:02d}', 'hora'


def g_pilha(r, nv):
    pilha, passos = [r.randrange(10, 99)], []
    passos.append(f'coloque {pilha[0]}')
    for _ in range(2 + 2 * nv):
        if len(pilha) > 1 and r.random() < 0.4:
            pilha.pop()
            passos.append('tire o de cima')
        else:
            pilha.append(r.randrange(10, 99))
            passos.append(f'coloque {pilha[-1]}')
    return 'Uma pilha de cartoes comeca vazia. Na ordem: ' + '; '.join(passos) + '. Que numero esta em cima no final? Responda so o numero.', str(pilha[-1]), 'int'


def g_comum(r, nv):
    n = 3 + nv
    a, b = r.sample(range(10, 10 + 4 * n), n), r.sample(range(10, 10 + 4 * n), n)
    return (f'Lista A: {", ".join(map(str, a))}. Lista B: {", ".join(map(str, b))}. Quantos numeros aparecem nas duas listas? Responda so o numero.',
            str(len(set(a) & set(b))), 'int')


LACRADAS = {'binario': g_binario, 'resto': g_resto, 'cifra': g_cifra, 'relogio': g_relogio, 'pilha': g_pilha, 'comum': g_comum}


def _itens_lacrados(fam, nivel, espaco, semente, n):
    saida = []
    for i in range(n):
        p, g, t = LACRADAS[fam](_rng('juiz', fam, nivel, espaco, semente, i), nivel)
        saida.append({'p': p, 'g': g, 't': t})
    return saida


def _regua():
    return _le('juiz_regua.json') or {}


def a_preparar(_, q):
    """Finds, on the ORIGINAL, the level of each sealed family where accuracy is closest to 50%. Owner only."""
    if _regua().get('congelada') and not q.get('refazer'):
        pv.fim('The sealed set is already prepared. Redoing it invalidates the confirmations already made (use refazer=1 if that is what you want).')
    _reserva('preparing the sealed set', 'Juiz', original=True)
    try:
        n, r = max(8, min(32, int(q.get('n', 16)))), {'niveis': {}}
        for fam in LACRADAS:
            curva = {}
            for nv in NIVEIS:
                curva[nv] = round(sum(x[1] for x in responder(_itens_lacrados(fam, nv, 'cal', 1, n))) / n, 3)
                if curva[nv] < 0.15:
                    break
            melhor = min(curva, key=lambda k: abs(curva[k] - 0.5))
            r['niveis'][fam] = {'nivel': melhor, 'acerto': curva[melhor], 'na_faixa': 0.25 <= curva[melhor] <= 0.75}
        r.update(congelada=True, quando=time.strftime('%d/%m/%Y %H:%M'), n_por_nivel=n, corretor=pv.VERSAO)
        _grava('juiz_regua.json', r)
    finally:
        OCUPADO.release()
    fora = [f for f, v in r['niveis'].items() if not v['na_faixa']]
    return {'texto': f'Sealed set prepared: {len(LACRADAS)} new families, level chosen on the original with {n} tasks per level. '
                     + (f'{len(fora)} family(ies) ended up outside the useful range (accuracy far from 50%).' if fora else 'All within the useful range.'),
            'familias': len(LACRADAS), 'fora_da_faixa': len(fora)}


# ---------------------------------------------------------------- attempts (memory) and scored forecast

def _ensaios():
    return _le('ensaios.json') or []


def _chance(q):
    v = q.get('chance')
    if v in (None, ''):
        return None
    v = float(v)
    if not 0 <= v <= 100:
        pv.fim('chance = number from 0 to 100: the chance that this edit succeeds (wins more than it loses, with a chance of luck of at most 10%)')
    return round(v / 100, 4)


def sucesso(c):
    return bool(c['ganhou'] > c['perdeu'] and c['p'] <= P_SUCESSO)


def ensaio(tipo, alvo, c, q, respostas, segundos, edicao, ok=None):
    """Stores the attempt and scores the forecast. Returns (id, sentence about the forecast)."""
    lista = _ensaios()
    ok = sucesso(c) if ok is None else bool(ok)
    ch = _chance(q)
    ident = 't%04d' % (len(lista) + 1)
    lista.append({'id': ident, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'tipo': tipo, 'alvo': alvo, 'de': c['de'], 'original': c['original'],
                  'editado': c['editado'], 'ganhou': c['ganhou'], 'perdeu': c['perdeu'], 'p': c['p'], 'nota_dif': c.get('nota_dif'), 'z': c.get('z'),
                  'sucesso': ok, 'chance': ch, 'respostas': respostas, 'segundos': round(segundos), 'edicao': edicao,
                  'hipotese': str(q.get('hipotese') or '')[:200], 'corretor': pv.VERSAO})
    _grava('ensaios.json', lista)
    if ch is None:
        return ident, f'[{ident}] No numeric forecast in this attempt (chance = 0 to 100).'
    return ident, (f'[{ident}] Forecast scored: you gave a {ch:.0%} chance of success; result: {"SUCCESS" if ok else "no success"} '
                   f'(error of this forecast {(ch - ok) ** 2:.2f}; 0 = perfect, 0.25 = guessing 50%). See the scoreboard.')


def _semear():
    """The first time, brings into memory the pular and posto measurements that are already in the log."""
    if _le('ensaios.json') is not None:
        return
    lista = []
    for m in _le('caderno.json') or []:
        d, linhas = m.get('dados') or {}, []
        if m.get('ferramenta') == 'pular':
            linhas = [('pular', {'camadas': r['camadas'], 'parte': d.get('parte'), 'juntas': len(r['camadas']) > 1}, r) for r in d.get('resultado', [])]
        elif m.get('ferramenta') == 'posto' and 'ganhou' in d:
            nomes = [t['tensor'] for t in d['tensores']] if d.get('tensores') else [d.get('tensor')]
            linhas = [('posto', {'tensores': nomes, 'manter': d.get('manter')}, d)]
        for tipo, alvo, r in linhas:
            p = round(pv.mcnemar(r['perdeu'], r['ganhou'], unilateral=True), 4)
            lista.append({'id': 't%04d' % (len(lista) + 1), 'quando': m['quando'], 'tipo': tipo, 'alvo': alvo, 'de': r['de'], 'original': r['original'],
                          'editado': r['editado'], 'ganhou': r['ganhou'], 'perdeu': r['perdeu'], 'p': p, 'nota_dif': None, 'z': None,
                          'sucesso': bool(r['ganhou'] > r['perdeu'] and p <= P_SUCESSO), 'chance': None, 'respostas': r['de'], 'segundos': None,
                          'edicao': d.get('edicao'), 'hipotese': str(d.get('hipotese') or '')[:200], 'medida': m['id'], 'corretor': m.get('corretor', 1)})
    _grava('ensaios.json', lista)


def _camadas_do(alvo):
    if alvo.get('camadas'):
        return [int(x) for x in alvo['camadas']]
    return [int(m.group(1)) for t in alvo.get('tensores') or [] for m in [re.match(r'blk\.(\d+)\.', str(t))] if m]


def _resumo(e):
    a = e['alvo']
    oque = ('layers ' + '+'.join(map(str, a['camadas'])) + (' together' if a.get('juntas') else '') + f' ({a.get("parte") or "tudo"})') if a.get('camadas') \
        else (', '.join(a.get('tensores') or []) + (f' with {a["manter"]:.0%} of the rank' if a.get('manter') else '')) if a.get('tensores') \
        else str(a.get('descricao') or a)[:120]
    nota = f', score {e["nota_dif"]:+.2f} (Z {e["z"]:+.1f})' if e.get('z') is not None else ''
    prev = f', forecast {e["chance"]:.0%}' if e.get('chance') is not None else ''
    return (f'[{e["id"]} {e["quando"]}] {e["tipo"]}: {oque} -> {e["editado"]}/{e["de"]} vs {e["original"]}/{e["de"]} '
            f'(won {e["ganhou"]}, lost {e["perdeu"]}, luck {e["p"]:.2f}{nota}{prev}) {"SUCCESS" if e["sucesso"] else "no success"}')


def a_precedentes(_, q):
    tipo = q.get('tipo')
    lista = _ensaios()
    tipos = sorted({e['tipo'] for e in lista})
    if not tipo:
        pv.fim('send tipo = ' + ', '.join(tipos or ['pular', 'posto', 'triagem', 'confirmar']) + ' (and, if you want, camadas = list)')
    do_tipo = [e for e in lista if e['tipo'] == tipo]
    cam = q.get('camadas')
    cam = [int(cam)] if isinstance(cam, (int, str)) and str(cam).isdigit() else [int(x) for x in (cam or [])]
    if cam:
        do_tipo.sort(key=lambda e: (min([abs(a - b) for a in _camadas_do(e['alvo']) for b in cam] or [99]), -e['de']))
    else:
        do_tipo.sort(key=lambda e: -e['de'])
    linhas = [f'Attempts of type "{tipo}" in memory: {len(do_tipo)}; successful: {sum(e["sucesso"] for e in do_tipo)}.']
    if do_tipo:
        linhas.append('Most similar' + (f' to layers {cam}' if cam else ' (largest measurements first)') + ':')
        linhas += ['  ' + _resumo(e) for e in do_tipo[:6]]
        pior = max(do_tipo, key=lambda e: e['perdeu'] - e['ganhou'])
        linhas.append('Largest loss of this type: ' + _resumo(pior))
        grandes = [e for e in do_tipo if e['de'] >= 512]
        if grandes:
            linhas.append('Large measurements (512 tasks or more), which weigh more than the small ones:')
            linhas += ['  ' + _resumo(e) for e in grandes[-4:]]
        custo = [e['respostas'] for e in do_tipo if e.get('respostas')]
        linhas.append(f'Average cost: {sum(custo) / max(1, len(custo)):.0f} answers per attempt.')
    else:
        linhas.append('No attempt of this type yet: the forecast starts with no history.')
    linhas.append('Limit: a result with few tasks is a clue, not a fact. A gain of +4 in 256 has already turned into 0 in 1024.')
    return {'texto': '\n'.join(linhas)}


def _placar():
    lista = _ensaios()
    cobradas = [e for e in lista if e.get('chance') is not None]
    saida = {'ensaios': len(lista), 'cobradas': len(cobradas), 'tipos': [], 'ultimas': [_resumo(e) for e in cobradas[-8:]][::-1]}
    if cobradas:
        taxa = sum(e['sucesso'] for e in lista) / len(lista)
        saida.update(brier=round(sum((e['chance'] - e['sucesso']) ** 2 for e in cobradas) / len(cobradas), 4),
                     brier_taxa=round(sum((taxa - e['sucesso']) ** 2 for e in cobradas) / len(cobradas), 4), taxa=round(taxa, 4))
    r = random.Random(len(lista))
    for t in sorted({e['tipo'] for e in lista}):
        es = [e for e in lista if e['tipo'] == t]
        s = sum(e['sucesso'] for e in es)
        custo = [e['respostas'] for e in es if e.get('respostas')]
        saida['tipos'].append({'tipo': t, 'tentativas': len(es), 'sucessos': s, 'media': round((1 + s) / (2 + len(es)), 3),
                               'sorteio': round(r.betavariate(1 + s, 1 + len(es) - s), 3), 'custo': round(sum(custo) / max(1, len(custo)))})
    conf = _le('confirmacoes.json') or []
    saida['confirmacoes'] = [{k: c.get(k) for k in ('id', 'quando', 'edicao', 'aprovada', 'total', 'novas', 'conhecidas', 'critica')} for c in conf][::-1]
    saida['receitas'] = [c['edicao'] for c in conf if c.get('aprovada')]
    saida['lacrado'] = bool(_regua().get('congelada'))
    saida['controles'] = (_le('controles.json') or {}).get('frase')
    return saida


def a_placar(_, q):
    p = _placar()
    linhas = [f'Memory: {p["ensaios"]} attempts stored; {p["cobradas"]} with a numeric forecast.']
    if p['cobradas']:
        linhas.append(f'Error of your forecasts (Brier): {p["brier"]:.3f}. Always guessing the historical success rate ({p["taxa"]:.0%}) would give {p["brier_taxa"]:.3f}. '
                      + ('Your forecasts are BETTER than the guess.' if p['brier'] < p['brier_taxa'] else 'Your forecasts do NOT beat the guess yet.'))
    else:
        linhas.append('No forecast scored yet: send chance (0 to 100) with each edit.')
    linhas.append('Per edit type (attempts, successes, estimated chance of success, average cost in answers):')
    linhas += [f'  {t["tipo"]}: {t["tentativas"]}, {t["sucessos"]}, {t["media"]:.0%}, {t["custo"]}' for t in p['tipos']] or ['  nothing yet']
    if p['tipos']:
        linhas.append('Suggestion of where to explore now (draw proportional to what has worked, with room for what is little tested): '
                      + max(p['tipos'], key=lambda t: t['sorteio'])['tipo'] + '.')
    linhas.append('Recipes approved in the sealed confirmation: ' + (', '.join(p['receitas']) or 'none yet') + '.')
    if p['confirmacoes']:
        linhas.append('Confirmations: ' + '; '.join(f'{c["edicao"]} {"APPROVED" if c["aprovada"] else "rejected"} ({c["total"]})' for c in p['confirmacoes'][:6]))
    if p['ultimas']:
        linhas.append('Latest scored forecasts:')
        linhas += ['  ' + x for x in p['ultimas']]
    linhas.append('Success = won more than it lost with a chance of luck of at most 10%. A successful attempt is not yet a gain: only the sealed confirmation approves.')
    return dict(p, texto='\n'.join(linhas))


# ---------------------------------------------------------------- applying a stored recipe

def _tensores_da(ed):
    if ed['origem'] == 'posto':
        return list(ed.get('tensores') or [ed['tensor']])
    if not ed.get('expandida'):
        pv.fim(f'Edit {ed["id"]} ({ed["origem"]}) does not store its operations; it cannot be confirmed.')
    return list(dict.fromkeys(e['tensor'] for e in ed['expandida']))


def _aplicar(ed):
    if ed['origem'] == 'posto':
        for nome in _tensores_da(ed):
            por_posto(nome, float(ed['manter']))
    elif ed['origem'] == 'pular':
        for nome in _tensores_da(ed):
            _zerar(nome)
    else:
        aplicar(ed['expandida'])


# ---------------------------------------------------------------- sealed confirmation

def a_confirmar(_, q):
    reg = _regua()
    if not reg.get('congelada'):
        pv.fim('The sealed set has not been prepared yet (the owner prepares it from the Entorno screen).')
    ed = ler_edicao(q.get('edicao'))
    nomes = _tensores_da(ed)
    n = max(16, min(128, int(q.get('n', 64))))
    cat = _le('catraca.json') or CATRACA
    _reserva('sealed confirmation', 'Juiz', original=True)
    resto, t0, c, crit = [], time.time(), None, []
    try:
        k = _semente('confirmacao')
        lote = {'novas': [it for f in LACRADAS for it in _itens_lacrados(f, reg['niveis'][f]['nivel'], 'lacrado', k, n)],
                'conhecidas': [it for d in GERADORES for it in itens(d, nivel(d), 'lacrado', k, n)]}
        orig = {g: responder(l) for g, l in lote.items()}
        _grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        _aplicar(ed)
        novo = {g: responder(l) for g, l in lote.items()}
        crit = [confere_critica(grader_SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '', regra) for p, regra in CRITICA]
        c = {g: pareado(orig[g], novo[g]) for g in lote}
        c['total'] = pareado(orig['novas'] + orig['conhecidas'], novo['novas'] + novo['conhecidas'])
    finally:
        resto = _fim(nomes)
    t = c['total']
    saldo = t['ganhou'] - t['perdeu']
    aprovada = bool(saldo >= cat['alvo']['ganho_liquido_minimo'] and t['p_exato'] <= cat['alvo']['p_maximo'] and all(crit) and not resto
                    and min(c[g]['ganhou'] - c[g]['perdeu'] for g in ('novas', 'conhecidas')) >= 0)
    conf = _le('confirmacoes.json') or []
    ident_c = 'c%03d' % (len(conf) + 1)
    conf.append({'id': ident_c, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'edicao': ed['id'], 'origem': ed['origem'], 'semente': k, 'n': n, 'aprovada': aprovada,
                 'total': f'{t["editado"]}/{t["de"]} vs {t["original"]}/{t["de"]}', 'novas': c['novas'], 'conhecidas': c['conhecidas'], 'geral': t,
                 'critica': f'{sum(crit)} of {len(crit)}', 'restaurado': not resto, 'corretor': pv.VERSAO})
    _grava('confirmacoes.json', conf)
    ident, prev = ensaio('confirmar', {'descricao': f'edit {ed["id"]} ({ed["origem"]})', 'tensores': nomes[:8]}, t, q, 2 * t['de'], time.time() - t0, ed['id'], aprovada)
    registrar('confirmar', f'sealed confirmation of edit {ed["id"]} ({ed["origem"]}): {t["editado"]}/{t["de"]} vs {t["original"]}/{t["de"]}, '
                 f'luck {t["p"]:.3f}: {"APPROVED" if aprovada else "rejected"}', {'confirmacao': ident_c, 'edicao': ed['id'], 'aprovada': aprovada, **t})
    linhas = [f'Sealed confirmation {ident_c} of edit {ed["id"]} ({ed["origem"]}, {len(nomes)} tensors). New questions that were never used and do not come back: '
              f'{len(LACRADAS)} families that the visible benchmark does not have + new numbers from the {len(GERADORES)} known templates, {n} of each.',
              'New families:       ' + medida_frase(c['novas']),
              'Known templates:    ' + medida_frase(c['conhecidas']),
              'Total:              ' + medida_frase(t),
              f'Critical suite: {sum(crit)} of {len(crit)}. Weights restored: ' + ('yes' if not resto else 'NO, tell the owner (NAO, avise o dono)'),
              f'Rule registered beforehand (ratchet): net gain of at least {cat["alvo"]["ganho_liquido_minimo"]}, chance of luck of at most '
              f'{cat["alvo"]["p_maximo"]}, whole critical suite, neither of the two groups with a negative balance.',
              'VERDICT: ' + ('APPROVED. The recipe goes into the library; turning it on for good is still the decision of the owner.' if aprovada
                             else f'REJECTED (balance {saldo:+d}). The edit did not show a gain that holds on new questions.'),
              prev, f'[{time.time() - t0:.0f} s] Only the aggregate is shown: the sealed questions are not shown to anyone.']
    return {'texto': '\n'.join(linhas), 'aprovada': aprovada}


# ---------------------------------------------------------------- engineering controls

def a_controles(_, q):
    nome = q.get('tensor') or 'blk.8.ssm_out.weight'
    n = max(4, min(32, int(q.get('n', 16))))
    _reserva('controls', 'Juiz', original=True)
    resto, t0 = [], time.time()
    try:
        lote = [it for d in GERADORES for it in itens(d, nivel(d), 'vis', 1, n)]
        a, b = responder(lote), responder(lote)
        rep = pareado(a, b)
        _grava('andamento.json', {'tensores': [nome], 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        with grader_SRV.TRAVA:
            _, _, mud_id = pv.percorrer(grader_SRV.sessao(), nome, None, None, lambda x: x)
        f = por_posto(nome, 1.0)
        reg = pareado(a, responder(lote))
    finally:
        resto = _fim([nome])
    with grader_SRV.TRAVA:
        dif = pv.difere(grader_SRV.sessao(), nome)
    frase = (f'original twice: {rep["iguais"]:.0%} of the answers identical, score {rep["nota_dif"]:+.3f}; rewriting {nome} without cutting: '
             f'{f["mudados"]} numbers changed, {reg["editado"]}/{reg["de"]} vs {reg["original"]}/{reg["de"]} (won {reg["ganhou"]}, lost {reg["perdeu"]}); '
             f'bytes different from disk after restoring: {dif}')
    _grava('controles.json', {'quando': time.strftime('%d/%m/%Y %H:%M'), 'tensor': nome, 'n': n, 'repeticao': rep, 'identidade_mudados': int(mud_id),
                                 'regravacao': dict(reg, mudados=f['mudados']), 'bytes_diferentes': dif, 'frase': frase, 'corretor': pv.VERSAO})
    registrar('controles', 'judge controls: ' + frase, {'repeticao': rep, 'regravacao': reg, 'mudados': f['mudados'], 'bytes_diferentes': dif})
    linhas = [f'Judge controls ({len(lote)} visible tasks, a single pass).',
              f'1. The same original twice: {rep["iguais"]:.0%} of the answers identical, {rep["ganhou"]} more correct and {rep["perdeu"]} fewer, '
              f'continuous score {rep["nota_dif"]:+.3f}. ' + ('The measurement repeats: a difference between original and edited comes from the edit.' if rep['iguais'] == 1 and not rep['nota_dif']
                                                          else 'The measurement does NOT repeat identically: this much is measurement noise, discount it from any result.'),
              f'2. Writing back the same numbers of {nome}: {mud_id} numbers changed (expected 0).',
              f'3. Decomposing and rewriting {nome} WITHOUT cutting anything: {f["mudados"]} numbers changed just from decomposing and requantizing; '
              + medida_frase(reg) + '. That is the effect of rewriting; the effect of cutting is whatever goes beyond it.',
              f'4. After restoring, bytes different from disk in {nome}: {dif}. Weights restored: ' + ('yes' if not resto and not dif else 'NO, tell the owner (NAO, avise o dono)'),
              f'[{time.time() - t0:.0f} s]']
    return {'texto': '\n'.join(linhas), 'frase': frase}


def grader_rotas():
    return {'grader_placar': a_placar, 'grader_precedentes': a_precedentes, 'grader_confirmar': a_confirmar, 'grader_controles': a_controles,
            'grader_preparar': a_preparar}


# ===== regras (was regras.py) =====
"""Naming by paired interventions. The measurement records use the item ID as the key.
The test items, the verdicts and the part names are kept in Portuguese on purpose: they are saved in regras.json and compared."""

VERSAO = 2
ITENS_C = 60
MIN_CANDIDATO = 4
MINUTOS = 110
EQUIVALENCIA = 10
LIMIAR = 5
USAR_IA = True
ITENS_A, ITENS_B, SENTINELAS = 7, 15, 8
ITENS_CALIBRACAO = 8
FAIXA_CALIBRACAO = (.35, .75)
INTERVALO_CONTROLE = 10
FRACAO_COLAPSO = .20
SEM, INCOMPLETO, TRIAGEM, INC, PEQUENA, MENOS, MAIS, COLAPSO = (
    'Sem teste neste modelo', 'Teste incompleto', 'Só triagem', 'Inconclusivo',
    'Variação pequena', 'Menos acertos', 'Mais acertos', 'Colapso')
DESCONHECIDO = 'Peça sem papel conhecido'

PAPEIS = dict(linha.split('|') for linha in """output|Saída de palavras
output_hc_down|Descida dos canais de saída
output_hc_norm|Ajuste dos canais de saída
output_hc_up|Subida dos canais de saída
per_layer_token_embd|Representação de palavras por camada
token_embd|Representação das palavras
attn_gate|Porta da atenção
attn_qkv|Consulta, chave e valor juntos
ffn_down_exps|Descida dos especialistas por rota
ffn_down_shexp|Descida do especialista comum
ffn_gate_exps|Porta dos especialistas por rota
ffn_gate_inp|Seleção dos especialistas por rota
ffn_gate_inp_shexp|Seleção do especialista comum
ffn_gate_shexp|Porta do especialista comum
ffn_up_exps|Subida dos especialistas por rota
ffn_up_shexp|Subida do especialista comum
hc_attn_down|Descida dos canais da atenção
hc_attn_inject|Entrada nos canais da atenção
hc_attn_norm|Ajuste dos canais da atenção
hc_attn_up|Subida dos canais da atenção
hc_ffn_down|Descida dos canais de transformação
hc_ffn_inject|Entrada nos canais de transformação
hc_ffn_norm|Ajuste dos canais de transformação
hc_ffn_up|Subida dos canais de transformação
ssm_a|Parâmetro A do estado
ssm_alpha|Parâmetro alfa do estado
ssm_beta|Parâmetro beta do estado
ssm_conv1d|Filtro local do estado
ssm_dt.bias|Ajuste do passo do estado
ssm_norm|Ajuste de escala do estado
ssm_out|Saída do estado
ple_conv1d|Filtro local da entrada por camada
ple_key|Chave da entrada por camada
ple_norm_conv|Ajuste do filtro por camada
ple_norm_key|Ajuste da chave por camada
ple_norm_query|Ajuste da consulta por camada
ple_value|Valor da entrada por camada
attn_k|Chave da atenção
attn_k_norm|Ajuste da chave da atenção
attn_output|Saída da atenção
attn_q|Consulta da atenção
attn_q_norm|Ajuste da consulta da atenção
attn_v|Valor da atenção
indexer.k_norm|Ajuste da chave do índice
indexer.k_proj|Chave do índice
indexer.q_norm|Ajuste da consulta do índice
indexer.q_proj|Consulta do índice
ffn_down|Descida da transformação
ffn_gate|Porta da transformação
ffn_up|Subida da transformação""".splitlines())


def chave(nome):
    return re.sub(r'^blk\.\d+\.', '', nome)


def papel(nome):
    return PAPEIS.get(chave(nome).removesuffix('.weight'), DESCONHECIDO)


def salvar(caminho, dados):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(dados, f, ensure_ascii=False)
    os.replace(tmp, caminho)


def preservar(caminho):
    caminho = Path(caminho)
    destino = Path(str(caminho) + '.antes-regras')
    if destino.exists() or not caminho.exists():
        return
    with tempfile.NamedTemporaryFile(dir=caminho.parent, delete=False) as tmp:
        temporario = Path(tmp.name)
    try:
        shutil.copyfile(caminho, temporario)
        try:
            os.link(temporario, destino)
        except FileExistsError:
            pass
    finally:
        temporario.unlink()


def gerar_perfil(perfil):
    import model_tabs
    if perfil not in model_tabs._perfis() or Path(perfil).name != perfil:
        raise ValueError('Unknown profile')
    tipos = sorted({chave(n) for n in model_tabs._tensores(perfil)})
    caminho = Path(model_tabs.weight_shapes_PASTA) / f'nomes_{perfil}.json'
    preservar(caminho)
    salvar(caminho,
           {'nomes': {k: [papel(k), SEM] for k in tipos}})


def pares(base, novo, ids):
    p = g = m = 0
    for i in ids:
        a, b = base[i]['acerto'], novo[i]['acerto']
        p += a > b
        g += b > a
        m += a == b == 1
    n = len(ids)
    return dict(n=n, perdas=p, ganhos=g, mantidos=m, erros=n-p-g-m,
                original=m+p, atual=m+g, D=100*(g-p)/n, p=mcnemar(p, g))


def plano(sessao, escritas, zero_ok):
    grupos, camadas = {}, {}
    for nome, t in sessao.tensores.items():
        k = chave(nome)
        alvos = grupos.setdefault(k, [])
        if nome in sessao.ende and t['tipo'] in zero_ok:
            alvos.append(nome)
        if k != nome:
            camadas.setdefault(int(nome.split('.')[1]), []).append(nome)
    plano = {}
    for k, nomes in grupos.items():
        nomes.sort(key=lambda n: int(n.split('.')[1]) if chave(n) != n else -1)
        if len(nomes) > 4:
            nomes = [nomes[int((i+.5)*len(nomes)/4)] for i in range(4)]
        plano[k] = dict(papel=papel(k), alvos=nomes)
    for camada, nomes in camadas.items():
        alvos = sorted(n for n in nomes if chave(n) in escritas)
        if any(n not in grupos[chave(n)] for n in alvos):
            alvos = []
        tipo = 'estado' if any(chave(n) == 'ssm_out.weight' for n in nomes) else 'atenção'
        plano[str(camada)] = dict(papel=f'Camada {camada} · {tipo}', alvos=alvos)
    return plano


class RestauracaoFalhou(RuntimeError):
    pass


class TempoEsgotado(Exception):
    pass


def intervir(modelo, alvos, medir, controle=False):
    tocados = []
    try:
        with getattr(modelo, 'trava', nullcontext()):
            for alvo in alvos:
                modelo.conferir(alvo, False)
                tocados.append(alvo)
                modelo.zerar(alvo)
            for alvo in alvos:
                modelo.conferir(alvo, True)
        if not controle:
            medir()
    finally:
        erros = []
        with getattr(modelo, 'trava', nullcontext()):
            for alvo in reversed(tocados):
                try:
                    modelo.restaurar(alvo)
                    modelo.conferir(alvo, False)
                except (Exception, SystemExit) as e:
                    erros.append(f'{alvo}: {e}')
                    if hasattr(modelo, 'marcar_pendente'):
                        try:
                            modelo.marcar_pendente(alvo)
                        except (Exception, SystemExit) as marca:
                            erros.append(str(marca))
        if erros:
            raise RestauracaoFalhou(', '.join(erros))
    if controle:
        medir()


def sem_proc(caminho):
    """The panel reads the model files through /proc/<pid>/root: without removing that, the identity changed every time the engine restarted
    and the rule-based measurement did not resume."""
    return re.sub(r'^/proc/\d+/root(?=/)', '', caminho)


class ModeloPainel:
    def __init__(self, srv):
        import tabs
        self.trava = srv.TRAVA
        self.s = srv.sessao()
        if self.s.est['editados']:
            raise ValueError('Restore the edited weights before measuring.')
        arquivos = sorted({t['arq'] for t in self.s.tensores.values()})
        self.identidade = [[sem_proc(a), os.stat(a).st_size, os.stat(a).st_mtime_ns] for a in arquivos]
        self.plano = plano(self.s, tabs.ESCRITAS, tabs.ZERO_OK)

    def responder(self, item):
        return pedir(item['p'] + SUFIXOS['direto'], MAXTOK['direto'])[0]

    def escolher(self, efeito):
        return pedir(f'Efeito confirmado: {efeito}. Escolha somente um ID: contagem ou saldo.', 8)[0].strip()

    def conferir(self, alvo, zero):
        t, end = self.s.tensor(alvo)
        with open(t['arq'], 'rb') as f:
            f.seek(t['pos'])
            for p in range(0, t['bytes'], 8 << 20):
                n = min(8 << 20, t['bytes'] - p)
                esperado = bytes(n) if zero else f.read(n)
                if len(esperado) != n or self.s.mem.ler(end+p, n) != esperado:
                    raise ValueError(f'Read-back failed: {alvo}, byte {p}')

    def zerar(self, alvo):
        self.s.marcar(alvo, 'teste de nomes por regras')
        t, end = self.s.tensor(alvo)
        for p in range(0, t['bytes'], 8 << 20):
            self.s.mem.gravar(end+p, bytes(min(8 << 20, t['bytes']-p)))

    def marcar_pendente(self, alvo):
        self.s.marcar(alvo, 'restauração pendente nas regras')

    def restaurar(self, alvo):
        pv.restaurar(self.s, alvo)


def protocolo(modelo, arquivo, minutos=None, passo=lambda texto, pct: None):
    inicio = time.monotonic()
    limite = inicio + 60*(MINUTOS if minutos is None else minutos)
    arquivo = Path(arquivo)
    if arquivo.exists():
        d = json.loads(arquivo.read_text(encoding='utf8'))
        if isinstance(d['identidade'], list):                 # measurement saved before 25/12: the path still had the pid
            d['identidade'] = [[sem_proc(x[0]), *x[1:]] if isinstance(x, list) and x and isinstance(x[0], str) else x for x in d['identidade']]
        if (d['identidade'], d['versao'], d['plano']) != (modelo.identidade, VERSAO, modelo.plano):
            raise ValueError('The GGUF, the targets or the protocol changed. Archive regras.json before measuring.')
    else:
        d = dict(identidade=modelo.identidade, versao=VERSAO, plano=modelo.plano,
                 itens={}, lotes={}, medidas={}, calibracao={}, niveis={}, controles={}, condicoes={},
                 intervencoes=0, frases={})
    def grava():
        salvar(arquivo, d)

    def lote(espaco, assunto, nv, quantidade):
        prefixo = f'{espaco}/{assunto}/{nv}'
        if prefixo not in d['lotes']:
            usados = {it['p'] for it in d['itens'].values()}
            ids = []
            for semente in range(100):
                for j, item in enumerate(itens(assunto, nv, espaco, semente, quantidade)):
                    if item['p'] in usados:
                        continue
                    i = f'{prefixo}/{semente}/{j}'
                    usados.add(item['p'])
                    ids.append(i)
                    d['itens'][i] = dict(item, assunto=assunto)
                    if len(ids) == quantidade:
                        break
                if len(ids) == quantidade:
                    break
            if len(ids) != quantidade:
                raise ValueError('The generator ran out of distinct questions')
            d['lotes'][prefixo] = ids
        return d['lotes'][prefixo]

    def medir(reg, ids):
        for i in ids:
            if i in reg and 'acerto' in reg[i]:
                continue
            if time.monotonic() >= limite:
                raise TempoEsgotado()
            it = d['itens'][i]
            try:
                reg[i] = corrigir(modelo.responder(it), it['g'], it['t'])
            except (Exception, SystemExit) as e:
                reg[i] = dict(erro=str(e))
                raise

    def rodada(reg, ids, alvos=(), controle=False):
        if reg.get('ok'):
            return
        if reg.get('erro') and alvos and not reg['erro'].startswith('TempoEsgotado:'):
            reg.setdefault('tentativas', []).append({'erro': reg.pop('erro'),
                                                     'respostas': reg.pop('respostas', {})})
        respostas = reg.setdefault('respostas', {})
        reg['ok'] = False
        try:
            intervir(modelo, alvos, lambda: medir(respostas, ids), controle)
            reg.update(ok=True, erro=None)
        except (Exception, SystemExit) as e:
            reg['erro'] = type(e).__name__ + ': ' + str(e)
            raise
        finally:
            grava()

    invalidas = 0

    def tentativa(reg, ids, alvos):
        nonlocal invalidas
        try:
            rodada(reg, ids, alvos)
        except (RestauracaoFalhou, TempoEsgotado):
            raise
        except (Exception, SystemExit) as e:
            invalidas += 1
            if invalidas >= 3:
                raise RuntimeError(f'Three invalid conditions in a row. Last error: {e}') from e
        else:
            invalidas = 0

    try:
        for a in GERADORES:
            if a in d['niveis']:
                continue
            taxas = {}
            for nv in NIVEIS:
                passo(f'Calibrating {ROTULO[a]}, level {nv}', 0)
                ids = lote('cal', a, nv, ITENS_CALIBRACAO)
                reg = d['calibracao'].setdefault(f'{a}/{nv}', {})
                rodada(reg, ids)
                taxas[nv] = sum(x['acerto'] for x in reg['respostas'].values()) / len(ids)
                if FAIXA_CALIBRACAO[0] <= taxas[nv] <= FAIXA_CALIBRACAO[1]:
                    break
            melhor = min(taxas, key=lambda k: abs(taxas[k]-.55))
            d['niveis'][a] = dict(nivel=melhor, taxa=taxas[melhor], apto=FAIXA_CALIBRACAO[0] <= taxas[melhor] <= FAIXA_CALIBRACAO[1])
            grava()
        for fase, n in [('A', ITENS_A), ('B', ITENS_B)]:
            ids = [i for a in GERADORES for i in lote(fase, a, d['niveis'][a]['nivel'], n)]
            todos = ids + (lote('A', 'humano', 0, SENTINELAS) if fase == 'A' else [])
            for vez in (1, 2):
                passo(f'Original {vez}, batch {fase}', 2)
                reg = d['medidas'].setdefault(f'{fase}{vez}', {})
                t = time.monotonic()
                if not reg.get('ok'):
                    rodada(reg, todos)
                    reg['segundos'] = time.monotonic()-t
                    grava()
            base = d['medidas'][fase+'1']['respostas']
            fila = [k for k, v in modelo.plano.items() if v['alvos']]
            if fase == 'B':
                fila = [k for k in fila if d['condicoes'].get(k, {}).get('A', {}).get('ok')]
                fila.sort(key=lambda k: -abs(d['condicoes'][k]['A']['total']['D']))
            for ctrl in d['controles'].values():
                if ctrl['fase'] == fase and 'total' not in ctrl:
                    rodada(ctrl, todos, ctrl['alvos'], True)
                    ctrl['total'] = pares(base, ctrl['respostas'], ids)
                    grava()
            for j, k in enumerate(fila):
                alvos = modelo.plano[k]['alvos']
                c = d['condicoes'].setdefault(k, {})
                r = c.setdefault(fase, {})
                if r.get('ok') and 'total' in r:
                    continue
                if time.monotonic()+d['medidas'][fase+'1'].get('segundos', 0) >= limite:
                    raise TempoEsgotado()
                passo(f'Batch {fase}, {k}', (5 if fase == 'A' else 52)+45*j/len(fila))
                tentativa(r, todos, alvos)
                if r.get('ok'):
                    r['total'] = pares(base, r['respostas'], ids)
                    r['assuntos'] = {a: pares(base, r['respostas'], [i for i in todos if d['itens'][i]['assunto']==a])
                                 for a in dict.fromkeys(d['itens'][i]['assunto'] for i in todos)}
                d['intervencoes'] += 1
                if d['intervencoes'] % INTERVALO_CONTROLE == 0:
                    ctrl = d['controles'].setdefault(str(d['intervencoes']), dict(fase=fase, alvos=alvos))
                    grava()
                    rodada(ctrl, todos, alvos, True)
                    ctrl['total'] = pares(base, ctrl['respostas'], ids)
                grava()
        def controle_c(ctrl):
            assunto = ctrl['assunto']
            ids = d['lotes'][f"C/{assunto}/{d['niveis'][assunto]['nivel']}"]
            rodada(ctrl, ids, ctrl['alvos'], True)
            base = d['medidas']['C/'+assunto]['respostas']
            ctrl['total'] = pares(base, ctrl['respostas'], ids)
            grava()

        for ctrl in d['controles'].values():
            if ctrl['fase'] == 'C' and 'total' not in ctrl:
                controle_c(ctrl)
        preliminar, _ = resultados(d)
        fila = [(k, r['candidato']) for k, r in preliminar.items() if r['candidato']]
        for k, candidato in sorted(fila, key=lambda par: -abs(par[1]['D'])):
            assunto = candidato['assunto']
            ids = lote('C', assunto, d['niveis'][assunto]['nivel'], ITENS_C)
            base = d['medidas'].setdefault('C/'+assunto, {})
            reg = d['condicoes'][k].setdefault('C', {'assunto': assunto})
            if 'total' in reg:
                continue
            passo(f'Original C, {assunto}', 97)
            rodada(base, ids)
            passo(f'Batch C, {k}, {assunto}', 98)
            tentativa(reg, ids, modelo.plano[k]['alvos'])
            if reg.get('ok'):
                reg['total'] = pares(base['respostas'], reg['respostas'], ids)
            d['intervencoes'] += 1
            if d['intervencoes'] % INTERVALO_CONTROLE == 0:
                ctrl = dict(fase='C', assunto=assunto, alvos=modelo.plano[k]['alvos'])
                d['controles'][str(d['intervencoes'])] = ctrl
                grava()
                controle_c(ctrl)
            grava()
    except TempoEsgotado:
        pass
    finally:
        d['resultados'], d['resumo'] = resultados(d)
        grava()
    for k, r in d['resultados'].items():
        if USAR_IA and r['confirmado'] and k not in d['frases'] and time.monotonic() < limite:
            try:
                frase = modelo.escolher(r['efeito'])
            except (Exception, SystemExit):
                frase = ''
            d['frases'][k] = frase if frase in ('contagem', 'saldo') else 'contagem'
            grava()
    d['resultados'], d['resumo'] = resultados(d)
    grava()
    return d



def resultados(d):
    cs = d['condicoes']
    ruido = max([abs(c['total']['D']) for c in d['controles'].values() if 'total' in c] or [0])
    bases = {}
    for fase in 'AB':
        orig, rep = [d['medidas'].get(fase+v, {}) for v in '12']
        if orig.get('ok') and rep.get('ok'):
            ids = [i for i in orig['respostas'] if d['itens'][i]['assunto'] != 'humano']
            ruido = max(ruido, abs(pares(orig['respostas'], rep['respostas'], ids)['D']))
            bases[fase] = {}
            for a in GERADORES:
                sub = [i for i in ids if d['itens'][i]['assunto']==a]
                bases[fase][a] = [sum(orig['respostas'][i]['acerto'] for i in sub), len(sub)]
    completas = {k: c for k,c in cs.items() if 'total' in c.get('B', {})}
    globais = holm({k: c['B']['total']['p'] for k,c in completas.items()})
    subtestes = holm({k: c['C']['total']['p'] for k,c in completas.items()
                      if 'total' in c.get('C', {})})
    saida = {}
    for k, info in d['plano'].items():
        c = cs.get(k, {})
        a, b = [c.get(f, {}).get('total') for f in 'AB']
        candidato = None
        confirmado = False
        efeito = SEM if not info['alvos'] else INCOMPLETO
        if a:
            erro = c.get('B', {}).get('erro') or ''
            efeito = INCOMPLETO if erro and not erro.startswith('TempoEsgotado:') else TRIAGEM
        if b and any('total' not in ctrl for ctrl in d['controles'].values()):
            efeito = INCOMPLETO
        elif b:
            delta = b['D']
            confirmado = k in globais and a['D']*delta > 0 and abs(delta) > max(LIMIAR, ruido)
            if confirmado:
                efeito = MAIS if delta > 0 else MENOS
                if delta < 0 and b['atual'] <= FRACAO_COLAPSO*b['original']:
                    efeito = COLAPSO
                else:
                    for assunto, vb in c['B']['assuntos'].items():
                        if not d['niveis'][assunto]['apto']:
                            continue
                        va = c['A']['assuntos'][assunto]
                        saldo = sum(v['ganhos']-v['perdas'] for v in (va, vb))
                        dif = 100*saldo/(va['n']+vb['n'])
                        if saldo*delta > 0 and abs(saldo) >= MIN_CANDIDATO:
                            if candidato is None or abs(dif) > abs(candidato['D']):
                                candidato = dict(assunto=assunto, D=dif)
                    rc = c.get('C', {})
                    if candidato and k in subtestes and rc['assunto'] == candidato['assunto']:
                        dc = rc['total']['D']
                        if dc*delta > 0 and abs(dc) > max(LIMIAR, ruido):
                            efeito += ' em ' + ROTULO[rc['assunto']].lower()
            else:
                lo, hi = intervalo(b['perdas'], b['ganhos'], b['n'])
                efeito = PEQUENA if -EQUIVALENCIA < lo <= hi < EQUIVALENCIA and ruido < EQUIVALENCIA else INC
        frases = []
        for fase, v in [('A', a), ('B', b)]:
            if v:
                frases.append(f"Batch {fase}: {v['original']} → {v['atual']} correct out of {v['n']}; "
                              f"lost {v['perdas']}, won {v['ganhos']}.")
        if frases:
            cam = sorted({int(n.split('.')[1]) for n in info['alvos'] if n.startswith('blk.')})
            onde = 'in layers '+', '.join(map(str,cam)) if cam else 'in the global part'
            frases.insert(0, 'Zeroing verified '+onde+'.')
        if confirmado and d['frases'].get(k)=='saldo':
            frases.append(f"Confirmed net change: {b['ganhos']-b['perdas']:+d} correct answers.")
        teste = {f: {v: c[f][v] for v in ('total','assuntos','assunto','erro') if v in c[f]}
                 for f in c}
        saida[k] = dict(papel=info['papel'], efeito=efeito, nome=efeito if k.isdigit() else info['papel'],
                        faz=' '.join(frases) or efeito, certeza='alta' if confirmado else 'baixa',
                        por='regra', candidato=candidato, confirmado=confirmado, teste=teste)
    return saida, dict(ruido=ruido if bases else None, base=bases, calibracao=d['niveis'],
                       confirmadas=sum(r['confirmado'] for r in saida.values()))
