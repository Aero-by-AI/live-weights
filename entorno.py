"""Self-improvement environment (stages 1 to 3 of ENTORNO.md).

Stage 1: benchmark from seeded generators (the task and the expected answer come from a program), exact checker, critical suite.
Stage 2: triage: applies a candidate (any weight edit), measures it against the champion on the same tasks and always restores.
Stage 3: ratchet rule recorded in a file, and blind search (sign SPSA) over one gain per layer.

The code measures and writes the report. The model only chooses what to try.
"""
import datetime
import hashlib
import json
import os
import random
import re
import threading
import time
import unicodedata

import numpy as np

import correcao
import pesos_vivo as pv
import trabalho

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'entorno')
SRV = None                       # server module (TRAVA, sessao, _pedir, _diario, ENSAIO)
JOB = {'nome': None}
TRAVA_JOB = trabalho.Fila('Entorno')      # alias for the panel's single reservation (trabalho.py)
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
    return correcao.corrigir(resposta or '', gabarito, tipo)['acerto']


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
    j = SRV._pedir(texto + (SUFIXOS[modo()] if sufixo else ''), max_tokens or MAXTOK[modo()])
    return j['choices'][0]['message'].get('content') or ''


def _passo(n=1):
    JOB['feito'] = JOB.get('feito', 0) + n
    if JOB.get('cancelar'):
        pv.fim('cancelled')
    if time.time() > JOB.get('prazo', 9e18):
        pv.fim('time limit exceeded')


def _responder(lista):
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
    r = {'niveis': {}, 'congelada': False, 'modo': q.get('modo') if q.get('modo') in SUFIXOS else modo(), 'corretor': correcao.VERSAO}
    _grava('regua.json', r)
    for d in GERADORES:
        curva = {}
        for nv in NIVEIS:
            ac = sum(a for _, a in _responder(itens(d, nv, 'cal', 1, n))) / n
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
    if SRV.ENSAIO['info']:
        pv.fim('A trial is in progress; wait for it to restore.')
    with SRV.TRAVA:
        ed = SRV.sessao().est['editados']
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
            c = SRV._ler_conceito(e['conceito'])
            for L, esp in SRV._grupo(c, e.get('grupo', 'conceito')):
                saida.append({'tensor': f'blk.{L}.ffn_down_exps.weight', 'bloco': int(esp), 'op': 'mul', 'valor': float(e['f'])})
        else:
            if e.get('op') not in ('mul', 'soma', 'fixar', 'ruido'):
                pv.fim('op must be mul, soma, fixar or ruido')
            saida.append({'tensor': e['tensor'], 'op': e['op'], 'valor': float(e['valor']),
                          **{k: int(e[k]) for k in ('bloco', 'linha') if e.get(k) is not None}})
    if not saida:
        pv.fim('no edits')
    with SRV.TRAVA:                                   # checks everything BEFORE writing anything
        s = SRV.sessao()
        for nome in {e['tensor'] for e in saida}:
            t, _ = s.tensor(nome)
            pv.checar_editavel(t, 0, t['n'])
    return saida


def camadas_da_familia(familia):
    """Tensors blk.N.<familia>.weight that exist and are on the GPU, in layer order (not every layer has every family)."""
    with SRV.TRAVA:
        s = SRV.sessao()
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
    with SRV.TRAVA:
        s = SRV.sessao()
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
    with SRV.TRAVA:                                   # the list in the file holds even if the edit stopped halfway
        s = SRV.sessao()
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
            SRV._diario(evento='entorno: restored after restart', tensores=len(nomes))
    trabalho.insistir('Entorno', 'restore after restart', volta)


# ---------------------------------------------------------------- measurement and triage

def _lote(dominios, n, espaco, semente):
    return {d: itens(d, nivel(d), espaco, semente, n) for d in dominios}


def _medir(lote):
    return {d: _responder(lista) for d, lista in lote.items()}


def _base(dominios, n):
    """Champion answers on the visible part. Stored: generation is deterministic."""
    b = _le('base.json') or {}
    velhos = [d for d in b if b[d].get('corretor') != correcao.VERSAO]
    for d in velhos:                                         # scores from the old grader are never compared with the new one's: regraded from the stored answers
        b[d]['acertos'] = [acerto(r, it) for r, it in zip(b[d]['respostas'], itens(d, b[d]['nivel'], 'vis', 1, len(b[d]['respostas'])))]
        b[d]['corretor'] = correcao.VERSAO
    if velhos:
        _grava('base.json', b)
    falta = [d for d in dominios if len(b.get(d, {}).get('acertos', [])) < n or b[d].get('nivel') != nivel(d)]
    JOB['total'] = JOB.get('total', 0) + len(falta) * n
    for d in falta:
        r = _responder(itens(d, nivel(d), 'vis', 1, n))
        b[d] = {'nivel': nivel(d), 'respostas': [x for x, _ in r], 'acertos': [a for _, a in r], 'corretor': correcao.VERSAO, 'quando': time.strftime('%d/%m/%Y %H:%M')}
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
                          'saldo': len(g) - len(p), 'p_mcnemar': round(correcao.mcnemar(len(p), len(g), unilateral=True), 4)}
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
        SRV._diario(**reg)
    if relato:
        import juiz
        g, pe = sum(x['ganhos'] for x in por_dom.values()), sum(x['perdas'] for x in por_dom.values())
        c = {'de': len(doms) * n, 'original': sum(x['campeao'] for x in por_dom.values()), 'editado': sum(x['candidato'] for x in por_dom.values()),
             'ganhou': g, 'perdeu': pe, 'p': round(correcao.mcnemar(pe, g, unilateral=True), 4)}
        relato['previsao'] = juiz.ensaio('triagem', {'descricao': str(q.get('hipotese') or '')[:100], 'tensores': tocados[:8]}, c, q, c['de'],
                                         relato['segundos'], ident)[1]
    hist = _le('triagens.json') or []
    hist.append({'quando': time.strftime('%d/%m/%Y %H:%M'), 'hipotese': q.get('hipotese', ''), 'edicoes': edicoes[:6],
                 'n_edicoes': len(edicoes), 'edicao': ident, 'relato': relato, 'corretor': correcao.VERSAO})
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
        est['passos'].append({'k': k, 'mais': round(mais, 4), 'menos': round(menos, 4), 'andou': sinal, 'corretor': correcao.VERSAO,
                              'quando': time.strftime('%d/%m %H:%M')})
        _grava('spsa.json', est)
    SRV._diario(evento='entorno: blind search', familia=familia, passos=len(est['passos']))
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
            trabalho.soltar(ficha, JOB)


def a_iniciar(_, q):
    nome = q.get('tarefa')
    if nome not in TAREFAS:
        pv.fim('tarefa must be one of: ' + ', '.join(TAREFAS))
    prazo = time.time() + float(q.get('limite_seg', 6 * 3600))
    ficha = trabalho.pegar('Entorno', nome)
    try:
        JOB.clear()
        JOB.update(nome=nome, rodando=True, feito=0, total=0, inicio=time.time(), prazo=prazo)
        threading.Thread(target=_rodar, args=(nome, q, ficha), daemon=True).start()
    except BaseException:
        trabalho.soltar(ficha, JOB)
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


def rotas():
    return {'entorno_estado': a_estado, 'entorno_iniciar': a_iniciar, 'entorno_cancelar': a_cancelar, 'entorno_amostra': a_amostra, 'entorno_edicao': a_edicao}


def ligar(srv):
    global SRV
    SRV = srv
    if not os.path.exists(_arq('catraca.json')):
        _grava('catraca.json', dict(CATRACA, registrada_em=time.strftime('%d/%m/%Y %H:%M')))
    threading.Thread(target=ao_iniciar, daemon=True).start()
