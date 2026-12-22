"""Tensor names given by the model itself.
For each tensor type: gathers the facts (technical name, shape, layers), runs a test (zeroes the tensor in a middle
layer, asks 5 questions, compares with the original, gives the tensor back) and hands everything to the model, which answers with a
short name and what the tensor does. A name written by hand by the human is never overwritten.
The test questions and the text sent to the model are in Portuguese on purpose: the measurements depend on them."""
import json
import math
import os
import re
import time

import medida
import pesos_vivo as pv
import troca

SRV = None
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nomes')
ARQ = os.path.join(PASTA, 'nomes.json')
TESTES = ['O que a galinha bota? Responda com uma palavra.', 'Quanto \u00e9 17 mais 25? Responda s\u00f3 o n\u00famero.',
          'Repita exatamente: lua verde sete mesa.', 'Escreva uma frase curta sobre o mar.',
          'What is the capital of Italy? Answer with one word.']
PEDACO = 64 << 20


def _carrega():
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'nomes': {}, 'base': []}


def _salva(d):
    os.makedirs(PASTA, exist_ok=True)
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)


def _chave(nome):
    return re.sub(r'^blk\.\d+\.', '', nome)


def _tipos():
    """{chave: {tipo, dims, camadas, na_gpu, mb, vizinhos}} in the order they appear in the model."""
    with SRV.TRAVA:
        s = SRV.sessao()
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
    with SRV.TRAVA:
        s = SRV.sessao()
        t, end = s.tensor(nome)
        for p in range(0, t['bytes'], PEDACO):
            s.mem.gravar(end + p, bytes(min(PEDACO, t['bytes'] - p)))
        s.marcar(nome, 'zerado para o teste de nomes')


def _devolver(nome):
    with SRV.TRAVA:
        s = SRV.sessao()
        if nome in s.est['editados']:
            pv.restaurar(s, nome)


def _perguntas():
    """For each question: [answer, certainty in % on the first piece of the answer]."""
    saida = []
    for p in TESTES:
        try:
            txt, toks = medida.pedir(p, 24)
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
             'Resid\u00edduo do modelo: 2560 n\u00fameros; cada camada tem 512 especialistas (MoE); vocabul\u00e1rio de 248320 peda\u00e7os de palavra.\n\n'.replace('Resid\u00edduo', 'Res\u00edduo')
             + '\n'.join(fatos) +
             '\n\nD\u00ea a este tensor um nome curto em portugu\u00eas que uma pessoa leiga entenda (no m\u00e1ximo 6 palavras, sem sigla e sem o nome t\u00e9cnico) '
             'e diga em uma frase o que ele faz e o que acontece quando ele \u00e9 zerado (em quantas camadas foi preciso zerar para mudar a resposta e como ela mudou). '
             'N\u00e3o invente resultado: se o teste n\u00e3o foi feito, escreva "n\u00e3o testado" na frase e use certeza baixa; se nada mudou em nenhuma dose, diga isso. '
             'Responda s\u00f3 com JSON: {"nome": "...", "faz": "...", "certeza": "alta|media|baixa"}')
    r = medida.pedir(texto, 160)[0]
    m = re.search(r'\{.*\}', r, re.S)
    try:
        j = json.loads(m.group(0))
        return {'nome': str(j['nome']).strip()[:60], 'faz': str(j.get('faz', '')).strip()[:300], 'certeza': str(j.get('certeza', 'baixa')).strip().lower()[:6]}
    except Exception:
        return {'nome': '', 'faz': 'The model did not return a valid name: ' + r[:160], 'certeza': 'baixa'}


def _rodar(so=None, tudo=False):
    d = _carrega()
    g = _tipos()
    chaves = [k for k in g if (so is None or k == so) and d['nomes'].get(k, {}).get('por') != 'humano']
    if so is None and not tudo:
        chaves = [k for k in chaves if not d['nomes'].get(k, {}).get('nome')]
    if not chaves:
        pv.fim('Nothing to name: every type already has a name. Use "Name again" on the row to redo one.')
    with SRV.TRAVA:
        if SRV.sessao().est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
    troca._passo('answering the 5 questions with the original model', 1)
    d['base'] = _perguntas()
    total = len(chaves)
    for i, k in enumerate(chaves):
        x = g[k]
        teste = None
        if x['na_gpu']:
            teste = {'doses': []}
            for alvos in _doses(x['na_gpu']):
                troca._passo(f'{i + 1} of {total}: testing {k} (zeroed: {_camadas(alvos)})', 2 + 96 * i / total)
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
        troca._passo(f'{i + 1} of {total}: the model is naming {k}', 2 + 96 * (i + 0.7) / total)
        n = _pedir_nome(k, x, teste, d['base'])
        n.update(por='ia', teste=teste, quando=time.strftime('%d/%m %H:%M'))
        d['nomes'][k] = n
        _salva(d)
    SRV._diario(evento='tensor names', nomeados=total)


def _seguro(fn):
    def f():
        try:
            fn()
        finally:
            with SRV.TRAVA:
                s = SRV.sessao()
                for n in [n for n, v in s.est['editados'].items() if 'teste de nomes' in json.dumps(v, ensure_ascii=False)]:
                    pv.restaurar(s, n)
    return f


def r_estado(_, q):
    d = _carrega()
    g = _tipos()
    linhas = []
    for k, x in g.items():
        n = d['nomes'].get(k, {})
        linhas.append({'chave': k, 'tipo': x['tipo'], 'dims': x['dims'], 'onde': _faixas(x['camadas']), 'testavel': bool(x['na_gpu']),
                       'nome': n.get('nome', ''), 'faz': n.get('faz', ''), 'certeza': n.get('certeza', ''), 'por': n.get('por', ''),
                       'quando': n.get('quando', ''), 'teste': n.get('teste')})
    return {'linhas': linhas, 'base': d.get('base', []), 'perguntas': TESTES, 'job': troca.JOB,
            'nomes': {k: [v.get('nome', ''), v.get('faz', '')] for k, v in d['nomes'].items() if v.get('nome')}}


def r_rodar(_, q):
    so = q.get('chave') or None
    return troca._job(_seguro(lambda: _rodar(so, bool(q.get('tudo')))))


def r_editar(_, q):
    d = _carrega()
    k, nome = q['chave'], (q.get('nome') or '').strip()
    if not nome:
        d['nomes'].pop(k, None)
    else:
        ant = d['nomes'].get(k, {})
        d['nomes'][k] = dict(ant, nome=nome[:60], faz=(q.get('faz') or ant.get('faz', '')).strip()[:300], por='humano', quando=time.strftime('%d/%m %H:%M'))
    _salva(d)
    return {'ok': True}


def rotas():
    return {'nomes_estado': r_estado, 'nomes_rodar': r_rodar, 'nomes_editar': r_editar}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update({'nomes_rodar', 'nomes_editar'})
