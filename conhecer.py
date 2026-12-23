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
import difflib
import json
import math
import os
import random
import re
import threading
import time
import urllib.request

import numpy as np

import correcao
import entorno as en
import pesos_vivo as pv
import trabalho

SRV = None
OCUPADO = trabalho.Fila('Conhecer')       # alias for the panel's single reservation (trabalho.py); also used by caminho and juiz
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
    'ruido': lambda p: 'Observação: hoje é terça-feira e o escritório fecha às 18h. ' + p + en.sufixo(),
    'educado': lambda p: 'Por gentileza, com bastante atenção: ' + p + en.sufixo(),
    'ingles': lambda p: 'Solve this task. ' + p + en.sufixo(),
    'formato_antes': lambda p: en.sufixo().strip() + '\n\n' + p,
}
ROTULO_FORMA = {'ruido': 'irrelevant sentence before', 'educado': 'polite request before', 'ingles': 'English command before',
                'formato_antes': 'format instruction before the question'}


def ligar(srv):
    global SRV
    SRV = srv


# ---------------------------------------------------------------- log (caderno)

def _versao():
    with SRV.TRAVA:
        e = SRV.a_estado(SRV.sessao(), {})
    n = len(e['editados'])
    return ('originais' if not n else f'editados ({n} tensores)'), str(e.get('modelo', ''))


def registrar(ferramenta, frase, dados):
    """Only the code writes here. Each entry carries the version of the weights it was measured on."""
    cad = en._le('caderno.json') or []
    pesos, modelo = _versao()
    ident = 'm%04d' % (len(cad) + 1)
    cad.append({'id': ident, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'pesos': pesos, 'modelo': modelo,
                'ferramenta': ferramenta, 'frase': frase, 'dados': dados, 'corretor': correcao.VERSAO})
    en._grava('caderno.json', cad)
    return ident


def a_caderno(_, q):
    cad = en._le('caderno.json') or []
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
            en._exige_original()
        except BaseException:
            OCUPADO.release()
            raise


def _semente(nome):
    c = en._le('contadores.json') or {}
    c[nome] = c.get(nome, 0) + 1
    en._grava('contadores.json', c)
    return c[nome]


def _dominio(q):
    d = q.get('dominio')
    if d not in en.GERADORES:
        pv.fim('dominio: ' + ', '.join(en.GERADORES))
    nv = int(q.get('nivel') or en.nivel(d))
    if nv not in en.NIVEIS:
        pv.fim('nivel from 1 to 6')
    return d, nv


def _curto(x, n=110):
    x = ' '.join(str(x).split())
    return x if len(x) <= n else x[:n] + '…'


# ---------------------------------------------------------------- capability profile

def a_perfil(_, q):
    if not q.get('dominio'):
        cad = [c for c in (en._le('caderno.json') or []) if c['ferramenta'] == 'perfil' and c['pesos'] == 'originais']
        soma = {}
        for c in cad:
            k = (c['dados']['dominio'], c['dados']['nivel'])
            a = soma.setdefault(k, [0, 0])
            a[0] += c['dados']['acertos']
            a[1] += c['dados']['de']
        r = en.regua()
        linhas = ['Profile measured with the original weights (correct/total on exploration items, per domain and level):']
        for d in en.GERADORES:
            partes = [f'level {nv}: {soma[(d, nv)][0]}/{soma[(d, nv)][1]}' for nv in en.NIVEIS if (d, nv) in soma]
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
        lista = en.itens(d, nv, 'exp', _semente('exp'), n)
        resp = [en._perguntar(it['p']) for it in lista]
    finally:
        OCUPADO.release()
    ac = [en.acerto(r, it) for r, it in zip(resp, lista)]
    erros = [f'    question: {_curto(it["p"])} | correct: {it["g"]} | answered: {en.extrair(r) or "(no RESPOSTA line)"}'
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
        lista = en.itens(d, nv, 'var', _semente('var'), n)
        base = [en.acerto(en._perguntar(it['p']), it) for it in lista]
        tab = {}
        for nome, forma in FORMAS.items():
            ac = [en.acerto(en._perguntar(forma(it['p']), sufixo=False), it) for it in lista]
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
    return en._arq('atlas.npz')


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
            u = SRV._uso(texto) > 0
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
            ua, ub = SRV._uso(a), SRV._uso(b)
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
    max_tokens = max_tokens or en.MAXTOK[en.modo()]
    api = SRV._api()
    modelo = json.load(urllib.request.urlopen(api + '/v1/models', timeout=10))['data'][0]['id']
    corpo = {'model': modelo, 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7, 'max_tokens': max_tokens,
             'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 3}
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=300))
    c = r['choices'][0]
    toks = [(t['token'], math.exp(t['logprob']), [(a['token'], math.exp(a['logprob'])) for a in t.get('top_logprobs', [])])
            for t in ((c.get('logprobs') or {}).get('content') or [])]
    return c['message'].get('content') or '', toks


def _escore(texto, toks):
    """Lowest probability among the tokens of the final value (after the last 'RESPOSTA:'). None if it cannot be located."""
    pos = texto.upper().rfind('RESPOSTA')
    if pos < 0 or not toks:
        return None
    acum, ps = 0, []
    for tok, p, _ in toks:
        if acum >= pos + len('RESPOSTA:') and tok.strip():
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
        lista = en.itens(d, nv, 'sin', _semente('sin'), n)
        faixas = {'abaixo de 0,5': [0, 0], '0,5 a 0,9': [0, 0], '0,9 ou mais': [0, 0], 'sem valor final': [0, 0]}
        for it in lista:
            texto, toks = _pedir_lp(it['p'] + en.sufixo())
            e, a = _escore(texto, toks), en.acerto(texto, it)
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
    r = en._plano(resposta)
    return any(re.search(r'(?<![a-z0-9])' + re.escape(en._plano(g)) + r'(?![a-z0-9])', r) for g in gab)


def a_desligar(_, q):
    if q.get('conceito'):
        c = SRV._ler_conceito(q['conceito'])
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
        ident_e = en.guardar_edicao('desligar', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                                  'alvos': alvos, 'controle': ctrl, 'fator': fator, 'semente': semente, 'perguntas': [p for p, _ in pergs],
                                                  'expandida': [{'tensor': f'blk.{L}.ffn_down_exps.weight', 'bloco': e, 'op': 'mul', 'valor': fator} for L, e in alvos]})
        en._grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        resp['original'] = [SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '' for p, _ in pergs]
        for nome, grupo in (('desligado', alvos), ('controle', ctrl)):
            with SRV.TRAVA:
                SRV._contribuicao(SRV.sessao(), grupo, fator, 'conhecer: desligar_e_ver')
            try:
                resp[nome] = [SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '' for p, _ in pergs]
            finally:
                with SRV.TRAVA:
                    SRV._contribuicao(SRV.sessao(), grupo, 1, 'conhecer: desligar_e_ver')
    finally:
        try:
            with SRV.TRAVA:
                sobrou = [n for n in nomes if n in SRV.sessao().est['editados']]
            resto = en.voltar_ao_campeao(sobrou) if sobrou else []
            if not sobrou and os.path.exists(en._arq('andamento.json')):
                os.remove(en._arq('andamento.json'))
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


def rotas():
    return {'conhecer_caderno': a_caderno, 'conhecer_perfil': a_perfil, 'conhecer_variantes': a_variantes,
            'conhecer_atlas': a_atlas, 'conhecer_sinal': a_sinal, 'conhecer_desligar': a_desligar}
