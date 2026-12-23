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
import math
import random
import re
import time

import numpy as np

import caminho as ca
import conhecer as co
import correcao
import entorno as en
import medida as me
import pesos_vivo as pv

SRV = None
P_SUCESSO = 0.10


def ligar(srv):
    global SRV
    SRV = srv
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
        p, g, t = LACRADAS[fam](en._rng('juiz', fam, nivel, espaco, semente, i), nivel)
        saida.append({'p': p, 'g': g, 't': t})
    return saida


def _regua():
    return en._le('juiz_regua.json') or {}


def a_preparar(_, q):
    """Finds, on the ORIGINAL, the level of each sealed family where accuracy is closest to 50%. Owner only."""
    if _regua().get('congelada') and not q.get('refazer'):
        pv.fim('The sealed set is already prepared. Redoing it invalidates the confirmations already made (use refazer=1 if that is what you want).')
    co._reserva('preparing the sealed set', 'Juiz', original=True)
    try:
        n, r = max(8, min(32, int(q.get('n', 16)))), {'niveis': {}}
        for fam in LACRADAS:
            curva = {}
            for nv in en.NIVEIS:
                curva[nv] = round(sum(x[1] for x in me.responder(_itens_lacrados(fam, nv, 'cal', 1, n))) / n, 3)
                if curva[nv] < 0.15:
                    break
            melhor = min(curva, key=lambda k: abs(curva[k] - 0.5))
            r['niveis'][fam] = {'nivel': melhor, 'acerto': curva[melhor], 'na_faixa': 0.25 <= curva[melhor] <= 0.75}
        r.update(congelada=True, quando=time.strftime('%d/%m/%Y %H:%M'), n_por_nivel=n, corretor=correcao.VERSAO)
        en._grava('juiz_regua.json', r)
    finally:
        co.OCUPADO.release()
    fora = [f for f, v in r['niveis'].items() if not v['na_faixa']]
    return {'texto': f'Sealed set prepared: {len(LACRADAS)} new families, level chosen on the original with {n} tasks per level. '
                     + (f'{len(fora)} family(ies) ended up outside the useful range (accuracy far from 50%).' if fora else 'All within the useful range.'),
            'familias': len(LACRADAS), 'fora_da_faixa': len(fora)}


# ---------------------------------------------------------------- attempts (memory) and scored forecast

def _ensaios():
    return en._le('ensaios.json') or []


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
                  'hipotese': str(q.get('hipotese') or '')[:200], 'corretor': correcao.VERSAO})
    en._grava('ensaios.json', lista)
    if ch is None:
        return ident, f'[{ident}] No numeric forecast in this attempt (chance = 0 to 100).'
    return ident, (f'[{ident}] Forecast scored: you gave a {ch:.0%} chance of success; result: {"SUCCESS" if ok else "no success"} '
                   f'(error of this forecast {(ch - ok) ** 2:.2f}; 0 = perfect, 0.25 = guessing 50%). See the scoreboard.')


def _semear():
    """The first time, brings into memory the pular and posto measurements that are already in the log."""
    if en._le('ensaios.json') is not None:
        return
    lista = []
    for m in en._le('caderno.json') or []:
        d, linhas = m.get('dados') or {}, []
        if m.get('ferramenta') == 'pular':
            linhas = [('pular', {'camadas': r['camadas'], 'parte': d.get('parte'), 'juntas': len(r['camadas']) > 1}, r) for r in d.get('resultado', [])]
        elif m.get('ferramenta') == 'posto' and 'ganhou' in d:
            nomes = [t['tensor'] for t in d['tensores']] if d.get('tensores') else [d.get('tensor')]
            linhas = [('posto', {'tensores': nomes, 'manter': d.get('manter')}, d)]
        for tipo, alvo, r in linhas:
            p = round(correcao.mcnemar(r['perdeu'], r['ganhou'], unilateral=True), 4)
            lista.append({'id': 't%04d' % (len(lista) + 1), 'quando': m['quando'], 'tipo': tipo, 'alvo': alvo, 'de': r['de'], 'original': r['original'],
                          'editado': r['editado'], 'ganhou': r['ganhou'], 'perdeu': r['perdeu'], 'p': p, 'nota_dif': None, 'z': None,
                          'sucesso': bool(r['ganhou'] > r['perdeu'] and p <= P_SUCESSO), 'chance': None, 'respostas': r['de'], 'segundos': None,
                          'edicao': d.get('edicao'), 'hipotese': str(d.get('hipotese') or '')[:200], 'medida': m['id'], 'corretor': m.get('corretor', 1)})
    en._grava('ensaios.json', lista)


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
    conf = en._le('confirmacoes.json') or []
    saida['confirmacoes'] = [{k: c.get(k) for k in ('id', 'quando', 'edicao', 'aprovada', 'total', 'novas', 'conhecidas', 'critica')} for c in conf][::-1]
    saida['receitas'] = [c['edicao'] for c in conf if c.get('aprovada')]
    saida['lacrado'] = bool(_regua().get('congelada'))
    saida['controles'] = (en._le('controles.json') or {}).get('frase')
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
            ca.por_posto(nome, float(ed['manter']))
    elif ed['origem'] == 'pular':
        for nome in _tensores_da(ed):
            ca._zerar(nome)
    else:
        en.aplicar(ed['expandida'])


# ---------------------------------------------------------------- sealed confirmation

def a_confirmar(_, q):
    reg = _regua()
    if not reg.get('congelada'):
        pv.fim('The sealed set has not been prepared yet (the owner prepares it from the Entorno screen).')
    ed = en.ler_edicao(q.get('edicao'))
    nomes = _tensores_da(ed)
    n = max(16, min(128, int(q.get('n', 64))))
    cat = en._le('catraca.json') or en.CATRACA
    co._reserva('sealed confirmation', 'Juiz', original=True)
    resto, t0, c, crit = [], time.time(), None, []
    try:
        k = co._semente('confirmacao')
        lote = {'novas': [it for f in LACRADAS for it in _itens_lacrados(f, reg['niveis'][f]['nivel'], 'lacrado', k, n)],
                'conhecidas': [it for d in en.GERADORES for it in en.itens(d, en.nivel(d), 'lacrado', k, n)]}
        orig = {g: me.responder(l) for g, l in lote.items()}
        en._grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        _aplicar(ed)
        novo = {g: me.responder(l) for g, l in lote.items()}
        crit = [en.confere_critica(SRV._pedir(p, 120)['choices'][0]['message'].get('content') or '', regra) for p, regra in en.CRITICA]
        c = {g: me.pareado(orig[g], novo[g]) for g in lote}
        c['total'] = me.pareado(orig['novas'] + orig['conhecidas'], novo['novas'] + novo['conhecidas'])
    finally:
        resto = ca._fim(nomes)
    t = c['total']
    saldo = t['ganhou'] - t['perdeu']
    aprovada = bool(saldo >= cat['alvo']['ganho_liquido_minimo'] and t['p'] <= cat['alvo']['p_maximo'] and all(crit) and not resto
                    and min(c[g]['ganhou'] - c[g]['perdeu'] for g in ('novas', 'conhecidas')) >= 0)
    conf = en._le('confirmacoes.json') or []
    ident_c = 'c%03d' % (len(conf) + 1)
    conf.append({'id': ident_c, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'edicao': ed['id'], 'origem': ed['origem'], 'semente': k, 'n': n, 'aprovada': aprovada,
                 'total': f'{t["editado"]}/{t["de"]} vs {t["original"]}/{t["de"]}', 'novas': c['novas'], 'conhecidas': c['conhecidas'], 'geral': t,
                 'critica': f'{sum(crit)} of {len(crit)}', 'restaurado': not resto, 'corretor': correcao.VERSAO})
    en._grava('confirmacoes.json', conf)
    ident, prev = ensaio('confirmar', {'descricao': f'edit {ed["id"]} ({ed["origem"]})', 'tensores': nomes[:8]}, t, q, 2 * t['de'], time.time() - t0, ed['id'], aprovada)
    co.registrar('confirmar', f'sealed confirmation of edit {ed["id"]} ({ed["origem"]}): {t["editado"]}/{t["de"]} vs {t["original"]}/{t["de"]}, '
                 f'luck {t["p"]:.3f}: {"APPROVED" if aprovada else "rejected"}', {'confirmacao': ident_c, 'edicao': ed['id'], 'aprovada': aprovada, **t})
    linhas = [f'Sealed confirmation {ident_c} of edit {ed["id"]} ({ed["origem"]}, {len(nomes)} tensors). New questions that were never used and do not come back: '
              f'{len(LACRADAS)} families that the visible benchmark does not have + new numbers from the {len(en.GERADORES)} known templates, {n} of each.',
              'New families:       ' + me.frase(c['novas']),
              'Known templates:    ' + me.frase(c['conhecidas']),
              'Total:              ' + me.frase(t),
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
    co._reserva('controls', 'Juiz', original=True)
    resto, t0 = [], time.time()
    try:
        lote = [it for d in en.GERADORES for it in en.itens(d, en.nivel(d), 'vis', 1, n)]
        a, b = me.responder(lote), me.responder(lote)
        rep = me.pareado(a, b)
        en._grava('andamento.json', {'tensores': [nome], 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        with SRV.TRAVA:
            _, _, mud_id = pv.percorrer(SRV.sessao(), nome, None, None, lambda x: x)
        f = ca.por_posto(nome, 1.0)
        reg = me.pareado(a, me.responder(lote))
    finally:
        resto = ca._fim([nome])
    with SRV.TRAVA:
        dif = pv.difere(SRV.sessao(), nome)
    frase = (f'original twice: {rep["iguais"]:.0%} of the answers identical, score {rep["nota_dif"]:+.3f}; rewriting {nome} without cutting: '
             f'{f["mudados"]} numbers changed, {reg["editado"]}/{reg["de"]} vs {reg["original"]}/{reg["de"]} (won {reg["ganhou"]}, lost {reg["perdeu"]}); '
             f'bytes different from disk after restoring: {dif}')
    en._grava('controles.json', {'quando': time.strftime('%d/%m/%Y %H:%M'), 'tensor': nome, 'n': n, 'repeticao': rep, 'identidade_mudados': int(mud_id),
                                 'regravacao': dict(reg, mudados=f['mudados']), 'bytes_diferentes': dif, 'frase': frase, 'corretor': correcao.VERSAO})
    co.registrar('controles', 'judge controls: ' + frase, {'repeticao': rep, 'regravacao': reg, 'mudados': f['mudados'], 'bytes_diferentes': dif})
    linhas = [f'Judge controls ({len(lote)} visible tasks, a single pass).',
              f'1. The same original twice: {rep["iguais"]:.0%} of the answers identical, {rep["ganhou"]} more correct and {rep["perdeu"]} fewer, '
              f'continuous score {rep["nota_dif"]:+.3f}. ' + ('The measurement repeats: a difference between original and edited comes from the edit.' if rep['iguais'] == 1 and not rep['nota_dif']
                                                          else 'The measurement does NOT repeat identically: this much is measurement noise, discount it from any result.'),
              f'2. Writing back the same numbers of {nome}: {mud_id} numbers changed (expected 0).',
              f'3. Decomposing and rewriting {nome} WITHOUT cutting anything: {f["mudados"]} numbers changed just from decomposing and requantizing; '
              + me.frase(reg) + '. That is the effect of rewriting; the effect of cutting is whatever goes beyond it.',
              f'4. After restoring, bytes different from disk in {nome}: {dif}. Weights restored: ' + ('yes' if not resto and not dif else 'NO, tell the owner (NAO, avise o dono)'),
              f'[{time.time() - t0:.0f} s]']
    return {'texto': '\n'.join(linhas), 'frase': frase}


def rotas():
    return {'juiz_placar': a_placar, 'juiz_precedentes': a_precedentes, 'juiz_confirmar': a_confirmar, 'juiz_controles': a_controles,
            'juiz_preparar': a_preparar}
