"""Shorter path and more quality in a single pass (21/12).

pular: zeroes what a layer writes (it becomes a pass-through), measures without reasoning, restores. Shows which layers the model does not miss.
posto: replaces a matrix with its reduced-rank version (only the strongest components), measures without reasoning, restores.
       Basis: LASER (Sharma et al., 2023): in some matrices this removes noise and accuracy goes up without training.
Both measure original and edited on the SAME questions, in direct mode (short answer, no written reasoning).
Nothing stays on: promoting an edit that won is a separate step.
"""
import os
import time

import numpy as np

import conhecer as co
import entorno as en
import medida as me
import pesos_vivo as pv

SRV = None
ORIG = {}                                             # answers of the original, in memory (valid while the weights are the ones on disk)
PARTES = {'misturador': ['ssm_out.weight', 'attn_output.weight'], 'ffn': ['ffn_down_exps.weight', 'ffn_down_shexp.weight']}
PARTES['tudo'] = PARTES['misturador'] + PARTES['ffn']
ZERO_OK = {'Q8_0', 'Q5_1', 'Q5_0', 'Q4_0', 'Q4_1', 'Q4_K', 'Q5_K', 'Q6_K', 'F32', 'F16', 'BF16'}     # zeroed bytes = zero values


def ligar(srv):
    global SRV
    SRV = srv


def _camadas():
    with SRV.TRAVA:
        s = SRV.sessao()
        return 1 + max(int(n.split('.')[1]) for n in s.tensores if n.startswith('blk.'))


def _escritas(L, parte):
    """Tensors through which layer L writes its result (the ones that exist in it)."""
    with SRV.TRAVA:
        s = SRV.sessao()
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
    with SRV.TRAVA:
        s = SRV.sessao()
        t, end = s.tensor(nome)
        z = bytes(min(64 << 20, t['bytes']))
        for p in range(0, t['bytes'], 64 << 20):
            s.mem.gravar(end + p, z[:min(64 << 20, t['bytes'] - p)])
        s.marcar(nome, 'caminho: layer skipped')


def _restaurar(nomes):
    with SRV.TRAVA:
        s = SRV.sessao()
        for n in nomes:
            if n in s.est['editados']:
                pv.restaurar(s, n)


def _fim(nomes):
    """Always: returns the weights to the disk values and only then releases (the model gate reopens by itself after this)."""
    resto = []
    try:
        _restaurar(nomes)
        with SRV.TRAVA:
            resto = [n for n in nomes if n in SRV.sessao().est['editados']]
    finally:
        try:
            if not resto and os.path.exists(en._arq('andamento.json')):
                os.remove(en._arq('andamento.json'))
        finally:
            co.OCUPADO.release()
    return resto


def _dominios(q, teto=32):
    doms = q.get('dominios') or list(en.GERADORES)
    doms = [doms] if isinstance(doms, str) else list(doms)
    ruins = [d for d in doms if d not in en.GERADORES]
    if ruins:
        pv.fim(f'unknown domain: {ruins[0]}. Available: ' + ', '.join(en.GERADORES))
    n = max(2, min(teto, int(q.get('n', 4))))
    return doms, n


def _responder(doms, n):
    """A single pass: no written reasoning, short answer, same visible benchmark tasks. Returns (answer, correct, continuous score)."""
    return {d: me.responder(en.itens(d, en.nivel(d), 'vis', 1, n)) for d in doms}


def _original(doms, n):
    saida = {}
    for d in doms:
        k = (d, en.nivel(d), n)
        if k not in ORIG:
            ORIG[k] = _responder([d], n)[d]
        saida[d] = ORIG[k]
    return saida


def _comparar(orig, novo):
    c = me.pareado([x for d in orig for x in orig[d]], [x for d in orig for x in novo[d]])
    c['por_dominio'] = {d: [sum(x[1] for x in orig[d]), sum(x[1] for x in novo[d])] for d in orig}
    return c


def _linha(rotulo, c):
    doms = ' '.join(f'{d} {x}>{y}' for d, (x, y) in c['por_dominio'].items() if x != y)
    return f'{rotulo}: ' + me.frase(c) + (f' | changed in: {doms}' if doms else '')


def por_posto(nome, manter):
    """Replaces the matrix with the version keeping the fraction `manter` of the strongest components (1.0 = decompose and rewrite without cutting)."""
    with SRV.TRAVA:
        d = SRV.sessao().tensor(nome)[0]['dims']
        w = pv.ler_faixa(SRV.sessao(), nome, 0, d[0] * d[1]).astype(np.float32).reshape(d[1], d[0])
    u, sv, vt = np.linalg.svd(w, full_matrices=False)
    k = max(1, int(round(manter * len(sv))))
    novo = ((u[:, :k] * sv[:k]) @ vt[:k]).astype(np.float32).ravel()
    pos = [0]

    def troca(x):
        y = novo[pos[0]:pos[0] + len(x)]
        pos[0] += len(x)
        return y
    with SRV.TRAVA:
        s = SRV.sessao()
        _, _, mudados = pv.percorrer(s, nome, None, None, troca)
        s.marcar(nome, f'caminho: rank {k} of {len(sv)}')
    return {'tensor': nome, 'k': k, 'posto_cheio': len(sv), 'energia': round(float((sv[:k] ** 2).sum() / (sv ** 2).sum()), 4),
            'mudados': int(mudados), 'forma': [d[1], d[0]]}


# ---------------------------------------------------------------- map

def a_mapa(_, q):
    with SRV.TRAVA:
        s = SRV.sessao()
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
    import juiz
    juiz._chance(q)
    grupos = [cam] if juntas else [[L] for L in cam]
    if len(grupos) * len(doms) * n > 400:
        pv.fim('Measurement too large for one call (more than 400 answers). Reduce camadas, dominios or n.')
    por_grupo = [[x for L in g for x in _escritas(L, parte)] for g in grupos]
    todos = [x for g in por_grupo for x in g]
    co._reserva('skipping layers', 'Caminho', original=True)
    res, t0 = [], time.time()
    try:
        ident_e = en.guardar_edicao('pular', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                              'camadas': cam, 'parte': parte, 'juntas': juntas, 'dominios': doms, 'n': n,
                                              'niveis': {d: en.nivel(d) for d in doms},
                                              'expandida': [{'tensor': x, 'op': 'fixar', 'valor': 0.0} for x in todos]})
        orig = _original(doms, n)
        en._grava('andamento.json', {'tensores': todos, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        for g, nomes in zip(grupos, por_grupo):
            try:
                for x in nomes:
                    _zerar(x)
                res.append((g, _comparar(orig, _responder(doms, n))))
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
    ident = co.registrar('pular', frase, {'edicao': ident_e, 'hipotese': q.get('hipotese', ''), 'parte': parte, 'juntas': juntas, 'dominios': doms, 'n': n,
                                          'resultado': [{'camadas': g, **c} for g, c in res]})
    if sem:
        linhas.append('No loss on these tasks: layers ' + ', '.join(map(str, sem)) + '.')
    import juiz
    melhor = max(range(len(res)), key=lambda i: res[i][1]['ganhou'] - res[i][1]['perdeu'])
    prev = [juiz.ensaio('pular', {'camadas': g, 'parte': parte, 'juntas': len(g) > 1}, c, q if i == melhor else dict(q, chance=None), c['de'],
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
    import juiz
    juiz._chance(q)
    formas = {}
    with SRV.TRAVA:
        s = SRV.sessao()
        for nome in nomes:
            t, _ = s.tensor(nome)
            d = t['dims']
            if len(d) != 2 or t['tipo'] not in pv.EDITAVEIS or min(d) < 64:
                pv.fim(f'{nome} ({t["tipo"]}, shape {d}) does not accept rank reduction here: only 2-dimensional matrices of the types '
                       + ', '.join(pv.EDITAVEIS) + '. See mapa_de_camadas.')
            formas[nome] = d
    co._reserva('rank reduction', 'Caminho', original=True)
    resto, t0, feitos = [], time.time(), []
    try:
        orig = _original(doms, n)
        ident_e = en.guardar_edicao('posto', {'hipotese': q.get('hipotese', ''), 'previsao': q.get('previsao', ''), 'desisto_se': q.get('desisto_se', ''),
                                              'tensores': nomes, 'manter': manter, 'dominios': doms, 'n': n,
                                              'niveis': {x: en.nivel(x) for x in doms}, 'como_refazer': 'SVD of each original tensor; keep the fraction `manter` of the largest components'})
        en._grava('andamento.json', {'tensores': nomes, 'quando': time.strftime('%d/%m/%Y %H:%M:%S')})
        for nome in nomes:
            feitos.append(por_posto(nome, manter))
        c = _comparar(orig, _responder(doms, n))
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
    ident = co.registrar('posto', f'{rot} with {manter:.0%} of the rank: {c["editado"]}/{c["de"]} vs {c["original"]}/{c["de"]} ({len(doms)} domains x {n}), p {p:.3f}',
                         {'edicao': ident_e, 'hipotese': q.get('hipotese', ''), 'tensores': feitos, 'manter': manter, 'p_mcnemar': round(p, 4),
                          'dominios': doms, 'n': n, **c})
    import juiz
    linhas.append(juiz.ensaio('posto', {'tensores': nomes, 'manter': manter}, c, q, c['de'], time.time() - t0, ident_e)[1])
    linhas.append(f'[{ident}; edit saved in {ident_e}; {time.time() - t0:.0f} s] Weights restored: ' + ('yes' if not resto else 'NO, tell the owner (NAO, avise o dono)'))
    linhas.append(f'Limit: with {len(doms) * n} tasks, a difference of 1 or 2 correct answers is not distinguishable from luck; a gain only counts with the chance of luck below '
                  '0.005 (ratchet) and repeated on new tasks: for that use confirmar_edicao with the edit identifier. The continuous score '
                  '(log of the probability of the answer key) moves before correctness does; Z beyond +-2.6 is hardly luck. Nothing was left on.')
    return {'texto': '\n'.join(linhas)}


def rotas():
    return {'caminho_mapa': a_mapa, 'caminho_pular': a_pular, 'caminho_posto': a_posto}
