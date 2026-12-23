"""Measuring one answer: 0/1 correctness and continuous score.

The continuous score is the log probability the model gave to the EXPECTED ANSWER, summed token by token up to the
first divergence. While the generated answer follows the expected answer, the sum is exact. At the first differing
token, the probability of the correct continuation is added if it is among the 20 most likely; if it is not, the
smallest of the 20 is added (an upper bound) and the sum stops there. It shows an edit moving the confidence before
that turns into a right or wrong answer.
"""
import json
import math
import re
import urllib.request

import correcao
import entorno as en

SRV = None
TOPO = 20
PISO = -12.0
_MODELO = {}


def ligar(srv):
    global SRV
    SRV = srv


def pedir(texto, max_tokens):
    """Text and tokens [(token, logprob, [(alternative, logprob)...])] of a direct answer."""
    api = SRV._api()
    if api not in _MODELO:
        _MODELO[api] = json.load(urllib.request.urlopen(api + '/v1/models', timeout=10))['data'][0]['id']
    corpo = {'model': _MODELO[api], 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7, 'max_tokens': max_tokens,
             'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': TOPO}
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=300))
    c = r['choices'][0]
    toks = [(t['token'], float(t['logprob']), [(a['token'], float(a['logprob'])) for a in t.get('top_logprobs', [])])
            for t in ((c.get('logprobs') or {}).get('content') or [])]
    return c['message'].get('content') or '', toks


def _norm(x, tipo):
    x = en._plano(x)
    if tipo == 'int':
        return re.sub(r'[^0-9-]', '', x)
    if tipo == 'data':
        return re.sub(r'[^0-9/]', '', x)
    return re.sub(r'[^a-z0-9]', '', x)


def nota(toks, gabarito, tipo):
    """Log probability of the expected answer up to the first divergence (0 = certain of it; PISO = never even answered)."""
    alvo = _norm(gabarito.split('|')[0], tipo)
    texto = ''.join(t for t, _, _ in toks)
    marcas = [m.end() for m in re.finditer(r'RESPOSTA\s*:', texto, re.I)]
    if not marcas or not alvo:
        return PISO
    pos, feito, s = 0, '', 0.0
    for tok, lp, alts in toks:
        pos += len(tok)
        if pos <= marcas[-1]:
            continue
        nt = _norm(tok, tipo)
        if feito == alvo:
            break
        if nt and alvo.startswith(feito + nt):
            s += lp
            feito += nt
            continue
        if not nt and not (feito and ('\n' in tok or tok.startswith('<|'))):
            continue                                   # space, quotes, thousands separator: not part of the value
        certas = [alp for a, alp in alts if _norm(a, tipo) and alvo.startswith(feito + _norm(a, tipo))]
        s += max(certas) if certas else min([alp for _, alp in alts] or [PISO])
        break
    return max(PISO, s)


def responder(lista):
    """[(answer, correct 0/1, continuous score)] for a list of items {p, g, t}, in direct mode (a single pass)."""
    saida = []
    for it in lista:
        r, toks = pedir(it['p'] + en.SUFIXOS['direto'], en.MAXTOK['direto'])
        saida.append((r, int(en.confere(r, it['g'], it['t'])), round(nota(toks, it['g'], it['t']), 4)))
    return saida


def pareado(orig, novo):
    """Compares two lists of (answer, correct, score) for the SAME questions."""
    n = len(orig)
    g = sum(1 for a, b in zip(orig, novo) if not a[1] and b[1])
    p = sum(1 for a, b in zip(orig, novo) if a[1] and not b[1])
    d = [b[2] - a[2] for a, b in zip(orig, novo)]
    media = sum(d) / max(1, n)
    dp = math.sqrt(sum((x - media) ** 2 for x in d) / max(1, n - 1)) if n > 1 else 0.0
    return {'original': sum(a[1] for a in orig), 'editado': sum(b[1] for b in novo), 'de': n, 'ganhou': g, 'perdeu': p,
            'p': round(correcao.mcnemar(p, g, unilateral=True), 4),
            'iguais': round(sum(en.extrair(a[0]) == en.extrair(b[0]) for a, b in zip(orig, novo)) / max(1, n), 3),
            'nota_original': round(sum(a[2] for a in orig) / max(1, n), 3), 'nota_editado': round(sum(b[2] for b in novo) / max(1, n), 3),
            'nota_dif': round(media, 3), 'z': round(media / (dp / math.sqrt(n)), 2) if dp > 0 else 0.0}


def frase(c):
    return (f'{c["editado"]} of {c["de"]} (original {c["original"]}) | won {c["ganhou"]}, lost {c["perdeu"]} | chance of a balance like this by luck '
            f'{c["p"]:.3f} | {c["iguais"]:.0%} of answers identical | continuous score {c["nota_original"]:.2f} -> {c["nota_editado"]:.2f} '
            f'(difference {c["nota_dif"]:+.3f}, Z {c["z"]:+.1f})')
