"""Triage (22/12): the working order for finding what is worth editing.
1 baseline        fixed questions on the intact model, with reasoning on: where it gets things wrong, rambles or hits the limit.
2 scan            without running the model: in each matrix, how much the strongest direction concentrates (1st singular value squared / total),
                  how far that is from normal for the family, and whether the direction repeats in the neighbouring layer. Produces a list of candidates.
3 test            removes the candidate direction (W = W - u u^T W) and measures on the baseline questions, against a random control.
4 name            the intact model gives the name from the measured effect."""
import json
import os
import re
import time
import urllib.request

import numpy as np

import areas
import medida
import pesos_vivo as pv
import receitas
import troca

SRV = None
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'triagem')
ARQ = os.path.join(PASTA, 'triagem.json')
MAXN = 70 << 20
NOTA = 'triagem: '
CONTROLES = 2
GRUPOS = {'dificil': 'hard', 'limite': 'medium', 'revisa': 'makes it double-check', 'par': 'pairs that differ by one detail', 'facil': 'easy (control)'}
CORTES = (0.0, 0.25, 0.5, 0.75)
# The questions and prompts sent to the model are kept in Portuguese on purpose: the measurements depend on the exact wording.
PERGUNTAS = [
    '[limite] Quantos números de 1 a 1000 são divisíveis por 3 ou por 5, mas não por 15? => 401',
    '[limite] Qual é o resto da divisão de 7 elevado a 100 por 13? => 9',
    '[limite] Em quantos zeros termina o número 100 fatorial? => 24',
    '[limite] Qual é a soma de todos os números primos menores que 60? => 440',
    '[limite] Quantos anagramas diferentes tem a palavra BANANA? => 60',
    '[limite] Quantos inteiros positivos menores que 1000 têm a soma dos algarismos igual a 10? => 63',
    '[limite] Qual é o menor inteiro positivo n tal que n fatorial é divisível por 1000? => 15',
    '[limite] Quantos divisores positivos tem o número 3600? => 45',
    '[dificil] Quantos inteiros de 1 a 10000 não são divisíveis por 2, nem por 3, nem por 5, nem por 7? => 2285',
    '[dificil] Quais são os três últimos algarismos de 7 elevado a 2026? Responda com o número formado por eles. => 649',
    '[dificil] Quantos pares ordenados (a, b) de inteiros positivos satisfazem a × b = 7200? => 54',
    '[dificil] Quantos números de 4 algarismos têm os algarismos em ordem estritamente crescente da esquerda para a direita? => 126',
    '[dificil] Qual é a soma de todos os divisores positivos de 2520? => 9360',
    '[dificil] Qual é o menor inteiro positivo que tem exatamente 24 divisores positivos? => 360',
    '[dificil] Quantas soluções em inteiros não negativos tem x + y + z + w = 12 com cada variável valendo no máximo 5? => 125',
    '[dificil] Qual é o centésimo número primo? => 541',
    '[dificil] Quantos números palíndromos de 5 algarismos são divisíveis por 11? => 82',
    '[dificil] Qual é a soma dos algarismos de 3 elevado a 50? => 144',
    '[dificil] Quantas sequências de 10 lançamentos de moeda não têm duas caras seguidas? => 144',
    '[dificil] Quantos triângulos de lados inteiros diferentes entre si têm perímetro 30? => 12',
    '[revisa] Um taco e uma bola custam juntos 110 centavos. O taco custa 100 centavos a mais que a bola. Quantos centavos custa a bola? => 5',
    '[revisa] Se 5 máquinas fazem 5 peças em 5 minutos, em quantos minutos 100 máquinas fazem 100 peças? => 5',
    '[revisa] Uma planta dobra de tamanho todo dia e cobre o lago inteiro em 48 dias. Em quantos dias ela cobre metade do lago? => 47',
    '[revisa] Um caracol está no fundo de um poço de 10 metros. De dia sobe 3 metros e de noite escorrega 2. Em que dia ele chega ao topo? => 8',
    '[revisa] Numa corrida você ultrapassa quem estava em segundo lugar. Em que posição você fica? => 2',
    '[revisa] Um médico entrega 3 comprimidos e manda tomar um a cada meia hora, começando agora. Em quantos minutos você toma o último? => 60',
    '[revisa] Quantos meses do ano têm 28 dias? => 12',
    '[revisa] Em uma mesa há 3 maçãs e você pega 2. Com quantas maçãs você fica? => 2',
    '[par] Quantos números de 1 a 100 são divisíveis por 3 ou por 4? => 50',
    '[par] Quantos números de 1 a 100 são divisíveis por 3 e por 4? => 8',
    '[par] De quantas maneiras 5 pessoas podem sentar em uma fila de 5 cadeiras? => 120',
    '[par] De quantas maneiras 5 pessoas podem sentar em uma mesa redonda, contando rotações como iguais? => 24',
    '[par] Qual é a soma dos números inteiros de 1 a 100? => 5050',
    '[par] Qual é a soma dos números ímpares de 1 a 100? => 2500',
    '[par] Um carro percorre 300 km em 4 horas. Qual é a velocidade média em km/h? => 75',
    '[par] Um carro percorre 300 km: a primeira metade a 50 km/h e a segunda metade a 75 km/h. Qual é a velocidade média em km/h? => 60',
    '[facil] Um trem sai às 14h10 e chega às 17h45. Quantos minutos dura a viagem? => 215',
    '[facil] Quanto é 17 × 23 + 49? => 440',
    '[facil] Um retângulo tem perímetro 46 e um dos lados mede 8. Qual é a área? => 120',
    '[facil] Quantos múltiplos de 7 existem entre 100 e 500? => 57']


def _carrega():
    os.makedirs(os.path.join(PASTA, 'dir'), exist_ok=True)
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'testes': {}}


def _salva(d):
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(ARQ + '.tmp', ARQ)


def _arq(nome):
    return os.path.join(PASTA, 'dir', nome.replace('/', '_') + '.npy')


def _itens(linhas):
    saida = []
    for l in linhas:
        m = re.match(r'\s*\[(\w+)\]\s*(.*)', l)
        g, l = (m.group(1).lower(), m.group(2)) if m else ('', l)
        p, _, r = l.partition('=>')
        if p.strip() and r.strip():
            saida.append({'pergunta': p.strip(), 'gabarito': r.strip(), 'grupo': g})
    return saida


def _num(txt):
    nums = re.findall(r'-?\d+(?:[.,]\d+)?', txt.replace('.', '') if re.search(r'\d\.\d{3}', txt) else txt)
    return nums[-1] if nums else ''


def _certo(ultimo, gabarito):
    try:
        return abs(float(ultimo.replace(',', '.')) - float(gabarito.replace(',', '.'))) < 1e-6
    except ValueError:
        return False


def _api(rota, corpo, espera=1800):
    return json.load(urllib.request.urlopen(urllib.request.Request(SRV._api() + rota, json.dumps(corpo).encode(), {'Content-Type': 'application/json'}), timeout=espera))


def _msg(pergunta):
    return [{'role': 'user', 'content': pergunta + ' Termine com o número da resposta.'}]


def _pensa(it, limite):
    """One answer with reasoning. custo = tokens spent if correct; the whole cap if wrong, cut off or unanswered."""
    if SRV._api() not in medida._MODELO:
        medida.pedir('ok', 1)
    r = _api('/v1/chat/completions', {'model': medida._MODELO[SRV._api()], 'messages': _msg(it['pergunta']), 'temperature': 0, 'seed': 7,
                                      'max_tokens': limite, 'reasoning_effort': 'medium', 'cache_prompt': False})
    c, u = r['choices'][0], r.get('usage', {})
    txt = c['message'].get('content') or ''
    s = {'tokens': int(u.get('completion_tokens', 0)), 'pensou': int((u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)),
         'limite': c.get('finish_reason') == 'length', 'ultimo': _num(txt), 'raciocinio': c['message'].get('reasoning_content') or ''}
    s['certo'] = _certo(s['ultimo'], it['gabarito']) and not s['limite']
    s['custo'] = s['tokens'] if s['certo'] else limite
    return s


def _corte(it, fr):
    """Cuts the reasoning at fraction fr of its length, closes the thinking block and asks for the answer. Returns whether it was correct."""
    rac = it['raciocinio']
    k = int(len(rac) * fr)
    k = rac.rfind('\n', 0, k) + 1 if fr else 0
    base = _api('/apply-template', {'messages': _msg(it['pergunta'])}, 60)['prompt']
    if '<think>' not in base[-20:]:
        base += '<think>\n'
    r = _api('/completion', {'prompt': base + rac[:k] + '\n</think>\n\nResposta final: **', 'n_predict': 12, 'temperature': 0, 'seed': 7, 'cache_prompt': False}, 300)
    m = re.search(r'-?\d+(?:[.,]\d+)?', (r.get('content') or '').replace('.', ''))
    return _certo(m.group(0) if m else '', it['gabarito'])


def _roda(itens, limite, rot, feito, total):
    saida = []
    for i, it in enumerate(itens):
        troca._passo(f'{rot}: question {i + 1} of {len(itens)} (reasoning, up to {limite} tokens)', 100 * (feito + i) / total)
        saida.append(_pensa(it, limite))
    return saida


def _resumo(rs):
    return {'tokens': sum(r['tokens'] for r in rs), 'custo': sum(r['custo'] for r in rs), 'certas': sum(1 for r in rs if r['certo']),
            'limite': sum(1 for r in rs if r['limite']), 'n': len(rs)}


def _limpo():
    with SRV.TRAVA:
        if SRV.sessao().est['editados']:
            pv.fim('There are edited weights. Turn everything off first: triage starts from the original model.')


# ---------------------------------------------------------------- 1 baseline

def _base(linhas, limite):
    _limpo()
    itens = _itens(linhas)
    if not itens:
        pv.fim('Write the questions in the format: question => correct number.')
    rs = _roda(itens, limite, 'intact model', 0, len(itens) * 1.25)
    for it, r in zip(itens, rs):
        it.update(r)
    for i, it in enumerate(itens):                      # cutting the reasoning: at which point it already knew the answer
        if it['certo'] and it['pensou'] >= 120:
            troca._passo(f'cutting the reasoning partway: question {i + 1} of {len(itens)}', 80 + 20 * i / len(itens))
            it['cortes'] = [bool(_corte(it, fr)) for fr in CORTES]
            sabia = 1.0
            for fr, ok in zip(reversed(CORTES), reversed(it['cortes'])):
                if not ok:
                    break
                sabia = fr
            it['sabia'], it['sobra'] = sabia, int(round(it['pensou'] * (1 - sabia)))
    d = _carrega()
    res = _resumo(rs)
    res['pensou'], res['sobra'] = sum(it['pensou'] for it in itens), sum(it.get('sobra', 0) for it in itens)
    d['base'] = {'quando': time.strftime('%d/%m %H:%M'), 'limite': limite, 'itens': itens, 'resumo': res}
    d['perguntas'] = linhas
    d['testes'] = {}                                    # old tests were measured against another baseline
    _salva(d)
    SRV._diario(evento='triage: baseline', resumo=d['base']['resumo'])


# ---------------------------------------------------------------- 2 weight scan

def _topo(W):
    """(strongest direction on the output side, share of the energy it carries)"""
    lado = W.shape[0] <= W.shape[1]
    G = (W @ W.T) if lado else (W.T @ W)
    v = np.random.default_rng(0).standard_normal(len(G)).astype(np.float32)
    for _ in range(80):
        v = G @ v
        v /= np.linalg.norm(v) + 1e-30
    lam = float(v @ (G @ v))
    u = v if lado else W @ v
    return u / (np.linalg.norm(u) + 1e-30), lam / max(1e-30, float(np.trace(G)))


def _varrer():
    with SRV.TRAVA:
        s = SRV.sessao()
        tens = [(n, dict(t), n in s.ende and t['tipo'] in pv.EDITAVEIS) for n, t in s.tensores.items()
                if len(t['dims']) == 2 and t['tipo'] in pv.LEITURA and t['n'] <= MAXN and min(t['dims']) >= 16]
    fam = {}
    for k, (n, t, ed) in enumerate(tens):
        if k % 5 == 0:
            troca._passo(f'reading the weights from disk: matrix {k + 1} of {len(tens)} ({n})', 100 * k / len(tens))
        W = np.asarray(pv.ler_disco(t, 0, t['n']), np.float32).reshape(t['dims'][1], t['dims'][0])
        u, conc = _topo(W)
        np.save(_arq(n), u.astype(np.float32))
        m = re.match(r'blk\.(\d+)\.(.+)', n)
        f, cam = (m.group(2), int(m.group(1))) if m else (n, 0)
        fam.setdefault(f, []).append({'nome': n, 'camada': cam, 'conc': conc, 'edit': bool(ed), 'tipo': t['tipo'], 'dims': t['dims'], 'u': u})
    saida = {}
    for f, ls in fam.items():
        ls.sort(key=lambda x: x['camada'])
        cs = np.array([x['conc'] for x in ls])
        med = float(np.median(cs))
        mad = float(np.median(np.abs(cs - med))) * 1.4826 + 1e-4
        for i, x in enumerate(ls):
            viz = [abs(float(x['u'] @ ls[j]['u'])) for j in (i - 1, i + 1) if 0 <= j < len(ls) and len(ls[j]['u']) == len(x['u'])]
            x['rep'] = round(max(viz), 3) if viz else None
            x['fora'] = round((x['conc'] - med) / mad, 2) if len(ls) >= 6 else 0.0
            x['conc'] = round(100 * x['conc'], 3)
            pass
        for x in ls:
            del x['u']
        saida[f] = {'mediana': round(100 * med, 3), 'camadas': ls, 'edit': any(x['edit'] for x in ls)}
    d = _carrega()
    d['varredura'] = {'quando': time.strftime('%d/%m %H:%M'), 'familias': saida, 'matrizes': len(tens)}
    _salva(d)
    SRV._diario(evento='triage: scan', matrizes=len(tens))


# ---------------------------------------------------------------- 3 test and 4 name

def _tira(nome, d, r=None):
    """Removes direction d from the tensor's output (d None = puts the original back). With r, it is the control: the same amount of change
    (same reading d^T W, same norm), but written along a random direction r. Returns how much the tensor changed (%)."""
    with SRV.TRAVA:
        s = SRV.sessao()
        if nome in s.est['editados']:
            pv.restaurar(s, nome)
        if d is None:
            return 0.0
        t, _ = s.tensor(nome)
        W = np.asarray(pv.ler_disco(t, 0, t['n']), np.float64).reshape(t['dims'][1], t['dims'][0])
        novo = (W - np.outer(d if r is None else r, d @ W)).astype(np.float32).ravel()
        pv.percorrer(s, nome, None, None, lambda x: novo.copy())
        s.marcar(nome, NOTA + ('direction removed' if r is None else 'control of the same size'))
        real = np.asarray(pv.ler_faixa(s, nome, 0, t['n']), np.float64).reshape(W.shape)
        return round(100 * float(np.linalg.norm(real - W) / np.linalg.norm(W)), 2)


def _achar(d, nome):
    for f, v in d.get('varredura', {}).get('familias', {}).items():
        for x in v['camadas']:
            if x['nome'] == nome:
                return f, x
    pv.fim('That tensor is not in the scan.')


def _testar(nome):
    _limpo()
    d = _carrega()
    if not d.get('base'):
        pv.fim('The baseline is missing (step 1).')
    f, x = _achar(d, nome)
    if not x['edit']:
        pv.fim('This tensor is not on the GPU in a format that can be edited live.')
    todos, limite = d['base']['itens'], d['base']['limite']
    ordem = sorted(range(len(todos)), key=lambda i: -todos[i]['custo'])
    idx = sorted(set(ordem[:12] + ordem[-4:])) if len(todos) > 16 else list(range(len(todos)))
    itens = [todos[i] for i in idx]
    base = _resumo(itens)
    u = np.load(_arq(nome)).astype(np.float64)
    t = {'quando': time.strftime('%d/%m %H:%M'), 'familia': f, 'camada': x['camada'], 'conc': x['conc'], 'n': len(itens), 'base': base, 'controles': []}
    bracos = [('without the direction', None)] + [(f'control {k + 1} of {CONTROLES}', 2026 + k) for k in range(CONTROLES)]
    saidas = []
    try:
        for k, (rot, sem) in enumerate(bracos):
            r = None
            if sem is not None:
                r = np.random.default_rng(sem).standard_normal(len(u))
                r /= np.linalg.norm(r)
            mudou = _tira(nome, u, r)
            rs = _roda(itens, limite, rot, k * len(itens), len(bracos) * len(itens))
            saidas.append(dict(_resumo(rs), mudou_pct=mudou, rs=rs))
    finally:
        _tira(nome, None)
    ed, cs = saidas[0], saidas[1:]
    pct = lambda s: round(100 * (s['custo'] / max(1, base['custo']) - 1), 1)
    t['mudou_pct'], t['edicao'], t['custo_pct'] = ed['mudou_pct'], {k: v for k, v in ed.items() if k != 'rs'}, pct(ed)
    t['controles'] = [dict({k: v for k, v in c.items() if k != 'rs'}, custo_pct=pct(c)) for c in cs]
    t['perdeu'] = sum(1 for a, b in zip(itens, ed['rs']) if a['certo'] and not b['certo'])
    t['ganhou'] = sum(1 for a, b in zip(itens, ed['rs']) if not a['certo'] and b['certo'])
    melhor_c, pior_c = min(c['custo_pct'] for c in t['controles']), max(c['custo_pct'] for c in t['controles'])
    if t['custo_pct'] <= -10 and t['custo_pct'] <= melhor_c - 10 and t['perdeu'] <= t['ganhou']:
        t['veredito'] = 'promising: beats the controls'
    elif t['custo_pct'] >= 15 and t['custo_pct'] >= pior_c + 10:
        t['veredito'] = 'essential: removing it does damage'
    else:
        t['veredito'] = 'no clear effect'
    t['itens'] = [{'i': i, 'tokens': a['tokens'], 'certo': a['certo'], 'ultimo': a['ultimo']} for i, a in zip(idx, ed['rs'])]
    cb, ce = base['certas'], ed['certas']
    t['tokens_pct'], t['tokens_controle_pct'] = t['custo_pct'], melhor_c
    troca._passo('the intact model gives the name', 99)
    try:
        txt = medida.pedir(f'Em um modelo de linguagem, uma direção foi removida dos pesos do tensor "{f}" na camada {x["camada"]} de 48. '
                           f'Efeito medido em {base["n"]} problemas de raciocínio: os acertos foram de {cb} para {ce}; o custo (tokens, com erro contando o teto) mudou {t["tokens_pct"]}% '
                           f'(o melhor controle de mesmo tamanho mudou {t["tokens_controle_pct"]}%). '
                           'Dê um nome curto, de até 6 palavras, em português, para o que essa direção faz no modelo. Baseie-se só no efeito medido. Responda só o nome.', 24)[0]
        t['nome'] = txt.strip().strip('".').split('\n')[0][:60]
    except Exception:
        t['nome'] = ''
    d = _carrega()
    d['testes'][nome] = t
    _salva(d)
    SRV._diario(evento='triage: test', tensor=nome, veredito=t['veredito'], nome=t['nome'], tokens_pct=t['tokens_pct'], controle_pct=t['tokens_controle_pct'])


# ---------------------------------------------------------------- routes

def r_estado(_, q):
    d = _carrega()
    for it in (d.get('base') or {}).get('itens', []):
        it.pop('raciocinio', None)
    return {'grupos': GRUPOS, 'cortes': CORTES, 'base': d.get('base'), 'perguntas': d.get('perguntas') or PERGUNTAS, 'varredura': d.get('varredura'), 'testes': d.get('testes', {}), 'job': troca.JOB}


def r_base(_, q):
    linhas = [l.strip() for l in (q.get('perguntas') or []) if l.strip()]
    limite = max(200, min(20000, int(q.get('limite') or 4000)))
    return areas._job(lambda: _base(linhas, limite), 'baseline', quem='Triagem')


def r_varrer(_, q):
    return areas._job(_varrer, 'scan', quem='Triagem')


def r_testar(_, q):
    return areas._job(lambda: _testar(q['nome']), 'direction test', quem='Triagem')


def r_nome(_, q):
    d = _carrega()
    if q['nome'] in d['testes']:
        d['testes'][q['nome']]['nome'] = (q.get('texto') or '').strip()[:60]
        _salva(d)
    return {'ok': True}


def rotas():
    return {'triagem_estado': r_estado, 'triagem_base': r_base, 'triagem_varrer': r_varrer, 'triagem_testar': r_testar, 'triagem_nome': r_nome}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'triagem_estado'})
