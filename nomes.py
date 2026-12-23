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

import threading
import regras
import correcao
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
        with open(ARQ, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {'nomes': {}, 'base': []}


def _salva(d):
    os.makedirs(PASTA, exist_ok=True)
    with open(ARQ + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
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


ESCRITAS = ['ssm_out.weight', 'attn_output.weight', 'ffn_down_exps.weight', 'ffn_down_shexp.weight']     # where the layer writes its result
ZERO_OK = {'Q8_0', 'Q5_1', 'Q5_0', 'Q4_0', 'Q4_1', 'Q4_K', 'Q5_K', 'Q6_K', 'F32', 'F16', 'BF16'}             # zeroed bytes = zero values


def _regua_camada(n):
    """Tasks from the panel's benchmark (the same ones on every call), in direct mode: {assunto: [(answer, correct, score)]}."""
    import entorno as en
    r = {d: medida.responder(en.itens(d, en.nivel(d), 'vis', 1, n)) for d in en.GERADORES}
    r['humano'] = medida.responder(en.itens('humano', 0, 'vis', 1, 2 * n))
    return r


def _assuntos(orig, novo):
    """{assunto: [correct normal, correct skipped, tasks, mean score normal, mean score skipped]}."""
    return {d: [sum(x[1] for x in orig[d]), sum(x[1] for x in novo[d]), len(orig[d]),
                round(sum(x[2] for x in orig[d]) / len(orig[d]), 2), round(sum(x[2] for x in novo[d]) / len(novo[d]), 2)] for d in orig}


def _pedir_nome_camada(L, total, pecas, teste, base, ja):
    import entorno as en
    rot = dict(en.ROTULO, humano='Conhecimento geral')
    mistura = ('aten\u00e7\u00e3o (attn_q, attn_k, attn_v: cada palavra consulta as outras)' if 'attn_q.weight' in pecas else
               'mem\u00f3ria em sequ\u00eancia (ssm: um estado que vai sendo atualizado palavra a palavra)' if 'ssm_out.weight' in pecas else 'n\u00e3o identificada')
    fatos = [f'Camada {L}. O modelo tem {total} camadas, numeradas de 0 a {total - 1}: a 0 e a primeira depois da entrada, a {total - 1} a ultima antes da saida.',
             f'Como esta camada mistura as palavras: {mistura}']
    if teste:
        fatos.append('\nTESTE: a camada foi PULADA (o que ela escreve foi zerado, ela virou passagem), o modelo foi medido e a camada foi devolvida.')
        a = teste.get('assuntos') or {}
        if a:
            fatos.append('MEDIDA POR ASSUNTO, as mesmas tarefas com a camada normal e com ela pulada. Nota = o quanto o modelo estava certo da resposta correta '
                         '(0 = certeza total; quanto mais negativa, pior). O veredito de cada linha ja foi calculado: so conte como efeito da camada as linhas '
                         'marcadas PIOROU ou PIOROU MUITO; IGUAL e MELHOROU nao sao falta dela. Do que mais piorou ao que menos:')
            for d, (ao, an, n, no, nn) in sorted(a.items(), key=lambda x: x[1][4] - x[1][3]):
                dif = nn - no
                v = 'PIOROU MUITO' if dif <= -1.2 or ao - an >= max(3, n // 2) else 'PIOROU' if dif <= -0.5 or ao - an >= 2 else 'MELHOROU' if dif >= 0.5 else 'IGUAL'
                fatos.append(f'- {rot.get(d, d)}: {v} (acertos de {ao} para {an} em {n}; nota de {no} para {nn})'.replace('.', ','))
            teste['pioraram'] = [d for d, (ao, an, n, no, nn) in a.items() if nn - no <= -0.5 or ao - an >= 2]
        fatos.append(f'CINCO PERGUNTAS SIMPLES (entre parenteses, a certeza na primeira palavra): {teste["mudaram"]} de 5 respostas mudaram.')
        for q, x, y in zip(TESTES, base, teste['respostas']):
            fatos.append(f'- {q}\n  normal: {x[0]} ({x[1]}%)\n  pulada: {y[0]} ({y[1]}%)' + ('  [texto igual]' if x[0] == y[0] else '  [MUDOU]'))
    else:
        fatos.append('TESTE: NAO FOI FEITO (esta camada nao esta editavel na memoria). Nao ha nenhum resultado de teste para ela.')
    if ja:
        fatos.append('\nNomes ja dados a outras camadas (use o MESMO nome se o que piorou for o mesmo; nome novo so se o que piorou for diferente): ' + '; '.join(ja))
    texto = ('Voc\u00ea \u00e9 um modelo de linguagem examinando uma das suas pr\u00f3prias camadas. '
             'Res\u00edduo do modelo: 2560 n\u00fameros; cada camada tem 512 especialistas (MoE); vocabul\u00e1rio de 248320 peda\u00e7os de palavra.\n\n'
             + '\n'.join(fatos) +
             '\n\nD\u00ea a esta camada um nome curto em portugu\u00eas que uma pessoa leiga entenda (no m\u00e1ximo 6 palavras, sem sigla, sem n\u00famero e sem nome t\u00e9cnico). '
             'O nome deve dizer o que esta camada mais sustenta: os assuntos marcados PIOROU MUITO ou PIOROU quando ela foi pulada. '
             'Se nenhuma linha est\u00e1 marcada PIOROU, o nome \u00e9 exatamente "Refor\u00e7o: quase n\u00e3o faz falta". '
             'Em uma frase, diga o que aconteceu quando ela foi pulada, citando s\u00f3 os assuntos que pioraram e os n\u00fameros deles (ou que nada piorou). '
             'N\u00e3o invente resultado: se o teste n\u00e3o foi feito, escreva "n\u00e3o testada" e use certeza baixa. Certeza alta s\u00f3 se a piora for grande (v\u00e1rios acertos ou nota bem pior). '
             'Responda s\u00f3 com JSON: {"nome": "...", "faz": "...", "certeza": "alta|media|baixa"}')
    r = medida.pedir(texto, 200)[0]
    m = re.search(r'\{.*\}', r, re.S)
    try:
        j = json.loads(m.group(0))
        return {'nome': str(j['nome']).strip()[:60], 'faz': str(j.get('faz', '')).strip()[:300], 'certeza': str(j.get('certeza', 'baixa')).strip().lower()[:6]}
    except Exception:
        return {'nome': '', 'faz': 'The model did not return a valid name: ' + r[:160], 'certeza': 'baixa'}


def _rodar_camadas(so=None, tudo=False, n=4):
    """Name of each layer: skips the layer (zeroes what it writes), measures by subject and on the 5 questions, gives it back, and the model gives the name."""
    with SRV.TRAVA:
        s = SRV.sessao()
        if s.est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
        tens, ende = dict(s.tensores), set(s.ende)
    total = 1 + max(int(x.split('.')[1]) for x in tens if x.startswith('blk.'))
    d = _carrega()
    cam = d.setdefault('camadas', {})
    fila = [L for L in (so if so else range(total)) if 0 <= L < total and cam.get(str(L), {}).get('por') != 'humano']
    if not so and not tudo:
        fila = [L for L in fila if not cam.get(str(L), {}).get('nome')]
    if not fila:
        pv.fim('Nothing to name: every layer already has a name.')
    troca._passo('measuring the original model', 1)
    base, orig, t0 = _perguntas(), _regua_camada(n), time.time()
    feitas = set()                      # names given in this run (the ones from older runs are no reference)
    for i, L in enumerate(fila):
        pecas = sorted(_chave(x) for x in tens if x.startswith(f'blk.{L}.'))
        alvos = [f'blk.{L}.{f}' for f in ESCRITAS if f'blk.{L}.{f}' in tens]
        teste = None
        if alvos and all(a in ende and tens[a]['tipo'] in ZERO_OK for a in alvos):
            troca._passo(f'{i + 1} of {len(fila)}: measuring with layer {L} skipped', 2 + 96 * i / len(fila))
            try:
                for a in alvos:
                    _zerar(a)
                r, novo = _perguntas(), _regua_camada(n)
            finally:
                for a in alvos:
                    _devolver(a)
            m, q = _mudou(base, r)
            teste = {'zerados': alvos, 'base': base, 'respostas': r, 'mudaram': m, 'queda': q, 'assuntos': _assuntos(orig, novo), 'n': n, 'corretor': correcao.VERSAO}
        troca._passo(f'{i + 1} of {len(fila)}: the model is naming layer {L}', 2 + 96 * (i + 0.7) / len(fila))
        ja = sorted({v["nome"] for k, v in cam.items() if v.get("nome") and int(k) != L and k in feitas})
        x = _pedir_nome_camada(L, total, pecas, teste, base, ja)
        x.update(por='ia', teste=teste, quando=time.strftime('%d/%m %H:%M'))
        cam[str(L)] = x
        feitas.add(str(L))
        d = _carrega()
        d.setdefault('camadas', {}).update(cam)
        _salva(d)
    SRV._diario(evento='layer names', nomeadas=len(fila), segundos=round(time.time() - t0))


PARTES_CAM = {'rotas': ['ffn_down_exps.weight'], 'comum': ['ffn_down_shexp.weight'], 'misturador': ['ssm_out.weight', 'attn_output.weight']}


def _margem(toks, alvo):
    """On the first piece of the answer: log-probability of the piece 'alvo' minus that of the best other piece (negative = another one won).
    If the target dropped out of the list of most likely pieces, uses the lowest value in the list (the real margin is even smaller)."""
    if not toks:
        return None
    alts = dict(toks[0][2])
    alts[toks[0][0]] = toks[0][1]
    outros = [v for k, v in alts.items() if k != alvo]
    if not outros:
        return None
    return round(alts.get(alvo, min(alts.values())) - max(outros), 3)


def _medir_itens(n, ref=None):
    """The panel's benchmark in direct mode: {assunto: [[correct, score, margin, first piece]]}. With ref (the measurement of the original),
    the margin is measured on the piece the ORIGINAL chose."""
    import entorno as en
    listas = {d: en.itens(d, en.nivel(d), 'vis', 1, n) for d in en.GERADORES}
    listas['humano'] = en.itens('humano', 0, 'vis', 1, 2 * n)
    saida = {}
    for d, lista in listas.items():
        saida[d] = []
        for i, it in enumerate(lista):
            try:
                r, toks = medida.pedir(it['p'] + en.SUFIXOS['direto'], en.MAXTOK['direto'])
                alvo = ref[d][i][3] if ref else (toks[0][0] if toks else '')
                saida[d].append([int(en.confere(r, it['g'], it['t'])), round(medida.nota(toks, it['g'], it['t']), 4), _margem(toks, alvo), toks[0][0] if toks else ''])
            except Exception:
                saida[d].append([0, None, None, ''])
    return saida


def _rodar_partes(camadas, n):
    """In each layer, zeroes ONE part at a time (routed experts, shared expert, mixer), measures and gives it back."""
    with SRV.TRAVA:
        s = SRV.sessao()
        if s.est['editados']:
            pv.fim('There are edited weights (a swap that is on, or another edit). Restore first: the test needs the original model.')
        tens, ende = dict(s.tensores), set(s.ende)
    arq = os.path.join(PASTA, 'partes.json')
    troca._passo('measuring the original model', 1)
    res = {'quando': time.strftime('%d/%m/%Y %H:%M'), 'n': n, 'original': _medir_itens(n), 'camadas': {}, 'corretor': correcao.VERSAO}
    total, k = len(camadas) * len(PARTES_CAM), 0
    for L in camadas:
        res['camadas'][str(L)] = {'misturador_tipo': 'atencao' if f'blk.{L}.attn_output.weight' in tens else 'estado'}
        for parte, fs in PARTES_CAM.items():
            k += 1
            alvos = [f'blk.{L}.{f}' for f in fs if f'blk.{L}.{f}' in tens]
            if not alvos or not all(a in ende and tens[a]['tipo'] in ZERO_OK for a in alvos):
                res['camadas'][str(L)][parte] = None
                continue
            troca._passo(f'{k} of {total}: layer {L}, only {parte} zeroed', 2 + 96 * (k - 1) / total)
            try:
                for a in alvos:
                    _zerar(a)
                novo = _medir_itens(n, res['original'])
            finally:
                for a in alvos:
                    _devolver(a)
            res['camadas'][str(L)][parte] = novo
            with open(arq + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(res, f, ensure_ascii=False)
            os.replace(arq + '.tmp', arq)
    SRV._diario(evento='layer parts', camadas=camadas, n=n)


def r_partes(_, q):
    cam = [int(x) for x in q.get('camadas') or []]
    if not cam or len(cam) > 48:
        pv.fim('send camadas = list of layer numbers')
    return troca._job(_seguro(lambda: _rodar_partes(cam, max(2, min(16, int(q.get('n', 6)))))), 'measuring the layer parts', quem='Nomes')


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


_TRAVA_NOMES = threading.RLock()


def _publicar_regras(d):
    with _TRAVA_NOMES:
        regras.preservar(ARQ)
        nomes = _carrega()
        nomes['resumo_regras'] = d['resumo']
        medidas_humanas = {}
        for k, entrada in d['resultados'].items():
            grupo = nomes.setdefault('camadas' if k.isdigit() else 'nomes', {})
            if grupo.get(k, {}).get('por') != 'humano':
                grupo[k] = dict(entrada, quando=time.strftime('%d/%m %H:%M'))
            else:
                medidas_humanas[k] = entrada
        nomes['medidas_humanas'] = medidas_humanas
        _salva(nomes)


def _rodar_regras():
    arquivo = regras.Path(PASTA) / 'regras.json'
    with SRV.TRAVA:
        modelo = regras.ModeloPainel(SRV)
    try:
        d = regras.protocolo(modelo, arquivo, passo=troca._passo)
    except (Exception, SystemExit):
        if arquivo.exists():
            parcial = json.loads(arquivo.read_text(encoding='utf8'))
            if (parcial.get('identidade') == modelo.identidade and
                    parcial.get('plano') == modelo.plano and
                    parcial.get('versao') == regras.VERSAO and 'resultados' in parcial):
                _publicar_regras(parcial)
        raise
    _publicar_regras(d)


def r_regras(_, q):
    return troca._job(_rodar_regras, 'measuring with the rules', quem='Nomes')


def r_estado(_, q):
    d = _carrega()
    g = _tipos()
    linhas = []
    for k, x in g.items():
        n = d['nomes'].get(k, {})
        regra = d.get('medidas_humanas', {}).get(k, {}) if n.get('por') == 'humano' else {}
        linhas.append({'chave': k, 'tipo': x['tipo'], 'dims': x['dims'], 'onde': _faixas(x['camadas']), 'testavel': bool(x['na_gpu']),
                       'papel': regras.papel(k), 'efeito': regra.get('efeito') or n.get('efeito') or (regras.INCOMPLETO if x['na_gpu'] else regras.SEM),
                       'medida': regra.get('faz', ''),
                       'nome': n.get('nome', ''), 'faz': n.get('faz', ''), 'certeza': n.get('certeza', ''), 'por': n.get('por', ''),
                       'quando': n.get('quando', ''), 'teste': regra.get('teste', n.get('teste'))})
    camadas = {}
    for k, n in d.get('camadas', {}).items():
        regra = d.get('medidas_humanas', {}).get(k, {}) if n.get('por') == 'humano' else {}
        camadas[k] = dict(n, **{v: regra[v] for v in ('papel', 'efeito', 'teste') if v in regra},
                          medida=regra.get('faz', ''))
    return {'regras': d.get('resumo_regras', {}), 'linhas_camadas': camadas, 'linhas': linhas, 'base': d.get('base', []), 'perguntas': TESTES, 'job': troca.JOB,
            'nomes': {k: [v.get('nome', ''), v.get('faz', '')] for k, v in d['nomes'].items() if v.get('nome')},
            'camadas': {k: [v.get('nome', ''), v.get('faz', '')] for k, v in d.get('camadas', {}).items() if v.get('nome')}}


def r_rodar(_, q):
    so = q.get('chave') or None
    return troca._job(_seguro(lambda: _rodar(so, bool(q.get('tudo')))), 'tensor names', quem='Nomes')


def r_camadas(_, q):
    so = [int(x) for x in q.get('camadas') or []] or None
    return troca._job(_seguro(lambda: _rodar_camadas(so, bool(q.get('tudo')), max(2, min(16, int(q.get('n', 4)))))), 'layer names', quem='Nomes')


def r_editar(_, q):
    with _TRAVA_NOMES:
        return _editar(q)


def _editar(q):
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
    return {'nomes_regras': r_regras, 'nomes_estado': r_estado, 'nomes_rodar': r_rodar, 'nomes_editar': r_editar, 'nomes_camadas': r_camadas, 'nomes_partes': r_partes}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update({'nomes_regras', 'nomes_rodar', 'nomes_editar', 'nomes_camadas', 'nomes_partes'})
