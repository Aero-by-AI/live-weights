#!/usr/bin/env python3
"""MCP 'pesos': the local AI reads its own weights and activations and measures itself. Nothing here leaves an edit switched on (desligar_e_ver restores by itself).
Talks to the live-weights server (live_weights_server.py, 127.0.0.1:8198). No dependencies (stdio, line-delimited JSON-RPC)."""
import collections
import json
import os
import re
import sys
import urllib.parse
import urllib.request

API = os.environ.get('PESOS_API', 'http://127.0.0.1:8198/api/')     # inside the cage it points to the gate


def api(rota, corpo=None, **q):
    url = API + rota + ('?' + urllib.parse.urlencode(q) if q else '')
    dados = json.dumps(corpo).encode() if corpo is not None else None
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, dados, {'Content-Type': 'application/json'}), timeout=1800)
        return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            raise RuntimeError(json.load(e).get('erro') or str(e))
        except ValueError:
            raise RuntimeError(str(e))


def f(v):
    return f'{v:.5g}'


def modelo_resumo(**_):
    e, ts = api('estado'), api('tensores')['tensores']
    fam = collections.OrderedDict()
    camadas = set()
    for nome, tipo, dims, nbytes, end, *_r in ts:
        m = re.match(r'blk\.(\d+)\.(.+)', nome)
        if m:
            camadas.add(int(m.group(1)))
        k = (m.group(2) if m else nome, tipo, 'x'.join(map(str, dims)))
        g = fam.setdefault(k, [0, 0, 0])
        g[0] += 1
        g[1] += nbytes
        g[2] += 1 if end else 0
    linhas = [f"model: {e['modelo']} | engine {e['motor']} port {e['porta']} | process {e['pid']}",
              f"layers (blk.N): {len(camadas)} | tensors: {e['tensores']} | readable in memory: {e['achados']} ({e['gb']} GB)",
              'families (name without blk.N | type | shape columns x rows x blocks | count | total MB | readable):']
    for (nome, tipo, forma), (n, b, ok) in fam.items():
        linhas.append(f'  {nome} | {tipo} | {forma} | {n} | {b / 2**20:.0f} | {ok}')
    ed = e['editados']
    linhas.append(f'tensors differing from disk now: {len(ed)}' + (': ' + ', '.join(x['nome'] for x in ed[:12]) + (' ...' if len(ed) > 12 else '') if ed else ' (weights equal to the GGUF file)'))
    try:
        c = api('conceitos')
        if c['conceitos']:
            linhas.append('mapped concepts: ' + ', '.join(f"{x['nome']} ({x['n']} experts" + (f", contribution {c['forcas'][x['nome']]}" if x['nome'] in c['forcas'] else '') + ')' for x in c['conceitos']))
    except RuntimeError:
        pass
    return '\n'.join(linhas)


def tensor_ler(nome, linha=0, bloco=0, coluna=0, n=32, **_):
    d = api('ler', t=nome, linha=int(linha), bloco=int(bloco), col=int(coluna), n=max(1, min(128, int(n))))
    dif = sum(1 for a, b in zip(d['valores'], d['disco']) if a != b)
    return (f"{d['nome']} | {d['tipo']} | shape {d['dims']} (columns, rows, blocks) | address {d['endereco']}\n"
            f"row {d['linha']}, block {d['bloco']}, columns {d['col']} to {d['col'] + len(d['valores']) - 1}:\n"
            + ' '.join(f(v) for v in d['valores'])
            + f"\nwhole row ({d['largura']} values): min {f(d['min'])} max {f(d['max'])} norm {f(d['norma'])}"
            + (f"\n{dif} of these values differ from the file (they were edited)" if dif else '\nthese values are equal to the file'))


def tensor_estatisticas(nome, bloco=0, **_):
    d = api('estat', t=nome, bloco=int(bloco))
    return (f"{d['nome']} | {d['tipo']} | shape {d['dims']} | block {d['bloco']} | {d['n']} values" + (' (first rows only: large tensor)' if d['parcial'] else '') + '\n'
            f"min {f(d['min'])} | max {f(d['max'])} | mean {f(d['media'])} | std {f(d['desvio'])} | norm {f(d['norma'])} | zeros {d['zeros']:.2%}\n"
            f"percentiles 1/25/50/75/99: {' '.join(f(v) for v in d['percentis'])}\n"
            f"largest by magnitude (row, column, value): {', '.join('(%d, %d, %s)' % (a, b, f(v)) for a, b, v in d['maiores'])}\n"
            f"differing from the file: {d['diferentes']} values")


def ativacao(texto, **_):
    r = api('perguntar', {'texto': texto, 'max_tokens': 1})
    a = r.get('ativ')
    if not a:
        return 'activation not read: ' + (r.get('aviso') or 'no data')
    usados = sum(1 for l in a['mapa'] for v in l if v > 0)
    linhas = [f"{a['tokens']} tokens (with the chat template) | {a['k']} experts per token in each layer | {usados} of {a['camadas'] * a['especialistas']} used",
              'layer: how many used | the 6 most used (expert=usage summed over tokens)']
    for i, l in enumerate(a['mapa']):
        top = sorted(((v, j) for j, v in enumerate(l) if v > 0), reverse=True)
        linhas.append(f"{i}: {len(top)} | " + ' '.join(f'{j}={v:.2f}' for v, j in top[:6]))
    linhas.append('This is the router\'s choice while READING the text (not during the answer). Weights of expert E in layer L: tensor blk.L.ffn_down_exps.weight, block E.')
    return '\n'.join(linhas)


def conceitos(nome='', **_):
    if not nome:
        c = api('conceitos')
        if not c['conceitos']:
            return 'no concept mapped'
        return '\n'.join(f"{x['nome']}: {x['n']} experts, created {x['criado']}" + (f", ACTIVE with contribution {c['forcas'][x['nome']]}" if x['nome'] in c['forcas'] else ', contribution 1 (original)') for x in c['conceitos'])
    c = api('conceito', nome=nome)
    por = collections.Counter(a[0] for a in c['alvo'])
    linhas = [f"concept {c['nome']}: {len(c['alvo'])} experts used in the topic sentences and almost never in the contrast ones | current contribution {c['forca']}",
              'topic sentences: ' + ' / '.join(c['frases'][:8]), 'contrast: ' + ' / '.join(c['contraste'][:8]),
              'experts per layer (layer: list): ' + '; '.join(f"{L}: {','.join(str(a[1]) for a in c['alvo'] if a[0] == L)}" for L in sorted(por))]
    b = c.get('bancada')
    if b:
        m = b['media']
        linhas.append(f"bench (contribution {b['forca']}): answers equal to the original -> topic {m['conceito']['assunto']:.0%}, other topics {m['conceito']['controle']:.0%}; "
                      f"random groups -> topic {m['acaso 1']['assunto']:.0%} and {m['acaso 2']['assunto']:.0%}, other topics {m['acaso 1']['controle']:.0%} and {m['acaso 2']['controle']:.0%}")
    return '\n'.join(linhas)


def diario(n=10, **_):
    d = api('diario', n=max(1, min(40, int(n))))
    linhas = [json.dumps(x, ensure_ascii=False) for x in d['linhas']] or ['log empty']
    if d.get('ensaio'):
        linhas.append('TRIAL IN PROGRESS NOW: ' + json.dumps(d['ensaio'], ensure_ascii=False))
    return '\n'.join(linhas)


def _c(rota, **corpo):
    return api('conhecer_' + rota, {k: v for k, v in corpo.items() if v not in (None, '')})['texto']


def caderno(n=25, busca='', **_):
    return _c('caderno', n=n, busca=busca)


def perfil_de_capacidade(dominio='', nivel=None, n=8, **_):
    return _c('perfil', dominio=dominio, nivel=nivel, n=n)


def testar_variantes(dominio, nivel=None, n=4, **_):
    return _c('variantes', dominio=dominio, nivel=nivel, n=n)


def atlas_de_roteamento(modo='estado', assunto='', camada=None, especialista=None, texto_a='', texto_b='', **_):
    return _c('atlas', modo=modo, assunto=assunto, camada=camada, especialista=especialista, texto_a=texto_a, texto_b=texto_b)


def sinal_de_erro(pergunta='', dominio='', nivel=None, n=12, **_):
    return _c('sinal', pergunta=pergunta, dominio=dominio, nivel=nivel, n=n)


def desligar_e_ver(perguntas, hipotese='', previsao='', desisto_se='', alvos=None, conceito='', fator=0, **_):
    return _c('desligar', perguntas=perguntas, alvos=alvos, conceito=conceito, fator=fator, hipotese=hipotese, previsao=previsao, desisto_se=desisto_se)


def mapa_de_camadas(**_):
    return api('caminho_mapa', {})['texto']


def pular_camada(camadas, hipotese='', previsao='', desisto_se='', chance=None, parte='tudo', juntas=False, dominios=None, n=4, **_):
    return api('caminho_pular', {k: v for k, v in dict(chance=chance, camadas=camadas, parte=parte, juntas=juntas, dominios=dominios, n=n, hipotese=hipotese, previsao=previsao, desisto_se=desisto_se).items() if v not in (None, '')})['texto']


def reduzir_posto(hipotese='', previsao='', desisto_se='', chance=None, tensor='', tensores=None, camada=None, familia=None, manter=0.5, dominios=None, n=4, **_):
    return api('caminho_posto', {k: v for k, v in dict(chance=chance, tensores=tensores, tensor=tensor, camada=camada, familia=familia, manter=manter, dominios=dominios, n=n, hipotese=hipotese, previsao=previsao, desisto_se=desisto_se).items() if v not in (None, '')})['texto']


def precedentes(tipo, camadas=None, **_):
    return api('grader_precedentes', {k: v for k, v in dict(tipo=tipo, camadas=camadas).items() if v not in (None, '')})['texto']


def placar(**_):
    return api('grader_placar', {})['texto']


def confirmar_edicao(edicao, hipotese='', previsao='', desisto_se='', chance=None, **_):
    return api('grader_confirmar', {k: v for k, v in dict(edicao=edicao, hipotese=hipotese, previsao=previsao, desisto_se=desisto_se, chance=chance).items() if v not in (None, '')})['texto']


S = lambda **p: {'type': 'object', 'properties': p, 'required': [k for k, v in p.items() if v.pop('obrigatorio', False)]}
FERRAMENTAS = {
    'modelo_resumo': (modelo_resumo, 'Summary of the weights of the model loaded now (the same model that runs this session): model, layers, tensor families (type, shape, count), what is edited and the mapped concepts. Start here.', S()),
    'tensor_ler': (tensor_ler, 'Reads values of a model tensor straight from GPU memory (up to 128 per call). Exact name, e.g. blk.23.attn_output.weight. In expert tensors (ffn_*_exps), bloco = expert number.',
                   S(nome={'type': 'string', 'obrigatorio': True}, linha={'type': 'integer'}, bloco={'type': 'integer'}, coluna={'type': 'integer'}, n={'type': 'integer'})),
    'tensor_estatisticas': (tensor_estatisticas, 'Statistics of a model tensor (or of one block/expert of it): min, max, mean, std, norm, percentiles, largest values and how many differ from the file.',
                            S(nome={'type': 'string', 'obrigatorio': True}, bloco={'type': 'integer'})),
    'ativacao': (ativacao, 'Shows which experts (MoE) the model\'s router picks, layer by layer, while reading a text. It is a measurement, not self-report. Takes a few seconds and uses the model.',
                 S(texto={'type': 'string', 'obrigatorio': True})),
    'diario': (diario, 'Log of the benches and trials already run on the model\'s weights (what was tried, with what result, and whether the restore worked). Read it before testing anything.', S(n={'type': 'integer'})),
    'caderno': (caderno, 'Measurement log: measured facts about the model that persist across sessions. Only the code writes to it. READ IT AT THE START of any task about the model itself. busca filters by term.',
                S(n={'type': 'integer'}, busca={'type': 'string'})),
    'perfil_de_capacidade': (perfil_de_capacidade, 'On which tasks the model starts to fail. Without dominio: summary of what has already been measured. With dominio (aritmetica, datas, unidades, texto, ordem, sequencia, tabela, codigo) and nivel 1 to 6: measures n new items (up to 16, ~3 s each) with a computed answer key and returns correct/total and examples of errors.',
                             S(dominio={'type': 'string'}, nivel={'type': 'integer'}, n={'type': 'integer'})),
    'testar_variantes': (testar_variantes, 'Does correctness depend on how the question is worded? Runs the same problems (same answer key) in 5 phrasings and counts how many flip between right and wrong. n up to 6 problems (~15 s per problem).',
                         S(dominio={'type': 'string', 'obrigatorio': True}, nivel={'type': 'integer'}, n={'type': 'integer'})),
    'atlas_de_roteamento': (atlas_de_roteamento, 'Which experts the router picks per topic. modo=estado (status); modo=construir (build once, 300 texts, minutes); modo=assunto (assunto=...): most typical experts for a topic; modo=especialista (camada, especialista): which topics an expert appears in; modo=comparar (texto_a, texto_b): what differs between two texts. It is the router\'s choice while reading, not proof of function.',
                            S(modo={'type': 'string'}, assunto={'type': 'string'}, camada={'type': 'integer'}, especialista={'type': 'integer'}, texto_a={'type': 'string'}, texto_b={'type': 'string'})),
    'sinal_de_erro': (sinal_de_erro, 'Per-token probability of the model\'s answer. With pergunta: shows where another continuation had a close probability. With dominio (and nivel, n up to 24): measures whether that probability predicts errors (accuracy per band). Token probability is not probability of being correct.',
                      S(pergunta={'type': 'string'}, dominio={'type': 'string'}, nivel={'type': 'integer'}, n={'type': 'integer'})),
    'desligar_e_ver': (desligar_e_ver, 'Causal test: sets the output of experts to fator (0 = off) for a moment, asks up to 4 questions, restores by itself and shows original vs. switched off vs. a matched random control. alvos = list of [layer, expert], or conceito = name. A question may carry an answer key: "question => word". Requires weights equal to the disk and, beforehand, hipotese, previsao and desisto_se (one sentence each). The whole edit is stored with an identifier.',
                       S(perguntas={'type': 'array', 'items': {'type': 'string'}, 'obrigatorio': True}, hipotese={'type': 'string', 'obrigatorio': True}, previsao={'type': 'string', 'obrigatorio': True}, desisto_se={'type': 'string', 'obrigatorio': True}, alvos={'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}, conceito={'type': 'string'}, fator={'type': 'number'})),
    'mapa_de_camadas': (mapa_de_camadas, 'What each model layer writes (attention or state-space mixer, expert network), which layers can be skipped entirely and which matrices accept rank reduction. Read-only.', S()),
    'pular_camada': (pular_camada, 'Shorter path: zeroes for a moment what a layer writes (it becomes a pass-through), measures original vs. edited on the same tasks in a SINGLE pass (no written reasoning) and restores by itself. camadas = list of up to 12 layers; each is tested alone, or all at once with juntas=true. parte = tudo (everything), misturador (mixer) or ffn. dominios = list (aritmetica, datas, unidades, texto, ordem, sequencia, tabela, codigo; default all), n = tasks per domain (2 to 32, default 4). Each layer takes ~10 s plus 1 s per answer. Requires hipotese, previsao, desisto_se and chance (0 to 100: chance of gaining more than it loses with at most a 10% chance of being luck), and calling precedentes(tipo=pular) first. Only works in the cage.',
                     S(camadas={'type': 'array', 'items': {'type': 'integer'}, 'obrigatorio': True}, chance={'type': 'number', 'obrigatorio': True}, hipotese={'type': 'string', 'obrigatorio': True}, previsao={'type': 'string', 'obrigatorio': True}, desisto_se={'type': 'string', 'obrigatorio': True}, parte={'type': 'string'}, juntas={'type': 'boolean'}, dominios={'type': 'array', 'items': {'type': 'string'}}, n={'type': 'integer'})),
    'reduzir_posto': (reduzir_posto, 'More quality per pass: swaps a matrix for a reduced-rank version for a moment (only the strongest components remain; manter = fraction kept, 0.005 to 0.99), measures original vs. edited on the same tasks in a SINGLE pass and restores by itself. On some matrices this removes noise and accuracy rises; on most it drops or does not change. tensor = full name, or camada + familia (e.g. camada 40, familia ssm_out.weight). Accepted families: see mapa_de_camadas. tensores = list of up to 8 names to swap TOGETHER. n up to 128. Requires hipotese, previsao, desisto_se and chance (0 to 100), and calling precedentes(tipo=posto) first. Only works in the cage.',
                      S(chance={'type': 'number', 'obrigatorio': True}, tensores={'type': 'array', 'items': {'type': 'string'}}, hipotese={'type': 'string', 'obrigatorio': True}, previsao={'type': 'string', 'obrigatorio': True}, desisto_se={'type': 'string', 'obrigatorio': True}, tensor={'type': 'string'}, camada={'type': 'integer'}, familia={'type': 'string'}, manter={'type': 'number'}, dominios={'type': 'array', 'items': {'type': 'string'}}, n={'type': 'integer'})),
    'precedentes': (precedentes, 'Memory across sessions: what has already been tried for an edit type (pular, posto, triagem, confirmar), the attempts most similar to the layers you want to touch, the largest loss and the cost. MANDATORY before every edit of that type: the gate refuses whoever did not look. Read-only.',
                    S(tipo={'type': 'string', 'obrigatorio': True}, camadas={'type': 'array', 'items': {'type': 'integer'}})),
    'placar': (placar, 'The judge\'s scoreboard: the error of your numeric forecasts (Brier) against guessing the historical rate, success and cost per edit type, a suggestion of where to explore, approved recipes and confirmations. Read-only. Read it at the start of the session.', S()),
    'confirmar_edicao': (confirmar_edicao, 'Sealed confirmation: replays a stored edit (identifier e0001, which every attempt returns) and measures original vs. edited on NEW questions you have never seen and will not see again: task families the visible benchmark does not have and new numbers in the known templates. Returns only the aggregate and the ratchet\'s verdict (APPROVED or REJECTED). Expensive (about 10 minutes, 2 per session): use it only on the edit you froze after winning on a large measurement. Requires hipotese, previsao, desisto_se and chance (0 to 100 of being approved), and precedentes(tipo=confirmar) first.',
                         S(edicao={'type': 'string', 'obrigatorio': True}, hipotese={'type': 'string', 'obrigatorio': True}, previsao={'type': 'string', 'obrigatorio': True}, desisto_se={'type': 'string', 'obrigatorio': True}, chance={'type': 'number', 'obrigatorio': True})),
    'conceitos': (conceitos, 'Concepts already mapped in the model\'s weights (topic -> experts). Without nome: list. With nome: experts per layer and the measured bench result.',
                  S(nome={'type': 'string'})),
}


def responde(msg):
    metodo, ident = msg.get('method'), msg.get('id')
    if metodo == 'initialize':
        return {'protocolVersion': msg.get('params', {}).get('protocolVersion', '2024-11-05'), 'capabilities': {'tools': {}},
                'serverInfo': {'name': 'pesos', 'version': '1.0'},
                'instructions': 'Reading and measuring the running local model. No tool leaves an edit switched on. Start with caderno. Use the outputs as measurements; the model\'s self-report is not a measurement; each report states the limit of what was measured.'}
    if metodo == 'tools/list':
        return {'tools': [{'name': n, 'description': d, 'inputSchema': s} for n, (_, d, s) in FERRAMENTAS.items()]}
    if metodo == 'tools/call':
        p = msg.get('params', {})
        try:
            texto, erro = FERRAMENTAS[p['name']][0](**(p.get('arguments') or {})), False
        except Exception as e:
            texto, erro = f'error: {e}', True
        return {'content': [{'type': 'text', 'text': texto}], 'isError': erro}
    if metodo == 'ping':
        return {}
    if ident is not None:
        raise LookupError(metodo)
    return None


for linha in sys.stdin:
    linha = linha.strip()
    if not linha:
        continue
    try:
        msg = json.loads(linha)
    except ValueError:
        continue
    try:
        r = responde(msg)
        if msg.get('id') is None:
            continue
        saida = {'jsonrpc': '2.0', 'id': msg['id'], 'result': r}
    except LookupError as e:
        saida = {'jsonrpc': '2.0', 'id': msg['id'], 'error': {'code': -32601, 'message': f'unknown method: {e}'}}
    sys.stdout.write(json.dumps(saida, ensure_ascii=False) + '\n')
    sys.stdout.flush()
