#!/usr/bin/env python3
"""MCP 'pesos': the local AI reads its own weights and activations and measures itself. Nothing here leaves an edit switched on (desligar_e_ver restores by itself).
Talks to the live-weights server (live_weights_server.py, 127.0.0.1:8198). No dependencies (stdio, line-delimited JSON-RPC).
painel and nomes read the state of the panel tabs; read-only and only outside the sandbox."""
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


# ---------------------------------------------------------------- panel tabs (read-only, without using the model)
# Each function returns (one-line summary, detail lines, the tab's job). The judges' question lists do not leave here: only counts.
# Fixed values the server stores in Portuguese, in English for display only.
_EN = {'aprovada': 'approved', 'reprovada no treino': 'rejected in training', 'reprovada com amostragem': 'rejected with sampling',
       'reprovada: edicao ao acaso faz o mesmo': 'rejected: a random edit does the same', 'reprovada nas reservadas': 'rejected on the held-out questions',
       'passou no treino, sem reservadas': 'passed training, no held-out questions',
       'Sem teste neste modelo': 'No test on this model', 'Teste incompleto': 'Incomplete test', 'Só triagem': 'Screening only', 'Inconclusivo': 'Inconclusive',
       'Variação pequena': 'Small change', 'Menos acertos': 'Fewer correct', 'Mais acertos': 'More correct', 'Colapso': 'Collapse',
       'baixa': 'low', 'media': 'medium', 'média': 'medium', 'alta': 'high', 'humano': 'human', 'direto': 'direct answer', 'raciocinio': 'reasoning'}


def _en(v):
    return _EN.get(v, v)


def _sn(v):
    return 'ON' if v else 'off'


def _job(j):
    j = j or {}
    if j.get('rodando'):
        return f"job running: {j.get('passo') or j.get('oque') or j.get('nome') or 'unnamed'}" + (f" ({j['pct']}%)" if j.get('pct') else '')
    return f"error in the last job: {j['erro']}" if j.get('erro') else ''


def _gb(b):
    return f'{(b or 0) / 2**30:.1f}'


def _p_troca():
    d = api('answer_edit_estado')
    ts, bat = d.get('trocas', []), d.get('bateria', [])
    det = [f"{t.get('id')} [{_sn(t.get('ligada'))}] {t.get('pergunta')!r}: {t.get('original')} -> {t.get('nova')} | answers now: {t.get('agora')}" for t in ts]
    det.append(f"control set: {len(bat)} questions, {sum(1 for b in bat if b.get('mudou'))} with an answer different from the baseline"
               + (' | model port CLOSED to the other services' if d.get('porta_fechada') else ''))
    return f"answer edits: {len(ts)}, on: {sum(1 for t in ts if t.get('ligada'))}", det, d.get('job')


def _p_areas():
    d = api('steering_estado')
    ars, det = d.get('areas', []), []
    for a in ars:
        m = a.get('medidas') or {}
        det.append(f"{a.get('id')} [{_sn(a.get('ligada'))}] {a.get('nome')}: inside = {a.get('dentro')!r}, outside = {a.get('fora')!r}, pushed word {a.get('alvo_txt')!r}"
                   + (f" | {m.get('pares')} pairs measured, boundary {m.get('fronteira')}, effect inside minimum {m.get('dentro_min')} and mean {m.get('dentro_media')}, outside maximum {m.get('fora_max')}" if m else ' | not measured')
                   + ('' if a.get('pronta') else ' | NOT READY'))
    return f"areas: {len(ars)}, on: {sum(1 for a in ars if a.get('ligada'))}", det, d.get('job')


def _p_mapa():
    d = api('state_map_estado')
    ps = d.get('pontos', [])
    g = collections.Counter(p.get('grupo') or 'no group' for p in ps)
    return f"{len(ps)} questions measured in {len(g)} groups, mean similarity between states {d.get('media')}", [f'{k}: {n} questions' for k, n in g.most_common(24)], d.get('job')


def _p_aprovacao():
    d = api('validation_estado')

    def lado(x):
        a, p, g = x.get('alvo') or {}, x.get('parecidas') or {}, x.get('gerais') or {}
        return f"target {a.get('ok')}/{a.get('n')}, similar that changed {p.get('mudaram')}/{p.get('n')}, general that changed {g.get('mudaram')}/{g.get('n')}"
    es, det, ok = d.get('edicoes', []), [], 0
    for e in es:
        v = (e.get('vereditos') or [None])[0]
        ok += 1 if v and v.get('resultado') == 'aprovada' else 0
        det.append(f"{e.get('chave')} ({e.get('tipo')}: {e.get('nome')}) | goal {e.get('meta')}%, maximum drop {e.get('queda')}%, questions spent {e.get('custo')} of {e.get('orcamento')} | "
                   + (f"last judgment {v.get('quando')}: {str(_en(v.get('resultado'))).upper()} | training: {lado(v.get('treino') or {})} | held-out: {lado(v.get('reservado') or {})}" if v else 'never judged'))
    return f"edits under validation: {len(es)}, approved in the last judgment: {ok}", det, d.get('job')


def _p_receitas():
    d = api('presets_estado')
    rs, det = d.get('receitas', []), []
    for r in rs:
        m = r.get('medida') or {}
        its = m.get('itens') or []

        def braco(k):
            return f"{sum((i.get(k) or {}).get('tokens') or 0 for i in its)} tokens and {sum(1 for i in its if (i.get(k) or {}).get('certo'))}/{len(its)} correct"
        det.append(f"{r.get('id')} [{_sn(r.get('ligada'))}] {r.get('nome')}: {r.get('faz')} | source: {r.get('fonte')} | tensors: {', '.join(r.get('alvos') or [])}"
                   + (f" | measured {m.get('quando')}: original {braco('original')}; preset {braco('receita')}; random edit {braco('acaso')}" if its else ' | not measured'))
    return f"presets: {len(rs)}, on: {sum(1 for r in rs if r.get('ligada'))}", det, d.get('job')


def _p_triagem():
    d = api('outlier_scan_estado')
    b, v, det = d.get('base') or {}, d.get('varredura') or {}, []
    r = b.get('resumo') or {}
    res = (f"baseline {b.get('quando')}: {r.get('certas')}/{r.get('n')} correct, {r.get('tokens')} tokens ({r.get('pensou')} of reasoning, {r.get('sobra')} after already having the answer), {r.get('limite')} at the limit of {b.get('limite')}"
           if r else 'no baseline')
    mats = sorted((c for fam in (v.get('familias') or {}).values() for c in fam.get('camadas') or []), key=lambda c: -(c.get('conc') or 0))
    if mats:
        det.append(f"scan {v.get('quando')} over {v.get('matrizes')} matrices (without using the model); highest concentration in a single direction (%): " + ', '.join(f"{c.get('nome')} {c.get('conc')}" for c in mats[:10]))
    for nome, t in (d.get('testes') or {}).items():
        det.append(f"test {nome} ({t.get('quando')}): {t.get('veredito')} | cost {t.get('custo_pct')}% against random controls {', '.join(str(c.get('custo_pct')) for c in t.get('controles') or [])}% | lost {t.get('perdeu')}, gained {t.get('ganhou')} in {t.get('n')} questions")
    return res, det, d.get('job')


def _p_poda():
    d = api('expert_pruning_estado')
    ps, det = d.get('perfis', []), []
    for p in ps:
        nv = p.get('novas') or {}
        det.append(f"{p.get('id')} [{_sn(p.get('ligado'))}] {p.get('nome')}: {p.get('n')} tensors zeroed | new sums correct out of 20, levels {', '.join(sorted(nv))}: {' '.join(str(nv[k]) for k in sorted(nv))} | general knowledge {p.get('gerais')}/10 | "
                   + '; '.join(f"{fam} in layers {','.join(map(str, cs))}" for fam, cs in (p.get('grade') or {}).items()))
    if d.get('niveis'):
        det.append('sum levels: ' + '; '.join(f'{x[0]} = {x[1]} (e.g. {x[2]})' for x in d['niveis']))
    return f"{len(ps)} profiles taken from {d.get('total')} tensors tested on {d.get('medido')}; on now: {d.get('ligado') or 'none'} ({d.get('podadas')} tensors zeroed)", det, d.get('job')


def _p_injecao():
    d = api('persistent_edits_estado')
    its, u = d.get('itens', []), d.get('ultima') or {}
    det = [f"{i.get('id')} [{'selected' if i.get('marcado') else 'not selected'}] {i.get('grupo')}: {i.get('nome')}" for i in its]
    if u:
        det.append(f"last injection {u.get('quando')}: {u.get('motivo')}")
    det.append(f"model: {(d.get('vivo') or {}).get('estado')} | model load seen at {d.get('carga_quando')}")
    return f"{_sn(d.get('ligada'))}; selected to be reapplied at each model load: {', '.join(str(i.get('id')) for i in its if i.get('marcado')) or 'none'}", det, d.get('job')


def _p_pulso():
    d = api('pulse_estado')
    cs = d.get('casos', [])
    return f"stored cases: {len(cs)}", [f"{c.get('id')} ({c.get('quando')}): {c.get('pergunta')!r} | pulse {'measured' if c.get('pulso') else 'not measured'} | adjustment {'done' if c.get('ajuste') else 'not done'}" for c in cs], d.get('job')


def _p_carga():
    d = api('partial_load_estado')
    v, r = d.get('vram') or [0, 0], d.get('ram') or [0, 0]
    det = [f"measurement {m.get('hora')}: {m.get('camadas')} layers on the GPU, {m.get('toks')} tokens per second over {m.get('tokens')} tokens, VRAM {_gb(m.get('vram'))} GB, RAM {_gb(m.get('ram'))} GB" for m in d.get('medidas') or []]
    det += [f"expert usage trace {t.get('nome')}: {t.get('registros')} records, recorded {t.get('quando')}, analyzed {t.get('analise') or 'no'}" for t in d.get('rastros') or []]
    det.append(f"usage recording: {'ON' if d.get('gravacao') else 'off'} | large tensors outside the GPU: {d.get('cegas')}")
    for k in ('criar', 'analise'):
        if _job(d.get(k)):
            det.append(_job(d.get(k)))
    return (f"VRAM used {_gb(v[0])} of {_gb(v[1])} GB | RAM free {_gb(r[0])} of {_gb(r[1])} GB | skeleton (model with part of its layers outside the GPU): {'ON' if d.get('esqueleto') else 'no'}"
            + (f" | error: {d['erro']}" if d.get('erro') else '')), det, d.get('job')


def _p_escaneador():
    d = api('moe_scanner_estado')
    ms = d.get('modelos', [])
    det = [f"{m.get('nome')} ({m.get('gb')} GB): " + (f"scanned on {m.get('quando')}, {len(m.get('camadas') or [])} layers, {m.get('esp')} experts per layer" if m.get('quando') else 'never scanned') + (f", missing {m.get('falta')}" if m.get('falta') else '') for m in ms]
    return f"models in the list: {len(ms)}, scanned: {sum(1 for m in ms if m.get('quando'))}", det, d.get('job')


def _p_agua():
    d, ms = api('trace_estado'), api('trace_modelos')
    return (f"question in progress: {d.get('pergunta')!r}" if d.get('rodando') else 'idle') + (f" | error: {d['erro']}" if d.get('erro') else ''), \
        ['models this tab opens: ' + '; '.join(f"{m.get('nome')} ({m.get('nota')})" for m in ms.get('modelos') or [])], None


def _p_entorno():
    d = api('agent_sandbox_estado')
    det = [f"{x.get('id')} ({x.get('nome')}): " + (f"level {x.get('nivel')}, accuracy per level {', '.join(f'{k}={v}' for k, v in sorted(x['curva'].items()))}, {'within the useful range' if x.get('na_faixa') else 'outside the useful range'}" if x.get('curva') else 'no curve measured')
           for x in d.get('dominios') or []]
    det.append(f"stored screenings: {len(d.get('triagens') or [])} | critical suite: {'passed' if (d.get('critica') or {}).get('passou') else 'NOT passed'}")
    t = d.get('tarefa') or {}
    return f"benchmark {'frozen' if d.get('congelada') else 'NOT frozen'} in mode {_en(d.get('modo'))}; champion: {d.get('campeao')}", det, {'rodando': t.get('rodando'), 'passo': t.get('nome'), 'erro': t.get('erro')}


def _p_gaiola():
    d = api('sandbox_estado')
    s, j = d.get('sessao') or {}, d.get('janela') or {}
    return ((f"session {s.get('id')} running: {s.get('tarefa')}" if s.get('rodando') else 'no session')
            + ' | exclusive reservation ' + (f"CLOSED ({j.get('motivo')}): only the panel talks to the model" if j.get('fechada') else 'open')), [f"stored messages: {d.get('total')}"], None


ABAS = collections.OrderedDict([
    ('answer_edit', (_p_troca, 'Targeted answer edit')), ('steering', (_p_areas, 'Steering directions')), ('state_map', (_p_mapa, 'State map')),
    ('validation', (_p_aprovacao, 'Validation')), ('presets', (_p_receitas, 'Edit presets')), ('outlier_scan', (_p_triagem, 'Outlier scan')), ('expert_pruning', (_p_poda, 'Expert pruning')),
    ('persistent_edits', (_p_injecao, 'Persistent edits')), ('pulse', (_p_pulso, 'Pulse')),
    ('partial_load', (_p_carga, 'Partial load')), ('moe_scanner', (_p_escaneador, 'MoE scanner')), ('trace', (_p_agua, 'Activation trace')), ('agent_sandbox', (_p_entorno, 'Agent sandbox')),
    ('sandbox', (_p_gaiola, 'Sandbox'))])
_APELIDO = {'prova': 'validation', 'trocas': 'answer_edit', 'area': 'steering', 'receita': 'presets', 'poda neural': 'expert_pruning', 'carga parcial': 'partial_load', 'troca de respostas': 'answer_edit'}


def _liso(s):
    return str(s or '').strip().lower().translate(str.maketrans('áàãâéêíóõôúç', 'aaaaeeiooouc'))


def painel(aba='', **_):
    aba = _liso(aba)
    aba = _APELIDO.get(aba, aba)
    if aba:
        if aba not in ABAS:
            raise RuntimeError(f"unknown tab: {aba}. Tabs: {', '.join(ABAS)}")
        fn, titulo = ABAS[aba]
        res, det, job = fn()
        return '\n'.join([f'{titulo}: {res}'] + det + ([_job(job)] if _job(job) else []))
    linhas = []
    for k, (fn, titulo) in ABAS.items():
        try:
            res, _d, job = fn()
            linhas.append(f'{k} ({titulo}): {res}' + (' | ' + _job(job) if _job(job) else ''))
        except Exception as e:
            linhas.append(f'{k} ({titulo}): not read ({e})')
    linhas.append('Detail of one tab: painel(aba=<name on the left>). Read-only: nothing here switches an edit on or off.')
    return '\n'.join(linhas)


def nomes(peca='', camada=None, **_):
    d = api('tensor_names_estado')
    ls, cs = d.get('linhas') or [], d.get('linhas_camadas') or {}
    if camada not in (None, ''):
        c = cs.get(str(int(camada)))
        if not c:
            return f'layer {camada}: no stored measurement'
        return (f"{c.get('papel')} | measured effect: {_en(c.get('efeito'))} ({'confirmed' if c.get('confirmado') else 'not confirmed'}, certainty {_en(c.get('certeza'))}, given by {_en(c.get('por'))} on {c.get('quando')})\n{c.get('faz')}")
    if peca:
        p = re.sub(r'^blk\.\d+\.', '', _liso(peca))
        ach = [l for l in ls if l.get('chave', '').lower() in (p, p + '.weight')] or [l for l in ls if p in l.get('chave', '').lower() or p in _liso(l.get('papel'))]
        if not ach:
            return f'no tensor matches "{peca}". Without arguments the tool lists all of them.'
        return '\n'.join(f"{l.get('chave')} | {l.get('tipo')} | shape {l.get('dims')} | {l.get('onde')}\n  role: {l.get('papel')}\n  measured effect: {_en(l.get('efeito'))} (certainty {_en(l.get('certeza'))}, given by {_en(l.get('por'))} on {l.get('quando')})\n  {l.get('faz')}"
                         + ('' if l.get('testavel') else '\n  no test: the tensor is not readable in GPU memory') for l in ach[:8])
    r = d.get('regras') or {}
    linhas = [f"rules: {r.get('confirmadas')} effects confirmed; measurement noise {r.get('ruido')}", 'tensors (name without blk.N | role | measured effect):']
    linhas += [f"  {l.get('chave')} | {l.get('papel')} | {_en(l.get('efeito'))}" for l in ls]
    linhas.append('layers (number: role | measured effect):')
    linhas += [f"  {k}: {cs[k].get('papel')} | {_en(cs[k].get('efeito'))}" for k in sorted(cs, key=int)]
    linhas.append('The role comes from a fixed dictionary keyed by the technical name. The effect comes from a test (zero the tensor and count correct answers item by item); "Incomplete test" and "Screening only" are unfinished measurements, not results.')
    return '\n'.join(linhas)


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
# The sandbox gate only forwards its own closed list (and the tab states hold what the model in the sandbox must not see): there these two do not appear.
if 'PESOS_API' not in os.environ:
    FERRAMENTAS['painel'] = (painel, 'State of the tabs of the weights panel: what each one holds, what is switched on in the weights now and whether a job is running. Without aba: one line per tab. With aba (' + ', '.join(ABAS) + '): the detail with the stored measurements. Read-only; does not use the model and does not switch anything on or off.',
                             S(aba={'type': 'string'}))
    FERRAMENTAS['nomes'] = (nomes, 'Role and measured effect of each tensor type and of each model layer. The role comes from a fixed dictionary; the effect comes from a test run by code (zero the tensor and count correct answers). Without arguments: list of all. peca = tensor name or part of it (e.g. ffn_down_shexp); camada = layer number. Read-only; does not use the model.',
                            S(peca={'type': 'string'}, camada={'type': 'integer'}))


def responde(msg):
    metodo, ident = msg.get('method'), msg.get('id')
    if metodo == 'initialize':
        return {'protocolVersion': msg.get('params', {}).get('protocolVersion', '2024-11-05'), 'capabilities': {'tools': {}},
                'serverInfo': {'name': 'pesos', 'version': '1.1'},
                'instructions': 'Reading and measuring the running local model. No tool leaves an edit switched on. Start with caderno. Use the outputs as measurements; the model\'s self-report is not a measurement; each report states the limit of what was measured.'
                                + (' painel shows what each panel tab holds and what is switched on in the weights; nomes gives the role and the measured effect of each tensor and layer.' if 'painel' in FERRAMENTAS else '')}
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
