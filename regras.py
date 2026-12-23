"""Naming by paired interventions. The measurement records use the item ID as the key.
The test items, the verdicts and the part names are kept in Portuguese on purpose: they are saved in regras.json and compared."""
import json
import math
import os
import re
import time
import shutil
import tempfile
from pathlib import Path
from contextlib import nullcontext

from correcao import ALFA, corrigir, holm, intervalo, mcnemar

VERSAO = 2
ITENS_C = 60
MIN_CANDIDATO = 4
MINUTOS = 110
EQUIVALENCIA = 10
LIMIAR = 5
USAR_IA = True
ITENS_A, ITENS_B, SENTINELAS = 7, 15, 8
ITENS_CALIBRACAO = 8
FAIXA_CALIBRACAO = (.35, .75)
INTERVALO_CONTROLE = 10
FRACAO_COLAPSO = .20
SEM, INCOMPLETO, TRIAGEM, INC, PEQUENA, MENOS, MAIS, COLAPSO = (
    'Sem teste neste modelo', 'Teste incompleto', 'Só triagem', 'Inconclusivo',
    'Variação pequena', 'Menos acertos', 'Mais acertos', 'Colapso')
DESCONHECIDO = 'Peça sem papel conhecido'

PAPEIS = dict(linha.split('|') for linha in """output|Saída de palavras
output_hc_down|Descida dos canais de saída
output_hc_norm|Ajuste dos canais de saída
output_hc_up|Subida dos canais de saída
per_layer_token_embd|Representação de palavras por camada
token_embd|Representação das palavras
attn_gate|Porta da atenção
attn_qkv|Consulta, chave e valor juntos
ffn_down_exps|Descida dos especialistas por rota
ffn_down_shexp|Descida do especialista comum
ffn_gate_exps|Porta dos especialistas por rota
ffn_gate_inp|Seleção dos especialistas por rota
ffn_gate_inp_shexp|Seleção do especialista comum
ffn_gate_shexp|Porta do especialista comum
ffn_up_exps|Subida dos especialistas por rota
ffn_up_shexp|Subida do especialista comum
hc_attn_down|Descida dos canais da atenção
hc_attn_inject|Entrada nos canais da atenção
hc_attn_norm|Ajuste dos canais da atenção
hc_attn_up|Subida dos canais da atenção
hc_ffn_down|Descida dos canais de transformação
hc_ffn_inject|Entrada nos canais de transformação
hc_ffn_norm|Ajuste dos canais de transformação
hc_ffn_up|Subida dos canais de transformação
ssm_a|Parâmetro A do estado
ssm_alpha|Parâmetro alfa do estado
ssm_beta|Parâmetro beta do estado
ssm_conv1d|Filtro local do estado
ssm_dt.bias|Ajuste do passo do estado
ssm_norm|Ajuste de escala do estado
ssm_out|Saída do estado
ple_conv1d|Filtro local da entrada por camada
ple_key|Chave da entrada por camada
ple_norm_conv|Ajuste do filtro por camada
ple_norm_key|Ajuste da chave por camada
ple_norm_query|Ajuste da consulta por camada
ple_value|Valor da entrada por camada
attn_k|Chave da atenção
attn_k_norm|Ajuste da chave da atenção
attn_output|Saída da atenção
attn_q|Consulta da atenção
attn_q_norm|Ajuste da consulta da atenção
attn_v|Valor da atenção
indexer.k_norm|Ajuste da chave do índice
indexer.k_proj|Chave do índice
indexer.q_norm|Ajuste da consulta do índice
indexer.q_proj|Consulta do índice
ffn_down|Descida da transformação
ffn_gate|Porta da transformação
ffn_up|Subida da transformação""".splitlines())


def chave(nome):
    return re.sub(r'^blk\.\d+\.', '', nome)


def papel(nome):
    return PAPEIS.get(chave(nome).removesuffix('.weight'), DESCONHECIDO)


def salvar(caminho, dados):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(dados, f, ensure_ascii=False)
    os.replace(tmp, caminho)


def preservar(caminho):
    caminho = Path(caminho)
    destino = Path(str(caminho) + '.antes-regras')
    if destino.exists() or not caminho.exists():
        return
    with tempfile.NamedTemporaryFile(dir=caminho.parent, delete=False) as tmp:
        temporario = Path(tmp.name)
    try:
        shutil.copyfile(caminho, temporario)
        try:
            os.link(temporario, destino)
        except FileExistsError:
            pass
    finally:
        temporario.unlink()


def gerar_perfil(perfil):
    import formas
    if perfil not in formas._perfis() or Path(perfil).name != perfil:
        raise ValueError('Unknown profile')
    tipos = sorted({chave(n) for n in formas._tensores(perfil)})
    caminho = Path(formas.PASTA) / f'nomes_{perfil}.json'
    preservar(caminho)
    salvar(caminho,
           {'nomes': {k: [papel(k), SEM] for k in tipos}})


def pares(base, novo, ids):
    p = g = m = 0
    for i in ids:
        a, b = base[i]['acerto'], novo[i]['acerto']
        p += a > b
        g += b > a
        m += a == b == 1
    n = len(ids)
    return dict(n=n, perdas=p, ganhos=g, mantidos=m, erros=n-p-g-m,
                original=m+p, atual=m+g, D=100*(g-p)/n, p=mcnemar(p, g))


def plano(sessao, escritas, zero_ok):
    grupos, camadas = {}, {}
    for nome, t in sessao.tensores.items():
        k = chave(nome)
        alvos = grupos.setdefault(k, [])
        if nome in sessao.ende and t['tipo'] in zero_ok:
            alvos.append(nome)
        if k != nome:
            camadas.setdefault(int(nome.split('.')[1]), []).append(nome)
    plano = {}
    for k, nomes in grupos.items():
        nomes.sort(key=lambda n: int(n.split('.')[1]) if chave(n) != n else -1)
        if len(nomes) > 4:
            nomes = [nomes[int((i+.5)*len(nomes)/4)] for i in range(4)]
        plano[k] = dict(papel=papel(k), alvos=nomes)
    for camada, nomes in camadas.items():
        alvos = sorted(n for n in nomes if chave(n) in escritas)
        if any(n not in grupos[chave(n)] for n in alvos):
            alvos = []
        tipo = 'estado' if any(chave(n) == 'ssm_out.weight' for n in nomes) else 'atenção'
        plano[str(camada)] = dict(papel=f'Camada {camada} · {tipo}', alvos=alvos)
    return plano


class RestauracaoFalhou(RuntimeError):
    pass


class TempoEsgotado(Exception):
    pass


def intervir(modelo, alvos, medir, controle=False):
    tocados = []
    try:
        with getattr(modelo, 'trava', nullcontext()):
            for alvo in alvos:
                modelo.conferir(alvo, False)
                tocados.append(alvo)
                modelo.zerar(alvo)
            for alvo in alvos:
                modelo.conferir(alvo, True)
        if not controle:
            medir()
    finally:
        erros = []
        with getattr(modelo, 'trava', nullcontext()):
            for alvo in reversed(tocados):
                try:
                    modelo.restaurar(alvo)
                    modelo.conferir(alvo, False)
                except (Exception, SystemExit) as e:
                    erros.append(f'{alvo}: {e}')
                    if hasattr(modelo, 'marcar_pendente'):
                        try:
                            modelo.marcar_pendente(alvo)
                        except (Exception, SystemExit) as marca:
                            erros.append(str(marca))
        if erros:
            raise RestauracaoFalhou(', '.join(erros))
    if controle:
        medir()


class ModeloPainel:
    def __init__(self, srv):
        import nomes
        self.trava = srv.TRAVA
        self.s = srv.sessao()
        if self.s.est['editados']:
            raise ValueError('Restore the edited weights before measuring.')
        arquivos = sorted({t['arq'] for t in self.s.tensores.values()})
        self.identidade = [[a, os.stat(a).st_size, os.stat(a).st_mtime_ns] for a in arquivos]
        self.plano = plano(self.s, nomes.ESCRITAS, nomes.ZERO_OK)

    def responder(self, item):
        import medida
        import entorno
        return medida.pedir(item['p'] + entorno.SUFIXOS['direto'], entorno.MAXTOK['direto'])[0]

    def escolher(self, efeito):
        import medida
        return medida.pedir(f'Efeito confirmado: {efeito}. Escolha somente um ID: contagem ou saldo.', 8)[0].strip()

    def conferir(self, alvo, zero):
        t, end = self.s.tensor(alvo)
        with open(t['arq'], 'rb') as f:
            f.seek(t['pos'])
            for p in range(0, t['bytes'], 8 << 20):
                n = min(8 << 20, t['bytes'] - p)
                esperado = bytes(n) if zero else f.read(n)
                if len(esperado) != n or self.s.mem.ler(end+p, n) != esperado:
                    raise ValueError(f'Read-back failed: {alvo}, byte {p}')

    def zerar(self, alvo):
        self.s.marcar(alvo, 'teste de nomes por regras')
        t, end = self.s.tensor(alvo)
        for p in range(0, t['bytes'], 8 << 20):
            self.s.mem.gravar(end+p, bytes(min(8 << 20, t['bytes']-p)))

    def marcar_pendente(self, alvo):
        self.s.marcar(alvo, 'restauração pendente nas regras')

    def restaurar(self, alvo):
        import pesos_vivo
        pesos_vivo.restaurar(self.s, alvo)


def protocolo(modelo, arquivo, minutos=None, passo=lambda texto, pct: None):
    import entorno as en
    inicio = time.monotonic()
    limite = inicio + 60*(MINUTOS if minutos is None else minutos)
    arquivo = Path(arquivo)
    if arquivo.exists():
        d = json.loads(arquivo.read_text(encoding='utf8'))
        if (d['identidade'], d['versao'], d['plano']) != (modelo.identidade, VERSAO, modelo.plano):
            raise ValueError('The GGUF, the targets or the protocol changed. Archive regras.json before measuring.')
    else:
        d = dict(identidade=modelo.identidade, versao=VERSAO, plano=modelo.plano,
                 itens={}, lotes={}, medidas={}, calibracao={}, niveis={}, controles={}, condicoes={},
                 intervencoes=0, frases={})
    def grava():
        salvar(arquivo, d)

    def lote(espaco, assunto, nv, quantidade):
        prefixo = f'{espaco}/{assunto}/{nv}'
        if prefixo not in d['lotes']:
            usados = {it['p'] for it in d['itens'].values()}
            ids = []
            for semente in range(100):
                for j, item in enumerate(en.itens(assunto, nv, espaco, semente, quantidade)):
                    if item['p'] in usados:
                        continue
                    i = f'{prefixo}/{semente}/{j}'
                    usados.add(item['p'])
                    ids.append(i)
                    d['itens'][i] = dict(item, assunto=assunto)
                    if len(ids) == quantidade:
                        break
                if len(ids) == quantidade:
                    break
            if len(ids) != quantidade:
                raise ValueError('The generator ran out of distinct questions')
            d['lotes'][prefixo] = ids
        return d['lotes'][prefixo]

    def medir(reg, ids):
        for i in ids:
            if i in reg and 'acerto' in reg[i]:
                continue
            if time.monotonic() >= limite:
                raise TempoEsgotado()
            it = d['itens'][i]
            try:
                reg[i] = corrigir(modelo.responder(it), it['g'], it['t'])
            except (Exception, SystemExit) as e:
                reg[i] = dict(erro=str(e))
                raise

    def rodada(reg, ids, alvos=(), controle=False):
        if reg.get('ok'):
            return
        if reg.get('erro') and alvos and not reg['erro'].startswith('TempoEsgotado:'):
            reg.setdefault('tentativas', []).append({'erro': reg.pop('erro'),
                                                     'respostas': reg.pop('respostas', {})})
        respostas = reg.setdefault('respostas', {})
        reg['ok'] = False
        try:
            intervir(modelo, alvos, lambda: medir(respostas, ids), controle)
            reg.update(ok=True, erro=None)
        except (Exception, SystemExit) as e:
            reg['erro'] = type(e).__name__ + ': ' + str(e)
            raise
        finally:
            grava()

    invalidas = 0

    def tentativa(reg, ids, alvos):
        nonlocal invalidas
        try:
            rodada(reg, ids, alvos)
        except (RestauracaoFalhou, TempoEsgotado):
            raise
        except (Exception, SystemExit) as e:
            invalidas += 1
            if invalidas >= 3:
                raise RuntimeError(f'Three invalid conditions in a row. Last error: {e}') from e
        else:
            invalidas = 0

    try:
        for a in en.GERADORES:
            if a in d['niveis']:
                continue
            taxas = {}
            for nv in en.NIVEIS:
                passo(f'Calibrating {en.ROTULO[a]}, level {nv}', 0)
                ids = lote('cal', a, nv, ITENS_CALIBRACAO)
                reg = d['calibracao'].setdefault(f'{a}/{nv}', {})
                rodada(reg, ids)
                taxas[nv] = sum(x['acerto'] for x in reg['respostas'].values()) / len(ids)
                if FAIXA_CALIBRACAO[0] <= taxas[nv] <= FAIXA_CALIBRACAO[1]:
                    break
            melhor = min(taxas, key=lambda k: abs(taxas[k]-.55))
            d['niveis'][a] = dict(nivel=melhor, taxa=taxas[melhor], apto=FAIXA_CALIBRACAO[0] <= taxas[melhor] <= FAIXA_CALIBRACAO[1])
            grava()
        for fase, n in [('A', ITENS_A), ('B', ITENS_B)]:
            ids = [i for a in en.GERADORES for i in lote(fase, a, d['niveis'][a]['nivel'], n)]
            todos = ids + (lote('A', 'humano', 0, SENTINELAS) if fase == 'A' else [])
            for vez in (1, 2):
                passo(f'Original {vez}, batch {fase}', 2)
                reg = d['medidas'].setdefault(f'{fase}{vez}', {})
                t = time.monotonic()
                if not reg.get('ok'):
                    rodada(reg, todos)
                    reg['segundos'] = time.monotonic()-t
                    grava()
            base = d['medidas'][fase+'1']['respostas']
            fila = [k for k, v in modelo.plano.items() if v['alvos']]
            if fase == 'B':
                fila = [k for k in fila if d['condicoes'].get(k, {}).get('A', {}).get('ok')]
                fila.sort(key=lambda k: -abs(d['condicoes'][k]['A']['total']['D']))
            for ctrl in d['controles'].values():
                if ctrl['fase'] == fase and 'total' not in ctrl:
                    rodada(ctrl, todos, ctrl['alvos'], True)
                    ctrl['total'] = pares(base, ctrl['respostas'], ids)
                    grava()
            for j, k in enumerate(fila):
                alvos = modelo.plano[k]['alvos']
                c = d['condicoes'].setdefault(k, {})
                r = c.setdefault(fase, {})
                if r.get('ok') and 'total' in r:
                    continue
                if time.monotonic()+d['medidas'][fase+'1'].get('segundos', 0) >= limite:
                    raise TempoEsgotado()
                passo(f'Batch {fase}, {k}', (5 if fase == 'A' else 52)+45*j/len(fila))
                tentativa(r, todos, alvos)
                if r.get('ok'):
                    r['total'] = pares(base, r['respostas'], ids)
                    r['assuntos'] = {a: pares(base, r['respostas'], [i for i in todos if d['itens'][i]['assunto']==a])
                                 for a in dict.fromkeys(d['itens'][i]['assunto'] for i in todos)}
                d['intervencoes'] += 1
                if d['intervencoes'] % INTERVALO_CONTROLE == 0:
                    ctrl = d['controles'].setdefault(str(d['intervencoes']), dict(fase=fase, alvos=alvos))
                    grava()
                    rodada(ctrl, todos, alvos, True)
                    ctrl['total'] = pares(base, ctrl['respostas'], ids)
                grava()
        def controle_c(ctrl):
            assunto = ctrl['assunto']
            ids = d['lotes'][f"C/{assunto}/{d['niveis'][assunto]['nivel']}"]
            rodada(ctrl, ids, ctrl['alvos'], True)
            base = d['medidas']['C/'+assunto]['respostas']
            ctrl['total'] = pares(base, ctrl['respostas'], ids)
            grava()

        for ctrl in d['controles'].values():
            if ctrl['fase'] == 'C' and 'total' not in ctrl:
                controle_c(ctrl)
        preliminar, _ = resultados(d)
        fila = [(k, r['candidato']) for k, r in preliminar.items() if r['candidato']]
        for k, candidato in sorted(fila, key=lambda par: -abs(par[1]['D'])):
            assunto = candidato['assunto']
            ids = lote('C', assunto, d['niveis'][assunto]['nivel'], ITENS_C)
            base = d['medidas'].setdefault('C/'+assunto, {})
            reg = d['condicoes'][k].setdefault('C', {'assunto': assunto})
            if 'total' in reg:
                continue
            passo(f'Original C, {assunto}', 97)
            rodada(base, ids)
            passo(f'Batch C, {k}, {assunto}', 98)
            tentativa(reg, ids, modelo.plano[k]['alvos'])
            if reg.get('ok'):
                reg['total'] = pares(base['respostas'], reg['respostas'], ids)
            d['intervencoes'] += 1
            if d['intervencoes'] % INTERVALO_CONTROLE == 0:
                ctrl = dict(fase='C', assunto=assunto, alvos=modelo.plano[k]['alvos'])
                d['controles'][str(d['intervencoes'])] = ctrl
                grava()
                controle_c(ctrl)
            grava()
    except TempoEsgotado:
        pass
    finally:
        d['resultados'], d['resumo'] = resultados(d)
        grava()
    for k, r in d['resultados'].items():
        if USAR_IA and r['confirmado'] and k not in d['frases'] and time.monotonic() < limite:
            try:
                frase = modelo.escolher(r['efeito'])
            except (Exception, SystemExit):
                frase = ''
            d['frases'][k] = frase if frase in ('contagem', 'saldo') else 'contagem'
            grava()
    d['resultados'], d['resumo'] = resultados(d)
    grava()
    return d



def resultados(d):
    import entorno as en
    cs = d['condicoes']
    ruido = max([abs(c['total']['D']) for c in d['controles'].values() if 'total' in c] or [0])
    bases = {}
    for fase in 'AB':
        orig, rep = [d['medidas'].get(fase+v, {}) for v in '12']
        if orig.get('ok') and rep.get('ok'):
            ids = [i for i in orig['respostas'] if d['itens'][i]['assunto'] != 'humano']
            ruido = max(ruido, abs(pares(orig['respostas'], rep['respostas'], ids)['D']))
            bases[fase] = {}
            for a in en.GERADORES:
                sub = [i for i in ids if d['itens'][i]['assunto']==a]
                bases[fase][a] = [sum(orig['respostas'][i]['acerto'] for i in sub), len(sub)]
    completas = {k: c for k,c in cs.items() if 'total' in c.get('B', {})}
    globais = holm({k: c['B']['total']['p'] for k,c in completas.items()})
    subtestes = holm({k: c['C']['total']['p'] for k,c in completas.items()
                      if 'total' in c.get('C', {})})
    saida = {}
    for k, info in d['plano'].items():
        c = cs.get(k, {})
        a, b = [c.get(f, {}).get('total') for f in 'AB']
        candidato = None
        confirmado = False
        efeito = SEM if not info['alvos'] else INCOMPLETO
        if a:
            erro = c.get('B', {}).get('erro') or ''
            efeito = INCOMPLETO if erro and not erro.startswith('TempoEsgotado:') else TRIAGEM
        if b and any('total' not in ctrl for ctrl in d['controles'].values()):
            efeito = INCOMPLETO
        elif b:
            delta = b['D']
            confirmado = k in globais and a['D']*delta > 0 and abs(delta) > max(LIMIAR, ruido)
            if confirmado:
                efeito = MAIS if delta > 0 else MENOS
                if delta < 0 and b['atual'] <= FRACAO_COLAPSO*b['original']:
                    efeito = COLAPSO
                else:
                    for assunto, vb in c['B']['assuntos'].items():
                        if not d['niveis'][assunto]['apto']:
                            continue
                        va = c['A']['assuntos'][assunto]
                        saldo = sum(v['ganhos']-v['perdas'] for v in (va, vb))
                        dif = 100*saldo/(va['n']+vb['n'])
                        if saldo*delta > 0 and abs(saldo) >= MIN_CANDIDATO:
                            if candidato is None or abs(dif) > abs(candidato['D']):
                                candidato = dict(assunto=assunto, D=dif)
                    rc = c.get('C', {})
                    if candidato and k in subtestes and rc['assunto'] == candidato['assunto']:
                        dc = rc['total']['D']
                        if dc*delta > 0 and abs(dc) > max(LIMIAR, ruido):
                            efeito += ' em ' + en.ROTULO[rc['assunto']].lower()
            else:
                lo, hi = intervalo(b['perdas'], b['ganhos'], b['n'])
                efeito = PEQUENA if -EQUIVALENCIA < lo <= hi < EQUIVALENCIA and ruido < EQUIVALENCIA else INC
        frases = []
        for fase, v in [('A', a), ('B', b)]:
            if v:
                frases.append(f"Batch {fase}: {v['original']} → {v['atual']} correct out of {v['n']}; "
                              f"lost {v['perdas']}, won {v['ganhos']}.")
        if frases:
            cam = sorted({int(n.split('.')[1]) for n in info['alvos'] if n.startswith('blk.')})
            onde = 'in layers '+', '.join(map(str,cam)) if cam else 'in the global part'
            frases.insert(0, 'Zeroing verified '+onde+'.')
        if confirmado and d['frases'].get(k)=='saldo':
            frases.append(f"Confirmed net change: {b['ganhos']-b['perdas']:+d} correct answers.")
        teste = {f: {v: c[f][v] for v in ('total','assuntos','assunto','erro') if v in c[f]}
                 for f in c}
        saida[k] = dict(papel=info['papel'], efeito=efeito, nome=efeito if k.isdigit() else info['papel'],
                        faz=' '.join(frases) or efeito, certeza='alta' if confirmado else 'baixa',
                        por='regra', candidato=candidato, confirmado=confirmado, teste=teste)
    return saida, dict(ruido=ruido if bases else None, base=bases, calibracao=d['niveis'],
                       confirmadas=sum(r['confirmado'] for r in saida.values()))

