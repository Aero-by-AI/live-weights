#!/usr/bin/env python3
"""Command line tools of the panel.

  cli.py TOOL [arguments]

    longos           Runs the long agent_sandbox measurements in a queue: calibrate, measure, map of the 48 layers, rank,...
    delta_sinal      Read-only: measures whether W_edited - W_original has a rank-1 direction on the residual axis...
    sonda_ativ       Read-only: which GPU blocks (other than the weights) change when the model answers? Are there...
"""
import sys


# ===== longos (was longos.py) =====
def longos():
    # Runs the long agent_sandbox measurements in a queue: calibrate, measure, map of the 48 layers, rank, blind search and atlas.
    # Usage (on the model's machine): K=$(sudo cat /etc/pesos-vivo/pesos-dono.chave) venv/bin/python -u cli.py longos [etapas...]
    import json, os, sys, time, urllib.request, urllib.error

    API = 'http://127.0.0.1:8198/api/'
    CHAVE = os.environ['K']
    AQUI = os.path.dirname(os.path.abspath(__file__))
    SAIDA = os.path.expanduser('~/longos/longos.jsonl')
    PORQUE = {'hipotese': 'long measurement requested by the owner on 21/12: map of how much each layer and each matrix is missed in a single pass',
              'previsao': 'the early layers drop accuracy; some of the middle and late ones change nothing',
              'desisto_se': 'the weights do not return to the original after a measurement'}


    def api(rota, corpo, espera=3600):
        req = urllib.request.Request(API + rota, json.dumps(corpo).encode(), {'Content-Type': 'application/json', 'X-Pesos-Dono': CHAVE})
        try:
            return json.load(urllib.request.urlopen(req, timeout=espera))
        except urllib.error.HTTPError as e:
            try:
                return {'erro': json.load(e).get('erro') or str(e)}
            except ValueError:
                return {'erro': str(e)}
        except Exception as e:
            return {'erro': f'{type(e).__name__}: {e}'}


    def anota(etapa, pedido, r, t0):
        linha = {'quando': time.strftime('%d/%m %H:%M:%S'), 'etapa': etapa, 'pedido': pedido, 'segundos': round(time.time() - t0), 'resposta': r}
        with open(SAIDA, 'a', encoding='utf-8') as f:
            f.write(json.dumps(linha, ensure_ascii=False) + '\n')
        print(time.strftime('%H:%M:%S'), etapa, json.dumps(pedido, ensure_ascii=False)[:90], '->', json.dumps(r, ensure_ascii=False)[:260], flush=True)
        if 'NAO, avise' in json.dumps(r, ensure_ascii=False):
            print('WEIGHTS NOT RESTORED: stopped.', flush=True)
            sys.exit(2)


    def tarefa(nome, **q):
        t0 = time.time()
        r = api('agent_sandbox_iniciar', dict(q, tarefa=nome))
        if 'erro' not in r:
            while True:
                time.sleep(15)
                e = api('agent_sandbox_estado', {})
                j = e.get('tarefa') or {}
                if 'erro' in e or not j.get('rodando'):
                    r = {'erro': j.get('erro')} if j.get('erro') else {'resultado': j.get('resultado'), 'estado_erro': e.get('erro')}
                    break
        anota(nome, q, r, t0)
        return r


    def calibrar():
        tarefa('calibrar', n=24)


    def medir():
        tarefa('medir', n=128)


    def mapa():
        for i in range(0, 48, 6):
            q = dict(PORQUE, camadas=list(range(i, i + 6)), parte='tudo', n=8)
            t0 = time.time()
            anota('pular', q, api('caminho_pular', q), t0)


    def posto():
        m = api('caminho_mapa', {})
        for L in range(48):
            fam = 'attn_output.weight' if L % 4 == 3 else 'ssm_out.weight'
            q = dict(PORQUE, camada=L, familia=fam, manter=0.25, n=8)
            t0 = time.time()
            anota('posto', q, api('caminho_posto', q), t0)


    def spsa():
        tarefa('spsa', familia='ssm_out', passos=10, por_dominio=8)


    def atlas():
        t0 = time.time()
        r = api('conhecer_atlas', {'modo': 'construir'})
        while 'erro' not in r:
            time.sleep(20)
            r = api('conhecer_atlas', {'modo': 'estado'})
            if 'being built' not in r.get('texto', ''):
                break
        anota('atlas', {}, r, t0)


    def confirma():
        for rota, q in (('caminho_pular', dict(camadas=[4, 8, 9, 12, 18, 27, 29, 32], juntas=True, parte='tudo', n=32)),
                        ('caminho_posto', dict(camada=8, familia='ssm_out.weight', manter=0.25, n=32)),
                        ('caminho_posto', dict(camada=16, familia='ssm_out.weight', manter=0.25, n=32))):
            q = dict(PORQUE, **q, hipotese='confirm with 256 tasks what tied or gained 2 with 64', previsao='the 8 layers together lose; the gain of 2 disappears')
            t0 = time.time()
            anota(rota, q, api(rota, q), t0)



    ETAPAS = {'calibrar': calibrar, 'medir': medir, 'mapa': mapa, 'posto': posto, 'spsa': spsa, 'atlas': atlas, 'confirma': confirma}
    for nome in (sys.argv[1:] or list(ETAPAS)[:6]):
        print(time.strftime('%H:%M:%S'), '=====', nome, flush=True)
        ETAPAS[nome]()
    print(time.strftime('%H:%M:%S'), 'FIM', flush=True)


# ===== delta_sinal (was delta_sinal.py) =====
def delta_sinal():
    # Read-only: measures whether W_edited - W_original has a rank-1 direction on the residual axis (2560), against controls.
    import sys, glob, json, time
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
    def abrir(pasta):
        ts = {}
        for c in sorted(glob.glob(pasta + '/*.gguf')):
            if 'mmproj' in c or 'mtp' in c.lower(): continue
            for t in GGUFReader(c).tensors: ts[t.name] = t
        return ts
    O = abrir(sys.argv[1]); H = abrir(sys.argv[2])
    print('tensors original', len(O), 'edited', len(H), 'names in common', len(set(O) & set(H)))
    def mat(t):
        x = dequantize(t.data, t.tensor_type).astype(np.float32)
        d = [int(v) for v in t.shape]            # ggml order: [ne0, ne1]
        return x.reshape(d[1], d[0])             # rows = ne1
    def analisa(nome, eixo):
        # eixo: 0 = residual on the rows (output writes to the residual), 1 = residual on the columns (matrix reads the residual)
        a, b = O[nome], H[nome]
        Wo, Wh = mat(a), mat(b)
        if eixo == 1: Wo, Wh = Wo.T, Wh.T
        D = Wh - Wo                                # (2560, n)
        G = D @ D.T
        w, V = np.linalg.eigh(G.astype(np.float64))
        s2 = w[::-1]; u = V[:, -1]
        n = D.shape[1]; rng = np.random.default_rng(0); p = rng.permutation(n); A, B = D[:, p[:n//2]], D[:, p[n//2:]]
        wa, Va = np.linalg.eigh((A @ A.T).astype(np.float64)); ua = Va[:, -1]
        frac_b = float(((ua @ B) ** 2).sum() / (B ** 2).sum())
        return dict(nome=nome, tipo_o=a.tensor_type.name, tipo_h=b.tensor_type.name,
                    rel=float(np.linalg.norm(D) / np.linalg.norm(Wo)), s1_s2=float(np.sqrt(s2[0] / s2[1])),
                    energia1=float(s2[0] / s2.sum()), metade=frac_b, acaso=1.0 / D.shape[0]), u
    res, dirs = [], {}
    alvos = [(f'blk.{i}.attn_output.weight', 0, 'alvo') for i in range(3, 48, 4)]
    ctrl = [(f'blk.{i}.attn_q.weight', 1, 'controle') for i in (3, 23, 43)] + [(f'blk.{i}.hc_attn_up.weight', 0, 'controle?') for i in (3, 23, 43)] + [(f'blk.{i}.ffn_down_shexp.weight', 0, 'alvo?') for i in (3, 23, 43)]
    for nome, eixo, papel in alvos + ctrl:
        if nome not in O or nome not in H: print('missing', nome); continue
        if list(O[nome].shape) != list(H[nome].shape): print('different shape', nome, O[nome].shape, H[nome].shape); continue
        t0 = time.time()
        try: r, u = analisa(nome, eixo)
        except Exception as e: print('error', nome, repr(e)[:150]); continue
        r['papel'] = papel; res.append(r)
        if u.shape[0] == 2560: dirs[nome] = u
        print(f"{papel:9} {nome:28} {r['tipo_o']:5}->{r['tipo_h']:7} |D|/|W| {r['rel']:.4f}  s1/s2 {r['s1_s2']:6.2f}  energy1 {r['energia1']*100:6.2f}%  half {r['metade']*100:6.2f}% (chance {r['acaso']*100:.2f}%)  {time.time()-t0:.0f}s", flush=True)
    ks = [k for k in dirs if 'attn_output' in k]
    if len(ks) > 1:
        M = np.abs(np.array([[dirs[a] @ dirs[b] for b in ks] for a in ks]))
        fora = M[~np.eye(len(ks), dtype=bool)]
        print('direction agreement across layers |ri.rj|: mean %.3f  min %.3f  max %.3f  (chance ~%.3f)' % (fora.mean(), fora.min(), fora.max(), 0.8 / np.sqrt(2560)))
    json.dump(res, open('delta_sinal.json', 'w'), indent=1)
    np.savez('delta_dirs.npz', **{k.replace('.', '_'): v for k, v in dirs.items()})


# ===== sonda_ativ (was sonda_ativ.py) =====
def sonda_ativ():
    # Read-only: which GPU blocks (other than the weights) change when the model answers? Are there readable activations?
    import json, hashlib, collections, urllib.request, numpy as np
    import live_weights as pv
    s = pv.Sessao(None)
    pesos = set(s.ende.values())
    def mapas(): return [(a, b) for a, b in pv.mapas_gpu(s.pid) if a not in pesos]
    def foto():
        f = {}
        for a, b in mapas():
            try: f[a] = (b - a, hashlib.blake2b(s.mem.ler(a, b - a), digest_size=8).digest())
            except OSError: pass
        return f
    def perg(t, n=1):
        c = json.dumps({"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": t}], "temperature": 0, "max_tokens": n, "reasoning_effort": "none", "cache_prompt": False}).encode()
        return json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8091/v1/chat/completions', c, {'Content-Type': 'application/json'}), timeout=120))['choices'][0]['message'].get('content')
    m = mapas(); tam = collections.Counter((b - a) >> 10 for a, b in m)
    print('blocks outside the weights:', len(m), 'GB %.2f' % (sum(b - a for a, b in m) / 2**30))
    print('sizes (KB: count):', sorted(tam.items())[:40], '...' if len(tam) > 40 else '')
    f0 = foto(); perg('What is the capital of France?'); f1 = foto(); perg('Write a poem about the sea.'); f2 = foto(); f3 = foto()
    mud01 = [a for a in f1 if a in f0 and f0[a] != f1[a]]; mud12 = [a for a in f2 if a in f1 and f1[a] != f2[a]]; parado = [a for a in f3 if a in f2 and f2[a] != f3[a]]
    print('changed with question 1:', len(mud01), '| with question 2:', len(mud12), '| with no question (noise):', len(parado), '| new/vanished blocks:', len(set(f2) ^ set(f0)))
    tm = collections.Counter(f2[a][0] >> 10 for a in mud12)
    print('sizes of the ones that change (KB: count):', sorted(tm.items()))
    # look inside the ones that change: do they look like float32 (hidden state 2560) or small int32 (expert indices < 512)?
    vistos = 0
    for a in sorted(mud12, key=lambda a: f2[a][0]):
        n = f2[a][0]; d = s.mem.ler(a, min(n, 1 << 20))
        i32 = np.frombuffer(d, '<i4'); f32 = np.frombuffer(d, '<f4')
        nz = np.flatnonzero(i32)
        if not len(nz): continue
        fim = int(nz[-1]) + 1; i = i32[:fim]; f = f32[:fim]
        idx_ok = float(((i >= 0) & (i < 512)).mean()); fin = np.isfinite(f); f_ok = float((fin & (np.abs(np.where(fin, f, 0)) < 1e4) & (np.abs(np.where(fin, f, 0)) > 1e-6)).mean())
        if vistos < 28:
            print(f'{a:#x} {n>>10:>8} KB used~{fim*4>>10:>6} KB  int<512: {idx_ok:.2f}  plausible float: {f_ok:.2f}  start i32 {i[:6].tolist()}  f32 {np.round(f[:4],3).tolist()}'); vistos += 1


def weight_shapes_calcular():
    """Calcula a forma de todos os tensores de um perfil da aba Formas dos pesos, fora do painel e com prioridade baixa, para o mapa
do modelo. Uso (como root, a pasta formas/ e do painel):  cli.py weight_shapes_calcular [perfil]      (sem perfil: o modelo carregado)
Pula o que ja esta guardado, entao pode ser interrompido e chamado de novo."""
    import json
    import os
    import sys

    NUCLEOS = str(max(2, (os.cpu_count() or 4) // 3))        # deixa a maior parte do processador para o resto da maquina
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(v, NUCLEOS)
    try:
        os.nice(19)
    except OSError:
        pass
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import threading

    import live_weights as pv
    import model_tabs


    class _SemPainel:
        TRAVA = threading.Lock()
        SEM_TRAVA = set()

        @staticmethod
        def sessao():
            raise SystemExit('fora do painel')


    def main():
        perfil = sys.argv[1] if len(sys.argv) > 1 else ''
        model_tabs.weight_shapes_ligar(_SemPainel)
        marca = model_tabs._marca(perfil)
        os.makedirs(model_tabs.weight_shapes_PASTA, exist_ok=True)
        json.dump({'pid': os.getpid()}, open(marca, 'w'))
        try:
            ts = model_tabs._tensores(perfil)
            nomes = [n for n, t in ts.items() if model_tabs._serve(t)]
            for i, n in enumerate(nomes):
                _, z, guardado = model_tabs._pega(n, perfil)
                if not guardado:
                    print(f'{i + 1}/{len(nomes)} {n} {float(z["seg"]):.1f}s', flush=True)
            os.remove(marca)
            print('pronto:', len(nomes), 'tensores', flush=True)
        except BaseException as e:
            json.dump({'pid': 0, 'erro': getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'}, open(marca, 'w'))
            raise


    if __name__ == '__main__':
        main()


if __name__ == '__main__':
    COMANDOS = {'weight_shapes_calcular': weight_shapes_calcular, 'longos': longos, 'delta_sinal': delta_sinal, 'sonda_ativ': sonda_ativ}
    if len(sys.argv) < 2 or sys.argv[1] not in COMANDOS:
        sys.exit('usage: cli.py ' + '|'.join(COMANDOS) + ' ...')
    sys.argv[:2] = [sys.argv[0] + ' ' + sys.argv[1]]
    COMANDOS[sys.argv[0].rsplit(' ', 1)[1]]()
