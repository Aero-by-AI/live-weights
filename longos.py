# Runs the long entorno measurements in a queue: calibrate, measure, map of the 48 layers, rank, blind search and atlas.
# Usage (on the model's machine): K=$(sudo cat /etc/pesos-vivo/pesos-dono.chave) venv/bin/python -u longos.py [etapas...]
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
    r = api('entorno_iniciar', dict(q, tarefa=nome))
    if 'erro' not in r:
        while True:
            time.sleep(15)
            e = api('entorno_estado', {})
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
