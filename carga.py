"""Partial load (23/12): the owner decides how much of the model stays in VRAM, measures the result and pulls the weights in piece by piece.

1. Layers between VRAM and RAM: an engine started with GUFO_RESIDENCY_DIR reads `layers` and writes `status` in that folder.
2. Expert use: the same engine records the routing (`trace`); expert_usage.py analyzes the recording.
3. Skeleton: a sparse copy of the GGUF with the large tensors empty, holding only a 32-byte mark at the start. The engine loads the
   skeleton in seconds and the real weights go from the real GGUF straight into its memory. The mark starts with zeros (the scale
   of the first block), so an empty tensor counts as zero in the whole computation.

Nothing about any particular machine lives here: that comes from the panel session or from carga/motor.json."""
import contextlib
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import pesos_vivo as pv
import posse
import trabalho
import troca

SRV = None
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'carga')
PROC, DRM = '/proc', '/sys/class/drm'          # the tests swap these for fake folders
QUEM = 'Carga parcial'
NOTA = 'carga parcial: '                       # start of the note in 'editados' (posse.py recognizes it)
PED = 64 << 20
VERSAO = 1
QUANT = {'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0', 'Q4_K', 'Q5_K', 'Q6_K', 'Q3_K', 'Q2_K', 'IQ4_NL', 'IQ4_XS'}
TEXTO = 'Explique em detalhes, em português, como funciona uma máquina a vapor, da caldeira até as rodas da locomotiva.'
JOB_CRIAR = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
JOB_ANALISE = dict(JOB_CRIAR)
ULTIMA = {}                                    # the last layer change: from, to, seconds, VRAM before and after
RESULTADO = {}                                 # the last message of a job of this tab that finished
_T = threading.Lock()                          # carga/medidas.json
_GUARDA = threading.Lock()                     # one recording is saved at a time


# ---------------------------------------------------------------- base

def _arq(*partes):
    os.makedirs(os.path.join(PASTA, *partes[:-1]), exist_ok=True)
    return os.path.join(PASTA, *partes)


def _le(arq, falta=None):
    try:
        with open(arq, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return falta


def _salva(arq, dado):
    with open(arq + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dado, f, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)


def _nome(x):
    return re.sub(r'[^\w\-]+', '_', (x or '').strip())[:60].strip('_') or pv.fim('Give it a name.')


def _num(x, tipo=float):
    try:
        return tipo(x)
    except (TypeError, ValueError):
        pv.fim(f'Invalid number: {x}')


def _sim(x):
    """Works for JSON (1, true) and for the address bar ('0' means no)."""
    return str(x).lower() in ('1', 'true', 'sim')


def _espaco(onde, precisa, oque):
    v = os.statvfs(onde)
    livre = v.f_bavail * v.f_frsize
    if livre < precisa:
        pv.fim(f'Not enough disk space: {oque} {precisa / 2**20:.0f} MB and {livre / 2**20:.0f} MB are free.')


def _vivo(pid, inicio):
    try:
        with open(f'{PROC}/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19] == inicio
    except (OSError, IndexError):
        return False


def _iniciar(fn, oque, passo):
    return trabalho.iniciar(troca.JOB, fn, QUEM, oque, antes=RESULTADO.clear, passo=passo)


def _resultado(texto):
    RESULTADO.update(texto=texto, hora=time.strftime('%H:%M:%S'))


def _sozinho(job, fn, passo, **mais):
    """A job that does not touch the weights (only disk or only math): it does not take the reservation, but two alike do not run at the same time."""
    with _T:
        if job['rodando']:
            pv.fim('A job of this kind is already running.')
        job.update(rodando=True, erro='', pct=0, fim='', passo=passo, **mais)

    def roda():
        try:
            fn()
            job['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            job['erro'] = trabalho._erro(e)
        finally:
            job['rodando'] = False
    threading.Thread(target=roda, daemon=True).start()
    return {'ok': True}


@contextlib.contextmanager
def _sessao():
    with SRV.TRAVA:
        yield SRV.sessao()


def _placa():
    """[used, total] of the card with the most VRAM, in bytes, or None."""
    v = []
    for c in glob.glob(DRM + '/card*/device/mem_info_vram_total'):
        try:
            v.append((int(open(c).read()), int(open(c.replace('_total', '_used')).read())))
        except (OSError, ValueError):
            pass
    return [max(v)[1], max(v)[0]] if v else None


def _ram():
    """[available, total] in bytes."""
    d = dict(l.split(':', 1) for l in open(PROC + '/meminfo') if l.startswith('Mem'))
    return [int(d[k].split()[0]) << 10 for k in ('MemAvailable', 'MemTotal')]


# ---------------------------------------------------------------- 1. layers between VRAM and RAM

def _controle(pid):
    """The engine's control folder as seen from here (works with and without a container), or None."""
    try:
        amb = open(f'{PROC}/{pid}/environ', 'rb').read().split(b'\0')
    except OSError:
        return None
    p = next((v[len(b'GUFO_RESIDENCY_DIR='):].decode() for v in amb if v.startswith(b'GUFO_RESIDENCY_DIR=')), '')
    return f'{PROC}/{pid}/root{p}' if p else None


def _status(pasta):
    """The status file as numbers, or None if the engine has not written all of it yet."""
    d = {'camadas': [], 'error': ''}
    try:
        for l in open(os.path.join(pasta, 'status'), encoding='utf-8', errors='replace').read().splitlines():
            k, _, v = l.partition(' ')
            if k == 'layer':
                c = v.split()
                d['camadas'].append([int(c[0]), int(c[2]), int(c[4])])
            elif k:
                d[k] = int(v) if v.strip().isdigit() else v.strip()
    except (OSError, TypeError, ValueError, IndexError):
        return None
    return d if all(isinstance(d.get(k), int) for k in ('target', 'applied', 'min', 'max')) else None


def _escreve(pasta, nome, valor):
    try:
        with open(os.path.join(pasta, nome), 'w') as f:
            f.write(f'{valor}\n')
    except OSError as e:
        pv.fim(f'Could not write to the engine control folder: {e.strerror}.')


def _do_motor():
    """(session, control folder, status), or refuses."""
    with _sessao() as s:
        pasta = _controle(s.pid)
    st = _status(pasta)
    return (s, pasta, st) if st else pv.fim('The running engine does not have memory control.')


def _aplicar(pid, inicio, pasta, n):
    v0, antes, t0 = _placa(), _status(pasta) or {}, time.time()
    velho = antes.get('error')                                      # a warning from before the request (e.g. from the recording) is not an answer to it
    feito, mudou, erro_desde = antes.get('applied'), t0, None
    try:
        _escreve(pasta, 'layers', n)
        while True:
            st, agora = _status(pasta) or {}, time.time()
            if st.get('applied') == n and st.get('target') == n:
                break
            if not _vivo(pid, inicio):
                pv.fim('The engine went down during the change.')
            if st and st['applied'] != feito:
                feito, mudou, erro_desde = st['applied'], agora, None
            erro = st.get('error')
            erro_desde = (erro_desde or agora) if erro else None
            if erro_desde and agora - erro_desde > (20 if erro == velho else 3):      # the engine retries every 2 s: an error that stays is a refusal
                pv.fim(f'The engine did not apply it: {erro}. It stayed with {feito} layers in VRAM.')
            if agora - mudou > 120:
                pv.fim(f'The engine did not answer within 2 minutes. It stayed with {feito} layers in VRAM.')
            troca._passo(f'{feito} layers in VRAM, going to {n}', 50)
            time.sleep(.05)
    except BaseException:
        if feito is not None and _vivo(pid, inicio):                # otherwise the engine would keep trying afterwards
            with contextlib.suppress(SystemExit):
                _escreve(pasta, 'layers', feito)
        raise
    seg = round(time.time() - t0, 2)
    time.sleep(.3)                                                  # the card's counter lags a little
    v1 = _placa()
    ULTIMA.clear()
    ULTIMA.update(de=antes.get('applied'), para=n, seg=seg, vram=v1[0] - v0[0] if v0 and v1 else None, hora=time.strftime('%H:%M:%S'))
    SRV._diario(evento='partial load: layers in VRAM', **ULTIMA)


def r_camadas(_, q):
    s, pasta, st = _do_motor()
    n = _num(q.get('camadas'), int)
    if not st['min'] <= n <= st['max']:
        pv.fim(f'Choose between {st["min"]} and {st["max"]} layers.')
    return _iniciar(lambda: _aplicar(s.pid, s.inicio, pasta, n), 'moving layers', 'telling the engine')


def _interruptor():
    d = _le(os.path.join(PASTA, 'motor.json')) or {}
    return d if d.get('ligar') and d.get('desligar') else None


def _roda_motor(comando, qual):
    guardada = ''
    with contextlib.suppress(SystemExit):
        s, pasta, st = _do_motor()
        guardada = pasta
        _escreve(pasta, 'trace', 0)
    if guardada and _arquivos_traco(guardada):                      # the engine is about to restart: a recording nobody saved is not lost
        troca._passo('saving the recording that was open')
        try:
            guardada = _guardar(s, guardada, 'saved_at_' + qual + time.strftime('_%d-%m_%Hh%M'))
            _resultado(f'The recording that was open was saved as {guardada}.')
        except (OSError, SystemExit) as e:
            _resultado(f'The recording that was open was not saved and is still in the engine control folder. {trabalho._erro(e)}')
    troca._passo('restarting the engine')
    r = subprocess.run(comando, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    SRV._diario(evento=f'partial load: memory control ({qual})', saida=r.returncode)
    if r.returncode:
        pv.fim('The engine command failed: ' + ((r.stderr or r.stdout).strip()[-300:] or f'exit code {r.returncode}'))


def r_motor(_, q):
    d = _interruptor() or pv.fim('carga/motor.json, with the commands for this engine, is missing.')
    qual = 'ligar' if _sim(q.get('ligar')) else 'desligar'
    return _iniciar(lambda: _roda_motor(d[qual], qual), f'{qual} (memory control)', 'starting')


# ---------------------------------------------------------------- measurements

def _api(s):
    """The port of the engine chosen in the panel. Another engine is never measured in its place."""
    api = f'http://127.0.0.1:{s.porta}'
    try:
        urllib.request.urlopen(api + '/v1/models', timeout=5).close()
    except OSError:
        pv.fim(f'The chosen engine did not answer on port {s.porta}. Nothing was measured.')
    return api


def _gera(api):
    """(text, tokens, tok/s) of the fixed generation."""
    modelo = json.load(urllib.request.urlopen(api + '/v1/models', timeout=10))['data'][0]['id']
    corpo = {'model': modelo, 'messages': [{'role': 'user', 'content': TEXTO}], 'temperature': 0, 'seed': 7, 'max_tokens': 200,
             'reasoning_effort': 'none', 'cache_prompt': False}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=600))
    n = (r.get('usage') or {}).get('completion_tokens') or 0
    v = (r.get('timings') or {}).get('predicted_per_second') or n / (time.time() - t0)
    return r['choices'][0]['message'].get('content') or '', n, round(v, 1)


def _medir(s, api):
    with SRV.TRAVA:
        pasta, esq = _controle(s.pid), _resumo(s)
        arquivo = os.path.realpath(esq['real'] if esq else _fora(s.pid, s.modelo) or s.modelo)
    st = _status(pasta) or {}
    texto, n, v = _gera(api)
    placa, depois = _placa(), _status(pasta) or {}
    m = {'id': f'{time.time():.3f}', 'hora': time.strftime('%d/%m %H:%M:%S'), 'modelo': os.path.basename(s.modelo), 'arquivo': arquivo,
         'camadas': depois.get('applied'), 'mudou': st.get('applied') != depois.get('applied'),
         'cheias': [esq['cheias'], esq['total']] if esq else None, 'vram': placa and placa[0], 'ram': _ram()[0], 'toks': v, 'tokens': n,
         'texto': texto[:300], 'sha': hashlib.sha256(texto.encode()).hexdigest()}
    with _T:
        _salva(_arq('medidas.json'), (_le(_arq('medidas.json'), []) or []) + [m])


def r_medir(_, q):
    with _sessao() as s:
        pass
    api = _api(s)                                                   # outside the lock: a silent engine does not stop the panel
    return _iniciar(lambda: _medir(s, api), 'measuring the speed', 'generating 200 tokens to measure')


def r_medidas_apagar(_, q):
    with _T:
        _salva(_arq('medidas.json'), [] if _sim(q.get('tudo')) else [m for m in _le(_arq('medidas.json'), []) if m['id'] != q.get('id')])
    return {'ok': True}


def _medidas():
    """igual: None on the first row of each model (its reference)."""
    saida, ref = [], {}
    for m in _le(os.path.join(PASTA, 'medidas.json'), []):
        novo = m['arquivo'] not in ref
        saida.append(dict({k: x for k, x in m.items() if k != 'sha'}, igual=None if novo else m['sha'] == ref[m['arquivo']]))
        ref.setdefault(m['arquivo'], m['sha'])
    return saida


# ---------------------------------------------------------------- 2. expert use

def _bytes_especialista(s):
    """Bytes of one expert (the *_exps parts of a layer divided by how many it has), averaged over the layers."""
    p = [(n.split('.')[1], t['bytes'] / t['dims'][-1]) for n, t in s.tensores.items() if n.startswith('blk.') and n.endswith('_exps.weight')]
    return round(sum(b for _, b in p) / len({c for c, _ in p})) if p else None


def _arquivos_traco(pasta):
    """trace.bin and whatever the engine writes next to it (trace.bin.something)."""
    a = os.path.join(pasta, 'trace.bin')
    return [a, *sorted(glob.glob(glob.escape(a) + '.*'))] if os.path.exists(a) else []


def _grava_traco(pasta, liga):
    _escreve(pasta, 'trace', int(liga))
    t0 = time.time()
    while time.time() - t0 < 10:
        if (_status(pasta) or {}).get('trace') == ('on' if liga else 'off'):
            return
        time.sleep(.1)
    erro = (_status(pasta) or {}).get('error')
    pv.fim(f'The engine did not carry out the recording request: {erro}.' if erro else 'The engine did not answer the recording request. This version of it may not have that feature.')


def r_gravar(_, q):
    _s, pasta, _st = _do_motor()
    _grava_traco(pasta, _sim(q.get('ligar')))
    return {'ok': True}


def _livre_nome(nome):
    k, base = 2, nome
    while os.path.exists(_arq('rastros', nome + '.bin')):
        nome, k = base[:60 - len(f'-{k}')] + f'-{k}', k + 1         # the suffix fits in the 60 characters: the name comes back unchanged through the UI
    return nome


def _guardar(s, pasta, nome):
    """Copies everything, checks it and only then deletes the source. If the recording is open, closes it first."""
    with _GUARDA:
        st = _status(pasta) or {}
        if st.get('trace') == 'on':
            _grava_traco(pasta, False)
            st = _status(pasta) or st
        fontes = _arquivos_traco(pasta) or pv.fim('There is no recording to save.')
        nome = _livre_nome(nome)
        destino = _arq('rastros', nome + '.bin')
        _espaco(os.path.dirname(destino), sum(map(os.path.getsize, fontes)), 'the recording takes')
        pares = [(a, destino + a[len(fontes[0]):]) for a in reversed(fontes)]             # the .bin goes last: the list only sees it complete
        rotulos = os.path.join(pasta, 'labels.json')                 # topics of the requests (expert_load.py); the engine deletes the old one when it starts
        if os.path.exists(rotulos):
            pares.insert(0, (rotulos, destino + '.labels.json'))
        try:
            for a, d in pares:
                shutil.copyfile(a, d + '.parte')
                if os.path.getsize(a) != os.path.getsize(d + '.parte'):
                    pv.fim('The recording changed during the copy. Try again.')
            _salva(destino[:-4] + '.info.json', {'modelo': os.path.basename(s.modelo), 'expert_bytes': _bytes_especialista(s), 'registros': st.get('trace_records')})
            for _a, d in pares:
                os.replace(d + '.parte', d)
        except BaseException:
            for _a, d in pares:
                with contextlib.suppress(OSError):
                    os.remove(d + '.parte')
            raise
        for a, _d in pares:
            os.remove(a)
        return nome


def r_guardar(_, q):
    descartar = _sim(q.get('descartar'))
    nome = '' if descartar else _nome(q.get('nome'))
    s, pasta, st = _do_motor()
    if not descartar:
        return {'nome': _guardar(s, pasta, nome)}
    if st.get('trace') == 'on':
        _grava_traco(pasta, False)
    for a in [*_arquivos_traco(pasta), os.path.join(pasta, 'labels.json')]:
        if os.path.exists(a):
            os.remove(a)
    return {'ok': True}


def _rastro(q):
    a = _arq('rastros', _nome(q.get('nome')) + '.bin')
    return a if os.path.exists(a) else pv.fim('Recording not found.')


def r_rastro(_, q):
    return _le(_rastro(q)[:-4] + '.analise.json') or pv.fim('This recording has not been analyzed yet.')


def r_rastro_apagar(_, q):
    a = _rastro(q)
    for x in [a, *glob.glob(glob.escape(a) + '.*'), a[:-4] + '.info.json', a[:-4] + '.analise.json']:
        if os.path.exists(x):
            os.remove(x)
    return {'ok': True}


def _analisar(arq, tamanhos, ms):
    """In a separate process: the computation is long and must not block the panel."""
    info = _le(arq[:-4] + '.info.json', {})
    pedido = {'cache_sizes': tamanhos, 'expert_bytes': info.get('expert_bytes'), 'read_ms_per_expert': ms}
    with tempfile.TemporaryDirectory() as t:                        # the module looks for labels.json next to the trace: each recording gets its own folder of links
        for a in [arq, *glob.glob(glob.escape(arq) + '.*')]:
            fim = a[len(arq):]
            os.symlink(os.path.abspath(a), os.path.join(t, 'labels.json' if fim == '.labels.json' else 'trace.bin' + fim))
        r = subprocess.run([sys.executable, os.path.abspath(__file__), json.dumps(dict(pedido, arq=os.path.join(t, 'trace.bin')))], capture_output=True, text=True, cwd=AQUI)
    if r.returncode:
        pv.fim('The analysis failed: ' + ((r.stderr.strip().splitlines() or ['no message'])[-1])[:300])
    _salva(arq[:-4] + '.analise.json', {'pedido': dict(pedido, arq=os.path.basename(arq)), 'quando': time.strftime('%d/%m %H:%M'), 'dados': json.loads(r.stdout)})


def r_analisar(_, q):
    arq = _rastro(q)
    tam = sorted({_num(x, int) for x in re.split(r'[\s,;]+', str(q.get('tamanhos') or '32 64 128 256').strip())})
    ms = _num(q['ms']) if q.get('ms') not in (None, '') else None
    if tam[0] < 1 or (ms is not None and ms < 0):
        pv.fim('The cache sizes and the read time must be positive.')
    if not os.path.exists(os.path.join(AQUI, 'expert_usage.py')):
        pv.fim('The analysis module (expert_usage.py) is missing from the panel folder.')
    nome = os.path.basename(arq)[:-4]
    return _sozinho(JOB_ANALISE, lambda: _analisar(arq, tuple(tam), ms), 'analyzing ' + nome, nome=nome)


def r_disco(_, q):
    import expert_usage
    with _sessao() as s:
        n = _bytes_especialista(s) or pv.fim('The running model has no experts.')
        fonte = _reais(s) if _esq(s) else s.tensores                # the skeleton file is all holes: reading it measures no disk at all
        arqs = {t['arq'] for nome, t in fonte.items() if nome.endswith('_exps.weight')}
    return {'ms': round(float(expert_usage.measure_disk(max(arqs, key=os.path.getsize), n)), 3), 'bytes': n}


# ---------------------------------------------------------------- 3. skeleton: create

def marca(nome):
    """Zeros wherever the scale of any block reached by the 32 bytes falls (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K...)."""
    h = hashlib.sha256(nome.encode()).digest()
    return b'\0' * 4 + h[:12] + b'\0' * 12 + h[12:16]


def _json_de(parte1):
    """One record per model, next to it: two skeletons fit in the same folder."""
    return re.sub(r'\.gguf$', '', parte1) + '.esqueleto.json'


def _camada(nome):
    m = re.match(r'blk\.(\d+)\.(.+)$', nome)
    return (int(m.group(1)), re.sub(r'\.weight$', '', m.group(2))) if m else (None, nome)


def _montagens(pid):
    tira = lambda x: re.sub(r'\\(\d{3})', lambda m: chr(int(m.group(1), 8)), x)
    return [(c[2], tira(c[3]), tira(c[4])) for c in (l.split() for l in open(f'{PROC}/{pid}/mountinfo'))]


def _fora(pid, caminho):
    """The same file by its path outside the container, or '' if there is no way to know."""
    dentro = f'{PROC}/{pid}/root{caminho}'
    sob = lambda x, p: x == p or x.startswith(p.rstrip('/') + '/')
    cands = [caminho]
    try:
        disp, raiz, ponto = max((m for m in _montagens(pid) if sob(caminho, m[2])), key=lambda m: len(m[2]))
        real = os.path.normpath(raiz.rstrip('/') + '/' + os.path.relpath(caminho, ponto))
        cands += [os.path.normpath(p.rstrip('/') + '/' + os.path.relpath(real, r)) for d, r, p in _montagens('self') if d == disp and sob(real, r)]
    except (OSError, ValueError, IndexError):
        pass
    for c in cands:
        try:
            if os.path.samefile(c, dentro):
                return c
        except OSError:
            pass
    return ''


def _abertos(pid):
    """{(file name, inode)} of the GGUFs the process has mapped or open, even if already replaced on disk."""
    v, limpo = set(), lambda x: os.path.basename(re.sub(r' \(deleted\)$', '', x))
    with contextlib.suppress(OSError):
        for l in open(f'{PROC}/{pid}/maps'):
            p = l.rstrip('\n').split(None, 5)
            if len(p) == 6 and limpo(p[5]).endswith('.gguf'):
                v.add((limpo(p[5]), int(p[4])))
    for f in glob.glob(f'{PROC}/{pid}/fd/*'):
        with contextlib.suppress(OSError):
            n = limpo(os.readlink(f))
            if n.endswith('.gguf'):
                v.add((n, os.stat(f).st_ino))
    return v


def _em_uso(arqs):
    alvo = {(os.path.basename(a), os.stat(a).st_ino) for a in arqs if os.path.exists(a)}
    return bool(alvo) and any(alvo & _abertos(os.path.basename(p)) for p in glob.glob(PROC + '/[0-9]*'))


def _partes(caminho):
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', caminho)
    v = sorted(glob.glob(f'{glob.escape(m.group(1))}-*-of-{m.group(2)}.gguf')) if m else [caminho]
    if not v or not all(os.path.isfile(x) for x in v):
        pv.fim(f'File not found: {caminho}')
    if m and len(v) != int(m.group(2)):
        pv.fim(f'Parts of the model are missing: found {len(v)} of {int(m.group(2))}.')
    return v


def _grande(t, limite):
    return t['tipo'] in QUANT and t['bytes'] >= limite


def _fora_da_gpu(s, limite):
    """Large tensors the panel does not find raw on the GPU, in three groups: those the engine converted at load, those it reads from the
    file when needed (outside the layers) and those of movable layers, which may be in memory the panel cannot see."""
    movel = {c[0] for c in (_status(_controle(s.pid)) or {'camadas': []})['camadas']}
    falta = [n for n, t in s.tensores.items() if _grande(t, limite) and n not in s.ende]
    fixos = {_camada(n)[1] for n in falta if _camada(n)[0] not in movel}              # a type also missing from the fixed layers: that is conversion
    conv = [n for n in falta if _camada(n)[0] is not None and (_camada(n)[0] not in movel or _camada(n)[1] in fixos)]
    arquivo = [n for n in falta if _camada(n)[0] is None]
    return conv, arquivo, sorted(set(falta) - set(conv) - set(arquivo))


def r_convertidos(_, q):
    """With the whole model running: those the engine converted must stay real in the skeleton."""
    limite = _limite(q)
    with _sessao() as s:
        if _esq(s):
            pv.fim('The running engine loaded a skeleton. This only works with the whole model.')
        if s.est.get('carregando') or not s.ende:
            pv.fim('The model is still loading or its tensors are not on the GPU.')
        reais, arquivo, _cegas = _fora_da_gpu(s, limite)
        mb = lambda v: round(sum(s.tensores[n]['bytes'] for n in v) / 2**20, 1)
        return {'reais': reais, 'mb': mb(reais), 'arquivo': arquivo, 'arquivo_mb': mb(arquivo)}


def _limite(q):
    v = _num(q.get('limite_mb') or 1)
    return int(v * 2**20) if v > 0 and v * 2**20 >= 64 else pv.fim('The size limit must be positive.')


def _separa(arqs, limite, reais):
    """[(file, start of the data, tensors)] and {name: bytes} of those left empty."""
    planos, vazios, nomes = [], {}, set()
    for a in arqs:
        t = pv.ler_gguf(a)
        nomes |= set(t)
        planos.append((a, min((x['pos'] for x in t.values()), default=os.path.getsize(a)), t))
        _exige_verdade(a, t)
        vazios.update({n: x['bytes'] for n, x in t.items() if _grande(x, limite) and n not in reais})
    sobra = sorted(set(reais) - nomes)
    if sobra:
        pv.fim(f'Does not exist in this model: {sobra[0]}' + (f' (and {len(sobra) - 1} more)' if len(sobra) > 1 else ''))
    return planos, vazios


def _exige_verdade(arq, tensores):
    for n, t in tensores.items():
        if t['tipo'] in QUANT and pv.amostra_disco(t, 0, 32) == marca(n):
            pv.fim(f'{arq} is a skeleton, not the real model ({n} is empty).')


def _exige_destino(arqs, pasta):
    """Only overwrites a file that is a skeleton recorded there. Returns the ones that already exist."""
    m, ja = _le(_json_de(os.path.join(pasta, os.path.basename(arqs[0])))) or {}, []
    for a in arqs:
        d = os.path.join(pasta, os.path.basename(a))
        if not os.path.exists(d):
            continue
        if any(os.path.samefile(d, r) for r in arqs):
            pv.fim('The destination folder is the one of the real model itself. Choose another.')
        t = pv.ler_gguf(d)
        meus = [n for n in m.get('vazios', {}) if n in t]
        if os.path.basename(a) not in m.get('arquivos', []) or (meus and not any(pv.amostra_disco(t[n], 0, 32) == marca(n) for n in meus)):
            pv.fim(f'{d} already exists and is not a skeleton. Choose another folder.')
        ja.append(d)
    return ja


def _criar(planos, vazios, pasta, limite, reais, total, ja):
    feito, novos, registro = 0, [], _json_de(os.path.join(pasta, os.path.basename(planos[0][0])))
    dono, antes, trocados = os.stat(planos[0][0]), _le(registro), 0
    usado = _em_uso(ja)
    try:
        for a, ini, t in planos:
            esq = os.path.join(pasta, os.path.basename(a))
            novos.append(esq + '.parte')
            with open(a, 'rb') as f, open(esq + '.parte', 'wb') as g:
                g.truncate(os.path.getsize(a))
                pedacos = [(0, ini)] + [(x['pos'], x['bytes']) for n, x in t.items() if n not in vazios]
                for pos, n in pedacos:
                    f.seek(pos)
                    g.seek(pos)
                    while n:                                        # in chunks: a real tensor can be several GB
                        d = f.read(min(32 << 20, n))
                        if not d:
                            pv.fim(f'File {a} ended too early.')
                        g.write(d)
                        n, feito = n - len(d), feito + len(d)
                        JOB_CRIAR.update(passo=f'writing {os.path.basename(a)}', pct=int(99 * feito / max(1, total)))
                for n, x in t.items():
                    if n in vazios:
                        g.seek(x['pos'])
                        g.write(marca(n))
        with contextlib.suppress(OSError):                          # whoever reads the real model must be able to read the skeleton too
            for p in novos:
                os.chown(p, dono.st_uid, dono.st_gid)
        disco = sum(os.stat(p).st_blocks * 512 for p in novos)
        _salva(registro, {                                          # before replacing the files: a crash halfway leaves the folder recognizable
            'versao': VERSAO, 'criado': time.strftime('%d/%m/%Y %H:%M'), 'pasta': pasta, 'arquivos': [os.path.basename(p[0]) for p in planos],
            'real': [os.path.realpath(p[0]) for p in planos], 'limite': limite, 'reais': sorted(reais), 'vazios': vazios, 'disco': disco})
        for p in novos:
            os.replace(p, p[:-6])
            trocados += 1
    except BaseException:
        if not trocados:                                            # nothing changed in the folder: the record also goes back to what it was
            if antes:
                _salva(registro, antes)
            elif os.path.exists(registro):
                os.remove(registro)
        raise
    finally:
        for p in novos:
            if os.path.exists(p):
                os.remove(p)
    JOB_CRIAR.update(pct=100, passo=f'ready in {pasta}: {len(vazios)} empty tensors, {disco / 2**20:.0f} MB on disk.' +
                     (' An engine is running with the old skeleton: restart it to use this one.' if usado else ''))


def r_criar(_, q):
    if JOB_CRIAR['rodando']:
        pv.fim('A skeleton is already being created.')
    pasta, real = os.path.normpath((q.get('pasta') or '').strip() or '.'), (q.get('real') or '').strip()
    if not os.path.isabs(pasta) or not os.path.isabs(real):
        pv.fim('Give the full path of the model and of the destination folder.')
    arqs, limite = _partes(real), _limite(q)
    reais = q.get('reais') or []
    reais = set(reais.split() if isinstance(reais, str) else reais)
    ja = _exige_destino(arqs, pasta)
    planos, vazios = _separa(arqs, limite, reais)
    if not vazios:
        pv.fim('No tensor is above that limit: nothing would be empty.')
    total = sum(ini + sum(x['bytes'] for n, x in t.items() if n not in vazios) for _, ini, t in planos)
    precisa = total + 4096 * len(vazios)
    acima = pasta
    while not os.path.isdir(acima):
        acima = os.path.dirname(acima)
    _espaco(acima, precisa, 'the skeleton takes')
    os.makedirs(pasta, exist_ok=True)
    return dict(_sozinho(JOB_CRIAR, lambda: _criar(planos, vazios, pasta, limite, reais, total, ja), 'starting'), mb=round(precisa / 2**20, 1), vazios=len(vazios))


# ---------------------------------------------------------------- 3. skeleton: running engine

def _esq(s):
    """The record of the skeleton this engine loaded, or None. Kept in the session."""
    if not hasattr(s, 'esqueleto'):
        m = _le(_json_de(f'{PROC}/{s.pid}/root{s.modelo}'))
        s.esqueleto = m if m and os.path.basename(s.modelo) in m.get('arquivos', []) and set(m['vazios']) <= set(s.tensores) else None
    return s.esqueleto


def _original(s, nome):
    """(file, position) of the part in the skeleton file, even after ajustar()."""
    t = s.tensores[nome]
    return t.get('esq') or (t['arq'], t['pos'])


def _reais(s):
    """Tensors of the real GGUF, checked one by one against the skeleton."""
    m = _esq(s)
    for a in m['real']:
        if not os.path.exists(a):
            pv.fim(f'Could not find the real model of this skeleton: {a}')
    if not hasattr(s, 'gguf_real'):
        t = {}
        for a in m['real']:
            p = pv.ler_gguf(a)
            _exige_verdade(a, p)
            t.update(p)
        for n in m['vazios']:
            if n not in t or any(t[n][k] != s.tensores[n][k] for k in ('tipo', 'dims', 'bytes')) or t[n]['pos'] + t[n]['bytes'] > os.path.getsize(t[n]['arq']):
                pv.fim(f'The real model does not match the skeleton ({n}).')
        s.gguf_real = t
    return s.gguf_real


def _alvos(s):
    """The parts that can be pulled and emptied: those raw on the GPU and those outside the layers, which the engine reads from the file."""
    return [n for n in _esq(s)['vazios'] if n in s.ende or _camada(n)[0] is None]


def _cheios(s):
    """{part: full?}. On the GPU, the state lives in the panel's per-process file (reset when the engine reloads); the first time, and
    always for a part that lives in the file, the mark answers: having it means being empty."""
    d, saida, novo = s.est.setdefault('carga', {}), {}, False
    for n in _alvos(s):
        if n in s.ende:
            if n not in d:
                d[n], novo = s.mem.ler(s.ende[n], 32) != marca(n), True
            saida[n] = d[n]
        else:
            arq, pos = _original(s, n)
            saida[n] = pv.amostra_disco({'arq': arq, 'pos': pos}, 0, 32) != marca(n)
    if novo:
        s.salvar()
    return saida


def vazias(s):
    """Empty parts on the GPU (the Editor skips them when loading an edit made on the whole model)."""
    return {n for n, c in _cheios(s).items() if not c and n in s.ende} if _esq(s) else set()


def ajustar(s):
    """To the other tabs, the original of a part is its file. For a part pulled to the GPU, the original becomes the real GGUF.
    If that is not reachable, the original becomes a path that does not exist: reading fails with a clear message, and nothing writes zeros by mistake.
    Never raises: whatever goes wrong shows up in the tab."""
    s.carga_erro = ''
    try:
        if not _esq(s):
            return
        cheios = _cheios(s)
        puxadas = [n for n, c in cheios.items() if c and n in s.ende]
        try:
            r = _reais(s) if puxadas else {}
        except (Exception, SystemExit) as e:
            s.carga_erro = trabalho._erro(e)
            r = {n: {'arq': _esq(s)['real'][0] + ' (the real model of this skeleton is not reachable)', 'pos': 0} for n in puxadas}
        puxadas = set(puxadas)
        for n in _esq(s)['vazios']:
            esq = _original(s, n)
            arq, pos = (r[n]['arq'], r[n]['pos']) if n in puxadas else esq
            s.tensores[n].update(esq=esq, arq=arq, pos=pos)
    except (Exception, SystemExit) as e:
        s.carga_erro = trabalho._erro(e)


def _trocado(s):
    """Was the skeleton recreated after this engine started? Then it uses a file that is no longer in the folder."""
    ab, pasta = _abertos(s.pid), os.path.dirname(f'{PROC}/{s.pid}/root{s.modelo}')
    for n in _esq(s)['arquivos']:
        inos = {i for b, i in ab if b == n}
        with contextlib.suppress(OSError):
            if inos and os.stat(os.path.join(pasta, n)).st_ino not in inos:
                return True
    return False


def _resumo(s):
    m = _esq(s)
    if not m:
        return None
    cheios = _cheios(s)
    tipos, soltos, editadas = {}, [], []
    livro = posse.livro(s) if s.est['editados'] else {}
    for n, c in cheios.items():
        L, tipo = _camada(n)
        if L is None:
            soltos.append([n, c, round(m['vazios'][n] / 2**20), n in s.ende])
        else:
            tipos.setdefault(tipo, {})[L] = c
        if n in s.est['editados']:
            editadas.append([L, tipo, ' and '.join(livro.get(n, {})) or 'Editor'])
    verdade = {}
    for n in m['reais']:
        if n in s.tensores:
            L, tipo = _camada(n)
            verdade.setdefault(tipo, []).append(L)
    fora = [n for n in m['vazios'] if n not in cheios]
    cegas = set(_fora_da_gpu(s, 0)[2]) & set(fora)
    return {'real': m['real'][0], 'pasta': m['pasta'], 'criado': m['criado'], 'total': len(cheios), 'cheias': sum(cheios.values()),
            'mb': [round(sum(m['vazios'][n] for n, c in cheios.items() if c) / 2**20), round(sum(m['vazios'][n] for n in cheios) / 2**20)],
            'camadas': 1 + max([_camada(n)[0] for n in s.tensores if n.startswith('blk.')], default=-1), 'tipos': tipos, 'soltos': soltos,
            'verdade': verdade, 'verdade_n': [len(m['reais']), round(sum(s.tensores[n]['bytes'] for n in m['reais'] if n in s.tensores) / 2**20)],
            'convertidos': len(fora) - len(cegas), 'editadas': editadas, 'trocado': _trocado(s)}


def _escolhe(nomes, q):
    """Names in the request: everything, or by layers (de/ate) and/or type."""
    de, ate, tipo = q.get('de'), q.get('ate'), q.get('tipo') or ''
    if _sim(q.get('tudo')):
        return list(nomes)
    if de in (None, '') and not tipo:
        pv.fim('Say what to pull or empty: everything, layers or a tensor type.')
    if de not in (None, ''):
        de = _num(de, int)
        ate = de if ate in (None, '') else _num(ate, int)
    v = [n for n in nomes for L, t in [_camada(n)] if (not tipo or t == tipo) and (de in (None, '') or (L is not None and de <= L <= ate))]
    return v or pv.fim('No part that can be pulled matches this choice.')


def _arquivo_de_fora(s, nome):
    """The skeleton file by a path that can be written to (the container's is usually read-only)."""
    visto = _original(s, nome)[0]
    a = os.path.join(_esq(s)['pasta'], os.path.basename(visto))
    try:
        if os.path.samefile(a, visto):
            return a
    except OSError:
        pass
    return _fora(s.pid, os.path.join(os.path.dirname(s.modelo), os.path.basename(a))) or pv.fim(f'The skeleton file the engine opened is no longer at {a}.')


def _buraco(fd, pos, n):
    """Gives the space back to the disk; where the file system cannot do that, writes zeros."""
    f = ctypes.CDLL(None, use_errno=True).fallocate
    f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    if f(fd, 3, pos, n):                                            # 3 = PUNCH_HOLE | KEEP_SIZE
        for p in range(0, n, PED):
            os.pwrite(fd, bytes(min(PED, n - p)), pos + p)


def _sobrou(arq, pos, n):
    """Does the empty part of the file still take disk space (the panel went down halfway through a pull)?"""
    with open(arq, 'rb') as f:
        try:
            return os.lseek(f.fileno(), pos + 8192, os.SEEK_DATA) < pos + n - 8192
        except OSError:
            return False


class _Trabalho:
    """Pull or empty. The server lock is taken every 64 MB, never for the whole part, and each time it checks that the engine is the same."""
    def __init__(self, pid, inicio, nomes, puxar):
        self.pid, self.inicio, self.nomes, self.puxar = pid, inicio, nomes, puxar
        self.s, self.mb, self.feito, self.total, self.feitos, self.prontas = None, 0, 0, 1, [], 0
        self.verbo = 'pulling' if puxar else 'emptying'

    @contextlib.contextmanager
    def vez(self):
        with _sessao() as s:
            if (s.pid, s.inicio) != (self.pid, self.inicio):
                pv.fim('The engine chosen in the panel changed in the middle of the job.')
            self.s = s
            yield s

    def andou(self, n):
        self.feito += n
        troca.JOB['pct'] = int(100 * self.feito / self.total)

    def roda(self):
        t0 = time.time()
        try:
            with self.vez() as s:
                self.total = max(1, sum(s.tensores[n]['bytes'] for n in self.nomes))
            for i, nome in enumerate(self.nomes):
                troca._passo(f'{self.verbo} {nome} ({i + 1} of {len(self.nomes)})')
                self.peca(nome)
                self.prontas += 1
        finally:
            self.fecha()
            seg, mb = round(time.time() - t0, 1), round(self.feito / 2**20)
            _resultado(f'{"Pulled" if self.puxar else "Emptied"} {self.prontas} of {len(self.nomes)} parts: {mb} MB in {seg} s.')
            SRV._diario(evento='partial load: ' + self.verbo, pecas=len(self.nomes), feitas=self.prontas, mb=mb, seg=seg)

    def peca(self, nome):
        """The mark goes last when pulling and comes first when emptying: a part interrupted halfway still looks empty."""
        with self.vez() as s:
            n, na_gpu = s.tensores[nome]['bytes'], nome in s.ende
            fonte = _reais(s)[nome] if self.puxar else None
            if na_gpu:
                # in 'editados' before the first write, and out only at the very end: that is what keeps the model's port closed
                s.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + NOTA + self.verbo)
                if not self.puxar:
                    s.est['carga'][nome] = False
                s.salvar()
                fd = None
            else:
                pos, fd = _original(s, nome)[1], os.open(_arquivo_de_fora(s, nome), os.O_RDWR)

        def grava(p, d):
            with self.vez() as s:
                if na_gpu:
                    s.mem.gravar(s.ende[nome] + p, d)
            if not na_gpu:
                d, q = memoryview(d), pos + p
                while len(d):
                    k = os.pwrite(fd, d, q)
                    d, q = d[k:], q + k
        try:
            if not self.puxar:
                grava(0, marca(nome))
                if na_gpu:
                    for p in range(32, n, PED):
                        grava(p, bytes(min(PED, n - p)))
                        self.andou(min(PED, n - p))
                else:
                    _buraco(fd, pos + 32, n - 32)
                    self.andou(n)
            else:
                try:
                    with open(fonte['arq'], 'rb') as f:
                        f.seek(fonte['pos'])
                        cabeca, p = f.read(32), 32
                        while p < n:
                            d = f.read(min(PED, n - p))
                            if not d:
                                pv.fim(f'The real model ended too early at {nome}.')
                            grava(p, d)
                            p += len(d)
                            self.andou(len(d))
                        grava(0, cabeca)
                except BaseException:
                    if not na_gpu:                                  # does not leave GBs stuck in a part that is still empty
                        _buraco(fd, pos + 32, n - 32)
                    raise
        finally:
            if fd is not None:
                os.close(fd)
        if na_gpu:
            with self.vez() as s:
                s.est['carga'][nome] = self.puxar
                s.salvar()
                self.feitos.append(nome)

    def fecha(self):
        """Unmarks the finished parts. If the panel moved on to another engine, cleans up in the old session: its file is what counts on return."""
        with SRV.TRAVA:
            try:
                s = SRV.sessao()
            except (OSError, SystemExit):
                s = None
            atual = s is not None and (s.pid, s.inicio) == (self.pid, self.inicio)
            if not atual:
                s = self.s if self.s is not None and _vivo(self.pid, self.inicio) else None
            if s is None:
                return
            for n in self.feitos:
                s.est['editados'].pop(n, None)
            posse.livro(s)
            ajustar(s)
            s.salvar()
            if atual:
                # the Editor's Undo keeps earlier bytes: on these parts it would bring back pieces of what left
                mexidos = [(s.ende[n], s.ende[n] + s.tensores[n]['bytes']) for n in self.feitos]
                SRV.HIST[:] = [o for o in SRV.HIST if not any(a <= e < b for e, _ in o['partes'] for a, b in mexidos)]


def _pedido(q, puxar):
    with _sessao() as s:
        m = _esq(s) or pv.fim('The running engine did not load a skeleton.')
        if s.est.get('carregando'):
            pv.fim('The engine is still loading the skeleton. Wait for it to answer.')
        if _trocado(s):
            pv.fim('The skeleton was recreated after this engine started. Restart the engine.')
        cheios = _cheios(s)
        nomes = [n for n in _escolhe(cheios, q) if cheios[n] != puxar or n in s.est['editados'] or
                 (not puxar and n not in s.ende and _sobrou(*_original(s, n), m['vazios'][n]))]
        if puxar and nomes:
            _reais(s)
            no_arquivo = [n for n in nomes if n not in s.ende]
            if no_arquivo:
                _espaco(_arquivo_de_fora(s, no_arquivo[0]), sum(m['vazios'][n] for n in no_arquivo), 'filling the skeleton file takes')
        t = _Trabalho(s.pid, s.inicio, nomes, puxar)
    if not nomes:
        _resultado('Nothing changed: it is already ' + ('full.' if puxar else 'empty.'))
        return {'ok': True, 'pecas': 0}
    return dict(_iniciar(t.roda, 'pulling weights' if puxar else 'emptying weights', 'starting'), pecas=len(nomes))


def r_puxar(_, q):
    return _pedido(q, True)


def r_esvaziar(_, q):
    return _pedido(q, False)


# ---------------------------------------------------------------- UI

def _lista_rastros():
    v = []
    for a in sorted(glob.glob(os.path.join(PASTA, 'rastros', '*.bin')), key=os.path.getmtime, reverse=True):
        v.append({'nome': os.path.basename(a)[:-4], 'bytes': sum(map(os.path.getsize, [a, *glob.glob(glob.escape(a) + '.*')])),
                  'quando': time.strftime('%d/%m %H:%M', time.localtime(os.path.getmtime(a))), 'registros': _le(a[:-4] + '.info.json', {}).get('registros'),
                  'analise': (_le(a[:-4] + '.analise.json') or {}).get('quando')})
    return v


def r_estado(_, q):
    d = {'vram': _placa(), 'ram': _ram(), 'job': troca.JOB, 'criar': JOB_CRIAR, 'analise': JOB_ANALISE, 'medidas': _medidas(), 'rastros': _lista_rastros(),
         'ultima': ULTIMA, 'resultado': RESULTADO, 'motor': None, 'pid': None, 'controle': None, 'pasta': False, 'gravacao': None, 'esqueleto': None,
         'erro_esqueleto': '', 'cegas': 0, 'parou_sozinha': False, 'analisador': os.path.exists(os.path.join(AQUI, 'expert_usage.py'))}
    i = _interruptor()
    try:
        with _sessao() as s:
            pasta = _controle(s.pid)
            d.update(motor=os.path.basename(s.modelo), pid=s.pid, pasta=bool(pasta), controle=_status(pasta), carregando=bool(s.est.get('carregando')))
            d['cegas'] = len(_fora_da_gpu(s, 1 << 20)[2]) if s.ende else 0
            ajustar(s)                                              # the real model may have gone away or come back
            d['erro_esqueleto'] = s.carga_erro
            d['esqueleto'] = _resumo(s)
            if not d['esqueleto']:
                if not hasattr(s, 'caminho_de_fora'):
                    s.caminho_de_fora = _fora(s.pid, s.modelo)
                d['real'] = s.caminho_de_fora
        if d['controle']:
            d['gravacao'] = sum(map(os.path.getsize, _arquivos_traco(pasta))) or None
            with contextlib.suppress(OSError):                      # the request is still 1 and the engine stopped: size limit or error
                d['parou_sozinha'] = d['controle'].get('trace') == 'off' and open(os.path.join(pasta, 'trace')).read().strip() == '1'
    except (Exception, SystemExit) as e:
        d['erro'] = trabalho._erro(e)
    d['interruptor'] = i and {'aviso': i.get('aviso', ''), 'ligado': d['pasta']}
    return d


def rotas():
    return {'carga_estado': r_estado, 'carga_camadas': r_camadas, 'carga_motor': r_motor, 'carga_medir': r_medir, 'carga_medidas_apagar': r_medidas_apagar,
            'carga_gravar': r_gravar, 'carga_guardar': r_guardar, 'carga_rastro': r_rastro, 'carga_rastro_apagar': r_rastro_apagar,
            'carga_analisar': r_analisar, 'carga_disco': r_disco, 'carga_convertidos': r_convertidos, 'carga_criar': r_criar,
            'carga_puxar': r_puxar, 'carga_esvaziar': r_esvaziar}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update(set(rotas()) - {'carga_estado', 'carga_rastro', 'carga_disco', 'carga_convertidos'})


if __name__ == '__main__':                     # the analysis process (see _analisar)
    import expert_usage
    p = json.loads(sys.argv[1])
    print(json.dumps(expert_usage.analyze(p['arq'], cache_sizes=tuple(p['cache_sizes']), expert_bytes=p['expert_bytes'], read_ms_per_expert=p['read_ms_per_expert'])))
