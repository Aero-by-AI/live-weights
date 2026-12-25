"""Layer reader of the Pulse tab: walks a ready-made answer word by word and returns the chance the model gives to each word.
Read only. The state of the layers comes from the engine's memory, through engine/layer-spy. One JSON request per line in, one JSON answer per line out.
tabs.py starts it as a separate process with a memory limit: layer_reader.py API FOLDER

  {"cmd":"caminho","nome":"certa","pergunta":"...","texto":"..."}      measures the words of the text (all, or only "quais") and keeps their states
  {"cmd":"placar","nome":"certa","palavras":[3,7]}                       only the chance of those words, now (with the weights as they are)
  {"cmd":"direcao","desvio":"dele","certa":"certa","arquivo":"..."}     the difference between the two paths, per layer
  {"cmd":"mapa","arquivo":"..."}                                          both paths in 2 axes per layer, to draw; with "agora", the words read with the edit on

Works with Gufo and the qwen4exp family (Qwen4-35B-A3B). Needs gdb and a C compiler, both only once: the compiler builds the spy, gdb finds where
this load of the model keeps its state (it pauses the engine for about a second)."""
import glob
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request

os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import live_weights as pv

API = 'http://127.0.0.1:8091'
PASTA = os.path.join(AQUI, 'pulse')
OCIOSO = 7200                                # the search for the smallest part only asks questions and takes over 10 min; if the panel closes, the input closes and this leaves at once
FONTE = os.path.join(AQUI, 'engine', 'layer-spy', 'layer_spy.c')


def post(r, c, t=60):
    return json.load(urllib.request.urlopen(urllib.request.Request(API + r, json.dumps(c).encode(), {'Content-Type': 'application/json'}), timeout=t))


def sig(x):
    return 1 / (1 + np.exp(np.minimum(-x, 80)))


# ---------------------------------------------------------------- the output of the model, applied to any state

def _partes(arq):
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', arq)
    return sorted(glob.glob(glob.escape(m.group(1)) + '-*-of-' + m.group(2) + '.gguf')) if m else [arq]


def _resumo(arq):
    """Vocabulary and output tensors of the GGUF. Reading them takes a while the first time, so they are kept."""
    import gguf
    st = os.stat(arq)
    g = os.path.join(PASTA, 'cache', f'{os.path.basename(arq)}.{st.st_size}.{int(st.st_mtime)}.json')
    if os.path.exists(g):
        return json.load(open(g, encoding='utf-8'))
    f = {'saida': {}}
    for a in _partes(arq):
        r = gguf.GGUFReader(a)
        if 'voc' not in f:
            f.update(voc=r.fields['tokenizer.ggml.tokens'].contents(), tipo=r.fields['tokenizer.ggml.model'].contents(),
                     camadas=next(x.contents() for n, x in r.fields.items() if n.endswith('.block_count')))
        for t in r.tensors:
            if t.name.startswith(('output', 'token_embd.weight')):
                f['saida'][t.name] = [a, int(t.tensor_type), int(t.data_offset), list(t.data.shape), t.data.dtype.str]
    os.makedirs(os.path.dirname(g), exist_ok=True)
    json.dump(f, open(g + '.tmp', 'w', encoding='utf-8'))
    os.replace(g + '.tmp', g)
    return f


class Lente:
    def __init__(self, arq):
        import gguf
        from gguf.quants import dequantize
        f = _resumo(arq)
        T, self.voc, self.tipo, self.camadas = f['saida'], f['voc'], f['tipo'], f['camadas']
        if 'output_hc_norm.weight' not in T:
            raise RuntimeError('the Pulse reads only the qwen4exp family (Qwen4-35B-A3B)')

        def d(n):
            a, tipo, pos, forma, dt = T[n]
            x, tipo = np.memmap(a, dt, 'r', pos, tuple(forma)), gguf.GGMLQuantizationType(tipo)
            if x.ndim < 2:
                return dequantize(x, tipo).astype(np.float32)
            s = None                                                    # in pieces: all at once takes twice the memory
            for i in range(0, len(x), 4096):
                y = dequantize(x[i:i + 4096], tipo)
                s = np.empty((len(x), y.shape[1]), np.float32) if s is None else s
                s[i:i + 4096] = y
            return s
        self.O = d('output.weight') if 'output.weight' in T else d('token_embd.weight')
        self.hc = d('output_hc_norm.weight'), d('output_hc_down.weight'), d('output_hc_up.weight')
        bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.u = {chr(c): c for c in bs} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in bs)}

    def peca(self, i):
        t = self.voc[int(i)]
        if self.tipo == 'gpt2':
            return bytes(self.u.get(c, 63) for c in t).decode('utf-8', 'replace') if all(c in self.u for c in t) else t
        m = re.fullmatch(r'<0x([0-9A-F]{2})>', t)
        return bytes([int(m.group(1), 16)]).decode('utf-8', 'replace') if m else t.replace('▁', ' ')


# ---------------------------------------------------------------- where the engine keeps the state of the layers

GDB = """set pagination off
set confirm off
set auto-solib-add off
break gufo::models::qwen4exp::rocm::RmsNormRows if $r8d > 5000 && $r9d > 1
commands
silent
printf "RES=%p N=%u DIM=%u FL=%u\\n", $rdi, $ecx, $r8d, $r9d
continue
end
break gufo::models::qwen4exp::rocm::RouterTopK
commands
silent
printf "TOPK=%p PESO=%p K=%u\\n", $rdx, $rcx, *(unsigned int*)($rsp+8)
continue
end
break gufo::models::qwen4exp::rocm::HcCombineMoeF16
commands
silent
printf "SOMA=%p\\n", $rdi
continue
end
continue
"""


def le_rota(s):
    """The addresses in what gdb printed: the buffer HcCombineMoeF16 writes to (the state at the end of a layer) and the experts the router chose."""
    v = {(int(a, 16), int(n), int(d), int(f)) for a, n, d, f in re.findall(r'RES=(0x[0-9a-f]+) N=(\d+) DIM=(\d+) FL=(\d+)', s)}
    e = re.search(r'TOPK=(0x[0-9a-f]+) PESO=(0x[0-9a-f]+) K=(\d+)', s)
    soma = {int(x, 16) for x in re.findall(r'SOMA=(0x[0-9a-f]+)', s)}
    bom = [x for x in v if x[1] > 1 and x[3] > 1 and x[0] in soma] if len(soma) == 1 else []
    if not bom or not e:
        raise RuntimeError('the state of the layers was not found in this engine')
    return {'res': hex(bom[0][0]), 'dim': bom[0][2], 'fluxos': bom[0][3], 'idx': e.group(1), 'peso': e.group(2), 'k': int(e.group(3))}


def achar(pid, inicio):
    """Once per load of the model."""
    guarda = os.path.join(PASTA, 'route.json')
    try:
        r = json.load(open(guarda))
        if r['pid'] == pid and r['inicio'] == str(inicio):
            return r
    except (OSError, ValueError, KeyError):
        pass
    with open(f'/proc/{pid}/exe', 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m.find(b'N4gufo6models8qwen4exp4rocm11RmsNormRows') < 0:
            raise RuntimeError('this engine has no qwen4exp model family, or its symbols were stripped')
    if not shutil.which('gdb'):
        raise RuntimeError('install gdb: it is used once per load, to find where the engine keeps the state')
    arq = os.path.join(PASTA, 'route.gdb')
    open(arq, 'w').write(GDB)
    g = subprocess.Popen(['gdb', '-q', '-batch', '-p', str(pid), '-x', arq], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    linhas, ok = [], threading.Event()

    def le():
        for l in g.stdout:
            linhas.append(l)
            if l.startswith('Breakpoint 3'):
                ok.set()
    t = threading.Thread(target=le, daemon=True)
    t.start()
    try:
        if not ok.wait(60):
            raise RuntimeError('gdb could not look at the engine')
        time.sleep(1)
        post('/completion', {'prompt': 'The water runs to the', 'n_predict': 2, 'temperature': 0, 'cache_prompt': False})
    finally:
        if g.poll() is None:
            g.terminate()                       # SIGTERM: gdb lets the engine go
            g.wait(20)
    t.join(5)
    r = dict(le_rota(''.join(linhas)), pid=pid, inicio=str(inicio))
    json.dump(r, open(guarda, 'w'))
    return r


def _espia():
    """The compiled spy. Built on first use and again when the source changes."""
    b = os.path.join(PASTA, 'layer_spy')
    if not os.path.exists(b) or os.path.getmtime(b) < os.path.getmtime(FONTE):
        cc = next((c for c in ('cc', 'gcc', 'clang') if shutil.which(c)), None)
        if not cc:
            raise RuntimeError('install a C compiler (gcc or clang): the layer spy is built on first use')
        r = subprocess.run([cc, '-O2', '-o', b + '.tmp', FONTE], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError('the layer spy did not compile: ' + r.stderr[-300:])
        os.replace(b + '.tmp', b)
    return b


class Espia:
    def __init__(self, r, camadas):
        self.D, self.K = r['dim'], r['k']
        self.p = subprocess.Popen([_espia(), str(r['pid']), r['idx'], r['res'], str(self.D), str(camadas), r['peso'], str(self.K)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ler(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('reading the engine stopped (did the model reload?)')
        return b

    def uma(self, linha, corpo):
        """One request to the engine with the spy armed. Returns the answer, how many layers went by and the ones it caught: (layer, whole, state)."""
        self.p.stdin.write(b'%d\n' % linha)
        self.p.stdin.flush()
        self.ler(4)
        try:
            r = post('/completion', corpo)
        finally:
            time.sleep(.0005)
            self.p.stdin.write(b'fim\n')
            self.p.stdin.flush()
            n, k, _ = struct.unpack('3i', self.ler(12))
            L = []
            for _ in range(n):
                cam, bom = struct.unpack('2i', self.ler(8))
                self.ler(8 * self.K)                                     # the experts of the layer: not used here
                L.append((cam, bom, np.frombuffer(self.ler(4 * self.D), '<f4')))
        return r, k, L


# ---------------------------------------------------------------- the reader

def contadores():
    t = urllib.request.urlopen(API + '/metrics', timeout=10).read().decode()
    return [int(float(re.search(rf'^llamacpp:{k} (\S+)', t, re.M).group(1))) for k in ('prompt_tokens_total', 'tokens_predicted_total')]


def firme(vistas, h):
    """A layer counts only when two readings agree: the copy can catch the engine in the middle of a write and bring a piece of the layer before."""
    if np.isfinite(h).all():
        for x in vistas:
            if np.abs(x - h).max() <= .02 * np.abs(h).max() and np.linalg.norm(x - h) <= .005 * np.linalg.norm(h):
                return True
        vistas.append(h)
    return False


class Leitor:
    def __init__(self):
        pid, modelo, inicio = pv.achar_processo()
        if pv.info_motor(pid)[0] != 'gufo':
            raise RuntimeError('the running model is not on Gufo')
        os.makedirs(PASTA, exist_ok=True)
        self.lente = Lente(modelo)
        self.C, rota = self.lente.camadas, achar(pid, inicio)
        self.F, self.D = rota['fluxos'], rota['dim'] // rota['fluxos']
        self.nucleo = 8
        self.es, self.cam = Espia(rota, self.C), {}

    def ids(self, t):
        return post('/tokenize', {'content': t, 'parse_special': True, 'add_special': False})['tokens']

    def le(self, texto, n, linha):
        """State of the last layer at token `linha`, only if the request was ours alone: another program in between moves the engine's counters."""
        for v in range(60):
            a = contadores()
            H, vistas = None, []
            for _ in range(6):                                # only the last layer: reading a batch, this engine does not flush the ones in the middle
                _, _, L = self.es.uma(linha, {'prompt': texto, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False})
                if L and L[-1][0] == self.C - 1 and L[-1][1] and firme(vistas, L[-1][2]):
                    H = L[-1][2][None]
                    break
            b = contadores()
            m, resto = divmod(b[0] - a[0], n)              # m requests of ours; each gives 1 word, or 0 if the model decides to end there
            if H is not None and m and not resto and b[1] - a[1] in (0, m):
                return H
            time.sleep(min(2, .2 * (v + 1)))
        raise RuntimeError('another program keeps using the model; try again when it is free')

    def meio(self, c, pe, j):
        """State of every layer at token j. This engine shows them only when it is the one writing the word: a draw among the most likely ones
        until it gives the word of the text, and the seed that gave it is repeated until every layer has two equal readings."""
        antes, p, t = ''.join(pe[:j]), pe[j], c['tk'][j]
        if not p or '\ufffd' in p or self.ids(antes) != c['tk'][:j]:
            return None
        z = self.logs(self.le(c['envia'], c['n'], j - 1), t, True)
        posto = int((z >= z[t]).sum())
        if posto > 400:
            return None
        # the engine keeps the start of the text and reuses it even after a weight changed: start over, so the whole reading comes from the weights of now
        post('/completion', {'prompt': antes, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False})
        H, vistas, certa, posto, boas = {}, {}, None, posto + 3 if posto > 1 else 1, 0
        for v in range(12 * posto + 120):
            s = v if certa is None else certa
            r, k, L = self.es.uma(0, {'prompt': antes, 'n_predict': 1, 'cache_prompt': True, 'seed': s, 'top_k': posto, 'top_p': 1, 'min_p': 0, 'temperature': 2 if posto > 1 else 0})
            if r.get('content') != p:
                posto = max(posto, 4)                         # one token at a time the numbers change a little: the order of the first ones can swap
                continue
            certa, boas = s, boas + 1
            if boas % 12 == 0:                                # a slow copy misses layer 0, which lasts less: try another core
                self.nucleo = (self.nucleo + 7) % os.cpu_count()
                os.sched_setaffinity(self.es.p.pid, {self.nucleo})
            if k != self.C:                                   # the first time it still computes the start of the text
                continue
            for cam, bom, h in L:
                if bom and cam not in H and firme(vistas.setdefault(cam, []), h):
                    H[cam] = h
            if len(H) == self.C:
                return np.array([H[x] for x in range(self.C)])
        return None

    def logs(self, H, alvo, tudo=False):
        """ln of the chance of `alvo` and the preferred word: the model's own output, computed here."""
        L = self.lente
        N, A, B = L.hc
        f = N.size // L.O.shape[1]
        x = H.reshape(len(H), f, -1)
        x = (x / np.sqrt((x * x).mean(2, keepdims=True) + 1e-6) * N.reshape(f, -1)).reshape(len(H), -1)
        y = x @ A.T / f                                       # the model divides by the number of streams before the gate
        x = (x * sig((y * sig(y)) @ B.T)).reshape(len(H), f, -1).mean(1)
        z = (x.astype(np.float32) @ L.O.T).astype(np.float64)
        if tudo:
            return z[-1]
        m = z.max(1, keepdims=True)
        lz = m[:, 0] + np.log(np.exp(z - m).sum(1))
        p = int(z[-1].argmax())
        return z[:, alvo] - lz, p, float(z[-1, p] - lz[-1])

    def caminho(self, q):
        base = post('/apply-template', {'messages': [{'role': 'user', 'content': q['pergunta']}], 'reasoning_effort': 'none',
                                        'chat_template_kwargs': {'enable_thinking': False}})['prompt']
        t = base + q['texto'].strip()
        tk, n0 = self.ids(t), len(self.ids(base))
        tk = tk[:n0 + int(q.get('teto', 48))]
        pe = [self.lente.peca(i) for i in tk]
        c = {'texto': ''.join(pe), 'tk': tk, 'n0': n0, 'H': {}}
        if self.ids(c['texto']) != tk:                    # cut in the middle of a letter: keep the whole text
            c['texto'], tk = t, self.ids(t)
            c['tk'], pe = tk, [self.lente.peca(i) for i in tk]
        c['envia'] = c['texto'] + ' e'                    # after the final period it would say nothing and the count in le() would not close; what comes later does not change what came before
        c['n'] = len(self.ids(c['envia']))
        sai, n = [], len(tk) - n0
        quais = range(n) if q.get('quais') is None else [i for i in q['quais'] if 0 <= i < n]
        if q.get('separa_de'):                            # only what comes after the two paths split
            o = self.cam[q['separa_de']]
            k = next((i for i, (x, y) in enumerate(zip(tk[n0:], o['tk'][o['n0']:])) if x != y), n)
            quais = range(k + 1, n)[:int(q.get('ate', 16))]
        for v, j in enumerate(n0 + i for i in quais):
            ln, p, lp = self.logs(self.le(c['envia'], c['n'], j - 1), tk[j])
            H = self.meio(c, pe, j - 1)
            if H is not None:                             # None: the word did not come out of the draw, only its chance is kept
                c['H'][j - n0] = H.reshape(self.C, self.F, -1).mean(1)
            sai.append({'i': j - n0, 'p': pe[j], 'chance': round(float(np.exp(ln[-1])), 4), 'ln': round(float(ln[-1]), 3), 'quer': self.lente.peca(p),
                        'quer_chance': round(float(np.exp(lp)), 4)})
            if q.get('avisa'):
                e = {'ev': 'passo', 'feitos': v + 1, 'de': len(quais)}
                if q.get('desenha') and time.time() > getattr(self, 'prox', 0):       # the lines so far, for the screen; every 2 s so the reading does not slow down
                    e['linhas'] = self._ate_aqui(c, q['nome'])
                    self.prox = time.time() + 2
                print(json.dumps(e), flush=True)
        self.cam[q['nome']] = c
        return {'palavras': sai, 'total': n}

    def placar(self, q):
        c = self.cam[q['nome']]
        r = [(c['tk'][c['n0'] + i], self.logs(self.le(c['envia'], c['n'], c['n0'] + i - 1), c['tk'][c['n0'] + i])) for i in q['palavras']]
        return {'ln': [round(float(x[0][-1]), 4) for _, x in r], 'prefere': [int(x[1] == t) for t, x in r]}       # prefere: the right word is its first choice

    def direcao(self, q):
        """One unit vector per layer, from the right path to the detour, without the part both share. Counts only after the two split."""
        a, b = self.cam[q['desvio']], self.cam[q['certa']]
        ta, tb = a['tk'][a['n0']:], b['tk'][b['n0']:]
        k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        if k >= len(ta) - 1 or k >= len(tb) - 1:
            raise RuntimeError('the right answer is the same as the model\'s: there is no detour to measure')
        A, B = (np.array([h for i, h in sorted(x['H'].items()) if i > k], np.float64) for x in (a, b))
        if not len(A) or not len(B):
            raise RuntimeError('one of the two paths could not be read')
        ma, mb = A.mean(0), B.mean(0)
        g = mb / np.linalg.norm(mb, axis=1, keepdims=True)
        d = ma - mb
        d -= (d * g).sum(1, keepdims=True) * g
        n = np.linalg.norm(d, axis=1, keepdims=True)
        np.save(q['arquivo'], (d / np.maximum(n, 1e-9)).astype(np.float32))
        return {'separa': k, 'distancia': [round(float(x), 3) for x in (n[:, 0] / np.linalg.norm(mb, axis=1))]}

    # ---- the drawing: only math on what was already read

    def _ate_aqui(self, c, nome):
        velho = self.cam.get(nome)
        try:
            self.cam[nome] = c
            if nome == 'certa':
                self.cam.pop('dele', None)
            return self.mapa({})['linhas'] if len(self.cam['certa']['H']) > 2 else []
        except (KeyError, ValueError, StopIteration, np.linalg.LinAlgError):        # without the drawing the reading goes on the same
            return []
        finally:
            if velho is not None:
                self.cam[nome] = velho

    def mapa(self, q):
        """The states already here, in 2 axes per layer. The first axis is the mean difference between the model's path and the right one (the same one
        the pulse edits); the other is what most separates the words in what is left. With "agora", uses the axes that were kept."""
        un = lambda h: h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-9)
        if not q.get('agora') and not (self.cam.get('dele') or {}).get('H'):
            return self._provisorio(un)
        if q.get('agora'):
            z = np.load(q['arquivo'])
            meio, base, toks = z['meio'], z['base'], [('agora', i, h) for i, h in sorted(self.cam[q['agora']]['H'].items())]
        else:
            a, b = self.cam['certa'], self.cam['dele']
            k = next(i for i, (x, y) in enumerate(zip(b['tk'][b['n0']:], a['tk'][a['n0']:])) if x != y)
            toks = [('comum' if i <= k else 'certa', i, h) for i, h in sorted(a['H'].items())] + [('dele', i, h) for i, h in sorted(b['H'].items()) if i > k]
        U = un(np.array([h for _, _, h in toks], np.float64))                                     # word, layer, numbers
        if not q.get('agora'):
            de = np.array([d for d, _, _ in toks])
            meio = U.mean(0)
            X, e1 = U - meio, un(U[de == 'dele'].mean(0) - U[de == 'certa'].mean(0))
            R = X - np.einsum('wcd,cd->wc', X, e1)[:, :, None] * e1
            w, V = np.linalg.eigh(np.einsum('wcd,vcd->cwv', R, R))
            e2 = un(np.einsum('cw,wcd->cd', V[:, :, -1], R))
            p = np.einsum('wcd,cd->wc', R, e2)
            for c in range(1, self.C):                                                            # the sign of the second axis is free: follow the layer before
                if p[:, c] @ p[:, c - 1] < 0:
                    e2[c], p[:, c] = -e2[c], -p[:, c]
            base = np.stack([e1, e2])
            if q.get('arquivo'):                                                                  # no file: a provisional drawing, in the middle of the reading
                np.savez(q['arquivo'], meio=meio.astype(np.float32), base=base.astype(np.float32))
        y = np.einsum('wcd,ecd->wce', U - meio, base)
        nome = {'agora': q.get('agora'), 'dele': 'dele'}
        peca = lambda d, i: self.lente.peca((lambda c: c['tk'][c['n0'] + i])(self.cam[nome.get(d) or 'certa']))
        return {'linhas': [{'de': d, 'i': i, 'w': peca(d, i), 'p': [[round(float(u), 3), round(float(v), 3)] for u, v in l]} for (d, i, _), l in zip(toks, y)]}

    def _provisorio(self, un):
        """Only the right answer was read so far: the 2 axes that most separate the words in each layer, turned to match the layer before and
        the drawing already on the screen."""
        c = self.cam['certa']
        ks = sorted(c['H'])
        X = un(np.array([c['H'][i] for i in ks], np.float64)).transpose(1, 0, 2)
        X = X - X.mean(1, keepdims=True)
        w, V = np.linalg.eigh(X @ X.transpose(0, 2, 1))
        P = V[:, :, ::-1][:, :, :2] * np.sqrt(np.maximum(w[:, ::-1][:, None, :2], 0))
        gira = lambda M: (lambda s: s[0] @ s[2])(np.linalg.svd(M))
        for k in range(1, self.C):
            P[k] = P[k] @ gira(P[k].T @ P[k - 1])
        velho = getattr(self, 'tela', {})
        ja = [n for n, i in enumerate(ks) if i in velho]
        if ja:
            P = P @ gira(np.einsum('cnk,cnj->kj', P[:, ja], np.array([velho[ks[n]] for n in ja]).transpose(1, 0, 2)))
        self.tela = {i: P[:, n] for n, i in enumerate(ks)}
        return {'linhas': [{'de': 'certa', 'i': i, 'w': self.lente.peca(c['tk'][c['n0'] + i]), 'p': [[round(float(u), 3), round(float(v), 3)] for u, v in P[:, n]]} for n, i in enumerate(ks)]}


if __name__ == '__main__':
    import select
    if len(sys.argv) > 2:
        API, PASTA = sys.argv[1:3]
    try:
        M = Leitor()
        print(json.dumps({'ev': 'pronto', 'camadas': M.C}), flush=True)
    except (Exception, SystemExit) as e:
        print(json.dumps({'ev': 'erro', 'msg': getattr(e, 'msg', None) or str(e) or type(e).__name__}, ensure_ascii=False), flush=True)
        os._exit(1)
    while select.select([sys.stdin], [], [], OCIOSO)[0]:
        l = sys.stdin.readline()
        if not l:
            break
        q = json.loads(l)
        try:
            if q['cmd'] not in ('caminho', 'placar', 'direcao', 'mapa'):
                raise RuntimeError('unknown request')
            print(json.dumps({'ev': 'ok', 'r': getattr(M, q['cmd'])(q)}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({'ev': 'erro', 'msg': str(e) or type(e).__name__}, ensure_ascii=False), flush=True)
    os._exit(0)
