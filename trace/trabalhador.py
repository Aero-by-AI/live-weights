"""The path of each word: asks the running model a question and hands over the state of every token, layer by layer, while it answers.
One JSON request per line on the input, one JSON event per line on the output. Only reads the engine's memory, through
layer_reader.py and engine/layer-spy, which the Pulse tab uses too."""
import collections
import glob
import json
import os
import queue
import struct
import sys
import threading
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
import layer_reader as lr
import live_weights as pv
from layer_reader import firme, post, sig

OCIOSO = 900                     # seconds without a question until the memory is given back
_S = threading.Lock()


def diz(ev, **k):
    with _S:
        sys.stdout.write(json.dumps(dict(k, ev=ev), ensure_ascii=False, separators=(',', ':')) + '\n')
        sys.stdout.flush()


def conecta(pid):
    motor, porta = pv.info_motor(pid)
    if motor != 'gufo':
        raise RuntimeError('the loaded model is not running on Gufo: only that engine can be read')
    lr.API = f'http://127.0.0.1:{porta}'


def partes():
    """GGUF files of the running model: the path it was given or, if it runs in a container with other paths, the one seen through its process."""
    pid, modelo, _ = pv.achar_processo()
    return lr._partes(modelo) if os.path.exists(modelo) else pv.arquivos_do_modelo(pid, modelo)


class Lente(lr.Lente):
    """What the model would say if it stopped at each layer: the model's own output applied to the state halfway through."""
    def __init__(self, arqs):
        try:
            super().__init__(arqs[0])
        except FileNotFoundError:                     # a container's files are seen through its process, and the paths kept from the last load died with it
            for g in glob.glob(os.path.join(lr.PASTA, 'cache', glob.escape(os.path.basename(arqs[0])) + '.*.json')):
                os.remove(g)
            super().__init__(arqs[0])

    def __call__(self, h):
        """h: layers x (4 streams * dim). Returns [[word, chance]] per layer and the chance of the final word per layer."""
        N, A, B = self.hc
        f = N.size // self.O.shape[1]
        x = h.reshape(len(h), f, -1)
        x = (x / np.sqrt((x * x).mean(2, keepdims=True) + 1e-6) * N.reshape(f, -1)).reshape(len(h), -1)
        y = x @ A.T / f                                              # the model divides by the number of streams before the gate
        x = (x * sig((y * sig(y)) @ B.T)).reshape(len(h), f, -1).mean(1)
        z = x.astype(np.float32) @ self.O.T
        z -= z.max(1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(1, keepdims=True)
        top = z.argmax(1)
        return [[self.peca(i), round(float(z[k, i]), 3)] for k, i in enumerate(top)], [round(float(v), 3) for v in z[:, top[-1]]]

    def posto(self, h, alvo):
        """(rank of the word among the most likely, chance that a draw at temperature 2 among the top ones gives it). h: state of the last layer."""
        N, A, B = self.hc
        f = N.size // self.O.shape[1]
        x = h.reshape(f, -1)
        x = (x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-6) * N.reshape(f, -1)).reshape(-1)
        y = x @ A.T / f
        z = ((x * sig((y * sig(y)) @ B.T)).reshape(f, -1).mean(0).astype(np.float32) @ self.O.T).astype(np.float64)
        n = int((z >= z[alvo]).sum())
        if n == 1:
            return 1, 1.
        p = np.exp((np.sort(-z)[:n + 3] + z.max()) / -2)
        return n, float(np.exp((z[alvo] - z.max()) / 2) / p.sum())


class Agua:
    """Receives the state of each token, finds the plane that best separates the tokens of the question and projects everything on it, on the spot."""
    def __init__(self, lente):
        self.lente, self.fila, self.corrida, self.livre = lente, collections.deque(), 0, True
        self.ha = threading.Condition()
        threading.Thread(target=self._le, daemon=True).start()

    def nova(self, corrida):
        with self.ha:
            self.corrida, self.i, self.esp, self.base, self.certos, self.vistos, self.falta, self.feito = corrida, 0, [], None, 0, 0, 0, 0
            self.prox = {}
            self.fila.clear()

    def token(self, h, peca, de, esp, cheio):
        """h: layers x dim (mean of the streams); cheio: the whole state, which the lens needs."""
        u = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-9)
        giro = [0.0] + [round(float(v), 1) for v in np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1)))]
        i, self.i = self.i, self.i + 1
        self.esp.append((i, u))
        p, v = self._ponto(u) if self.base is not None else ([], 0)
        diz('tok', corrida=self.corrida, p=p, visto=v, i=i, peca=peca, de=de, giro=giro, esp=esp)
        n = len(self.esp)
        if de == 'inicio' or n >= 3 and (self.base is None or n >= 1.6 * self.feito):
            self._plano()
        with self.ha:
            self.falta += 1
            self.fila.append((self.corrida, i, cheio))
            self.ha.notify()

    def _plano(self):
        """One plane per layer, the one that best separates the tokens in it, turned to match the previous layer's; redone as the answer grows."""
        n = self.feito = len(self.esp)
        U = np.array([u for _, u in (self.esp if n <= 96 else [self.esp[k] for k in np.linspace(0, n - 1, 96).astype(int)])]).transpose(1, 0, 2)
        meio = U.mean(1)
        X = U - meio[:, None]
        w, V = np.linalg.eigh(X @ X.transpose(0, 2, 1))
        B = np.einsum('lnk,lnd->lkd', V[:, :, ::-1][:, :, :2], X)
        B /= np.linalg.norm(B, axis=2, keepdims=True) + 1e-9
        P, ant = X @ B.transpose(0, 2, 1), None
        for c in range(len(B)):
            if ant is not None:
                a, _, b = np.linalg.svd(P[c].T @ ant)
                P[c], B[c] = P[c] @ (a @ b), (a @ b).T @ B[c]
            ant = P[c]
        if self.base is not None:                                  # and the whole stays as close as possible to the drawing already on screen
            velho = (U - self.meio[:, None]) @ self.base.transpose(0, 2, 1)
            a, _, b = np.linalg.svd(np.einsum('lnk,lnj->kj', P, velho))
            B = np.einsum('jk,ljd->lkd', a @ b, B)
        self.meio, self.base = meio, B
        r = [(i, *self._ponto(u)) for i, u in self.esp]
        diz('plano', corrida=self.corrida, i=[x[0] for x in r], p=[x[1] for x in r], visto=[x[2] for x in r])

    def _ponto(self, u):
        d = u - self.meio
        p = np.einsum('ld,lkd->lk', d, self.base)
        return [[round(float(a), 3), round(float(b), 3)] for a, b in p], round(100 * float((p * p).sum() / ((d * d).sum() + 1e-12)))

    def _le(self):
        while True:
            with self.ha:
                while not self.fila or not self.livre:
                    self.ha.wait()
                c, i, h = self.fila.pop()                           # the newest one goes ahead: the screen follows what has just come out
            pal, fim = self.lente(h)
            if c != self.corrida:
                continue
            prox = self.prox.get(i)
            if prox:
                self.vistos += 1
                self.certos += pal[-1][0] == prox
            self.falta -= 1
            diz('lente', corrida=c, i=i, pal=pal, fim=fim, certos=self.certos, vistos=self.vistos)

    def soltar(self, livre):
        with self.ha:
            self.livre = livre
            self.ha.notify()

    def esperar(self, q, faz=lambda: False):
        """Finishes the words of each layer; a new question goes ahead."""
        if self.esp and len(self.esp) > max(2, self.feito):
            self._plano()
        self.soltar(True)
        while (faz() or self.falta) and q.empty():
            time.sleep(.02)


PEDE = {'fam': None, 'quando': 0}      # the piece the "Trace comparison" tab is showing now


def pedidos():
    """Reads the input without blocking: a queue of requests, None when it ends."""
    q = queue.Queue()

    def le():
        for l in sys.stdin:
            try:
                j = json.loads(l)
            except ValueError:
                continue
            if 'toque' in j:
                PEDE.update(fam=j['toque'], quando=time.time())       # does not go in the queue: a queued request interrupts the answer
            else:
                q.put(j)
        q.put(None)
    threading.Thread(target=le, daemon=True).start()
    return q


# ---------------------------------------------------------------- the engine

def achar(pid, inicio):
    """Where the engine keeps the state and the chosen experts. The Pulse tab uses the same file, so gdb attaches once per load for both."""
    os.makedirs(lr.PASTA, exist_ok=True)
    return lr.achar(pid, inicio)


ULTIMA = 5085866842117071      # seed that makes the engine's draw (xorshift64*) land at the end of the list: 0.999999999999999


class Espia(lr.Espia):
    """The middle layers of Qwen4 only reach the memory when the engine computes one token at a time; in a batch, only the last one does."""
    def __init__(self, r, camadas):
        super().__init__(r, camadas)
        self.C, self.f, self.nucleo, self.exp = camadas, r['fluxos'], 8 % os.cpu_count(), []

    def uma(self, linha, corpo):
        """As in layer_reader, and keeps in self.exp the experts of each record: (which, weight)."""
        self.ultimo = linha, corpo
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
            L, self.exp = [], []
            for _ in range(n):
                cam, bom = struct.unpack('2i', self.ler(8))
                self.exp.append((np.frombuffer(self.ler(4 * self.K), '<i4'), np.frombuffer(self.ler(4 * self.K), '<f4')))
                L.append((cam, bom, np.frombuffer(self.ler(4 * self.D), '<f4')))
        return r, k, L

    def repete(self):
        return self.uma(*self.ultimo)

    def outro_nucleo(self):
        """A slow copy misses layer 0, which lasts less: try another core."""
        self.nucleo = (self.nucleo + 7) % os.cpu_count()
        os.sched_setaffinity(self.p.pid, {self.nucleo})

    def token(self, corpo):
        """Repeats the same step until every layer is in whole. The computation is deterministic, so the readings complete each other."""
        tem, vistas = {}, {}
        for v in range(60):
            if v % 12 == 11:
                self.outro_nucleo()
            r, k, L = self.uma(0, corpo)
            # right count = no layer went by unseen; without that the layer number cannot be trusted
            if L and L[-1][0] == self.C - 1 and k == self.C:
                for (cam, bom, h), (i, w) in zip(L, self.exp):
                    if bom and cam not in tem and firme(vistas.setdefault(cam, []), h):
                        tem[cam] = (i, w, h)
            if len(tem) == self.C:
                break
        faltam = [c for c in range(self.C) if c not in tem]
        if len(faltam) > self.C // 4 or self.C - 1 in faltam:
            return r, None, None, faltam
        H = np.empty((self.C, self.D), np.float32)
        cs = sorted(tem)
        for c in range(self.C):
            H[c] = tem[c][2] if c in tem else (tem[max([x for x in cs if x < c] or cs[:1])][2] + tem[min(x for x in cs if x > c)][2]) / 2
        E = [[[int(e), round(float(w), 3)] for e, w in sorted(zip(*tem[c][:2]), key=lambda x: -x[1])] if c in tem else [] for c in range(self.C)]
        return r, H, E, faltam

    def fim(self, texto, linha):
        """Only the last layer, at token `linha` of the text: that is what this engine shows when it reads a question."""
        vistas = []
        for _ in range(8):
            _, _, L = self.uma(linha, {'prompt': texto, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False})
            if L and L[-1][0] == self.C - 1 and L[-1][1] and firme(vistas, L[-1][2]):
                return L[-1][2]

    def escrita(self, antes, ids, j, lente, vezes=20, para=lambda: False):
        """State of the layers at word j, which is already in the text: the engine has to write that word itself.
        With the seed ULTIMA, a draw among the top K always gives the K-th: it is enough to ask for K = rank of the word. The rank computed here
        is about 1% off for rare words, so the neighbours are tried too; a word that does not come out is left unread."""
        nada, peca = (None, None, None, []), lente.peca(ids[j])
        if not peca or '\ufffd' in peca or post('/tokenize', {'content': antes, 'parse_special': True, 'add_special': False})['tokens'] != ids[:j]:
            return nada
        h = self.fim(antes, j - 1)                                    # no cache: the engine keeps the start of the text even after a weight changes
        if h is None:
            return nada
        posto = lente.posto(h, ids[j])[0]
        for v in range(vezes):
            if para():
                break
            k = posto + (v + 1) // 2 * (1 if v % 2 else -1)
            c = {'prompt': antes, 'n_predict': 1, 'cache_prompt': True, 'temperature': 2, 'seed': ULTIMA, 'top_k': k, 'top_p': 1, 'min_p': 0}
            if k > 0 and post('/completion', c).get('content') == peca:
                x = self.token(c)
                return x if x[0].get('content') == peca else nada
        return nada


class Sobre:
    """Touches for the "Trace comparison" tab: only works while it is open (the page says so every few seconds)."""
    def __init__(self, arqs, C, lente):
        self.arqs, self.C, self.lente, self.tq, self.erro, self.pal, self.esp, self.corrida = arqs, C, lente, None, None, [], {}, 0

    def nova(self, corrida):
        self.corrida, self.pal, self.esp = corrida, [], {}
        if self.tq:
            self.tq.nova()
            if PEDE['fam'] == self.tq.fam:
                self._peca()

    def poe(self, i, tok, peca, H, E, falta):
        self.pal.append((i, tok, peca, H, falta))
        self.esp[i] = E

    def _peca(self):
        diz('peca', corrida=self.corrida, fam=self.tq.fam, cam=self.tq.cam, pesada=self.tq.pesada)

    def faz(self, durante=False):
        """One piece of what is missing; returns whether it did anything."""
        fam = PEDE['fam']
        if fam != self.erro:
            self.erro = None
        if not fam or time.time() - PEDE['quando'] > 15 or fam == self.erro:
            return False
        import toque
        try:
            if self.tq is None:
                self.tq = toque.Toque(self.arqs, self.C)
                self.inv = {self.lente.peca(i): i for i in range(len(self.lente.voc) - 1, -1, -1)}
            if self.tq.fam != fam:
                self.tq.escolhe(fam)
                self._peca()
            while len(self.tq.pal) < len(self.pal):
                i, tok, peca, H, falta = self.pal[len(self.tq.pal)]
                self.tq.poe(i, self.inv.get(peca) if tok is None else tok, H, falta)
            f = [] if durante and self.tq.pesada else self.tq.falta()
            f = f[-1:-3:-1] if durante else f if self.tq.pesada else f[:8]
            if f:
                diz('toque', corrida=self.corrida, fam=fam, s=self.tq.faz(f, self.esp))
            return bool(f)
        except toque.SemNuvem:                  # trace/preparar.py is still drawing this piece: try again on the next round
            return False
        except Exception as e:
            self.erro = fam
            diz('toque_erro', corrida=self.corrida, fam=fam, msg=str(e))
            return False


def lugares(t, pe):
    """Where each piece starts in the text. A symbol split into several pieces stays whole in the piece where it starts."""
    ini = [0]
    for j, x in enumerate(pe):
        a = ini[-1]
        if t.startswith(x, a):
            ini.append(a + len(x))
        else:
            y = next((y for y in pe[j + 1:] if '\ufffd' not in y), None)
            k = t.find(y, a) if y else len(t)
            ini.append(len(t) if k < 0 else k)
    return ini


def principal(q):
    pid, _, inicio = pv.achar_processo()
    conecta(pid)
    rota, arqs = achar(pid, inicio), partes()
    lente = Lente(arqs)
    C = lente.camadas
    es, ag = Espia(rota, C), Agua(lente)
    so = Sobre(arqs, C, lente)
    uso = time.time()
    diz('pronto', camadas=C, dim=rota['dim'] // rota['fluxos'], especialistas=1)
    prox = None
    while True:
        try:
            ped = prox or q.get(timeout=.1)
        except queue.Empty:
            if time.time() - uso > OCIOSO:
                return
            if so.faz():
                uso = time.time()
            continue
        prox, uso = None, time.time()
        if ped is None:
            return
        if 'texto' not in ped:
            continue
        ag.nova(ped['corrida'])
        so.nova(ped['corrida'])
        ag.soltar(False)
        t0, perdidos, por, n, H = time.time(), 0, 'limite', 0, None

        def mostra(H, E, falta, tok, peca, de):
            so.poe(ag.i, tok, peca, H, E, falta)
            ag.token(H.reshape(C, rota['fluxos'], -1).mean(1), peca, de, E, H)
        t = post('/apply-template', {'messages': [{'role': 'user', 'content': ped['texto']}], 'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False}})['prompt']
        tk = post('/tokenize', {'content': t, 'parse_special': True, 'add_special': False})['tokens']
        pe = [lente.peca(i) for i in tk]
        ini = lugares(t, pe)
        a0 = t.find(ped['texto'].strip())
        a1 = a0 + len(ped['texto'].strip())
        corpo = lambda p, c: {'prompt': p, 'n_predict': 1, 'temperature': 0, 'cache_prompt': c}
        # the question: each token is read as the last one of a text that ends in it
        da = [j for j in range(1, len(tk) - 1) if ini[j + 1] > a0 and ini[j] < a1]
        diz('frase', corrida=ped['corrida'], pecas=[t[ini[j]:ini[j + 1]] for j in da])      # the page shows the whole question, read or not
        pj = {j: k for k, j in enumerate(da)}
        if len(da) > 24:
            diz('corte', corrida=ped['corrida'], mostra=24, de=len(da))
        raras = []
        for j in [*da[-24:], len(tk) - 1]:
            if not q.empty():
                break
            _, H, E, falta = es.escrita(t[:ini[j]], tk, j, lente)
            if H is None:
                perdidos += 1
                if j in pj:
                    raras.append(j)
                continue
            if j in pj:
                diz('lugar', corrida=ped['corrida'], i=ag.i, k=pj[j])
            mostra(H, E, falta, tk[j], pe[j], 'pergunta' if j in pj else 'inicio')
            so.faz(True)
            n += 1
        txt, pulou = t, H is None                                     # without the end of the question, the opening word checks no reading
        if q.empty():
            post('/completion', corpo(t, False))
        for _ in range(ped['max']):
            if not q.empty():
                break
            # this step returns the word and, right after it, the engine already computes its path
            r, H, E, falta = es.token(corpo(txt, True))
            if r.get('stopped_eos') or not r['content']:
                por = 'fim'
                break
            txt += r['content']
            ag.prox[ag.i - 1] = r['content'] if not pulou else None
            pulou = H is None
            if H is None:
                perdidos += 1
                continue
            mostra(H, E, falta, None, r['content'], 'resposta')
            so.faz(True)
            n += 1
        if not q.empty():
            por, prox = 'parado', q.get()
        elif not n:
            diz('erro', corrida=ped['corrida'], msg='the model was busy with another request and the reading failed; try again')
        seg = time.time() - t0
        if prox is None:
            diz('escrito', corrida=ped['corrida'], por=por, tokens=n, seg=round(seg, 1), perdidos=perdidos)
            ate = time.time() + 45                                   # rare words of the question take long: they are left for after the answer
            for j in raras:
                if not q.empty() or time.time() > ate:
                    break
                _, H, E, falta = es.escrita(t[:ini[j]], tk, j, lente, 400, lambda: not q.empty() or time.time() > ate)
                if H is not None:
                    diz('lugar', corrida=ped['corrida'], i=ag.i, k=pj[j])
                    mostra(H, E, falta, tk[j], pe[j], 'pergunta')
                    n, perdidos = n + 1, perdidos - 1
            ag.esperar(q, so.faz)
        diz('fim', corrida=ped['corrida'], por=por, tokens=n, perdidos=perdidos, seg=round(seg, 1), certos=ag.certos, vistos=ag.vistos)


if __name__ == '__main__':
    try:
        principal(pedidos())
    except Exception as e:
        diz('erro', msg=str(e) if isinstance(e, RuntimeError) else f'{type(e).__name__}: {e}')
    os._exit(0)
