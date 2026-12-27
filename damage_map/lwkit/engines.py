"""What an app needs from a running model, and two things that offer it.

    tensors()                      -> {name: {dims, type, bytes, n}} of the weights the engine holds
    read(name, start=0, size=None) -> raw bytes of a tensor as they are in the engine's memory now
    write(name, data, start=0)     -> overwrite raw bytes in the engine's memory (the file on disk is never written)
    ask(prompt)                    -> {'text': answer, 'logprob': of the answer, 'top': {token: logprob}}
    source(name)                   -> {'file', 'pos'}: where this tensor's bytes are in the file the engine loaded
    identity()                     -> changes whenever the model is loaded again (a reload brings the file's weights back)
    hold(who, what) / release()    -> one job at a time on the weights

ToyEngine   a small model computed with numpy from a GGUF held in memory. Its answers really depend on the weights, so a
            whole app can be tested end to end on any machine, with no GPU and no root.
PanelEngine the real thing, with the live-weights panel doing every write (its lock, its ledger, its closed port). Use this
            one whenever the panel is running.
LiveEngine  the real thing: live-weights attached to a running engine (Linux, root). Raw bytes go straight to the GPU-mapped
            memory; questions go to the engine's own HTTP API.
"""
import json
import os
import sys
import signal
import urllib.error
import urllib.request
import zlib

import numpy as np

from . import gguf_io


class EngineError(Exception):
    pass


class Engine:
    """Shared behaviour: bounds are checked here so both engines refuse the same mistakes."""
    name = 'engine'

    def tensors(self):
        raise NotImplementedError

    def _check(self, name, start, size):
        t = self.tensors().get(name)
        if t is None:
            raise EngineError(f'The engine has no tensor called "{name}".')
        if start < 0 or size < 0 or start + size > t['bytes']:
            raise EngineError(f'"{name}" has {t["bytes"]} bytes; {size} bytes at {start} do not fit.')
        return t

    def identity(self):
        """What tells this loaded model apart from any other load. A journal written under one identity is void under another."""
        return None

    def settle(self):
        """Makes every write done so far real. Engines that write at once have nothing to do."""
        return None

    def hold(self, who, what=''):
        return None

    def release(self):
        return None


# ---------- toy engine ----------

def toy_token(word, vocab):
    """Word -> token number. Known words keep their place; unknown ones fall on a fixed place by their checksum."""
    return vocab.index(word) if word in vocab else zlib.crc32(word.encode()) % len(vocab)


class ToyEngine(Engine):
    """Residual toy model: x = mean of the word embeddings; each layer adds tanh(W x); the answer is the row of
    output.weight that matches x best. Layers are the tensors named blk.<i>.<anything>, applied in order of i then name."""
    name = 'toy'

    def __init__(self, path):
        g = gguf_io.read_gguf(path)
        self.path = path
        self.info = g['tensors']
        self.vocab = str(g['meta'].get('toy.vocab', '')).split()
        self.mem = {n: bytearray(gguf_io.raw(t)) for n, t in self.info.items()}
        self.asked = 0
        self.held = None
        self.load = 0        # tests raise it to stand for "the model was loaded again"

    def tensors(self):
        return {n: {'dims': t['dims'], 'type': t['type'], 'bytes': t['bytes'], 'n': t['n']} for n, t in self.info.items()}

    def read(self, name, start=0, size=None):
        t = self.info.get(name) or self._check(name, 0, 0)
        size = t['bytes'] - start if size is None else size
        self._check(name, start, size)
        return bytes(self.mem[name][start:start + size])

    def write(self, name, data, start=0):
        self._check(name, start, len(data))
        self.mem[name][start:start + len(data)] = data

    def source(self, name):
        t = self.info[name]
        return {'file': t['file'], 'pos': t['pos']}

    def identity(self):
        return ['toy', os.path.abspath(self.path), self.load]

    def _matrix(self, name):
        t = self.info[name]
        return gguf_io.numbers(t, bytes(self.mem[name])).reshape(t['dims'][::-1])

    def layers(self):
        def key(n):
            p = n.split('.')
            return (int(p[1]), n)
        return sorted((n for n in self.info if n.startswith('blk.')), key=key)

    def state(self, prompt, upto=None):
        """The vector that reaches output.weight (or the one after `upto` layers)."""
        E = self._matrix('token_embd.weight')
        ids = [toy_token(w, self.vocab) for w in prompt.lower().split()] or [0]
        x = E[ids].mean(0)
        for n in self.layers()[:upto]:
            x = x + np.tanh(self._matrix(n) @ x)
        return x

    def ask(self, prompt):
        self.asked += 1
        z = self._matrix('output.weight') @ self.state(prompt)
        z = z - z.max()
        lp = z - np.log(np.exp(z).sum())
        best = int(lp.argmax())
        words = self.vocab or [str(i) for i in range(len(lp))]
        return {'text': words[best], 'logprob': float(lp[best]), 'top': {words[i]: float(lp[i]) for i in range(len(lp))}}

    def hold(self, who, what=''):
        if self.held:
            raise EngineError(f'The weights are in use by {self.held}.')
        self.held = who

    def release(self):
        self.held = None


def make_toy(path, layers=6, width=32, seed=0, types=('F32', 'Q8_0'), strength=1.0,
             vocab='egg house paris blue seven dog red four london cat green nine rome bird white two'):
    """Writes a toy model GGUF. Layer i gets two matrices (attn and ffn), in the given storage types by turns."""
    rng = np.random.default_rng(seed)
    words = vocab.split()
    tensors = {'token_embd.weight': (rng.normal(0, 1, (len(words), width)), 'F32')}
    k = 0
    for i in range(layers):
        for part in ('attn', 'ffn'):
            tensors[f'blk.{i}.{part}.weight'] = (rng.normal(0, strength / np.sqrt(width), (width, width)), types[k % len(types)])
            k += 1
    tensors['output.weight'] = (rng.normal(0, 1, (len(words), width)), 'F32')
    return gguf_io.write_gguf(path, tensors, {'toy.vocab': vocab, 'general.name': 'toy'})


# ---------- live engine ----------

class LiveEngine(Engine):
    """live-weights as a library, writing the GPU memory itself. Needs Linux, root, and the live-weights folder.
    Only for an engine with NO live-weights panel on it: two programs on the GPU memory at once swap bytes, and nothing
    closes the model's port while a weight is edited. With the panel running this refuses to start: use PanelEngine."""
    name = 'live'

    def __init__(self, folder=None, pid=None, panel='http://127.0.0.1:8198', key_file='/etc/pesos-vivo/pesos-dono.chave'):
        folder = folder or os.environ.get('LIVE_WEIGHTS_DIR')
        if not folder or not os.path.exists(os.path.join(folder, 'live_weights.py')):
            raise EngineError('Set LIVE_WEIGHTS_DIR to the folder that has live_weights.py.')
        if os.name != 'posix' or os.geteuid() != 0:
            raise EngineError('The live engine needs Linux and root (it writes the memory of another process).')
        try:
            urllib.request.urlopen(panel + '/', timeout=3)
            running = True
        except Exception:
            running = False
        if running:
            raise EngineError('The live-weights panel is running on this machine: use "--engine panel", so the panel does the writes.')
        sys.path.insert(0, folder)
        import live_weights as lw
        self.lw = lw
        try:
            self.s = lw.Sessao(pid, escrever=True)
        except SystemExit as e:
            raise EngineError(getattr(e, 'msg', 'live-weights could not attach to the engine.'))
        if self.s.est.get('carregando'):
            raise EngineError('The engine is still loading the model. Try again in a moment.')
        self.api = f'http://127.0.0.1:{self.s.porta}' if self.s.porta else 'http://127.0.0.1:8091'
        self.panel, self.key_file, self.model_id, self.held = panel, key_file, None, False

    def tensors(self):
        # live-weights sizes a tensor by the distance to the next one, padding included: use the exact size when known
        out = {}
        for n, t in self.s.tensores.items():
            if n in self.s.ende:
                exact = gguf_io.exact_bytes(t['tipo'], t['n'])
                out[n] = {'dims': t['dims'], 'type': t['tipo'], 'bytes': min(t['bytes'], exact or t['bytes']), 'n': t['n']}
        return out

    def read(self, name, start=0, size=None):
        t = self._check(name, start, 0)
        size = t['bytes'] - start if size is None else size
        self._check(name, start, size)
        return self.s.mem.ler(self.s.ende[name] + start, size)

    def write(self, name, data, start=0):
        self._check(name, start, len(data))
        try:
            self.s.mem.gravar(self.s.ende[name] + start, data)
        except SystemExit as e:
            raise EngineError(getattr(e, 'msg', 'write refused'))

    def source(self, name):
        t = self.s.tensores[name]
        return {'file': t['arq'], 'pos': t['pos']}

    def identity(self):
        return ['live', self.s.pid, str(self.s.inicio), str(self.s.modelo)]

    def _post(self, url, body, headers=None, timeout=600):
        req = urllib.request.Request(url, json.dumps(body).encode(), dict({'Content-Type': 'application/json'}, **(headers or {})))
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    def ask(self, prompt, max_tokens=24):
        if self.model_id is None:
            self.model_id = json.load(urllib.request.urlopen(self.api + '/v1/models', timeout=30))['data'][0]['id']
        r = self._post(self.api + '/v1/chat/completions', {
            'model': self.model_id, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 7,
            'max_tokens': max_tokens, 'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 20})
        c = r['choices'][0]
        toks = ((c.get('logprobs') or {}).get('content') or [])
        first = toks[0] if toks else {}
        return {'text': (c['message'].get('content') or '').strip(),
                'logprob': float(sum(t['logprob'] for t in toks)) if toks else 0.0,
                'top': {t['token']: float(t['logprob']) for t in first.get('top_logprobs', [])}}

    def hold(self, who, what=''):
        return None

    def release(self):
        return None


# ---------- live engine, through the live-weights panel ----------

class _WaitToStop:
    """While the panel is writing weights, a request to stop (Ctrl+C, kill) waits: it is delivered when the write has ended,
    so the program never walks away from a tensor that is half written."""

    def __enter__(self):
        self.got, self.old = [], {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self.old[sig] = signal.signal(sig, lambda n, f: self.got.append((n, f)))
            except (ValueError, OSError):        # not the main thread: whoever started this handles the stop
                pass
        return self

    def __exit__(self, kind, *_):
        for sig, h in self.old.items():
            signal.signal(sig, h)
        if kind is None:                         # an error already on its way out ends the work by itself
            for n, f in self.got:
                h = self.old.get(n)
                if callable(h):
                    h(n, f)
                elif h != signal.SIG_IGN:
                    raise SystemExit(128 + n)


class PanelEngine(Engine):
    """The real thing when the live-weights panel is running: every write is done BY the panel, never beside it.

    Why not write the memory ourselves: the panel is the one reader and writer of the GPU memory (two programs on it at
    once swap bytes), it closes the model's port to everyone else while a weight differs from the file, and it keeps the
    ledger of what is edited. So a write here becomes an edit file (memory XOR file, per tensor) that the panel loads,
    and putting bytes back becomes the panel's own restore. Questions go straight to the model's port, which only root
    reaches while weights are edited: run this as root on the machine of the panel.

    Writes are gathered and sent when they are needed: at the next ask(), at settle() and at release().
    read() answers from what the engine holds or is about to hold; it never touches GPU memory."""
    name = 'panel'

    def __init__(self, folder=None, panel='http://127.0.0.1:8198', key_file=None, api=None, ask=None, recover=False):
        self.folder = folder or os.environ.get('LIVE_WEIGHTS_DIR')
        if not self.folder:
            raise EngineError('Set LIVE_WEIGHTS_DIR to the folder the live-weights panel runs from.')
        self.panel = panel.rstrip('/')
        self._call, self._asker = api or self._http, ask
        self.key = None
        if api is None:
            for p in ([key_file] if key_file else []) + [os.environ.get('LIVE_WEIGHTS_KEY'), '/etc/pesos-vivo/pesos-dono.chave']:
                if p and os.path.exists(p):
                    with open(p) as f:
                        self.key = f.read().strip()
                    break
            if not self.key:
                raise EngineError('The owner key of the panel could not be read. Run as root, or set LIVE_WEIGHTS_KEY to its file.')
        st = self._api('estado')
        # tensors the panel already shows as edited: a normal run refuses to start over them; a recovery run (after a run
        # that died) is there to put them back, so it takes them as its own
        self.stale = {e['nome'] if isinstance(e, dict) else e for e in st.get('editados') or []}
        if self.stale and not recover:
            raise EngineError(f'{len(self.stale)} tensor(s) are edited in the panel right now. Not entering: restore them first '
                              '(the restore command of the app with "--engine panel:recover", or Restore all in the panel).')
        self.pid, self.port, self.model = st['pid'], st.get('porta') or 8091, st['modelo']
        self.sizes, self.info = {}, {}
        on_disk = {}
        for part in self._model_files():
            on_disk.update(gguf_io.read_gguf(part)['tensors'])
        for row in self._api('tensores')['tensores']:
            name, located, effect = row[0], row[4] is not None, row[8] if len(row) > 8 else None
            # no address = not in GPU memory; effect False = the engine does not use these bytes; the router's address is a
            # scratch area the engine reuses
            if name in on_disk and located and effect is not False and 'ffn_gate_inp.' not in name:
                self.info[name] = on_disk[name]
                self.sizes[name] = int(row[3])               # the panel's own size (it may count the padding after the tensor)
        self.cur, self.pending, self.wrote, self.held, self.model_id = {}, {}, False, False, None

    # --- talking to the panel
    def _http(self, route, body, timeout=900):
        req = urllib.request.Request(f'{self.panel}/api/{route}', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', 'X-Pesos-Dono': self.key})
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            text = e.read().decode('utf-8', 'replace')
            try:
                return json.loads(text)
            except ValueError:
                return {'erro': text[:300] or str(e)}

    def _api(self, route, **body):
        r = self._call(route, body)
        if isinstance(r, dict) and r.get('erro'):
            raise EngineError(f'The panel refused "{route}": {r["erro"]}')
        return r

    def _model_files(self):
        """The GGUF the engine loaded, with every part when it is split in -00001-of-0000N files."""
        import glob
        import re
        if self._call != self._http:
            return [self.model]
        with open(f'/proc/{self.pid}/cmdline', 'rb') as f:
            args = f.read().decode('utf-8', 'replace').split('\0')
        first = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ('--model', '-m')), None)
        if not first or os.path.basename(first) != os.path.basename(self.model):
            raise EngineError('The model file of the engine could not be found from its command line.')
        m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', first)
        return sorted(glob.glob(f'{m.group(1)}-?????-of-{m.group(2)}.gguf')) if m else [first]

    # --- the engine interface
    def tensors(self):
        return {n: {'dims': t['dims'], 'type': t['type'], 'bytes': t['bytes'], 'n': t['n']} for n, t in self.info.items()}

    def source(self, name):
        t = self.info[name]
        return {'file': t['file'], 'pos': t['pos']}

    def identity(self):
        return ['panel', self.pid, str(self.model)]

    def read(self, name, start=0, size=None):
        t = self._check(name, start, 0)
        size = t['bytes'] - start if size is None else size
        self._check(name, start, size)
        held = self.pending.get(name, self.cur.get(name))
        return gguf_io.raw(self.info[name], start, size) if held is None else bytes(held[start:start + size])

    def write(self, name, data, start=0):
        self._check(name, start, len(data))
        buf = self.pending.get(name)
        if buf is None:
            buf = self.pending[name] = bytearray(self.cur[name] if name in self.cur else gguf_io.raw(self.info[name]))
        buf[start:start + len(data)] = data

    def settle(self):
        """Sends the gathered writes to the panel: one edit file for the tensors that now differ from the model file, and
        the panel's restore for the ones that are back to it."""
        import zipfile
        if not self.pending:
            return
        with _WaitToStop():
            self._settle()

    def _settle(self):
        import zipfile
        load, back = {}, []
        for name, buf in self.pending.items():
            if bytes(buf) == gguf_io.raw(self.info[name]):
                if name in self.cur or name in self.stale:
                    back.append(name)
            elif self.cur.get(name) != bytes(buf):
                load[name] = bytes(buf)
        for name in back:
            self._api('restaurar', t=name)
            self.cur.pop(name, None)
            self.stale.discard(name)
        if load:
            self.wrote = True
            edit = f'lwkit_{os.getpid()}'
            path = os.path.join(self.folder, 'edicoes', edit + '.pvz')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            man = {'modelo': os.path.basename(self.model), 'criado': 'lwkit', 'tensores': []}
            try:
                with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
                    for i, (name, new) in enumerate(load.items()):
                        x = np.bitwise_xor(np.frombuffer(new, 'u1'), np.frombuffer(gguf_io.raw(self.info[name]), 'u1')).tobytes()
                        x += bytes(max(0, self.sizes[name] - len(x)))        # the padding the panel counts stays as in the file
                        z.writestr(f't{i}', zlib.compress(x, 1))
                        man['tensores'].append({'nome': name, 'bytes': self.sizes[name], 'tipo': self.info[name]['type'],
                                                'arquivo': f't{i}', 'notas': ['lwkit']})
                    z.writestr('manifesto.json', json.dumps(man))
                self._api('carregar', nome=edit)
            except BaseException:
                # the panel may have written part of it without listing the tensor as edited: put every one of them back
                # now, and keep as "still to restore" the ones the panel could not put back
                for name in load:
                    self.stale.add(name)
                    try:
                        self._api('restaurar', t=name)
                    except Exception:
                        continue
                    self.cur.pop(name, None)
                    self.stale.discard(name)
                raise
            finally:
                if os.path.exists(path):
                    os.remove(path)
            self.cur.update(load)
        self.pending.clear()
        edited = {e['nome'] if isinstance(e, dict) else e for e in self._api('estado').get('editados') or []}
        if edited != set(self.cur) | self.stale:
            raise EngineError('The panel\'s list of edited tensors is not the one expected: '
                              f'panel {sorted(edited)[:6]}, expected {sorted(self.cur)[:6]}.')

    def ask(self, prompt, max_tokens=24):
        self.settle()
        if self._asker:
            return self._asker(prompt)
        api = f'http://127.0.0.1:{self.port}'
        try:
            if self.model_id is None:
                self.model_id = json.load(urllib.request.urlopen(api + '/v1/models', timeout=60))['data'][0]['id']
            req = urllib.request.Request(api + '/v1/chat/completions', json.dumps({
                'model': self.model_id, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 7,
                'max_tokens': max_tokens, 'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True,
                'top_logprobs': 20}).encode(), {'Content-Type': 'application/json'})
            c = json.load(urllib.request.urlopen(req, timeout=300))['choices'][0]
        except Exception as e:                   # a damaged model can make the engine refuse: that is a wrong answer, not a crash
            return {'text': f'[engine error: {str(e)[:80]}]', 'logprob': -1e9, 'top': {}, 'error': True}
        toks = ((c.get('logprobs') or {}).get('content') or [])
        return {'text': (c['message'].get('content') or '').strip(),
                'logprob': float(sum(t['logprob'] for t in toks)) if toks else 0.0,
                'top': {t['token']: float(t['logprob']) for t in (toks[0].get('top_logprobs', []) if toks else [])}}

    def hold(self, who, what=''):
        self._api('reserva', pid=os.getpid(), quem=who, oque=what)
        self.held = True

    def release(self):
        """Sends what is left, checks that the panel shows nothing edited beyond what was meant to stay, and lets go."""
        try:
            self.settle()
        finally:
            if self.held:
                self._api('reserva', pid=os.getpid(), soltar=1)
                self.held = False

    def check_memory(self, edge=65536):
        """The first and last bytes of every tensor the panel holds, read from GPU memory and compared with the model file
        (or with what this engine wrote). Returns the names that differ. Reads memory directly, so call it only while
        holding the weights and with nothing else working on them. Needs root."""
        sys.path.insert(0, self.folder)
        import live_weights as lw
        s = lw.Sessao(None)
        bad = []
        for name, t in self.info.items():
            if name not in s.ende:
                continue
            for p in {0, max(0, t['bytes'] - edge)}:
                k = min(edge, t['bytes'] - p)
                if s.mem.ler(s.ende[name] + p, k) != self.read(name, p, k):
                    bad.append(name)
                    break
        os.close(s.mem.fd)
        return bad


def open_engine(spec):
    """'toy:PATH' -> ToyEngine on that GGUF. 'panel' -> PanelEngine (the live-weights panel does the writes; use this one
    whenever the panel is running). 'live' or 'live:PID' -> LiveEngine (writes the memory itself; only with no panel)."""
    if spec.startswith('toy:'):
        return ToyEngine(spec[4:])
    if spec in ('panel', 'panel:recover'):
        return PanelEngine(recover=spec.endswith(':recover'))
    if spec == 'live' or spec.startswith('live:'):
        return LiveEngine(pid=int(spec[5:]) if spec.startswith('live:') else None)
    raise EngineError('Engine must be "toy:PATH", "panel" ("panel:recover" for the restore command), or "live" / "live:PID".')
