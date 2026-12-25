#!/usr/bin/env python3
"""A stand-in for the patched engine: the same files and HTTP routes, no GPU and no model.

  GUFO_TAP_DIR=$PWD/control python3 fake_engine.py serve --port 8193

It follows PROTOCOL.md closely enough to run breakpoint_test.py and the Debugger tab. The "model" is a toy recurrence whose words mean
nothing: a pass here proves the protocol and the client, not the engine."""
import argparse
import hashlib
import json
import os
import re
import select
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HEADER = struct.Struct('<8sIIQQQqIIIIiIIIIiIIfI')
WORDS = [' ' + a + b for a in 'ba ce di fo gu la me ni'.split() for b in 'ra se ti no lu ka'.split()]
VERBS = 'edit', 'step', 'continue', 'detach'
OPS = 'off', 'capture', 'replace', 'add', 'scale'


def noise(*key, size):
    seed = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], 'little')
    return np.random.default_rng(seed).normal(size=size).astype('<f4')


class Refused(Exception):
    pass


class Tap:
    """The control directory, as the engine sees it."""

    def __init__(self, directory, layers, streams, dim):
        self.dir, self.layers, self.streams, self.dim = directory, layers, streams, dim
        self.now, self.text, self.error = {'op': 'off', 'stops': set(), 'wait': 300, 'seq': 0}, None, ''
        self.event = self.passes = self.stops = self.edits = 0
        self.held = self.step = self.finished = False
        os.makedirs(directory, exist_ok=True)
        for name in ('command', 'event', 'events.log', 'alive', 'stop.bin', 'control', 'capture.bin', 'capture.log', 'inject.bin'):
            if os.path.exists(self.path(name)):
                os.remove(self.path(name))
        self.status()

    def path(self, name):
        return os.path.join(self.dir, name)

    def write(self, name, data):
        with open(self.path(name + '.tmp'), 'wb') as f:
            f.write(data)
        os.replace(self.path(name + '.tmp'), self.path(name))

    def fields(self, name):
        try:
            text = open(self.path(name), encoding='utf-8').read()
        except OSError:
            return {}, ''
        return dict(line.partition(' ')[::2] for line in text.splitlines()), text

    def status(self):
        self.write('status', (f'enabled 1\nlayers {self.layers}\nstreams {self.streams}\nhc_dim {self.dim}\nseq {self.now["seq"]}\nerror {self.error}\n'
                              f'held {int(self.held)}\nstops {self.stops}\nheld_edits {self.edits}\nalive 1\n').encode())

    def inject(self):
        try:
            data = open(self.path('inject.bin'), 'rb').read()
        except OSError:
            data = b''
        if len(data) != 4 * self.dim:
            raise Refused(f'inject.bin must hold exactly {self.dim} float32')
        return np.frombuffer(data, '<f4')

    def request(self, q):
        """The part shared by `control` and an `edit` command."""
        op = q.get('op', '')
        if op not in OPS:
            raise Refused('control: op must be off, capture, replace, add or scale')
        if op in ('add', 'scale') and 'alpha' not in q:
            raise Refused('control: this op needs an alpha')
        if op in OPS[2:] and 'layer' not in q:
            raise Refused('control: this op needs a layer')
        mask = int(q.get('streams', (1 << self.streams) - 1))
        if not 0 < mask < 1 << self.streams:
            raise Refused('control: streams is out of range')
        return {'op': op, 'layer': int(q.get('layer', -1)), 'mask': mask, 'alpha': float(q.get('alpha', 1)),
                'vector': self.inject() if op in ('replace', 'add') else None}

    def poll(self):
        """Read at the start of every pass; a new seq applies it."""
        q, text = self.fields('control')
        if not text.endswith('\n') or text == self.text or 'seq' not in q or 'op' not in q or int(q['seq']) == self.now['seq']:
            return
        self.text, self.error = text, ''
        new = {'op': 'off', 'stops': set(), 'wait': 300}
        try:
            new = {**self.request(q), 'stops': set(), 'wait': int(q.get('wait', 300)), 'pos': int(q.get('pos', -1)), 'phase': q.get('phase', 'any'),
                   'capture': q['op'] == 'capture' or q.get('capture') == '1', 'log': q.get('log') == '1'}
            stop = q.get('stop')
            if stop == 'all':
                new['stops'] = set(range(self.layers))
            elif stop is not None:
                if not re.fullmatch(r'\d+(,\d+)*', stop) or max(map(int, stop.split(','))) >= self.layers:
                    raise Refused('control: stop must be all or boundaries like 3,20')
                new['stops'] = {int(x) for x in stop.split(',')}
        except Refused as e:
            self.error, new = str(e), {'op': 'off', 'stops': set(), 'wait': 300}
        self.now = {**new, 'seq': int(q['seq'])}
        self.step, self.finished = self.step and bool(self.now['stops']), False
        if self.now.get('log'):
            open(self.path('capture.log'), 'wb').close()
        self.status()

    def record(self, H, before, p, applied):
        q = self.now
        return HEADER.pack(b'GUFOTAP\0', 1, HEADER.size, q['seq'], self.passes, 1, p['position'], int(p['phase'] == 'generation'), 3, p['row'], p['rows'],
                           p['token'], self.layers, self.dim, self.streams, int(applied), q.get('layer', -1), OPS.index(q['op']), q.get('mask', 15),
                           q.get('alpha', 0), 0) + H.tobytes() + before.tobytes()

    def edit(self, row, q):
        width = self.dim // self.streams
        for i in range(self.streams):
            if q['mask'] >> i & 1:
                s = slice(i * width, (i + 1) * width)
                with np.errstate(over='ignore'):
                    row[s] = {'replace': lambda: q['vector'][s], 'scale': lambda: row[s] * np.float32(q['alpha']),
                              'add': lambda: row[s] + np.float32(q['alpha']) * q['vector'][s]}[q['op']]()

    def announce(self, kind, reason, layer, p, error=''):
        self.event += 1
        lines = [f'id {self.event}', f'kind {kind}', f'reason {reason}', f'error {error}', f'seq {self.now["seq"]}', f'layer {layer}', f'position {p["position"]}',
                 f'phase {p["phase"]}', f'token {p["token"]}', f'pass {self.passes}', 'session 1', f'wait {self.now["wait"]}', f'time_ms {int(time.time() * 1000)}']
        with open(self.path('events.log'), 'a', encoding='utf-8') as f:
            f.write('\t'.join(lines) + '\n')
        self.write('event', ('\n'.join(lines) + '\n').encode())

    def alive(self):
        try:
            return os.stat(self.path('alive')).st_mtime_ns
        except OSError:
            return 0

    def command(self):
        """The command that answers the current event, or None once `wait` runs out. Touching `alive` starts the wait again."""
        end, alive = time.monotonic() + self.now['wait'], self.alive()
        while time.monotonic() < end:
            if self.alive() != alive:
                end, alive = time.monotonic() + self.now['wait'], self.alive()
            q, text = self.fields('command')
            if text.endswith('\n') and q.get('id') == str(self.event) and 'do' in q:
                return q
            time.sleep(.002)
        return None

    def hold(self, H, layer, p):
        reason, error, self.step = 'step' if self.step and layer not in self.now['stops'] else 'breakpoint', '', False
        self.stops += 1
        while True:
            self.write('stop.bin', self.record(H, np.zeros(0, '<f4'), p, False))
            self.held = True
            self.status()
            self.announce('stop', reason, layer, p, error)
            q = self.command()
            self.held, error = False, ''
            if q is None:
                self.finished = True
                self.announce('timeout', 'no command', layer, p)
                break
            if q['do'] in VERBS[1:]:
                self.step, self.finished = q['do'] == 'step', q['do'] == 'detach'
                self.announce('run', q['do'], layer, p)
                break
            reason = 'refused'
            try:
                if q['do'] != 'edit':
                    raise Refused('command: do must be edit, step, continue or detach')
                if 'op' not in q:
                    raise Refused('command: edit needs an op')
                if q['op'] in OPS[:2]:
                    raise Refused('command: edit needs replace, add or scale')
                row = H[layer].copy()
                self.edit(row, self.request({**q, 'layer': layer}))
                if not np.isfinite(row).all():
                    raise Refused('command: the edit gives a value that is not finite')
            except Refused as e:
                error = str(e)
                continue
            H[layer], reason = row, 'edited'
            self.edits += 1
        self.status()


class Model:
    """Each layer adds noise that depends on the words so far. What the last layer ends with picks the next word and leaks into the passes after
    it, so an edit changes the answer and an untouched stop does not."""

    def __init__(self, tap, delay):
        self.tap, self.delay, self.lock = tap, delay, threading.Lock()
        self.out = noise('output', size=(len(WORDS), tap.dim))

    def forward(self, words, first, memory, gone):
        """One pass over the words from `first` on. A prompt is a single pass: the row looked at is the control's `pos`, or else the last."""
        t = self.tap
        t.poll()
        t.passes += 1
        q, last = t.now, len(words) - 1
        phase = 'generation' if first else 'prompt'
        chosen = q.get('phase', 'any') in ('any', phase)
        look = last if q.get('pos', -1) < 0 else q['pos']
        for at in range(first, last + 1):
            p = {'position': at, 'phase': phase, 'token': len(words[at]), 'row': at - first, 'rows': last - first + 1}
            H, before, applied = np.zeros((t.layers, t.dim), '<f4'), np.zeros(t.dim, '<f4'), False
            here = noise('word', at, words[at], size=(t.layers, 64))
            for layer in range(t.layers):
                H[layer] = (H[layer - 1] * np.float32(.97) if layer else memory) + np.resize(here[layer], t.dim)
                if not t.finished and (at == look and chosen and layer in q['stops'] or t.step and at == last):
                    t.hold(H, layer, p)
                if at == look and chosen and q['op'] in OPS[2:] and layer == q['layer']:
                    before, applied = H[layer].copy(), True
                    t.edit(H[layer], q)
                if at == last:
                    if gone():
                        raise ConnectionError
                    time.sleep(self.delay)
            if at == look and chosen and q.get('capture'):
                data = t.record(H, before, p, applied)
                t.write('capture.bin', data)
                if q['log']:
                    with open(t.path('capture.log'), 'ab') as f:
                        f.write(data)
            memory = np.float32(.5) * memory + np.float32(.1) * H[-1]
        z = (self.out @ H[-1]).astype(np.float64) / np.sqrt(t.dim)
        z -= z.max()
        return memory, z - np.log(np.exp(z).sum())

    def answer(self, prompt, n, gone):
        words, memory, first = re.findall(r'\s*\S+', prompt) or [' '], np.zeros(self.tap.dim, '<f4'), 0
        with self.lock:
            for i in range(n + 1):
                memory, logp = self.forward(words, first, memory, gone)
                first = len(words)
                if i < n:                                                # like the engine, one more pass after the last word
                    words.append(WORDS[int(logp.argmax())])
                    yield words[-1], logp


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, code=200):
        body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def gone(self):
        ready, _, _ = select.select([self.connection], [], [], 0)
        return bool(ready) and self.connection.recv(1, socket.MSG_PEEK) == b''

    def do_GET(self):
        self.reply({'data': [{'id': 'fake'}]} if self.path == '/v1/models' else {'error': 'not found'}, 200 if self.path == '/v1/models' else 404)

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        chat = self.path.endswith('/chat/completions')
        prompt = q['messages'][-1]['content'] if chat else q['prompt']
        words = MODEL.answer(prompt, int(q.get('max_tokens', 32)), self.gone)
        try:
            if q.get('stream'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for w, _ in words:
                    self.wfile.write(b'data: ' + json.dumps({'choices': [{'delta': {'content': w}} if chat else {'text': w}]}).encode() + b'\n\n')
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n')
                return
            got = list(words)
            top = [{WORDS[i]: float(l[i]) for i in np.argsort(-l)[:20]} for _, l in got]
            text = ''.join(w for w, _ in got)
            self.reply({'choices': [{'message': {'content': text}} if chat else {'text': text, 'logprobs': {
                'tokens': [w for w, _ in got], 'token_logprobs': [t[w] for t, (w, _) in zip(top, got)], 'top_logprobs': top}}],
                'timings': {'prompt_n': len(re.findall(r'\s*\S+', prompt)), 'cache_n': 0, 'predicted_n': len(got)}})
        except ConnectionError:
            pass


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('serve', choices=['serve'])
    a.add_argument('--port', type=int, default=8193)
    a.add_argument('--control', default=os.environ.get('GUFO_TAP_DIR'), help='the control directory (default: GUFO_TAP_DIR)')
    a.add_argument('--layers', type=int, default=4)
    a.add_argument('--streams', type=int, default=4)
    a.add_argument('--dim', type=int, default=8192, help='numbers in the state of one layer, all streams together')
    a.add_argument('--delay', type=float, default=.0005, help='seconds per layer')
    a = a.parse_args()
    if not a.control:
        raise SystemExit('set GUFO_TAP_DIR or pass --control')
    MODEL = Model(Tap(a.control, a.layers, a.streams, a.dim), a.delay)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
