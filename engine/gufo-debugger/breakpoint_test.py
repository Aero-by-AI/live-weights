#!/usr/bin/env python3
"""Acceptance tests of the layer breakpoint, against a running engine that nothing else is using.

  python3 breakpoint_test.py --url http://127.0.0.1:8193 --control control

The bar is bit-identical: the same tokens and the same log-probabilities, not "close"."""
import argparse
import json
import os
import random
import struct
import subprocess
import threading
import time
import urllib.request

HEADER = struct.Struct('<8sIIQQQqIIIIiIIIIiIIfI')
FIELDS = 'magic version header_bytes seq pass session pos phase run row rows token layers dim streams applied layer op mask alpha reserved'.split()

args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument('--url', default='http://127.0.0.1:8193')
args.add_argument('--control', required=True, help='the directory in GUFO_TAP_DIR')
args.add_argument('--long', type=float, default=5, help='seconds of the long stop in B7 (default 5)')
args.add_argument('--json', help='also write the results to this file')
args = args.parse_args()

SHORT = 'Once upon a time a king'
_words = random.Random(7)
LONG = ' '.join(_words.choice('house river stone light wind map weight layer iron night door book green seven north'.split()) for _ in range(300))
results = []


def path(name):
    return os.path.join(args.control, name)


def read(name):
    """A file of `key value` lines."""
    try:
        return dict(line.partition(' ')[::2] for line in open(path(name), encoding='utf-8').read().splitlines())
    except FileNotFoundError:
        return {}


def write(name, data):
    with open(path(name + '.tmp'), 'wb') as f:
        f.write(data)
    os.replace(path(name + '.tmp'), path(name))


def check(name, ok, detail):
    results.append([name, bool(ok), str(detail)])
    print('PASS' if ok else 'FAIL', '|', name, '|', detail, flush=True)


def lines(fields):
    return ''.join(f'{k} {v}\n' for k, v in fields.items())


def control(vector=None, **fields):
    """A new request to the engine. It applies from the next pass on."""
    global seq
    if vector is not None:
        write('inject.bin', vector)
    seq += 1
    write('control', lines({'seq': seq, **fields}).encode())


def command(event, vector=None, **fields):
    if vector is not None:
        write('inject.bin', vector)
    write('command', lines({'id': event['id'], **fields}).encode())


def last_id():
    return int(read('event').get('id', 0))


def wait_event(after, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        e = read('event')
        if int(e.get('id', 0)) > after:
            return e
        time.sleep(.002)
    raise TimeoutError(f'no event after {after}')


def record(data):
    """capture.bin, stop.bin or one entry of capture.log: `state` has one row of bytes per layer."""
    h = dict(zip(FIELDS, HEADER.unpack_from(data)))
    assert h['magic'] == b'GUFOTAP\0' and h['header_bytes'] == HEADER.size and (h['layers'], h['dim']) == (N, DIM), h
    rows = [data[HEADER.size + i * DIM * 4:HEADER.size + (i + 1) * DIM * 4] for i in range(N + 1)]
    return {**h, 'state': rows[:N], 'before': rows[N]}


def stopped():
    return record(open(path('stop.bin'), 'rb').read())


def ask(prompt, n):
    body = {'model': MODEL, 'prompt': prompt, 'max_tokens': n, 'temperature': 0, 'seed': 1, 'ignore_eos': True, 'cache_prompt': False, 'logprobs': 20}
    r = urllib.request.Request(args.url + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    l = d['choices'][0]['logprobs']
    return {'tokens': l['tokens'], 'logprobs': l['token_logprobs'], 'top': l['top_logprobs'], 'prompt_n': d['timings']['prompt_n']}


def same(a, b):
    return all(a[k] == b[k] for k in ('tokens', 'logprobs', 'top'))


class Background:
    """A question asked while the test talks to the engine."""

    def __init__(self, *a):
        self.answer = self.error = None

        def run():
            try:
                self.answer = ask(*a)
            except Exception as e:
                self.error = repr(e)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def running(self):
        return self.thread.is_alive()

    def same(self, other):
        """Waits for the end, then compares."""
        self.thread.join(60)
        return self.answer is not None and same(self.answer, other)


status = read('status')
if status.get('enabled') != '1' or 'stops' not in status:
    raise SystemExit(f'{args.control} has no status of an engine with breakpoints: is GUFO_TAP_DIR set?')
N, STREAMS, DIM, seq = int(status['layers']), int(status['streams']), int(status['hc_dim']), int(status.get('seq') or 0)
MODEL = json.load(urllib.request.urlopen(args.url + '/v1/models', timeout=10))['data'][0]['id']
EMPTY = bytes(DIM * 4)
_gauss = random.Random(3)
VECTOR = struct.pack(f'<{DIM}f', *[_gauss.gauss(0, 2) for _ in range(DIM)])
MID = N // 2
try:
    # The references: an answer with the tap off, and the state of every layer in every pass, captured without stopping
    control(op='off')
    base = ask(SHORT, 12)
    start = base['prompt_n']
    control(op='capture', pos=-1, log=1, eager=1)
    ask(SHORT, 12)
    data, size = open(path('capture.log'), 'rb').read(), HEADER.size + (N + 1) * DIM * 4
    reference = {r['pos']: r['state'] for r in (record(data[i:i + size]) for i in range(0, len(data), size))}

    # B1 stops at one layer in every pass, goes on: same answer, right state, later layers not run yet
    last, seen = last_id(), []
    control(op='off', stop=MID)
    q = Background(SHORT, 12)
    while len(seen) < 13:
        e = wait_event(last)
        last = int(e['id'])
        if e['kind'] != 'stop':
            continue
        s = stopped()
        seen.append(int(e['layer']) == MID and s['state'][:MID + 1] == reference[int(e['position'])][:MID + 1]
                    and all(x == EMPTY for x in s['state'][MID + 1:]) and read('status')['held'] == '1' and q.running())
        command(e, do='continue')
    check('B1 stop at one layer in every pass', all(seen) and q.same(base), f'{sum(seen)} of 13 stops with the right state and the next layer not run; same answer: {q.same(base)}')

    # B2 one layer at a time, into the next word
    last, where = last_id(), []
    control(op='off', stop=0, pos=-1, phase='generation')
    q = Background(SHORT, 12)
    while len(where) < 2 * N + 1:
        e = wait_event(last)
        last = int(e['id'])
        if e['kind'] == 'stop':
            where.append((int(e['position']) - start, int(e['layer'])))
            command(e, do='step' if len(where) < 2 * N + 1 else 'detach')
    check('B2 step layer by layer', where == [(i // N, i % N) for i in range(2 * N + 1)] and q.same(base), f'{len(where)} stops, (word, layer) up to {where[-1]}; same answer: {q.same(base)}')

    # B3 an edit while stopped gives what the same edit gives when the engine applies it by itself, without stopping
    cases = []
    for layer in sorted({round(i * (N - 1) / 3) for i in range(4)}):
        for op, alpha in (('add', .7), ('scale', 1.3), ('replace', None)):
            edit = {'op': op, 'streams': 5, **({} if alpha is None else {'alpha': alpha})}
            control(vector=VECTOR, layer=layer, pos=start + 2, capture=1, **edit)
            right = ask(SHORT, 12)
            c, last = record(open(path('capture.bin'), 'rb').read()), last_id()
            control(op='off', stop=layer, pos=start + 2)
            q = Background(SHORT, 12)
            e = wait_event(last)
            before = stopped()['state'][layer]
            command(e, vector=VECTOR, do='edit', **edit)
            e = wait_event(int(e['id']))
            after = stopped()['state'][layer]
            command(e, do='continue')
            cases.append((q.same(right) and before == c['before'] and after == c['state'][layer] and e['reason'] == 'edited', not same(base, right)))
    check('B3 edit while stopped = the same edit without stopping', all(x for x, _ in cases), f'{sum(x for x, _ in cases)} of {len(cases)} identical; the edit changed the answer in {sum(y for _, y in cases)}')

    # B4 two edits in one stop that cancel out
    last = last_id()
    control(op='off', stop=1, pos=start + 1)
    q = Background(SHORT, 12)
    e = wait_event(last)
    states = [stopped()['state'][1]]
    for alpha in (2, .5):
        command(e, do='edit', op='scale', alpha=alpha)
        e = wait_event(int(e['id']))
        states.append(stopped()['state'][1])
    command(e, do='continue')
    check('B4 edit, look, undo, continue', states[0] != states[1] and states[0] == states[2] and q.same(base), f'back byte by byte: {states[0] == states[2]}; same answer: {q.same(base)}')

    # B5 a wrong command neither releases nor changes anything
    last = last_id()
    control(op='off', stop=1, pos=start + 1)
    q = Background(SHORT, 12)
    e = wait_event(last)
    before, refused = stopped()['state'][1], []
    for vector, wrong in ((None, {'do': 'xyz'}), (None, {'do': 'edit'}), (None, {'do': 'edit', 'op': 'scale'}), (VECTOR[:40], {'do': 'edit', 'op': 'replace'}),
                          (struct.pack('<f', 3e38) * DIM, {'do': 'edit', 'op': 'add', 'alpha': 2}), (None, {'do': 'edit', 'op': 'scale', 'alpha': 2, 'streams': 0})):
        command(e, vector=vector, **wrong)
        e = wait_event(int(e['id']))
        refused.append(e['error'] if e['kind'] == 'stop' and e['reason'] == 'refused' else '')
    command({'id': 1}, do='continue')
    time.sleep(.3)
    held = q.running() and stopped()['state'][1] == before
    command(e, do='continue')
    check('B5 wrong commands refused, old ones ignored', all(refused) and held and q.same(base), refused)

    # B6 nobody answers: it releases itself in time; and a wrong control is refused
    control(op='off', stop='all', wait=2)
    t = time.time()
    answer = ask(SHORT, 12)
    t, e = time.time() - t, read('event')
    check('B6 no command: releases itself', e['kind'] == 'timeout' and 2 <= t < 6 and same(answer, base) and read('status')['held'] == '0', f'wait of 2 s, took {t:.1f} s; same answer: {same(answer, base)}')
    for bad in (N + 5, -1, 'x', ','):
        control(op='off', stop=bad)
        ask(SHORT, 4)
        error = read('status')['error']
        check(f'B6 stop {bad} refused', 'stop must' in error, error)

    # B7 a long stop: the server keeps answering meanwhile
    last, served = last_id(), 0
    control(op='off', stop=N - 1, pos=start + 1, wait=int(args.long) + 60)
    q = Background(SHORT, 12)
    e = wait_event(last)
    t = time.time()
    while time.time() - t < args.long:
        urllib.request.urlopen(args.url + '/v1/models', timeout=5).read()
        served += 1
        time.sleep(1)
    command(e, do='continue')
    check(f'B7 stop of {args.long:g} s', q.same(base) and served, f'the server answered {served} times meanwhile; error: {q.error}')

    # B8 a stop inside the prompt, at a row in the middle
    control(op='off')
    right, last = ask(LONG, 8), last_id()
    control(op='off', stop=1, pos=50)
    q = Background(LONG, 8)
    e = wait_event(last)
    s = stopped()
    command(e, do='edit', op='scale', alpha=1)
    command(wait_event(int(e['id'])), do='continue')
    check('B8 stop inside the prompt', e['phase'] == 'prompt' and s['pos'] == 50 and q.same(right), f'position {s["pos"]} of {right["prompt_n"]}; same answer: {q.same(right)}')

    # B9 events.log: no gap, in time order, a stop and its release in the same pass
    last, t = last_id(), time.time() * 1000
    control(op='off', stop=0, pos=start + 1)
    q = Background(SHORT, 12)
    for i in range(N):
        e = wait_event(last)
        while e['kind'] != 'stop':
            e = wait_event(int(e['id']))
        last = int(e['id'])
        command(e, do='step' if i < N - 1 else 'detach')
    same_answer = q.same(base)
    log = [dict(c.partition(' ')[::2] for c in l.split('\t')) for l in open(path('events.log'), encoding='utf-8').read().splitlines()]
    ids, times, tail = [int(x['id']) for x in log], [int(x['time_ms']) for x in log], log[-2 * N:]
    check('B9 event history', ids == list(range(1, len(ids) + 1)) and times == sorted(times) and t - 1 <= int(tail[0]['time_ms']) <= time.time() * 1000 and same_answer
          and [x['kind'] for x in tail] == ['stop', 'run'] * N and all(tail[i]['pass'] == tail[i + 1]['pass'] for i in range(0, 2 * N, 2)) and log[-1] == read('event'),
          f'{len(ids)} events; same answer: {same_answer}')

    # B10 `alive` renews the wait; without it the engine releases itself
    last = last_id()
    control(op='off', stop=1, pos=start + 1, wait=2)
    q = Background(SHORT, 12)
    e = wait_event(last)
    t = time.time()
    while time.time() - t < 6:
        with open(path('alive'), 'a'):
            os.utime(path('alive'))
        time.sleep(.5)
    held = last_id() == int(e['id']) and q.running()
    t = time.time()
    e = wait_event(int(e['id']))
    t = time.time() - t
    check('B10 alive renews the wait', held and e['kind'] == 'timeout' and 1 < t < 3 and q.same(base), f'held 6 s with a wait of 2 s: {held}; then released in {t:.1f} s; same answer: {q.same(base)}')

    # B11 the client dies while the engine is held: released in time, its answer cancelled, new requests served
    for stream in (True, False):
        body = json.dumps({'model': MODEL, 'prompt': SHORT, 'max_tokens': 4000, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False, 'stream': stream})
        last = last_id()
        control(op='off', stop=MID, pos=start + 1, wait=3)
        client = subprocess.Popen(['curl', '-sN', '-H', 'Content-Type: application/json', '-d', body, args.url + '/v1/completions'], stdout=subprocess.DEVNULL)
        e = wait_event(last)
        client.kill()
        client.wait()
        t = time.time()
        freed = wait_event(int(e['id']))
        t = time.time() - t
        control(op='off')
        answer = ask(SHORT, 12)
        last = last_id()
        control(op='off', stop=0, pos=0)
        q = Background(SHORT, 2)
        g = wait_event(last)
        command(g, do='detach')
        q.thread.join(60)
        passes = int(g['pass']) - int(e['pass'])
        check(f'B11 client killed while held, stream={stream}', freed['kind'] == 'timeout' and 2 < t < 4.5 and same(answer, base) and passes < 2000,
              f'released in {t:.1f} s; next answer the same: {same(answer, base)}; {passes} passes until the next stop, the dead request wanted 4000')

    s = read('status')
    check('B12 nothing held at the end', s['held'] == '0' and not s['error'], f'{s["stops"]} stops, {s["held_edits"]} edits while held')
finally:
    control(op='off')
failed = sum(not ok for _, ok, _ in results)
if args.json:
    json.dump(results, open(args.json, 'w'), indent=1)
print(f'PASS {len(results) - failed} FAIL {failed}')
raise SystemExit(bool(failed))
