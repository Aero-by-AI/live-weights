# Read the model's final hidden state for one prompt, and make a targeted edit to one row of the output matrix.
#
# How the reading works: logit(token) = row(token) . h, where h is the final hidden state. The model's API only
# returns the 20 most likely tokens, so h is read through the weights themselves: 17 rarely used tokens get their
# output rows overwritten for a moment with "row of the top token + a small step in one dimension". They show up in
# the top 20 next to the top token, and the difference in log-probability is exactly (row difference) . h.
# 2560 such equations give h. The borrowed rows are written back at the end.
#
# Run as root: once a weight is edited, the server closes the model port to every other user.
#   sudo PESOS_KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave) PROBE_GGUF=/path/model.gguf venv/bin/python probe.py measure "<prompt>" 0 h.npy
import json, os, sys, time, urllib.request, urllib.error
import numpy as np

KEY = os.environ.get('PESOS_KEY', '')
SERVER = os.environ.get('PESOS_URL', 'http://127.0.0.1:8198')
MODEL = os.environ.get('MODEL_URL', 'http://127.0.0.1:8091')
T = 'output.weight'
HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = os.path.join(HERE, 'vocab.json')
_model = []


def http(url, body=None, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 dict({'Content-Type': 'application/json'}, **(headers or {})))
    try:
        return json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        raise SystemExit(f'{url} {e.code} {e.read()[:300]}')


def server(route, body):
    return http(f'{SERVER}/api/{route}', body, {'X-Pesos-Dono': KEY})


def row(token):
    return np.array(server('ler', {'t': T, 'linha': int(token), 'n': 1 << 20})['valores'], np.float64)


def write(items, note=None):
    """items: [(token, vector, 'somar' | 'fixar')]  (add to the row | replace the row)"""
    body = {'t': T, 'itens': [{'linha': int(l), 'vetor': [float(x) for x in v], 'modo': m} for l, v, m in items]}
    if note:
        body['nota'] = note
    return server('linha_vetor', body)


def restore():
    return server('restaurar', {'t': 'tudo'})


def tok(text):
    return http(MODEL + '/tokenize', {'content': text})['tokens']


def ask(prompt, n=8, top=20):
    if not _model:
        _model.append(http(MODEL + '/v1/models')['data'][0]['id'])
    c = {'model': _model[0], 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 7,
         'max_tokens': n, 'reasoning_effort': 'none', 'cache_prompt': False}
    if top:
        c.update(logprobs=True, top_logprobs=top)
    ch = http(MODEL + '/v1/chat/completions', c)['choices'][0]
    pos = [(t['token'], {x['token']: x['logprob'] for x in t['top_logprobs']})
           for t in ((ch.get('logprobs') or {}).get('content') or [])]
    return ch['message'].get('content') or '', pos


def vocab():
    """Token strings, read once from the GGUF file (PROBE_GGUF) and cached next to this script."""
    if not os.path.exists(VOCAB):
        from gguf import GGUFReader
        f = GGUFReader(os.environ['PROBE_GGUF']).fields['tokenizer.ggml.tokens']
        json.dump([bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data], open(VOCAB, 'w'))
    return json.load(open(VOCAB))


def probes(n=17):
    """Rarely used tokens whose text is plain and tokenizes back to themselves."""
    v, out = vocab(), []
    for i in range(len(v) * 5 // 6, len(v)):
        s = v[i]
        if len(s) >= 7 and s.isascii() and s.isalnum() and tok(s) == [i]:
            out.append((i, s))
            if len(out) == n:
                break
    return out


def measure(prompt, pos, out):
    """h such that logit(token) = row(token) . h at position pos of the answer to prompt."""
    text, ps = ask(prompt, pos + 1)
    ids = tok(text)
    assert len(ps) == pos + 1, (text, len(ps))
    ref_text = ps[pos][0]
    ref_id = ids[pos] if len(ids) > pos else tok(ref_text)[0]
    print('baseline answer:', repr(text), '| top token:', repr(ref_text), ref_id, '|',
          [(a, round(b, 2)) for a, b in list(ps[pos][1].items())[:6]], flush=True)
    pr = probes()
    orig = {i: row(i) for i, _ in pr}
    for _, s in pr:
        assert s not in ps[pos][1], s
    wref = row(ref_id)
    dims = len(wref)
    (ci, cs), xs = pr[0], pr[1:]
    eqs, ms = [], []
    try:
        write([(ci, wref, 'fixar')])           # a clone of the top token: the reference every probe is compared to
        wc = row(ci)
        queue = [(j, 0.25) for j in range(dims)]
        t0, rounds = time.time(), 0
        while queue:
            batch, queue = queue[:len(xs)], queue[len(xs):]
            items = []
            for (j, d), (xi, _) in zip(batch, xs):
                v = wref.copy()
                v[j] += d
                items.append((xi, v, 'fixar'))
            write(items)
            top = ask(prompt, pos + 1)[1][pos][1]
            if cs not in top:
                raise SystemExit(f'the clone left the top 20: {list(top.items())[:5]}')
            for (j, d), (xi, xt) in zip(batch, xs):
                if xt in top:
                    eqs.append(row(xi) - wc)   # the row as it really is in memory, quantization included
                    ms.append(top[xt] - top[cs])
                elif d > 0.002:
                    queue.append((j, d / 4))   # fell out of the top 20: retry with a smaller step
                else:
                    print('dimension with no reading:', j)
            rounds += 1
            if rounds % 20 == 0:
                print(f'round {rounds}, equations {len(ms)}, left {len(queue)}, {time.time() - t0:.0f}s', flush=True)
    finally:
        write([(i, orig[i], 'fixar') for i, _ in pr])
        print('probe rows written back; largest difference:',
              max(float(np.abs(row(i) - orig[i]).max()) for i, _ in pr), flush=True)
    D, m = np.array(eqs), np.array(ms)
    h, _, rank, _ = np.linalg.lstsq(D, m, rcond=None)
    print('equations', D.shape, 'rank', rank, '|h|', round(float(np.linalg.norm(h)), 2))
    # independent check: log-probability gaps between the real top tokens, which were not used in the fit
    for s, lp in list(ps[pos][1].items())[1:8]:
        i = tok(s)
        if len(i) == 1:
            print(f'  check {s!r}: measured {lp - ps[pos][1][ref_text]:+.3f} predicted {float((row(i[0]) - wref) @ h):+.3f}')
    np.save(out, h)
    json.dump({'prompt': prompt, 'pos': pos, 'ref_id': int(ref_id), 'ref_text': ref_text}, open(out + '.json', 'w'))


def edit(h_file, target, margin):
    """Raise the target token until it is `margin` above the top token, only along h (the simple edit)."""
    h, info = np.load(h_file), json.load(open(h_file + '.json'))
    gap = float((row(info['ref_id']) - row(target)) @ h)
    v = (gap + margin) / float(h @ h) * h
    r = write([(target, v, 'somar')], note=f'answer swap: token {target} raised {gap + margin:.1f} for {info["prompt"]!r}')
    print('gap was', round(gap, 2), '| largest weight change', round(float(np.abs(v).max()), 4), r)


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'measure':                         # measure "<prompt>" <position> <file.npy>
        measure(sys.argv[2], int(sys.argv[3]), os.path.join(HERE, sys.argv[4]))
    elif c == 'edit':                          # edit <file.npy> <target token id> <margin>
        edit(os.path.join(HERE, sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    elif c == 'ask':                           # ask "<prompt>" ["<prompt>" ...]
        for p in sys.argv[2:]:
            text, ps = ask(p, 12)
            print(repr(p), '->', repr(text), '|', [(t, round(d[t], 2) if t in d else None) for t, d in ps[:4]])
    elif c == 'restore':
        print(restore())
    else:
        print('usage: probe.py measure|edit|ask|restore ...')
