# Read-only: which GPU blocks (other than the weights) change when the model answers? Are there readable activations?
import json, hashlib, collections, urllib.request, numpy as np
import pesos_vivo as pv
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
