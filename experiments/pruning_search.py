"""Search for the pruning profiles used by the Expert pruning tab (expert_pruning, in tabs.py). Mixers first; cuts directly with the hard sums as the criterion, then goes deeper for the easy ones (nested profiles).

Usage: python3 pruning_search.py OWNER_KEY   (the owner key is in /etc/pesos-vivo/pesos-dono.chave). Writes corte2.json next to this script.
The questions sent to the model are kept in Portuguese on purpose: the measurements depend on the exact wording."""
import json, os, random, re, sys, time, urllib.request
import numpy as np
K = sys.argv[1]
AQUI = os.path.dirname(os.path.abspath(__file__)); ARQ = os.path.join(AQUI, "corte2.json")
def post(url, corpo, h=None, t=600):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(corpo).encode(), dict({"Content-Type": "application/json"}, **(h or {}))), timeout=t))
def P(rota, c):
    return post("http://localhost:8198/api/" + rota, c, {"X-Pesos-Dono": K})
MOD = json.load(urllib.request.urlopen("http://localhost:8091/v1/models"))["data"][0]["id"]
def resp(q):
    try:
        r = post("http://localhost:8091/v1/chat/completions", {"model": MOD, "messages": [{"role": "user", "content": q + " Responda só o número."}], "temperature": 0, "seed": 7,
                                                               "max_tokens": 14, "reasoning_effort": "none", "cache_prompt": False, "logprobs": True, "top_logprobs": 1}, t=120)
    except Exception:
        return "", 0.0
    c = r["choices"][0]; lp = [t["logprob"] for t in ((c.get("logprobs") or {}).get("content") or [])]
    return (c["message"].get("content") or "").strip(), (float(np.exp(min(lp))) if lp else 0.0)
def certo(txt, g):
    m = re.findall(r"-?\d+", txt.replace(".", "").replace(" ", ""))
    return bool(m) and m[0] == str(g)
def nivel(n, rng):
    R = rng.randint
    if n == 1: a, b = R(2, 50), R(2, 50); return f"Quanto é {a} + {b}?", a + b
    if n == 2:
        if R(0, 1): a, b = R(30, 99), R(2, 29); return f"Quanto é {a} − {b}?", a - b
        a, b = R(2, 9), R(2, 12); return f"Quanto é {a} × {b}?", a * b
    if n == 3:
        k = R(0, 2)
        if k == 0: a, b = R(100, 899), R(100, 899); return f"Quanto é {a} + {b}?", a + b
        if k == 1: a, b = R(500, 999), R(100, 499); return f"Quanto é {a} − {b}?", a - b
        a, b = R(12, 99), R(3, 9); return f"Quanto é {a} × {b}?", a * b
    if n == 4:
        if R(0, 1): a, b = R(12, 99), R(12, 99); return f"Quanto é {a} × {b}?", a * b
        b, q = R(3, 25), R(11, 99); return f"Quanto é {b * q} dividido por {b}?", q
    k = R(0, 2)
    if k == 0: a, b = R(100, 999), R(12, 99); return f"Quanto é {a} × {b}?", a * b
    if k == 1: a, b, c = R(12, 60), R(12, 60), R(100, 999); return f"Quanto é {a} × {b} + {c}?", a * b + c
    a, b = R(1000, 9999), R(1000, 9999); return f"Quanto é {a} + {b}?", a + b
GERAIS = [("Qual é a capital da França? Responda com uma palavra.", "paris"), ("De que cor é o céu limpo de dia? Responda com uma palavra.", "azul"), ("Qual é o oposto de quente? Responda com uma palavra.", "frio"),
          ("Que animal produz mel? Responda com uma palavra.", "abelha"), ("Qual é a capital da Itália? Responda com uma palavra.", "roma"), ("O que a galinha bota? Responda com uma palavra.", "ovo"),
          ("De que cor é a grama? Responda com uma palavra.", "verde"), ("Qual é o feminino de rei? Responda com uma palavra.", "rainha"), ("Que órgão bombeia o sangue? Responda com uma palavra.", "cora"),
          ("Qual planeta é conhecido como planeta vermelho? Responda com uma palavra.", "marte")]
def gerais():
    n = 0
    for q, g in GERAIS:
        try:
            r = post("http://localhost:8091/v1/chat/completions", {"model": MOD, "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 12, "reasoning_effort": "none", "cache_prompt": False}, t=120)
            n += g in (r["choices"][0]["message"].get("content") or "").lower()
        except Exception:
            pass
    return n
def passa(itens):                      # stops at the first error
    for q, g in itens:
        t, p = resp(q)
        if not certo(t, g) or p < 0.5: return False
    return True
def conta(itens): return sum(certo(resp(q)[0], g) for q, g in itens)
EST = {"inicio": time.strftime("%d/%m %H:%M"), "fase": "preparing", "perfis": {}, "log": []}
def salva():
    EST["agora"] = time.strftime("%H:%M:%S"); json.dump(EST, open(ARQ + ".tmp", "w"), ensure_ascii=False); os.replace(ARQ + ".tmp", ARQ)
def diz(*a):
    m = " ".join(str(x) for x in a); print(time.strftime("%H:%M:%S"), m, flush=True); EST["log"].append(time.strftime("%H:%M:%S") + " " + m); EST["log"] = EST["log"][-300:]; salva()
def zera(n): P("op", {"t": n, "op": "escala", "v": 0, "alcance": "tensor"})
def volta(n): P("restaurar", {"t": n})
try:
    P("restaurar", {"t": "tudo"})
    rng = random.Random(2026); TR, HO = {}, {}
    for L in range(1, 6):
        visto, tr, ho = set(), [], []
        while len(tr) < 10 or len(ho) < 20:
            q, g = nivel(L, rng)
            if q in visto: continue
            visto.add(q)
            t, p = resp(q)
            if certo(t, g) and p >= 0.5: (tr if len(tr) < 10 else ho).append((q, g))
        TR[L], HO[L] = tr, ho
    tens = [x for x in json.load(urllib.request.urlopen("http://localhost:8198/api/tensores"))["tensores"] if x[4]]
    porfam = {}
    for x in tens:
        m = re.match(r"blk\.(\d+)\.(.+)\.weight$", x[0])
        if m: porfam.setdefault(m.group(2), {})[int(m.group(1))] = x[0]
    FAMS = ["attn_output", "ssm_out", "ffn_down_shexp", "hc_ffn_up", "hc_attn_up", "ffn_down_exps"]
    unidades = [porfam[f][c] for f in FAMS for c in sorted(porfam.get(f, {}), reverse=True)]
    EST["total"] = len(unidades); diz("parts:", len(unidades), "| general questions on the original:", gerais())
    cortes = []
    def confere(rot):
        d = {"n": len(cortes), "cortes": list(cortes), "novas": {L: conta(HO[L]) for L in HO}, "gerais": gerais()}
        EST["perfis"][rot] = d; diz("PROFILE", rot, "cuts", len(cortes), "new sums (out of 20)", d["novas"], "general", d["gerais"])
    # these labels are the keys of NOMES in the expert_pruning section of tabs.py: keep both sides identical
    for rot, ate in (("ate nivel 5", 5), ("ate nivel 3", 3), ("so nivel 1", 1)):
        EST["fase"] = "cutting: " + rot
        itens = [x for k in range(ate, 0, -1) for x in TR[k]]             # hardest first (a failure shows up early)
        resto = [n for n in unidades if n not in cortes]
        for i, nome in enumerate(resto):
            zera(nome)
            if passa(itens): cortes.append(nome)
            else: volta(nome)
            EST["passo"] = f"{i + 1} of {len(resto)}"
            if i % 12 == 11 or i == len(resto) - 1: diz(f"{rot}: tested {i + 1} of {len(resto)}, cut in total {len(cortes)} (last: {nome} {'cut' if nome in cortes else 'needed'})")
            else: salva()
        confere(rot)
    EST["fase"] = "done"
except Exception as e:
    EST["fase"] = "error: " + repr(e)[:300]; diz("ERROR", repr(e)[:300])
finally:
    try: P("restaurar", {"t": "tudo"})
    except Exception as e: diz("failed to restore", repr(e)[:200])
    diz("weights restored"); salva()
