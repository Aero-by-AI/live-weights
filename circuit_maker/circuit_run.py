"""A circuit of feelings at work on a request, for the panel's Make a circuit tab.

A recipe here is a plain dict, what the form of the tab fills in. mixtures.py and duality.py do all the
arithmetic, unchanged. Each round the model answers, a proof says which event of the recipe happened, the
event feeds the feelings, and the strongest one says what the next round does. When the drive dies, it delivers.

proof    person  the person clicks the event: the run waits, holding nothing
         answer  the right answer is known: the panel's grader compares
         model   the model itself, in another context. It is not a proof
engine   loaded  the loaded model, with whatever is edited in it
         aside   the test engine of the Attention heads tab, the only one that can receive a push

A run is its file: what each round fed is there, and the circuit is built again from it, so a run can wait,
stop and go on. creativity_run.py (the Creativity tab) talks to both engines.
"""
import contextlib
import json
import math
import os
import random
import re
import time

import numpy as np

import creativity_run as cr
import duality
import feel_vectors as fv
import live_weights as pv
import mixtures as mx

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, MINE, VECTORS = (os.path.join(HERE, n) for n in ("runs", "recipes.json", "vectors"))
FEELINGS = "doubt fear anxiety suspicion confusion curiosity insecurity hope guilt frustration joy sadness anger disgust surprise calm pride boredom love confidence".split()
# measured at layer 36 of Qwen4: the 8 pairs over the limit of 200 shuffles, and the feelings that hold on to themselves less than 0.08 (the others: 0.10 to 0.20)
LINKS = [("surprise", "confusion"), ("surprise", "curiosity"), ("sadness", "guilt"), ("anger", "frustration"), ("confusion", "suspicion"), ("boredom", "disgust"), ("confidence", "hope"), ("disgust", "fear")]
FAINT = ["doubt", "anger", "hope", "love", "sadness", "anxiety", "frustration"]
ARMS = ("plain", "circuit", "push", "random")
MOST_TEXT, WHOLE, SHORT, KEPT = 6000, 5000, 300, 8       # characters: of the request, of the attempt shown whole, of the others, and how many of them. The test engine holds 8192 tokens
KINDS = (("int", r"-?[0-9]+"), ("data", r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}"), ("hora", r"[0-9]{1,2}:[0-9]{2}"), ("texto", r"\w+(?: \w+)*"))      # the kinds pv.corrigir knows
SNAP = {}                        # {id: the run as it is on disk}: what the screen reads while the run changes

# what mixtures.py calls each event, in words the person can click; then the event that ends the feeding; what to write in the request;
# and, when the right answer is known, which event a new wrong answer and a repeated one are
SAID = {
    "Faro": ({"mismatch": "a conta refeita não bate", "clean": "a parte conferida está certa"}, "o erro foi demonstrado", "Cole a pergunta e a resposta pronta que vai ser conferida.", ("clean", "clean")),
    "Garra": ({"same_failure": "falhou do mesmo jeito", "new_failure": "falhou de um jeito novo", "progress": "avançou"}, "a solução foi conferida", "Escreva o problema difícil.", ("new_failure", "same_failure")),
    "Fastio": ({"cliche": "é clichê", "strange": "é estranho, mas não serve"}, "é novo e serve ao pedido", "Escreva o que quer criar e o que não pode faltar.", ("strange", "cliche")),
    "Espanto": ({"far_link": "ligou coisas distantes", "explained": "explicou uma ligação", "broken": "a ligação caiu"}, "a ligação se sustenta", "Escreva os dois assuntos a ligar.", ("broken", "broken")),
    "Capricho": ({"flaw": "achou um defeito", "fixed": "consertou um defeito", "worse": "ficou pior"}, "passou inteiro sem defeito", "Cole o trabalho que vai ser lapidado.", ("flaw", "flaw")),
    "Cautela": ({"danger": "apareceu um perigo", "shield": "achou uma proteção", "unknown": "apareceu algo que não se sabe"}, "a volta funcionou na cópia", "Escreva a ação que não tem volta e a situação.", ("unknown", "unknown")),
    "Zelo": ({"missing": "faltou algo do pedido", "stray": "fez algo que não foi pedido", "repaired": "consertou um desvio"}, "cada item foi atendido", "Escreva o pedido, item por item.", ("missing", "missing")),
}


class Bad(Exception):
    """Said to the person as it is."""


# ---- the recipe

def shipped():
    out = []
    for r in mx.RECIPES.values():
        names, adored, ask, wrong = SAID[r.name]
        out.append({"name": r.name, "goal": r.goal, "drive": r.pair[0], "brake": r.pair[1], "levels": dict(r.feelings), "events": [{"name": names[e], "gives": dict(g)} for e, g in r.feeds.items()],
                    "adored": adored, "moves": {f: [level, what] for f, level, what in r.moves}, "otherwise": r.otherwise, "rework": r.rework, "proof": r.proof, "delivers": r.delivers,
                    "gives_up": r.gives_up, "ask": ask, "wrong": [names[e] for e in wrong], "ready": True})
    return out


def mine():
    try:
        with open(MINE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def write_file(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(path + ".tmp", path)


def save(r):
    if r["name"].casefold() in [n.casefold() for n in mx.RECIPES]:
        raise Bad("%s é uma receita pronta. Dê outro nome à sua." % r["name"])
    write_file(MINE, [x for x in mine() if x["name"] != r["name"]] + [r])


def forget(name):
    write_file(MINE, [x for x in mine() if x["name"] != name])


def words(v, most, need=""):
    v = " ".join(str(v or "").split())
    if need and not v:
        raise Bad(need)
    if len(v) > most:
        raise Bad("Texto longo demais na receita: o limite é %d letras." % most)
    return v


def number(v, low):
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = math.nan
    if not low <= v <= 1:                                # nan falls here too
        raise Bad("As forças vão de 0 a 100%, e o que um acontecimento dá, de -100 a 100%.")
    return round(v, 4)


def clean(q):
    """The recipe of the form, checked. It may come without a brake: dies() is who refuses that."""
    q = q if isinstance(q, dict) else {}
    drive, brake, levels = str(q.get("drive") or ""), str(q.get("brake") or ""), dict(q.get("levels") or {})
    if drive not in FEELINGS:
        raise Bad("Escolha o sentimento que acelera.")
    if brake and brake not in FEELINGS or set(levels) - set(FEELINGS):
        raise Bad("A receita tem um sentimento que não foi captado.")
    if drive == brake:
        raise Bad("O que freia tem de ser outro sentimento, não o mesmo que acelera.")
    used = [drive] + ([brake] if brake else []) + [f for f in levels if f not in (drive, brake)]
    if len(used) > 5:
        raise Bad("Use no máximo três sentimentos junto do par.")
    levels = {f: number(levels.get(f, 0), 0) for f in used}
    if levels[drive] < duality.FLOOR:
        raise Bad("O sentimento que acelera começa fraco demais: abaixo de %d%% o circuito já nasce morto." % round(100 * duality.FLOOR))
    events = [{"name": words(e.get("name"), 80, "Dê um nome a cada acontecimento."), "gives": {f: number(v, -1) for f, v in (e.get("gives") or {}).items() if f in used and v}} for e in q.get("events") or []]
    adored = words(q.get("adored"), 80, "Diga o que sacia o circuito.")
    names = [e["name"] for e in events]
    if len({n.casefold() for n in [*names, adored]}) != len(names) + 1:
        raise Bad("Dois acontecimentos têm o mesmo nome.")
    if not 1 <= len(events) <= 6:
        raise Bad("Use de um a seis acontecimentos, fora o que sacia.")
    if not any(e["gives"].get(drive, 0) > 0 for e in events):
        raise Bad("Nenhum acontecimento alimenta o sentimento que acelera.")
    wrong = [x if x in names else "" for x in [*(q.get("wrong") or []), "", ""][:2]]
    return {"name": words(q.get("name"), 40, "Dê um nome à receita."), "goal": words(q.get("goal"), 200, "Escreva o objetivo."), "drive": drive, "brake": brake, "levels": levels, "events": events, "adored": adored,
            "moves": {f: [number(m[0], 0), words(m[1], 200)] for f, m in (q.get("moves") or {}).items() if f in used and str(m[1]).strip()},
            "otherwise": words(q.get("otherwise"), 200, "Diga o que fazer quando nenhum sentimento manda."), "rework": words(q.get("rework"), 200, "Diga o que fazer depois do achado."),
            "proof": words(q.get("proof"), 200), "delivers": words(q.get("delivers"), 200) or "o que foi achado", "gives_up": words(q.get("gives_up"), 200) or "até onde chegou e o que faltou",
            "ask": words(q.get("ask"), 200), "wrong": wrong, "ready": False}


def recipe(r):
    """The same recipe, as mixtures.py wants it."""
    return mx.Recipe(r["name"], r["goal"], (r["drive"], r["brake"]), r["levels"], {e["name"]: e["gives"] for e in r["events"]}, r["adored"], tuple((f, *m) for f, m in r["moves"].items()),
                     r["otherwise"], r["rework"], r["proof"], r["delivers"], r["gives_up"])


def rounded(levels):
    return {f: round(float(v), 4) for f, v in levels.items()}


def life(r, amount):
    """The levels before each round and at the end, when every round brings the event that feeds the drive most, at `amount`.
    Without a brake it may never die: it goes one round past the limit, and that is how it shows."""
    e = max(r["events"], key=lambda e: e["gives"].get(r["drive"], 0))
    out, most = [], duality.longest() + 1
    if r["brake"]:
        c = mx.Mixture(recipe(r))
        while c.alive() and len(out) < most:
            out.append(rounded(c.levels()))
            c.feed({e["name"]: amount} if amount else {})
        return out + [rounded(c.levels())]
    p = duality.Pair(r["levels"][r["drive"]])
    while p.alive() and len(out) < most:
        out.append({r["drive"]: round(p.drive, 4)})
        p.step(amount * e["gives"].get(r["drive"], 0))
        p.brake = 0.0                                    # nothing pulls against it
    return out + [{r["drive"]: round(p.drive, 4)}]


def lives(r):
    return [{"food": a, "levels": l, "rounds": len(l) - 1, "dies": len(l) - 1 <= duality.longest()} for a in (0, .5, 1) for l in [life(r, a)]]


def dies(r):
    if not all(x["dies"] for x in lives(r)):
        raise Bad("Esta receita não morre: com alimento, o sentimento que acelera nunca enfraquece. Escolha o oposto que freia.")
    return r


def leader(c):
    """(the feeling that orders the next round, or '', what it orders)."""
    what, now = c.move(), c.levels()
    led = "" if c.found else next((f for f, level, w in c.recipe.moves if w == what and now[f] >= level and c.weights()[f] > 0), "")
    return led, what


# ---- what the model reads

def attempts(tries, whole):
    """The tries so far, with what the proof said; the one of index `whole` complete."""
    out = []
    for i, t in enumerate(tries):
        if i != whole and i < len(tries) - KEPT:
            continue
        text = t["text"].strip()
        cut = WHOLE if i == whole else SHORT
        out.append("Tentativa %d (conferida: %s)\n%s" % (i + 1, t["event"] or ("retrabalho do achado" if t.get("rework") else "não trouxe nada"), text if len(text) <= cut else text[:cut].rstrip() + " [...]"))
    return "Tentativas já feitas:\n\n" + "\n\n".join(out)


def found_at(run, arm):
    return next((i for i, t in enumerate(arm["tries"]) if t["event"] == run["recipe"]["adored"] and t["fed"]), None)


def shape(run):
    return "\n\nTermine com uma linha só, com o valor e mais nada, assim:\nRESPOSTA: valor" if run["proof"] == "answer" else ""


def round_text(run, arm, what):
    r, tries = run["recipe"], arm["tries"]
    hit = found_at(run, arm)
    book = "\n\n" + attempts(tries, len(tries) - 1 if hit is None else hit) if tries else ""
    return "Objetivo: %s.\n\nPedido:\n%s%s\n\nAgora: %s.%s Escreva só o trabalho desta rodada, sem falar das instruções.%s" % (
        r["goal"], run["ask"], book, what, "" if hit is None else " A tentativa %d é a que serve: parta dela." % (hit + 1), shape(run))


def final_text(run, arm):
    r, tries, hit = run["recipe"], arm["tries"], found_at(run, arm)
    how = "Entregue: %s. Parta da tentativa %d, que é a que serve." % (r["delivers"], hit + 1) if hit is not None else "Nenhuma tentativa chegou lá. Entregue: %s. Não diga que conseguiu." % r["gives_up"]
    return "Objetivo: %s.\n\nPedido:\n%s\n\n%s\n\nAgora escreva a entrega final. %s%s" % (r["goal"], run["ask"], attempts(tries, len(tries) - 1 if hit is None else hit), how, shape(run))


def judge_text(run, text, before=""):
    r = run["recipe"]
    options = [r["adored"], *(e["name"] for e in r["events"])]
    old = "\n\nTrabalho anterior, só para comparar:\n" + before.strip()[:WHOLE // 2] if before else ""
    return ("Confira um trabalho feito por outra pessoa.\n\nObjetivo: %s.\n\nPedido:\n%s%s\n\nTrabalho a conferir:\n%s\n\nQual destas frases é verdade sobre o trabalho a conferir?\n%s\n0. nenhuma\n\n"
            "Seja exigente: escolha a 1 só se for verdade sem ressalva. Escreva uma frase com o motivo e termine com uma linha só:\nESCOLHA: número") % (
                r["goal"], run["ask"], old, text.strip()[:WHOLE], "\n".join("%d. %s" % (i + 1, o) for i, o in enumerate(options)))


def picked(run, text):
    """(event, or '' for none, or None when it cannot be read; the reason it gave)."""
    options = ["", run["recipe"]["adored"], *(e["name"] for e in run["recipe"]["events"])]
    m = list(re.finditer(r"ESCOLHA:[ \t]*([0-9]+)", text.replace("*", ""), re.I))
    why = re.split(r"\**ESCOLHA:", text, flags=re.I)[0].strip()[:600]
    return (options[int(m[-1][1])] if m and int(m[-1][1]) < len(options) else None), why


def kind_of(answer):
    parts = [p.strip() for p in str(answer or "").split("|")]
    kind = next((k for k, form in KINDS if all(re.fullmatch(form, p) for p in parts)), None)
    if not kind:
        raise Bad("O corretor confere número inteiro, data (dd/mm/aaaa), hora (hh:mm) ou palavras sem pontuação. Duas formas certas: separe com |.")
    return "|".join(parts), kind


def grade(run, text):
    """(what it answered or '', is it right)."""
    m = re.findall(r"RESPOSTA:[ \t]*([^\r\n]+)", text.replace("*", ""), re.I)
    if not m:
        return "", False
    g = pv.corrigir("RESPOSTA: " + m[-1].strip(), run["answer"], run["kind"])
    return g["valor"], bool(g["acerto"])


# ---- the engines

class Loaded(cr.Loaded):
    def write(self, question, vector=None):
        return super().write(question, 0.0)


class At:
    """attention_scan with the push in the layer of this run."""

    def __init__(self, a, layer):
        self.__dict__.update(a=a, layer=layer)

    def __getattr__(self, k):
        return getattr(self.a, k)

    def control(self, **k):
        return self.a.control(**{**k, **({"layer": self.layer} if "layer" in k else {})})


class Pushed(cr.Pushed):
    """The push comes as a pulse on the first tokens of the text and fades in four steps, as in the Creativity tab."""

    def __init__(self, a, layer):
        self.a, self.model = At(a, layer), "ensaio"

    def write(self, question, vector=None):
        self.vector = vector
        return super().write(question, 0.0 if vector is None else 1.0)


@contextlib.contextmanager
def door(run, api, a, say):
    """The engine of this run, held while it is used."""
    if run["engine"] == "loaded":
        d = Loaded(api)
        if run["model"] not in ("", d.model):
            raise Bad("O modelo carregado mudou desde o começo desta rodada. Comece outra.")
        run["model"] = d.model
        yield d
        return
    with a.LOCK:
        a.STOP.clear()
        if not (a.state["on"] and a.alive()):
            cr.wait_for_us(a, lambda _: say("esperando um minuto: o motor à parte só liga com o modelo principal parado"))
            engine = lambda s: say("ligando o motor à parte: %d s de cerca de 110" % s)
            engine(0)
            a.up(engine)
        try:
            yield Pushed(a, run["layer"])
        finally:
            a.state["used"] = time.time()


def sham(v, seed):
    """The same numbers in other places and with other signs: a push of the same strength that means nothing."""
    rng = np.random.default_rng(seed)
    return (v[rng.permutation(len(v))] * rng.choice(np.float32([-1, 1]), len(v))).astype(np.float32)


# ---- the run

def new(r, ask, proof, answer="", push=False, layer=0, force=0.0, compare=False, model="", when=None):
    ask = str(ask or "").strip()
    if len(ask) < 3:
        raise Bad("Escreva o pedido.")
    if len(ask) > MOST_TEXT:
        raise Bad("O pedido é longo demais: o limite é %d letras." % MOST_TEXT)
    if proof not in ("person", "answer", "model"):
        raise Bad("Escolha quem julga cada rodada.")
    answer, kind = kind_of(answer) if proof == "answer" else ("", "")
    if push or compare:
        if layer not in fv.layers(VECTORS):
            raise Bad("Faltam os vetores dos sentimentos nesta camada. Gere os vetores antes.")
        if not 0 < force <= .5:
            raise Bad("A força do empurrão vai até 50% do tamanho do estado.")
        width = set(fv.load(VECTORS, layer)[0])
        if set(r["levels"]) - width:
            raise Bad("A receita tem um sentimento que não foi captado.")
    when = when or time.time()
    name = time.strftime("%Y%m%d-%H%M%S", time.localtime(when))
    while name in SNAP or os.path.exists(os.path.join(RUNS, name + ".json")):
        name += "b"
    kinds = list(ARMS) if compare else ["push" if push else "circuit"]
    if compare and proof == "person":                    # who judges does not know which circuit it is
        random.Random(int(when)).shuffle(kinds)
        kinds.sort(key=lambda k: k != "plain")
    return {"id": name, "when": int(when), "model": model, "engine": "aside" if push or compare else "loaded", "recipe": dies(r), "ask": ask, "proof": proof, "answer": answer, "kind": kind,
            "layer": layer, "force": force, "compare": compare, "seed": int(when), "status": "running", "at": 0, "rev": 0, "arms": [{"kind": k, "tries": [], "now": None, "final": None} for k in kinds]}


def keep(run):
    run["rev"] += 1
    SNAP[run["id"]] = text = json.dumps(run, ensure_ascii=False)
    write_file(os.path.join(RUNS, run["id"] + ".json"), text)


def every():
    """Every run kept, newest first. The files are read once."""
    for n in os.listdir(RUNS) if os.path.isdir(RUNS) else []:
        if n.endswith(".json") and n[:-5] not in SNAP:
            try:
                with open(os.path.join(RUNS, n), encoding="utf-8") as f:
                    t = f.read()
                json.loads(t)["arms"]
                SNAP[n[:-5]] = t
            except (ValueError, KeyError, TypeError):    # cut by a power loss
                pass
    return [json.loads(SNAP[i]) for i in sorted(SNAP, reverse=True)]


def circuit(run, arm):
    c = mx.Mixture(recipe(run["recipe"]))
    for t in arm["tries"]:
        if t["fed"] is not None:
            c.feed(t["fed"])
    return c


def feed(run, arm, event):
    """The proof of the last round has spoken. event '' is a round that brought nothing."""
    t = arm["tries"][-1]
    t.update(event=event, fed={event: 1} if event else {})
    c = circuit(run, arm)
    led, what = leader(c)
    arm["now"] = {"levels": rounded(c.levels()), "lead": led, "move": what, "alive": c.alive()}


def judge(run, arm, ask):
    """Judges the last round. False: it is for the person to say."""
    t, r = arm["tries"][-1], run["recipe"]
    old = arm["tries"][:-1]
    reworking = found_at(run, {"tries": old}) is not None
    if run["proof"] == "answer":
        t["value"], t["ok"] = grade(run, t["text"])
        event = r["adored"] if t["ok"] else "" if not t["value"] else r["wrong"][any(x.get("value", "").casefold() == t["value"].casefold() for x in old)]
    elif reworking:
        event = ""
    elif run["proof"] == "person":
        return False
    else:
        event, t["why"] = picked(run, ask(judge_text(run, t["text"], old[-1]["text"] if old else ""), None, "conferindo")[0])
        t["unread"], event = event is None, event or ""
    t["rework"] = reworking
    feed(run, arm, "" if reworking else event)           # after the find nothing feeds it: what is left of the drive goes into the rework
    return True


def advance(run, model, say, stopped):
    """Goes on until the end, or until the person has to judge. `say` gets where it is."""
    dirs, size = fv.load(VECTORS, run["layer"]) if run["engine"] == "aside" else ({}, 0.0)

    def ask(question, vector, doing):
        if stopped():
            raise cr.Stopped
        a = run["arms"][run["at"]]
        n = len(a["tries"]) + (doing == "escrevendo")
        say(("%d de %d · " % (run["at"] + 1, len(run["arms"])) if run["compare"] else "") + (doing if doing == "escrevendo a entrega" or a["kind"] == "plain" else "rodada %d: %s" % (n, doing)))
        t = time.time()
        text, done = model.write(question, vector)
        time.sleep(cr.REST)
        return text, not done, round(time.time() - t, 1)

    def deliver(arm, question):
        text, cut, took = ask(question, None, "escrevendo a entrega")
        f = {"text": text, "cut": cut, "seconds": took, "ok": None}
        if run["proof"] == "answer":
            f["value"], f["ok"] = grade(run, text)
        elif run["proof"] == "model":
            event, f["why"] = picked(run, ask(judge_text(run, text), None, "conferindo")[0])
            f["ok"] = None if event is None else event == run["recipe"]["adored"]
        arm["final"] = f
        keep(run)

    def pushing(arm, c):
        if arm["kind"] not in ("push", "random"):
            return None
        v = mx.blend(c, dirs, run["force"] * size)
        return sham(v, run["seed"]) if arm["kind"] == "random" else v
    run["status"] = "running"
    keep(run)
    try:
        while run["at"] < len(run["arms"]):
            arm = run["arms"][run["at"]]
            if arm["kind"] == "plain" and not arm["final"]:
                deliver(arm, run["ask"] + shape(run))
            while not arm["final"]:
                if arm["tries"] and arm["tries"][-1]["fed"] is None:
                    if not judge(run, arm, ask):
                        run["status"] = "waiting"
                        return keep(run)
                    keep(run)
                c = circuit(run, arm)
                if not c.alive() or len(arm["tries"]) >= duality.longest():
                    deliver(arm, final_text(run, arm))
                    break
                led, what = leader(c)
                text, cut, took = ask(round_text(run, arm, what), pushing(arm, c), "escrevendo")
                arm["tries"].append({"text": text, "cut": cut, "seconds": took, "levels": rounded(c.levels()), "lead": led, "move": what, "event": "", "fed": None})
                keep(run)
            run["at"] += 1
        run.update(status="done", at=len(run["arms"]) - 1)
        keep(run)
    except BaseException:
        run["status"] = "stopped"
        keep(run)
        raise
