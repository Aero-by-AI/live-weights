"""What the panel's Layer translator tab does: one sentence read by the test engine and translated layer by layer, and the
three steps that prepare it (texts, states, translators).

What layer_translator already collected is only read, from OLD. Everything new goes to data/ next to this file:
  data/texts.json          only when OLD has none
  data/blocks/             the blocks that were missing, in the same format
  data/translators/N/      one file per layer, made from N texts, and the report. A finished N takes the place of the older ones
  data/readings/           ID.npz, the states of one sentence, and ID.json, the translation of them
train() and translate() run in a process of their own; the engine is the one of the Attention heads tab (attention_scan).
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

from layer_translator import collect, engine, translator as tr

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LAYER_TRANSLATOR_DATA") or HERE / "data")
OLD = Path(os.environ.get("LAYER_TRANSLATOR_OLD") or HERE / "old")
FIRST = HERE / "first_report.json"          # the report of 27/12, from 2,700 texts: what the graph shows until the panel trains its own
MINUTES, HOT = 50, 85                       # the engine lives an hour at most; degrees at which the collection stops
FALSES, TOP = 3, 3                          # false translations per layer; words shown per layer
LEAST = 200                                 # texts it takes to teach and judge at all
STOP = threading.Event()


class Stopped(Exception):
    pass


# ---- what exists

_memo = {}


def cached(path):
    """A JSON file, read again only when it changes; None when it is not there."""
    try:
        s = path.stat()
        if _memo.get(path, (None,))[0] != (s.st_mtime_ns, s.st_size):
            _memo[path] = (s.st_mtime_ns, s.st_size), json.loads(path.read_text(encoding="utf-8"))
        return _memo[path][1]
    except (OSError, ValueError):
        return None


def texts_file():
    return next((p for p in (DATA / "texts.json", OLD / "texts.json") if p.exists()), None)


def blocks():
    """{number: file}, both folders together."""
    return {int(p.stem[6:]): p for d in (OLD, DATA) for p in sorted((d / "blocks").glob("block_*.npz"))}


def texts_in(numbers, total):
    return sum(min(collect.BLOCK, total - n * collect.BLOCK) for n in numbers)


def layers_done(folder):
    return sorted(int(p.stem) for p in folder.glob("[0-9]*.npz"))


def trained():
    """The translators to read with: the ones with all the layers, or, before the first ones are finished, what there is."""
    sets = sorted((DATA / "translators").glob("[0-9]*"), key=lambda p: int(p.name))
    whole = [p for p in sets if (cached(p / "report.json") or {}).get("complete")]
    return (whole or [p for p in sets if layers_done(p)] or [None])[-1]


def size(paths):
    return sum(p.stat().st_size for p in paths)


def situation():
    """What the Prepare card shows."""
    file = texts_file()
    total = len(cached(file) or []) if file else 0
    have, times, now = blocks(), cached(DATA / "times.json") or {}, trained()
    n = texts_in(have, total)
    training = DATA / "translators" / str(n)
    report = cached(now / "report.json") if now else None
    return {"texts": total, "texts_mb": size([file]) / 1e6 if file else 0,
            "blocks": len(have), "blocks_all": -(-total // collect.BLOCK), "states": n, "states_mb": size(have.values()) / 1e6,
            "minutes": MINUTES, "block_seconds": times.get("block", 44), "layer_seconds": times.get("layer"), "layer_texts": times.get("layer_texts"),
            "layers": len(layers_done(now)) if now else 0, "layers_mb": size(now.glob("*.npz")) / 1e6 if now else 0, "trained": int(now.name) if now else 0,
            "going": len(layers_done(training)), "report": report or cached(FIRST), "own_report": bool(report), "free_gb": shutil.disk_usage(HERE).free / 1e9}


def note(**times):
    DATA.mkdir(parents=True, exist_ok=True)
    keep(DATA / "times.json", {**(cached(DATA / "times.json") or {}), **times})


def keep(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, path)


# ---- the engine

class Tap(engine.Engine):
    """The engine client over the engine attention_scan started. The caller holds a.LOCK."""

    def __init__(self, a, tick=lambda: None):
        super().__init__(a.TAP, a.URL, "ensaio", rest=collect.REST)
        self.a, self.tick, self.seq = a, tick, max(self.seq, a.state["seq"])

    def control(self, **keys):
        g = super().control(**keys)
        self.a.state.update(seq=g, used=time.time())         # the other tabs go on counting from here
        return g

    def ask(self, prompt, tokens=1):
        if STOP.is_set():
            raise Stopped
        self.tick()
        return super().ask(prompt, tokens)


def trouble():
    """Why the collection must stop between two blocks, or ''."""
    if STOP.is_set():
        raise Stopped
    hot = max([int(p.read_text()) // 1000 for p in Path("/sys/class/drm").glob("card*/device/hwmon/*/temp1_input")] or [0])
    if hot >= HOT:
        return "a placa chegou a %d graus" % hot
    unit = os.environ.get("PESOS_ENGINE_UNIT")
    if not unit:
        return ""
    r = subprocess.run(["journalctl", "-u", unit, "--since", "-60s", "--no-pager"], capture_output=True, text=True)
    return "alguém usou o modelo principal" if "event=received method=POST" in r.stdout else ""


def gather(a, say):
    """Collects the missing blocks. `say(what, number, of)`. Returns why it ended: "" when nothing is missing."""
    STOP.clear()
    if not texts_file():
        say("texts", 0, 0)
        r = subprocess.run([sys.executable, "-B", str(HERE / "texts.py")], capture_output=True, text=True)
        if r.returncode:
            raise a.Refused("Os textos não puderam ser montados: " + (r.stderr.strip().splitlines() or ["sem mensagem"])[-1][:200])
    texts, have = cached(texts_file()), blocks()
    every, at = -(-len(texts) // collect.BLOCK), {"n": 0, "i": 0, "t": 0.0, "times": []}

    def block(n):
        if at["t"]:
            at["times"].append(time.time() - at["t"])
        at.update(n=n, i=0, t=time.time())

    def tick():
        at["i"] += 1
        say("reading", at["n"], every, at["i"])
    with a.LOCK:
        a.STOP.clear()
        if a.state["on"]:
            a.down()                                         # an engine that is already old would not live long enough
        say("engine", 0, 0)
        a.up(lambda s: say("engine", s, 0))
        try:
            why = collect.run(Tap(a, tick), texts, DATA / "blocks", MINUTES, trouble, have=have, wait=STOP.wait, say=block)
        except OSError:
            raise a.Refused("O motor à parte desligou no meio. O que foi lido está guardado: continue de onde parou.")
        finally:
            a.down()
            if at["times"]:
                note(block=round(float(np.mean(at["times"])), 1))
    return {"all done": "", "the time is over": "o motor à parte só fica ligado %d minutos por vez" % MINUTES}.get(why, why)


def read(a, text, chat, say):
    """Reads one sentence. Returns the id of the reading, still without a translation."""
    STOP.clear()
    with a.LOCK:
        a.STOP.clear()
        t0 = time.time()
        if not (a.state["on"] and a.alive()):
            say("engine", 0, 0)
            a.up(lambda s: say("engine", s, 0))
        t1 = time.time()
        try:
            say("sentence", 0, 0)
            e = Tap(a)
            states, said = collect.one(e, e.frame(text) if chat else text)
            e.control(op="off")
        except OSError:
            raise a.Refused("O motor à parte desligou no meio. Clique de novo.")
        finally:
            a.state["used"] = time.time()
    readings().mkdir(parents=True, exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S")
    while (readings() / (rid + ".npz")).exists():
        rid += "b"
    collect.store(readings() / (rid + ".npz"), states=states.astype(np.float32), said=np.array(said or ""), text=np.array(text), chat=np.array(chat),
                  model=np.array(re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", os.path.basename(a.MODEL))), engine=np.array(t1 - t0), seconds=np.array(time.time() - t1))
    return rid


# ---- readings

def readings():
    return DATA / "readings"


def listed():
    """Newest first, the ones that were translated."""
    return [cached(p) for p in sorted(readings().glob("*.json"), reverse=True)[:40] if cached(p)]


def same(text, chat):
    """The id of a reading of this very text, or None. The same file and text give the same states."""
    for p in sorted(readings().glob("*.npz"), reverse=True):
        with np.load(p) as d:
            if str(d["text"]) == text and bool(d["chat"]) == chat:
                return p.stem
    return None


def stamp():
    """Which translators there are: a translation made with others is made again."""
    f = trained()
    return "%s-%d" % (f.name, len(layers_done(f))) if f else ""


# ---- in a process of their own

def output(model):
    """The output of the model, from its file, and the word of a number."""
    sys.path.insert(0, str(HERE.parent / "trace"))
    import trabalhador
    lens = trabalhador.Lente(model)
    return tr.Output(*lens.hc, lens.O), lens.peca


def member(path, name):
    """One array of a .npz as it is on the disk: np.savez does not compress, so a layer is read without the others."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
    if info.compress_type:
        raise ValueError("compressed: " + str(path))
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)
        f.seek(sum(struct.unpack("<HH", f.read(4))), 1)
        np.lib.format.read_magic(f)
        shape, _, kind = np.lib.format.read_array_header_1_0(f)
        return np.memmap(path, kind, "r", f.tell(), shape)


def data(texts, files):
    """(state(layer), final, columns, last layer) of the texts that have states."""
    use = [texts[i] for f in files for i in member(f, "index")]
    states = [member(f, "states") for f in files]
    final = np.concatenate([member(f, "final") for f in files])
    last = states[0].shape[1]
    return (lambda l: final if l == last else np.concatenate([s[:, l] for s in states]).astype(np.float32)), final, {k: np.array([x[k] for x in use]) for k in ("part", "kind", "doc")}, last


def report(folder, col, last, model):
    """The score of every layer that is done, from what its file keeps."""
    te, rows = col["part"] == "test", []
    for l in layers_done(folder):
        with np.load(folder / ("%02d.npz" % l)) as d:
            r = {"lam": float(d["lam"]), "translator": (d["rank"], d["ln"]), "direct": (d["direct"],), "false": [(x,) for x in d["false"]]}
        start = tr.hit(r["translator"]) if l == 0 else start
        rows.append(tr.row(l, r, start, col["kind"][te], col["doc"][te], np.random.default_rng(l)))
    whole = len(rows) == last + 1
    keep(folder / "report.json", {"layers": rows, **(tr.summary(rows) if whole else {}), "complete": whole, "all": last + 1, "model": os.path.basename(model),
                                  "train": int((~te).sum()), "test": int(te.sum()), "test_documents": len(np.unique(col["doc"][te]))})


def train(model):
    """One translator per layer, with its score. Layer 0 first, it is the control; then from the last one back, where there is more to read."""
    files = list(dict(sorted(blocks().items())).values())
    texts = cached(texts_file())
    state, final, col, last = data(texts, files)
    folder = DATA / "translators" / str(len(final))
    folder.mkdir(parents=True, exist_ok=True)
    out, _ = output(model)
    Y = out.mix(final)
    target, spent = out.words(Y)[:, 0], []
    for k, l in enumerate([0, *range(last, 0, -1)]):
        print("passo", k, last + 1, flush=True)
        path = folder / ("%02d.npz" % l)
        if path.exists():
            continue
        t = time.time()
        r = tr.one_layer(out, state(l), Y, target, col["part"], col["kind"], FALSES, l)
        w, my, mean = r["fit"]
        collect.store(path, w=w.astype(np.float16), my=my, mean=mean, lam=np.array(r["lam"]), rank=r["translator"][0], ln=r["translator"][1],
                      direct=r["direct"][0], false=np.stack([f[0] for f in r["false"]]))
        report(folder, col, last, model)
        spent.append(time.time() - t)
        note(layer=round(float(np.mean(spent)), 1), layer_texts=len(final))
    report(folder, col, last, model)
    for p in folder.parent.glob("[0-9]*"):                   # ours, and older: the new ones are whole now
        if p != folder:
            shutil.rmtree(p)
    print("pronto")


def look(out, word, y, target):
    """For every vector: the TOP words with their chance, and the place and chance of the target."""
    z = y.astype(np.float32) @ out.O.T
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    best = np.argsort(-z, 1)[:, :TOP]
    return [{"top": [[word(i), float(p[k, i])] for i in best[k]], "place": int((z[k] > z[k, target]).sum()) + 1, "chance": float(p[k, target])} for k in range(len(z))]


def translate(rid, model):
    """Writes ID.json from ID.npz: what every layer would say, translated and read directly."""
    t, mark, folder = time.time(), stamp(), trained()
    with np.load(readings() / (rid + ".npz")) as d:
        states, said, meta = d["states"], str(d["said"]), {"text": str(d["text"]), "chat": bool(d["chat"]), "model": str(d["model"]), "engine": float(d["engine"]), "seconds": float(d["seconds"])}
    out, word = output(model)
    direct = out.mix(states)
    near = np.argsort(-(direct[-1] @ out.O.T))[:20]          # the word the engine said, by number; the first one when no piece has that text
    target = next((int(i) for i in near if word(i) == said), int(near[0]))
    have = blocks()
    learned = [x["prompt"] for i, x in enumerate(cached(texts_file()) or []) if i // collect.BLOCK in have and x["part"] != "test" and x["chat"] == meta["chat"]]
    layers, y = layers_done(folder), []
    for l in layers:
        with np.load(folder / ("%02d.npz" % l)) as f:
            y.append(f["my"] + ((tr.features(states[l:l + 1], out.streams) - f["mean"]) @ f["w"].astype(np.float32))[0])
    straight, told = look(out, word, direct, target), dict(zip(layers, look(out, word, np.stack(y), target)))
    keep(readings() / (rid + ".json"), {"id": rid, **meta, "said": said or word(target), "stamp": mark, "words": len(out.O), "known": meta["text"] in {p.strip() for p in learned}, "texts": int(folder.name), "translating": round(time.time() - t, 1),
                                        "layers": [{"layer": l, "direct": straight[l], "translator": told.get(l)} for l in range(len(states))]})
    print("pronto")
