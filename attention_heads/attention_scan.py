"""Reads one sentence with the full Qwen4 on the test engine that has the attention
capture, for the panel's Attention heads tab, and measures what the answer loses when one
head is switched off. The engine comes up only for that. No weight is touched and the main
engine is not used: the switch closes the head's output gate inside the test engine
(engine/gufo-capture).

A reading is two files in readings/: ID.json (text, tokens, model, date) and ID.bin, the
weights as uint16 (65535 = 100%), in the order layer, token that reads, head, token read
(only the token itself and the ones before it). A measure is measures/ID-LAYER.json: the
answer with everything on and with each head of that layer off.
"""
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np

import attention_capture as ac
import attention_heads as ah

HERE = os.path.dirname(os.path.abspath(__file__))
READINGS, MEASURES, TAP = os.path.join(HERE, "readings"), os.path.join(HERE, "measures"), os.path.join(HERE, "run", "tap")
NAME, PORT = "live-weights-capture", os.environ.get("PESOS_CAPTURE_PORT") or "8206"
URL = "http://127.0.0.1:" + PORT
IMAGE = os.environ.get("PESOS_CAPTURE_IMAGE") or "ghcr.io/gufo-org/toolboxes/gufo-runtime:0.42.0"
ENGINE = os.environ.get("PESOS_CAPTURE_ENGINE") or os.path.join(HERE, "run", "gufo")      # Gufo built with engine/gufo-capture
MODEL = os.environ.get("PESOS_CAPTURE_MODEL") or ""     # first file of the Qwen4-35B-A3B GGUF
UNIT = os.environ.get("PESOS_ENGINE_UNIT") or ""        # systemd unit of the main engine: a request there in the last minute keeps this one down
CARD = os.environ.get("PESOS_CAPTURE_CARD") or "/dev/dri/renderD128"
MOST = 100                       # tokens of one sentence: what the screen still shows well
ANSWER, COMPARED = 24, 8         # tokens written as the answer; how many of its first ones are compared
IDLE, LONGEST = 300, 3600        # seconds without a scan until it goes down; it never outlives the second, even if the panel dies
NEEDS = 42e9                     # free video memory it takes to come up (it uses about 38 GB)
LOCK = threading.Lock()          # the engine goes up, down or reads: one thing at a time
STOP = threading.Event()
state = {"on": False, "used": 0.0, "seq": 0}


class Refused(Exception):
    """Said to the person as it is."""


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def free_memory():
    total = used = 0
    for card in os.listdir("/sys/class/drm"):
        d = "/sys/class/drm/%s/device/mem_info_vram_" % card
        if re.fullmatch(r"card\d+", card) and os.path.exists(d + "total"):
            total, used = total + int(open(d + "total").read()), used + int(open(d + "used").read())
    return total - used


def busy():
    """Why the engine must not come up now, or ''."""
    if not os.path.exists(ENGINE):
        return "O motor de leitura não está nesta máquina."
    if not os.path.exists(MODEL):
        return "Falta dizer qual arquivo o motor de leitura carrega (PESOS_CAPTURE_MODEL)."
    if float(open("/proc/uptime").read().split()[0]) < 600:
        return "A máquina ligou há menos de 10 minutos. Espere completar 10."
    ps = sh("docker", "ps", "--format", "{{.Names}}")
    if ps.returncode:
        return "O Docker da máquina não respondeu."
    if [n for n in ps.stdout.split() if re.search(r"captura|ensaio|cut|test", n) and n != NAME]:
        return "Outro teste está usando a placa de vídeo. Tente quando ele acabar."
    if UNIT and "event=received method=POST" in sh("journalctl", "-u", UNIT, "--since", "-60s", "--no-pager").stdout:
        return "O modelo principal respondeu alguém no último minuto. Tente daqui a pouco."
    if os.getloadavg()[0] > 8:
        return "A máquina está ocupada com outra conta. Tente daqui a pouco."
    if free_memory() < NEEDS:
        return "Falta memória de vídeo: o motor de leitura precisa de 42 GB livres."
    return ""


def alive():
    try:
        urllib.request.urlopen(URL + "/v1/models", timeout=3).read()
        return True
    except (OSError, urllib.error.URLError):
        return False


def down():
    r = sh("docker", "logs", NAME)
    if not r.returncode:
        with open(os.path.join(HERE, "run", "engine.log"), "w") as f:
            f.write(r.stdout + r.stderr)
    sh("docker", "rm", "-f", NAME)
    state["on"] = False


def up(step):
    """The caller holds LOCK. `step(seconds)` is called while it loads."""
    sh("docker", "rm", "-f", NAME)                       # one of ours, left behind when the panel restarted
    why = busy()
    if why:
        raise Refused(why)
    shutil.rmtree(TAP, ignore_errors=True)
    os.makedirs(TAP)
    owner = os.stat(ENGINE)                              # the engine runs as the owner of its file, never as root
    if os.geteuid() == 0:
        os.chown(TAP, owner.st_uid, owner.st_gid)
    cards = ["--group-add=%d" % g for g in sorted({os.stat(d).st_gid for d in ("/dev/kfd", CARD)})]
    r = sh("docker", "run", "-d", "--name", NAME, "--pull=never", "--user", "%d:%d" % (owner.st_uid, owner.st_gid), *cards,
           "--device", "/dev/kfd", "--device", CARD, "--cap-drop", "ALL", "--security-opt=no-new-privileges",
           "--ulimit", "memlock=-1", "--ipc=private", "--shm-size=1g", "--memory", "16g", "-e", "HOME=/tmp", "-e", "GUFO_TAP_DIR=/tap",
           "-p", "127.0.0.1:%s:%s" % (PORT, PORT), "-v", TAP + ":/tap", "-v", ENGINE + ":/candidate:ro",
           "-v", os.path.dirname(MODEL) + ":/modelo:ro", "--entrypoint", "timeout", IMAGE, str(LONGEST), "/candidate",
           "serve", "--host", "0.0.0.0", "--port", PORT, "llm", "--model=/modelo/" + os.path.basename(MODEL),
           "--served-model-name", "ensaio", "--context", "8192", "--cache-ram-bytes", "off")
    if r.returncode:
        sh("docker", "rm", "-f", NAME)
        raise Refused("O motor de leitura não subiu: " + (r.stderr.strip().splitlines() or ["sem mensagem"])[0][:200])
    t = time.time()
    while time.time() - t < 600:
        if STOP.is_set():
            down()
            raise Refused("Parado antes de ler.")
        if alive():
            state.update(on=True, used=time.time(), seq=0)
            threading.Thread(target=watch, daemon=True).start()
            return
        if sh("docker", "inspect", "-f", "{{.State.Running}}", NAME).stdout.strip() != "true":
            break
        step(int(time.time() - t))
        time.sleep(1)
    down()
    raise Refused("O motor de leitura não subiu. O registro está em attention_heads/run/engine.log.")


def watch():
    """Puts the engine down IDLE seconds after the last scan."""
    while state["on"]:
        time.sleep(5)
        if time.time() - state["used"] > IDLE and LOCK.acquire(blocking=False):
            try:
                if state["on"] and time.time() - state["used"] > IDLE:
                    down()
            finally:
                LOCK.release()


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def status():
    with open(os.path.join(TAP, "status")) as f:
        return dict(line.rstrip("\n").partition(" ")[::2] for line in f)


def control(**keys):
    state["seq"] += 1
    with open(os.path.join(TAP, "control.tmp"), "w") as f:
        f.write("seq %d\n" % state["seq"] + "".join("%s %s\n" % x for x in keys.items()))
    os.replace(os.path.join(TAP, "control.tmp"), os.path.join(TAP, "control"))
    return state["seq"]


def byte_table():
    """The GPT-2 table: printable character of the vocabulary -> byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}


_VOCAB = []


def pieces(ids):
    """The text of every token. A character cut between two tokens shows as the replacement sign in both."""
    if not _VOCAB:
        from gguf import GGUFReader
        f = GGUFReader(MODEL).fields["tokenizer.ggml.tokens"]
        _VOCAB.extend(bytes(f.parts[i]) for i in f.data)
    table, out = byte_table(), []
    for i in ids:
        word = _VOCAB[i].decode("utf-8")
        out.append((bytes(table[c] for c in word) if all(c in table for c in word) else word.encode()).decode("utf-8", "replace"))
    return out


def pack(weights):
    """{layer: [token that reads, head, token read]} -> uint16 in the order of the file."""
    out = []
    for layer in sorted(weights):
        w = weights[layer]
        out += [np.rint(w[t, :, :t + 1] * 65535).astype("<u2").ravel() for t in range(w.shape[0])]
    return np.concatenate(out)


def checked(capture, ids):
    """The weights, or an error: never a reading that does not add up."""
    if capture.sparse or capture.start or capture.rows != len(ids) or capture.token != ids[-1]:
        raise RuntimeError("the capture is not of this sentence")
    weights = ah.every_layer(capture)
    for item in capture.layers:
        w = weights[item.layer]
        if np.abs(w.sum(-1) - 1).max() > 1e-9 or np.triu(w.transpose(1, 0, 2), 1).any():
            raise RuntimeError("layer %d: the weights do not add up" % item.layer)
        r = item.n_rows - 1
        if np.abs(item.weights(r) - w[r, :, :r + 1]).max() > 1e-6:
            raise RuntimeError("layer %d: the two ways of computing the weights differ" % item.layer)
    return weights


def save(text, tokens, weights, when=None):
    os.makedirs(READINGS, exist_ok=True)
    when = when or time.time()
    name = time.strftime("%Y%m%d-%H%M%S", time.localtime(when))
    while os.path.exists(os.path.join(READINGS, name + ".json")):
        name += "b"
    meta = {"id": name, "text": text, "tokens": tokens, "when": int(when), "model": re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", os.path.basename(MODEL)),
            "layers": sorted(weights), "heads": next(iter(weights.values())).shape[1]}
    for ext, data in ((".bin", pack(weights).tobytes()), (".json", json.dumps(meta, ensure_ascii=False).encode())):      # the .json last: it is what the list shows
        with open(os.path.join(READINGS, name + ext + ".tmp"), "wb") as f:
            f.write(data)
        os.replace(os.path.join(READINGS, name + ext + ".tmp"), os.path.join(READINGS, name + ext))
    return name


def readings():
    """Newest first."""
    out = []
    for n in sorted(os.listdir(READINGS), reverse=True) if os.path.isdir(READINGS) else []:
        if n.endswith(".json"):
            with open(os.path.join(READINGS, n), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def scan(text, step):
    """The id of the reading of `text`. `step(what, seconds)` says where it is."""
    with LOCK:
        STOP.clear()
        if not (state["on"] and alive()):
            step("engine", 0)
            up(lambda s: step("engine", s))
        try:
            step("reading", 0)
            ids = post("/tokenize", {"content": text})["tokens"]
            if len(ids) > MOST:
                raise Refused("A frase tem %d tokens; o limite é %d." % (len(ids), MOST))
            if len(ids) < 2:
                raise Refused("Escreva pelo menos duas palavras.")
            target = os.path.join(TAP, "attention.bin")
            if os.path.exists(target):
                os.remove(target)
            seq = control(op="off", attention=2, attention_rows=4096, pos=-1, phase="prompt")
            time.sleep(.2)
            post("/v1/completions", {"model": "ensaio", "prompt": text, "max_tokens": 1, "temperature": 0, "seed": 1, "cache_prompt": False})
            t = time.time()
            while not os.path.exists(target) and time.time() - t < 10:
                time.sleep(.1)
            time.sleep(.3)
            capture = ac.load(target)
            control(op="off")
            if capture.seq != seq:
                raise RuntimeError("the capture is of another request")
            return save(text, pieces(ids), checked(capture, ids))
        finally:
            state["used"] = time.time()


def ask(text, tokens):
    """(answer, its tokens, the chances of the 20 likeliest tokens at each of them)."""
    d = post("/v1/completions", {"model": "ensaio", "prompt": text, "max_tokens": tokens, "temperature": 0, "seed": 1, "presence_penalty": 0,
                                 "frequency_penalty": 0, "cache_prompt": False, "logprobs": 20})["choices"][0]
    lp = d["logprobs"]
    return d["text"], lp["tokens"], [{t: math.exp(v) for t, v in top.items()} for top in lp["top_logprobs"]]


def change(p, q):
    """How much of the chance moved to other tokens, 0 to 1. The engine lists 20 tokens: one that is missing on a side
    counts there as the smallest of that side's list, so this is never more than the real change."""
    lost = sum(max(0.0, v - q.get(t, min(q.values()))) for t, v in p.items())
    won = sum(max(0.0, v - p.get(t, min(p.values()))) for t, v in q.items())
    return min(1.0, max(lost, won))


def measure(reading, layer, step):
    """Switches off, one at a time, every head of `layer` and compares the answer to the sentence of `reading`: the text it
    writes, and the chances at each of the first tokens of the normal answer (the same words before it on both sides)."""
    text, heads = reading["text"], []
    with LOCK:
        STOP.clear()
        if not (state["on"] and alive()):
            step("engine", 0)
            up(lambda s: step("engine", s))
        try:
            step("measuring", 0)
            control(op="off")
            answer, words, _ = ask(text, ANSWER)
            cuts = [i for i in range(min(COMPARED, len(words))) if "\ufffd" not in "".join(words[:i + 1])]      # not in the middle of a character
            if not cuts:
                raise Refused("O modelo não escreveu nada depois desta frase: não há resposta para comparar.")
            chances = lambda: [ask(text + "".join(words[:i]), 1)[2][0] for i in cuts]
            normal = chances()
            for h in range(reading["heads"]):
                if STOP.is_set():
                    raise Refused("Parado antes de terminar.")
                step("measuring", h + 1)
                seq = control(op="off", heads_off="%d:%d" % (layer, h))
                other = ask(text, ANSWER)[0]
                a, off, b = status(), chances(), status()
                passes, hits = (int(b[k]) - int(a[k]) for k in ("passes_seen", "heads_off_hits"))
                if b["error"] or int(b["seq"]) != seq or b["heads_off"] != "1" or not passes or passes != hits:
                    raise Refused("O motor de leitura não desligou a cabeça o tempo todo. A medida não foi guardada.")
                heads.append({"text": other, "change": float(np.mean([change(p, q) for p, q in zip(normal, off)])),
                              "chances": [q.get(words[i]) for i, q in zip(cuts, off)]})
            control(op="off")
            if ask(text, ANSWER)[0] != answer or chances() != normal:
                raise Refused("O motor de leitura não repetiu a própria resposta. A medida não foi guardada.")
            out = {"layer": layer, "answer": answer, "words": [words[i] for i in cuts], "chances": [p.get(words[i]) for i, p in zip(cuts, normal)], "heads": heads}
            os.makedirs(MEASURES, exist_ok=True)
            path = os.path.join(MEASURES, "%s-%d.json" % (reading["id"], layer))
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        finally:
            if alive():
                control(op="off")
            state["used"] = time.time()


def measures(rid):
    """{layer: measure} of one reading."""
    out = {}
    for n in os.listdir(MEASURES) if os.path.isdir(MEASURES) else []:
        if n.endswith(".json") and n.startswith(rid + "-"):
            with open(os.path.join(MEASURES, n), encoding="utf-8") as f:
                m = json.load(f)
            out[m["layer"]] = m
    return out
