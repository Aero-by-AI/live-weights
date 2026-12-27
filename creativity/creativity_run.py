"""One jugs problem through the creativity circuit with satiety, for the panel's Creativity tab.

It is the loop of satiety_run.run_arm: a first attempt, then new attempts with the notebook
of what was tried, while curiosity is alive; then the final answer. satiety.py, duality.py and
puzzles.py are the files of the test, unchanged.

without the push  the loaded model answers, with whatever is edited in it
with the push     the test engine of the Attention heads tab answers (attention_scan): the
                  loaded model has no place to receive a push. It reads the original file
"""
import json
import os
import threading
import time
import urllib.request

import numpy as np

import puzzles
import satiety as sa

HERE = os.path.dirname(os.path.abspath(__file__))
LAST = os.path.join(HERE, "last.json")
LAYER = 21                       # where the test of 27/12 chose to push; push.npy is that vector
LENGTH = 1500                    # longest answer, in tokens
PIECE, WANE = 8, (1, 0.75, 0.5, 0.25)          # a pulse: tokens of each step, and how it weakens
REST = 0.25                      # seconds between two requests
OWN = "O modelo principal respondeu"           # attention_scan refuses for a minute after any request, ours too
STOP = threading.Event()
state = {"run": None, "read": False, "main": 0.0}


class Stopped(Exception):
    pass


def body(prompt, n):
    return {"prompt": prompt, "max_tokens": n, "temperature": 0, "seed": 7, "presence_penalty": 0, "frequency_penalty": 0, "cache_prompt": False}


def framing(question):
    return {"messages": [{"role": "user", "content": question}], "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


def result(d):
    c = d["choices"][0]
    return c["text"], c.get("finish_reason") == "stop"


class Loaded:
    """The model that is loaded, through its own port."""

    def __init__(self, api):
        self.api = api
        self.model = json.load(urllib.request.urlopen(api + "/v1/models", timeout=10))["data"][0]["id"]

    def post(self, path, data):
        state["main"] = time.time()
        r = urllib.request.Request(self.api + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=300) as f:
            out = json.load(f)
        state["main"] = time.time()
        return out

    def write(self, question, force):
        prompt = self.post("/apply-template", framing(question))["prompt"]
        return result(self.post("/v1/completions", {"model": self.model, **body(prompt, LENGTH)}))


class Pushed:
    """The test engine. The caller holds a.LOCK."""

    def __init__(self, a):
        self.a, self.model = a, "ensaio"
        if not os.path.exists(os.path.join(HERE, "push.npy")):
            raise a.Refused("Falta a direção do empurrão: creativity/push.npy, um vetor do tamanho do estado da camada %d." % LAYER)
        self.vector = np.load(os.path.join(HERE, "push.npy"))

    def piece(self, prompt, n, force=0.0):
        a = self.a
        if force:
            (self.vector * np.float32(force)).astype(np.float32).tofile(os.path.join(a.TAP, "inject.bin"))
            a.control(op="add", layer=LAYER, alpha=1, pos=-1, phase="generation")
        else:
            a.control(op="off")
        try:
            got = result(a.post("/v1/completions", {"model": self.model, **body(prompt, n)}))
            time.sleep(.02)                              # the engine writes its status after the answer
            why = self.trouble()
            if why:
                raise RuntimeError("the push did not go in: " + why)
        finally:
            if force:
                a.control(op="off")
        a.state["used"] = time.time()
        return got

    def trouble(self):
        try:
            with open(os.path.join(self.a.TAP, "status")) as f:
                return next((l[6:].strip() for l in f if l.startswith("error ")), "")
        except FileNotFoundError:
            return ""

    def write(self, question, force):
        prompt, text = self.a.post("/apply-template", framing(question))["prompt"], ""
        for k in WANE if force else ():
            new, done = self.piece(prompt + text, PIECE, k * force)
            text += new
            if done:
                return text, True
            time.sleep(REST)
        new, done = self.piece(prompt + text, LENGTH)
        return text + new, done


def judge(puzzle, finds, text):
    tried = {tuple(f["steps"]) for f in finds}
    seen = {x for f in finds for s in f["states"] for x in s}
    return sa.find(puzzle, sa.attempt(text)[0], tried, seen)


def best(finds):
    """The shortest path that solves, cut where it solves, or None."""
    return min((f["steps"][:f["hit"] + 1] for f in finds if f["hit"] is not None), key=len, default=None)


def keep(run):
    with open(LAST + ".tmp", "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False)
    os.replace(LAST + ".tmp", LAST)


def last():
    if not state["read"] and os.path.exists(LAST):       # only once: while a new run starts there is nothing to show
        state["read"] = True
        try:
            with open(LAST, encoding="utf-8") as f:
                state["run"] = json.load(f)
        except ValueError:                               # cut by a power loss: as if there were none
            pass
    return state["run"]


def solve(puzzle, model, pushed, say, stopped):
    """Fills state["run"] as it goes; the screen reads it."""
    circuit, finds = sa.Circuit(), []
    run = {"size": puzzle["size"], "goal": puzzle["goal"], "push": pushed, "when": int(time.time()), "possible": puzzles.shortest(tuple(puzzle["size"]), puzzle["goal"]) is not None,
           "tries": [], "curve": [[circuit.drive, circuit.brake]], "answer": None, "best": None}
    state["run"] = run

    def ask(question, force, what):
        if stopped():
            raise Stopped
        say(what)
        t = time.time()
        text, done = model.write(question, force)
        time.sleep(REST)
        return text, done, round(time.time() - t, 1)
    while len(finds) <= sa.ROUNDS and circuit.alive():   # the first attempt and up to ROUNDS more, as in the test
        n = len(finds)
        text, done, took = ask(sa.search_text(puzzle, finds, True) if n else puzzles.ask(puzzle, "plain"),
                               circuit.drive if pushed and n else 0.0, n + 1)
        f = judge(puzzle, finds, text)
        finds.append(f)
        circuit.feed(f)
        run["tries"].append({**f, "text": text, "seconds": took})
        run["curve"].append([round(circuit.drive, 3), round(circuit.brake, 3)])
        run["best"] = best(finds)
    text, done, took = ask(sa.deliver_text(puzzle, finds, True), 0.0, 0)
    run["answer"] = {"text": text, "label": puzzles.label(puzzle, text, done), "seconds": took}
    keep(run)


def wait_for_us(a, say):
    """The test engine refuses while the loaded model is in use. When the use was this tab's, it is a matter of a minute."""
    while time.time() - state["main"] < 75 and a.busy().startswith(OWN):
        if STOP.is_set():
            raise Stopped
        say("wait")
        time.sleep(1)


def start(size, goal, pushed, api, a, say):
    """The whole run. `say` gets the number of the attempt being written, 0 for the final answer, "wait", or the seconds the engine is loading as "engine 12"."""
    puzzle = {"family": "jugs", "solvable": True, **puzzles.two_jugs(*size, goal)}
    STOP.clear()
    if not pushed:
        return solve(puzzle, Loaded(api), False, say, STOP.is_set)
    with a.LOCK:
        a.STOP.clear()
        stopped = lambda: STOP.is_set() or a.STOP.is_set()
        if not (a.state["on"] and a.alive()):
            wait_for_us(a, say)
            say("engine 0")
            a.up(lambda s: say("engine %d" % s))
        try:
            solve(puzzle, Pushed(a), True, say, stopped)
        finally:
            a.state["used"] = time.time()
