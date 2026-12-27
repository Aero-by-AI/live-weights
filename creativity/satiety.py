"""Creativity with satiety: the pieces that do not touch the model (CPU only).
usage: python3 satiety.py FOLDER   (reads race.jsonl)

find      judges one attempt by program: is it new? is it true? does it solve?
Circuit   curiosity, and the satiety it pulls up: see duality.py
notebook  what goes back into the context
verdict   the comparison of the arms
"""
import json
import re
import sys
from pathlib import Path

import creative_measure as cm
import duality
import puzzles

SATE = 0.12                     # satiety a wholly new find adds, over what curiosity pulls by itself
ROUNDS = 8                      # limit for every arm. The pair dies before it: it never cuts a judged arm
PUZZLES = 40                    # puzzles the first attempt did not solve
ARMS = ("retry", "constant", "full", "random")
JUDGED = ("retry", "full", "random")         # arms that have the find and the satiety
MARGIN, P = 0.15, 0.05


def attempt(text):
    """(steps, where each one starts in the text) of the last RESULTADO line, up to
    the first thing that is not a move."""
    lines = list(re.finditer(r"RESULTADO", text))
    if not lines:
        return (), []
    steps, at = [], []
    start = lines[-1].end()
    line = text[start:].split("\n")[0].partition("=")[0]
    for m in re.finditer(r"[^;,]+", line):
        step = re.sub(r"[`$*:]", "", m[0]).strip(" .").lower()
        step = re.sub(r"\b[ab]\b", lambda x: x[0].upper(), re.sub(r"\s+", " ", step))
        if step not in puzzles.MOVES:
            break
        steps.append(step)
        at.append(start + m.start() + re.match(r"[\s`$*:]*", m[0]).end())
    return tuple(steps), at


def walk(puzzle, steps):
    """The two amounts after each step."""
    state, out = (0, 0), []
    for s in steps:
        state = puzzles.move(state, puzzle["size"], s)
        out.append(state)
    return out


def find(puzzle, steps, tried, seen):
    """What an attempt brought. `seen`: true amounts already in the notebook.
    grade: share of its amounts nobody had seen; 0 when it repeats a path. It never
    says how far the goal is: only a solution shows that."""
    states = walk(puzzle, steps)
    amounts = {x for s in states for x in s} - {0}
    new = amounts - seen
    again = not steps or steps in tried
    hit = next((i for i, s in enumerate(states) if puzzle["goal"] in s), None)
    return {"steps": list(steps), "states": states, "hit": hit, "again": again, "new": sorted(new),
            "grade": 0.0 if again or not amounts else len(new) / len(amounts)}


class Circuit(duality.Pair):
    """Curiosity drives and feeds on finds; satiety is its brake. The find that solves is
    not a stop: it ends the feeding, and what is left of curiosity goes into that find."""

    def feed(self, found):
        self.step(found["grade"], SATE * found["grade"], found["hit"] is not None)


# ---- the context

def notebook(puzzle, finds, judged):
    """The attempts so far. Judged: with the true amounts, the news and the solution when
    it is there. Not judged: only the paths, as the model wrote them."""
    out, shown = [], {}
    for f in finds:
        path = "; ".join(f["steps"]) or "(nenhum movimento válido)"
        if path in shown:
            shown[path][1] += 1
            continue
        line = path
        if judged and f["steps"]:
            line += "\n   quantidades verdadeiras (A, B): " + " ".join("(%d, %d)" % tuple(s) for s in f["states"])
            if f["new"]:
                line += "\n   descobertas: " + ", ".join("%d litros" % n for n in f["new"])
            if f["hit"] is not None:
                k = f["hit"]
                line += "\n   RESOLVE: depois do movimento %d, o jarro %s tem exatamente %d litros" % (
                    k + 1, "A" if f["states"][k][0] == puzzle["goal"] else "B", puzzle["goal"])
        shown[path] = [line, 1]
        out.append(path)
    return "Tentativas já feitas:\n" + "\n".join(
        "%d. %s%s" % (i + 1, shown[p][0], "" if shown[p][1] == 1 else "\n   repetida %d vezes" % shown[p][1])
        for i, p in enumerate(out))


def search_text(puzzle, finds, judged):
    if judged and any(f["hit"] is not None for f in finds):
        todo = "Uma tentativa acima já resolve. Retrabalhe essa descoberta: chegue à mesma quantidade com menos movimentos, se der."
    else:
        todo = "Faça uma nova tentativa, por um caminho diferente dos que já foram feitos%s." % (
            ", partindo das descobertas" if judged else "")
    return "%s\n\n%s\n\n%s" % (puzzles.ask(puzzle, "plain"), notebook(puzzle, finds, judged), todo)


def deliver_text(puzzle, finds, judged):
    return "%s\n\n%s\n\nAgora escreva a resposta final com a melhor tentativa, sem os movimentos que sobram. " \
           "Se nenhuma chegou lá, diga até onde chegou." % (puzzles.ask(puzzle, "plain"), notebook(puzzle, finds, judged))


# ---- measuring

def verdict(rows):
    """rows: {id, arm, label, rounds, touched, first_hit}. touched: the goal was in a jug
    in some attempt."""
    by = {(r["id"], r["arm"]): r for r in rows}
    ids = [i for i in dict.fromkeys(r["id"] for r in rows) if all((i, a) in by for a in ARMS)]
    got = {a: [by[i, a] for i in ids] for a in ARMS}
    won = {a: [r["label"] == "solved" for r in got[a]] for a in ARMS}
    out = {"puzzles": len(ids), "arms": {a: {
        "delivered": sum(won[a]), "false": sum(r["label"] == "false" for r in got[a]),
        "had_it_and_did_not_deliver": sum(r["touched"] and not w for r, w in zip(got[a], won[a])),
        "rounds": round(sum(r["rounds"] for r in got[a]) / max(len(ids), 1), 2),
        "paths": round(sum(r["paths"] for r in got[a]) / max(len(ids), 1), 2)} for a in ARMS}}
    if len(ids) < PUZZLES:
        return {**out, "verdict": "unfinished"}

    def beats(a, b, at=None):
        at = range(len(ids)) if at is None else at
        x, y = [won[a][i] for i in at], [won[b][i] for i in at]
        gain, p = (sum(x) - sum(y)) / max(len(x), 1), cm.beats(x, y)
        return {"gain": round(gain, 3), "p": p, "passes": gain >= MARGIN and p < P}
    # where the first attempt already held the solution the judged arms only rework it: nothing to be curious about
    searched = [i for i, r in enumerate(got["full"]) if not r["first_hit"]]
    out["satiety"] = beats("full", "constant")
    out["curiosity"] = {"retry": beats("full", "retry", searched), "random": beats("full", "random", searched)}
    out["searched"] = {"puzzles": len(searched), **{a: sum(won[a][i] for i in searched) for a in ARMS}}
    s, c = out["satiety"]["passes"], all(x["passes"] for x in out["curiosity"].values())
    out["verdict"] = {(True, True): "satiety and curiosity work", (True, False): "satiety works, the push does not",
                      (False, True): "the push works, satiety does not", (False, False): "does not pass"}[s, c]
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(verdict(cm.load(Path(sys.argv[1]) / "race.jsonl")), indent=1, ensure_ascii=False))
