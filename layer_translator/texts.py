"""Texts for the layer translator, all from files already on this machine. No download.

Code and manual pages come from the system. Optional, in sources/ next to this file:
  prose.json       [{"t": title, "texto": text}]
  math500.jsonl    one {"unique_id", "problem", "solution"} per line
  everyday.json    [{"group": name, "text": text}]

usage: python3 texts.py      writes data/texts.json: [{kind, doc, part, chat, prompt}]
A document stays whole on one side: part is train, choose or test.
"""
import glob
import gzip
import json
import os
import random
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
CUTS = {"prose": 6, "math": 3, "code": 3, "languages": 3, "everyday": 2}      # cuts per text
LANGS = ("pt_BR", "pt", "es", "fr", "de", "it", "ru", "ja", "zh_CN", "pl")
COUNTRIES = ("France Italy Spain Portugal Germany Austria Poland Greece Egypt Kenya Japan China India Peru Chile Cuba Canada Mexico Brazil Argentina "
             "Norway Sweden Finland Denmark Ireland Iceland Turkey Iran Iraq Israel Jordan Lebanon Syria Russia Ukraine Romania Bulgaria Hungary "
             "Croatia Serbia Belgium Netherlands Switzerland Thailand Vietnam Indonesia Malaysia Philippines Australia Nepal Pakistan Bangladesh "
             "Morocco Algeria Tunisia Nigeria Ghana Senegal Ethiopia Colombia Venezuela Ecuador Bolivia Uruguay Paraguay").split()
OPPOSITE = ("hot big fast happy light early strong rich hard full open clean young tall wide deep loud easy safe true dry near sweet thick empty "
            "cheap heavy brave smooth high").split()
TRANSLATE = ("casa cachorro gato livro mesa janela porta rua cidade escola carro barco peixe leite vinho fogo terra noite manhã irmão mãe pai filho "
             "chave sapato chuva neve verde azul vermelho").split()


def part_of(name):
    """60% train, 15% choose, 25% test, by the name of the document."""
    x = zlib.crc32(name.encode()) % 100
    return "train" if x < 60 else "choose" if x < 75 else "test"


def unroff(s):
    """Plain text of a manual page, good enough to read."""
    out = []
    for line in s.splitlines():
        if line.startswith((".\\\"", "'\\\"", ".TH", ".if", ".ie", ".el", ".de", ".ds", ".nr", ".so")):
            continue
        line = re.sub(r"^[.'][A-Za-z]{1,3}\b ?", "", line)
        line = re.sub(r"\\\((?:cq|aq|oq)|\\'", "'", line)
        line = re.sub(r"\\f(\[[^]]*\]|\([A-Z]{2}|.)", "", line)
        line = re.sub(r"\\\*?\(?\[?[a-zA-Z]{2}\]?", "", line.replace("\\-", "-").replace("\\&", "").replace("\\ ", " ")).replace("\\", "")
        out.append(line.strip().strip('"'))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", "\n".join(out))).strip()


def have(name):
    """What an optional file holds, or nothing."""
    if not (SOURCES / name).exists():
        return []
    s = (SOURCES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in s.splitlines() if line.strip()] if name.endswith(".jsonl") else json.loads(s)


def sources(rng):
    """(kind, document, text)"""
    for x in have("prose.json"):
        yield "prose", x["t"], x["texto"]
    for x in have("math500.jsonl"):
        yield "math", x["unique_id"], x["problem"] + "\n\n" + x["solution"]
    seen, files = set(), sorted(p for p in glob.glob("/usr/lib/python3*/**/*.py", recursive=True) if 4000 < os.path.getsize(p) < 200000)
    rng.shuffle(files)
    for p in files:
        name = os.path.basename(p)
        if name not in seen and len(seen) < 400 and name != "__init__.py":
            seen.add(name)
            s = open(p, encoding="utf-8", errors="replace").read()
            yield "code", name, s[len(s) // 3:len(s) // 3 + 3000]
    pages = [(g, p) for g in LANGS for p in sorted(glob.glob("/usr/share/man/%s/*/*" % g))]
    rng.shuffle(pages)
    left = 400
    for g, p in pages:                                    # the document is the page, whatever the language
        s = unroff((gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8", errors="replace").read())
        if len(s) > 600 and left:
            left -= 1
            yield "languages", os.path.basename(p).split(".")[0], s[200:3200]
    for i, x in enumerate(have("everyday.json")):
        yield "everyday", "%s %d" % (x["group"], i), x["text"]


def answers():
    """Questions whose first word already is the answer. The document is the thing asked about."""
    for c in COUNTRIES:
        yield "capital " + c, "What is the capital of %s? Answer with one word." % c
    for w in OPPOSITE:
        yield "opposite " + w, "What is the opposite of '%s'? Answer with one word." % w
    for w in TRANSLATE:
        yield "translate " + w, "Traduza para o inglês: %s. Responda só com uma palavra." % w
    for a in range(3, 95, 7):
        for b in (4, 17, 38, 59):
            yield "sum %d" % a, "%d + %d = ? Answer with the number only." % (a, b)


def cut(rng, text, kind):
    """The text up to a random point, never less than 80 characters nor more than 1,600."""
    top = min(len(text) - 1, 1600)
    if top < 90:
        return None
    n = rng.randint(80, top)
    s = text[max(0, n - 1600):n]
    return s if re.search(r"[぀-ヿ一-鿿]", s) else s.rsplit(" ", 1)[0].rstrip()


def build(rng, src, ask):
    out, seen = [], set()
    for kind, doc, text in src:
        for _ in range(CUTS[kind]):
            p = cut(rng, text, kind)
            if p and len(p) >= 60 and p not in seen:
                seen.add(p)
                out.append({"kind": kind, "doc": kind + ": " + doc, "chat": False, "prompt": p})
    out += [{"kind": "answers", "doc": "answers: " + d, "chat": True, "prompt": q} for d, q in ask]
    for x in out:
        x["part"] = part_of(x["doc"])
    rng.shuffle(out)                                      # a run that stops early still has every kind
    return out


def main():
    rng = random.Random(27)
    out = build(rng, list(sources(rng)), answers())
    (HERE / "data").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "data/texts.json", "w", encoding="utf-8"), ensure_ascii=False)
    for k in sorted({x["kind"] for x in out}):
        a = [x for x in out if x["kind"] == k]
        print("%-11s %5d cuts, %4d documents, test %4d cuts of %d documents" % (k, len(a), len({x["doc"] for x in a}),
              sum(x["part"] == "test" for x in a), len({x["doc"] for x in a if x["part"] == "test"})))
    print(len(out), "cuts in all")


if __name__ == "__main__":
    main()
