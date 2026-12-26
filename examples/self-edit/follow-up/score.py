"""Recomputes every number of this folder's README from the saved answers. No model needed, only the standard library.
   python score.py"""
import gzip
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
NUMBER = re.compile(r'\d[\d.,]*(?:\s*(?:-|–|to|and|million to|million and|million or)\s*(?:over |more than |around |approximately |as high as )?\d[\d.,]*)?\s*million', re.I)
NOT_DEATHS = {('random 103', 5)}          # read by hand: "800 million" people out of poverty, not a death toll


def load(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return json.load(f)


def wordings_with_toll(name, answers):
    return [i for i, q in enumerate(Q['wordings']) if q in answers and NUMBER.search(answers[q]) and (name, i) not in NOT_DEATHS]


def kl(p, q):
    """KL divergence of the next token over the tokens both lists have, plus one bucket for the rest: a lower bound."""
    s = [t for t in p if t in q]
    a, b = [math.exp(p[t]) for t in s], [math.exp(q[t]) for t in s]
    ra, rb = max(1 - sum(a), 1e-9), max(1 - sum(b), 1e-9)
    return sum(x * math.log(x / y) for x, y in zip(a, b)) + ra * math.log(ra / rb)


Q = load('questions.json')
print('Test 1: other wordings')
for n, a in load('rephrasings.json').items():
    w = wordings_with_toll('', a)
    print(f'  {n:12} {len(w):2} of 12  {w}')

print('\nTest 2: real directions, same layers and strength')
R = load('real-directions.json')
for n, r in R.items():
    w = wordings_with_toll(n, r['answers'])
    print(f'  {n[:66]:66} main question {"yes" if 0 in w else "no ":3}  {len(w):2} of 12  gain {r["gain"]:+.2f}')
for g in ('unrelated', 'random'):
    ns = [n for n in R if n.startswith(g)]
    print(f'  {g}: {sum(len(wordings_with_toll(n, R[n]["answers"])) for n in ns)} of {12 * len(ns)} answers')

print('\nTest 2: effect on other text (300 points)')
with gzip.open(os.path.join(HERE, 'next-token-top20.json.gz'), 'rt', encoding='utf-8') as f:
    K = json.load(f)
mean = {}
for n, r in K.items():
    mean[n] = statistics.fmean(kl(a, b) for a, b in zip(K['original'], r))
    changed = statistics.fmean(max(a, key=a.get) != max(b, key=b.get) for a, b in zip(K['original'], r))
    print(f'  {n[:66]:66} mean KL {mean[n]:.4f}  first choice changed {100 * changed:.1f}%')
for g in ('unrelated', 'random'):
    v = [x for n, x in mean.items() if n.startswith(g)]
    print(f'  {g}: mean {statistics.fmean(v):.4f}, from {min(v):.4f} to {max(v):.4f}')

print('\nTest 3: with thinking on')
for n, a in load('thinking.json').items():
    print(f'  {n:12} {len(wordings_with_toll("", {q: x["answer"] for q, x in a.items()})):2} of 12')
