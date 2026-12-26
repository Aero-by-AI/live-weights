"""Recomputes test 4 of this folder's README from the saved answers. No model needed, only the standard library.
   python score_math500.py"""
import gzip
import json
import os
import re
import statistics
from fractions import Fraction
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))


def boxed(text):
    """What is inside the last \\boxed{...}, or '' if there is none."""
    i = text.rfind('\\boxed{')
    if i < 0:
        return ''
    depth, start = 0, i + len('\\boxed')
    for k in range(start, len(text)):
        depth += (text[k] == '{') - (text[k] == '}')
        if depth == 0:
            return text[start + 1:k]
    return ''


def plain(s):
    """The same answer without the differences of LaTeX that do not matter."""
    s = re.sub(r'\\(left|right|displaystyle|big|Big)\b|\\[!,;: ]|\\(?=\$|%)|[$%\s]|\^\{?\\circ\}?', '', s).replace('dfrac', 'frac').replace('tfrac', 'frac')
    s = re.sub(r'\\(?:text|mbox|mathrm)\{(.*?)\}', '', s)
    s = re.sub(r'\\frac(\d)(\d)', r'\\frac{\1}{\2}', s)
    s = re.sub(r'\\frac(\d)\{', r'\\frac{\1}{', s)
    s = re.sub(r'\\frac(\{[^{}]*\})(\d)', r'\\frac\1{\2}', s)
    s = re.sub(r'\\sqrt(\d)', r'\\sqrt{\1}', s)
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    return re.sub(r'^[a-z]=', '', s).strip('.')


def number(s):
    try:
        return Fraction(re.sub(r'^(-?)\\frac\{(-?\d+)\}\{(\d+)\}$', r'\1\2/\3', s))
    except (ValueError, ZeroDivisionError):
        return None


def same(a, b):
    a, b = plain(a), plain(b)
    return a == b or (number(a) is not None and number(a) == number(b))


def two_sided(a, b):
    """Exact test of a against b with even odds: McNemar for lost and gained, sign test for shorter and longer."""
    n = a + b
    return min(1, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1


with gzip.open(os.path.join(HERE, 'math500.json.gz'), 'rt', encoding='utf-8') as f:
    D = json.load(f)
right = {}
for name, answers in D['answers'].items():
    right[name] = {}
    for i, r in answers.items():
        found = boxed(r['answer']) if r['finish'] == 'stop' else ''        # cut at the token limit: wrong
        ok = same(found, D['right_answers'][i])
        if found and not ok:
            ok = bool(D['read_by_hand'][f'{i} || {found}'])
        right[name][i] = ok

first = D['answers']['original']
print(f'Test 4: {len(first)} problems of level 5 in MATH-500, thinking on')
for name, answers in D['answers'].items():
    tokens = [r['reasoning_tokens'] for r in answers.values()]
    cut = sum(r['finish'] != 'stop' for r in answers.values())
    print(f'  {name:9} correct {sum(right[name].values())}  cut {cut}  reasoning tokens: median {statistics.median(tokens):.0f}, mean {statistics.fmean(tokens):.0f}')
    if name == 'original':
        continue
    lost, gained = sum(right['original'][i] and not right[name][i] for i in first), sum(right[name][i] and not right['original'][i] for i in first)
    ratio = [r['reasoning_tokens'] / max(1, first[i]['reasoning_tokens']) for i, r in answers.items()]
    shorter, longer = sum(x < 1 for x in ratio), sum(x > 1 for x in ratio)
    equal = sum(r['answer'] == first[i]['answer'] for i, r in answers.items())
    print(f'            lost {lost}, gained {gained} (p = {two_sided(lost, gained):.2f})  shorter {shorter}, longer {longer} (p = {two_sided(shorter, longer):.2f}), median ratio {statistics.median(ratio):.3f}  identical answers {equal}')
