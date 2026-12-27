"""eval-mutation: if the model silently got worse, would your test battery notice?

run      damages the loaded model on purpose, one tensor at a time, asks the user's battery and an independent reference
         battery each time, puts the bytes back, and reports which real degradations the battery missed.
distill  from the report of a run, picks K items of the battery that keep most of its ability to notice damage.
restore  puts the weights back if a run was killed.
"""
import argparse
import collections
import fnmatch
import hashlib
import json
import os
import signal
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwkit import diff, engines, gguf_io, report, work

FAMILIES = ('zero', 'noise', 'precision', 'bitflip')
LEVELS = {'zero': [0], 'noise': [0.1, 0.3, 1.0], 'precision': [6, 4, 3], 'bitflip': [1, 16, 256]}
ENCODES = {'F32': 4, 'F16': 2, 'Q8_0': 34}      # types the kit can write -> bytes per block
CHUNK = 34 * 128 * 1024                         # whole blocks of every type, and whole groups of 32 values
SENSITIVE, BLIND, ENOUGH = 0.9, 0.5, 5
VANISHED, HARMLESS, CAUGHT, MISSED = 'vanished', 'no degradation shown', 'caught', 'missed'


class AppError(Exception):
    pass


# ---------- the mutants ----------

def label(family, level):
    return family if family == 'zero' else f'{family} {level:g}'


def plan(tensors, families=FAMILIES, levels=None, targets=None, max_mutants=120, seeds=(0,)):
    """(mutants, not_applicable). Candidates are every target tensor x family x level (x seed for the random families).
    Above max_mutants, candidates are picked so that layers, tensor kinds, families and levels stay evenly used."""
    levels = dict(LEVELS, **(levels or {}))
    if targets:
        names = [n for n in tensors if any(fnmatch.fnmatch(n, p) for p in targets)]
    else:
        names = [n for n in tensors if diff.layer_of(n) is not None]
    if not names:
        raise AppError('No tensor matches --targets.')
    if max_mutants < 1 or not seeds or min(seeds) < 0:
        raise AppError('At least one mutant and one seed are needed, and seeds cannot be negative.')
    pool, skipped = [], collections.Counter()
    for f in families:
        if f not in FAMILIES:
            raise AppError(f'Unknown family "{f}". Choose from {", ".join(FAMILIES)}.')
        for lv in levels[f]:
            if (f == 'precision' and lv < 2) or (f == 'noise' and lv <= 0) or (f == 'bitflip' and lv < 1) \
                    or (f in ('precision', 'bitflip') and lv != int(lv)):
                raise AppError(f'{lv:g} is not a valid level for {f}.')
            for n in names:
                if f in ('noise', 'precision') and tensors[n]['type'] not in ENCODES:
                    skipped[(f, tensors[n]['type'])] += 1
                    continue
                for s in (seeds if f in ('noise', 'bitflip') else seeds[:1]):
                    pool.append({'tensor': n, 'layer': diff.layer_of(n), 'kind': diff.kind_of(n), 'type': tensors[n]['type'],
                                 'family': f, 'level': lv, 'seed': int(s)})
    rng = np.random.default_rng(seeds[0])
    pool = [pool[i] for i in rng.permutation(len(pool))]
    if len(pool) > max_mutants:
        used, chosen = collections.Counter(), []

        def keys(m):
            return (('tensor', m['tensor']), ('layer', m['layer']), ('kind', m['kind']), ('family', m['family']),
                    ('level', m['family'], m['level']))
        while len(chosen) < max_mutants:
            i = min(range(len(pool)), key=lambda j: sum(used[k] for k in keys(pool[j])))
            m = pool.pop(i)
            used.update(keys(m))
            chosen.append(m)
        pool = chosen
    order = {n: i for i, n in enumerate(tensors)}
    pool.sort(key=lambda m: (order[m['tensor']], FAMILIES.index(m['family']), m['level'], m['seed']))
    for i, m in enumerate(pool):
        m['id'] = i
    return pool, [{'family': f, 'type': t, 'combinations': c} for (f, t), c in sorted(skipped.items())]


def coarser(x, bits):
    """Values rounded to a grid of `bits` bits, per block of 32 values."""
    pad = np.zeros(-len(x) % 32, np.float32)
    b = np.concatenate([x, pad]).reshape(-1, 32)
    scale = np.abs(b).max(1, keepdims=True) / (2 ** (int(bits) - 1) - 1)
    return (np.round(b / np.where(scale > 0, scale, 1)) * scale).reshape(-1)[:len(x)].astype(np.float32)


def encode_change(type_name, old, before, after):
    """Bytes for `after`. A block that decodes to the same numbers as before, or whose encoding does not move, keeps its
    original bytes: neither re-encoding nor a different spelling of the same values counts as a change."""
    size = ENCODES[type_name]
    a = np.frombuffer(gguf_io.to_bytes(type_name, before), 'u1').reshape(-1, size)
    b = np.frombuffer(gguf_io.to_bytes(type_name, after), 'u1').reshape(-1, size).copy()
    values = gguf_io.to_numbers(type_name, b.tobytes()).reshape(len(b), -1)
    same = (a == b).all(1) | (values == before.reshape(len(b), -1)).all(1)
    b[same] = np.frombuffer(old, 'u1').reshape(-1, size)[same]
    return b.tobytes()


def _put(engine, swap, name, start, old, new):
    """Writes and reads back. Returns how many bytes are now different from the original ones."""
    swap.put(name, new, start)
    now = engine.read(name, start, len(new))
    if now != new:
        raise AppError(f'The engine did not keep the bytes written to {name}. The run stops here.')
    return int(np.count_nonzero(np.frombuffer(now, 'u1') != np.frombuffer(old, 'u1')))


def apply_mutant(engine, swap, m):
    """Damages one tensor. Returns the number of bytes that really changed in the engine."""
    name, fam, level = m['tensor'], m['family'], m['level']
    t = engine.tensors()[name]
    rng = np.random.default_rng([m['seed'], zlib.crc32(name.encode()), FAMILIES.index(fam), int(round(level * 1e6))])
    changed = 0
    if fam == 'bitflip':
        bits = rng.choice(t['bytes'] * 8, size=min(int(level), t['bytes'] * 8), replace=False)
        masks = collections.Counter()
        for b in bits.tolist():
            masks[b // 8] += 1 << (b % 8)
        for pos, mask in sorted(masks.items()):
            old = engine.read(name, pos, 1)
            changed += _put(engine, swap, name, pos, old, bytes([old[0] ^ mask]))
        return changed
    spread = 0.0
    if fam == 'noise':                          # standard deviation of the whole tensor, chunk by chunk
        n = total = squares = 0
        for p in range(0, t['bytes'], CHUNK):
            x = gguf_io.to_numbers(t['type'], engine.read(name, p, min(CHUNK, t['bytes'] - p))).astype(np.float64)
            n, total, squares = n + x.size, total + x.sum(), squares + (x * x).sum()
        spread = float(np.sqrt(max(0.0, squares / n - (total / n) ** 2)))
    for p in range(0, t['bytes'], CHUNK):
        old = engine.read(name, p, min(CHUNK, t['bytes'] - p))
        if fam == 'zero':
            new = bytes(len(old))
        else:
            x = gguf_io.to_numbers(t['type'], old)
            y = coarser(x, level) if fam == 'precision' else (x + rng.normal(0, level * spread, x.size)).astype(np.float32)
            new = encode_change(t['type'], old, x, y)
        changed += _put(engine, swap, name, p, old, new)
    return changed


def put_back(engine, swap, name):
    swap.restore(name)
    h = hashlib.sha256()
    size = engine.tensors()[name]['bytes']
    for p in range(0, size, CHUNK):
        h.update(engine.read(name, p, min(CHUNK, size - p)))
    if h.hexdigest() != swap.kept[name]['sha']:
        raise AppError(f'{name} did not come back to its original bytes. The run stops here.')


# ---------- measuring ----------

def scored(items, what):
    keep = [it for it in items if 'expect' in it]
    if not keep:
        raise AppError(f'The {what} has no item with an "expect" answer, so nothing can be marked right or wrong.')
    return keep


def moves(before, after):
    """Per item: 1 = right before and wrong now, -1 = wrong before and right now, 0 = no change. Sum = net drop in items."""
    return [int(a['ok']) - int(b['ok']) for a, b in zip(before, after)]


def raise_threshold(drops, start, allowed):
    """Smallest threshold >= start whose false-alarm rate over the no-op drops is within `allowed`."""
    t = start
    while sum(d >= t for d in drops) / len(drops) > allowed:
        t += 1
    return t


def halves(mutants, seed):
    """Two halves of similar size. All mutants of one tensor go to the same half: they are near copies of each other."""
    by = collections.defaultdict(list)
    for m in mutants:
        by[m['tensor']].append(m['id'])
    names = sorted(by)
    np.random.default_rng(seed).shuffle(names)
    a, b = [], []
    for n in names:
        (a if len(a) <= len(b) else b).extend(by[n])
    return sorted(a), sorted(b)


def tally(rows):
    c, total = sum(m['class'] == CAUGHT for m in rows), sum(m['class'] in (CAUGHT, MISSED) for m in rows)
    return {'caught': c, 'degraded': total, 'score': c / total if total else None}


def breakdown(rows, key):
    by = {}
    for m in rows:
        if m['class'] in (CAUGHT, MISSED):
            by.setdefault(key(m), []).append(m)
    return [dict(tally(v), name=str(k)) for k, v in by.items()]


def verdict(t):
    if t['degraded'] < ENOUGH:
        return 'not enough degrading mutants to judge'
    return 'sensitive' if t['score'] >= SENSITIVE else 'blind' if t['score'] < BLIND else 'partial'


def controls(ref_moves, user_alarm, size, how_many, seed, alarm_drop, min_drop):
    """Random batteries of the same size drawn from the reference.
    score: over the mutants the whole reference calls degraded. The control has an edge there, as its items also judge.
    fair_score / fair_user: harm is decided only by the reference items OUTSIDE the control, for both batteries."""
    out, n = [], ref_moves.shape[1]
    if size >= n:                               # the draw would be the reference itself
        return out
    bad = ref_moves.sum(1) >= min_drop
    for k in range(how_many):
        pick = np.sort(np.random.default_rng([seed, k]).choice(n, size, replace=False))
        alarm = ref_moves[:, pick].sum(1) >= alarm_drop
        rest = np.delete(ref_moves, pick, axis=1).sum(1) >= min_drop
        out.append({'items': pick.tolist(), 'score': float(alarm[bad].mean()) if bad.any() else None,
                    'fair_degraded': int(rest.sum()), 'fair_score': float(alarm[rest].mean()) if rest.any() else None,
                    'fair_user': float(user_alarm[rest].mean()) if rest.any() else None})
    return out


def _plain(o):
    return o.item() if hasattr(o, 'item') else str(o)


def read_checkpoint(path, sign):
    """The saved part of a run that did not finish, or None when there is none or it belongs to another plan."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            saved = json.load(f)
    except ValueError:
        return None
    return saved if saved.get('sign') == sign else None


def write_checkpoint(path, data):
    """On disk for good before the next mutant starts: the machine itself may go down in the middle of a run."""
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(data, f, default=_plain)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


def run_mutation(engine, battery, reference, journal, families=FAMILIES, levels=None, targets=None, max_mutants=120,
                 seeds=(0,), alarm=0.0, alarm_drop=1, min_drop=1, noops=4, control_batteries=20, progress=None,
                 checkpoint=None, pace=None, skip=None):
    """checkpoint: a file that keeps every measured mutant, so the same command continues a run that died.
    pace: (seconds of work, seconds of rest). The rest happens between mutants, with every weight back in place.
    skip: tensor name patterns not to touch. The plan stays the same (so a saved run still continues); the planned
    mutants on those tensors that were not measured yet are left out and listed in the report."""
    if alarm_drop < 1 or min_drop < 1 or noops < 2 or not 0 <= alarm <= 1 or control_batteries < 0:
        raise AppError('Drops must be 1 or more, --noops 2 or more, --alarm between 0 and 1, --control-batteries 0 or more.')
    say = progress or (lambda text: None)
    dropped = {'battery': len(battery), 'reference': len(reference)}
    battery, reference = scored(battery, 'battery'), scored(reference, 'reference')
    dropped = {'battery': dropped['battery'] - len(battery), 'reference': dropped['reference'] - len(reference)}
    mutants, skipped = plan(engine.tensors(), families, levels, targets, max_mutants, seeds)
    if not mutants:
        raise AppError('No mutant can be made: noise and precision need tensors stored as F32, F16 or Q8_0. Add zero or bitflip.')
    each = len(battery) + len(reference)
    say(f'{len(mutants)} mutants, up to {each * (len(mutants) + noops + 1)} questions.')
    sign = hashlib.sha256(json.dumps([
        [[m['tensor'], m['family'], m['level'], m.get('seed')] for m in mutants],
        sorted([n, t['type'], t['bytes']] for n, t in engine.tensors().items()),
        [[it['prompt'], it.get('expect')] for it in battery], [[it['prompt'], it.get('expect')] for it in reference],
        [alarm, alarm_drop, min_drop, noops]], default=_plain).encode()).hexdigest()
    saved, done, block = read_checkpoint(checkpoint, sign), {}, time.monotonic()
    first = set(halves(mutants, seeds[0])[0])
    measured = {m['id'] for m in saved['mutants']} if saved else set()
    left_out = [m for m in mutants if m['id'] not in measured and any(fnmatch.fnmatch(m['tensor'], p) for p in skip or [])]
    if left_out:
        mutants = [m for m in mutants if m['id'] not in {x['id'] for x in left_out}]
        say(f'{len(left_out)} planned mutants left out (--skip).')
    if not mutants:
        raise AppError('--skip leaves no mutant to run.')

    def ask():
        with np.errstate(all='ignore'):         # a damaged model may well produce overflow or NaN
            return work.run(engine, battery), work.run(engine, reference)

    with work.Swap(engine, journal, 'eval-mutation', 'mutation testing of a battery') as sw:
        clean_b, clean_r = ask()
        if not any(r['ok'] for r in clean_r):
            raise AppError('The clean model gets every reference item wrong, so no degradation could be seen.')
        if saved:
            if [r['ok'] for r in clean_b] != saved['clean_b'] or [r['ok'] for r in clean_r] != saved['clean_r']:
                raise AppError('The untouched model no longer answers as it did in the saved part of this run. '
                               f'Delete {checkpoint} to start again.')
            done = {m['id']: m for m in saved['mutants']}
            say(f'Continuing: {len(done)} of {len(mutants)} mutants were already measured.')
        # no-op controls: nothing touched, then identical bytes written back
        noop = saved['noops'] if saved else []
        for i in range(0 if saved else noops):
            kind = 'untouched' if i < noops - noops // 2 else 'identical bytes written'
            if kind != 'untouched':
                name = mutants[(i * 7919) % len(mutants)]['tensor']
                for p in range(0, engine.tensors()[name]['bytes'], CHUNK):
                    old = engine.read(name, p, min(CHUNK, engine.tensors()[name]['bytes'] - p))
                    _put(engine, sw, name, p, old, old)
            b, r = ask()
            noop.append({'kind': kind, 'battery_drop': sum(moves(clean_b, b)), 'reference_drop': sum(moves(clean_r, r))})
        drops_b, drops_r = [x['battery_drop'] for x in noop], [x['reference_drop'] for x in noop]
        use_alarm, use_drop = raise_threshold(drops_b, alarm_drop, alarm), raise_threshold(drops_r, min_drop, alarm)
        calibration = {'noops': noop, 'allowed_rate': alarm,
                       'alarm_drop_asked': alarm_drop, 'alarm_drop_used': use_alarm,
                       'false_alarm_rate_asked': sum(d >= alarm_drop for d in drops_b) / noops,
                       'false_alarm_rate_used': sum(d >= use_alarm for d in drops_b) / noops,
                       'min_drop_asked': min_drop, 'min_drop_used': use_drop,
                       'reference_false_rate_asked': sum(d >= min_drop for d in drops_r) / noops}
        right_r = sum(r['ok'] for r in clean_r)
        for m in mutants:
            m['half'] = 1 if m['id'] in first else 2
            if m['id'] in done:
                m.update(done[m['id']])
                continue
            m['bytes_changed'] = apply_mutant(engine, sw, m)
            if not m['bytes_changed']:
                m['class'] = VANISHED
            else:
                b, r = ask()
                mb, mr = moves(clean_b, b), moves(clean_r, r)
                c = work.compare(clean_r, r)
                m.update(battery_moves=mb, reference_moves=mr, battery_drop=sum(mb), reference_drop=sum(mr),
                         reference_p=c['p'], reference_accuracy=work.accuracy(r), alarm=sum(mb) >= use_alarm)
                if m['reference_drop'] >= use_drop:
                    m['class'] = CAUGHT if m['alarm'] else MISSED
                    m['severity'] = 'catastrophic' if 2 * sum(x['ok'] for x in r) <= right_r else 'subtle'
                else:
                    m['class'] = HARMLESS
            put_back(engine, sw, m['tensor'])
            done[m['id']] = m
            if checkpoint:
                write_checkpoint(checkpoint, {'sign': sign, 'clean_b': [r['ok'] for r in clean_b], 'clean_r': [r['ok'] for r in clean_r],
                                              'noops': noop, 'mutants': list(done.values())})
            if (m['id'] + 1) % 10 == 0:
                say(f'{m["id"] + 1} of {len(mutants)} mutants done.')
            if pace and len(done) < len(mutants) and time.monotonic() - block >= pace[0]:
                say(f'Resting {pace[1]:g} s, every weight back in place.')
                time.sleep(pace[1])
                block = time.monotonic()

    # everything below only reads the measurements
    asked = [m for m in mutants if m['class'] != VANISHED]
    bad = [m for m in mutants if m['class'] in (CAUGHT, MISSED)]
    missed = [m for m in bad if m['class'] == MISSED]
    ref = np.array([m['reference_moves'] for m in asked]).reshape(len(asked), len(reference))
    ctl = controls(ref, np.array([m['alarm'] for m in asked], bool), len(battery), control_batteries, seeds[0], use_alarm, use_drop)
    groups = []
    for g in dict.fromkeys(it['group'] for it in reference if it.get('group')):
        idx = [i for i, it in enumerate(reference) if it.get('group') == g]
        groups.append({'group': g, 'reference_items': len(idx), 'battery_items': sum(it.get('group') == g for it in battery),
                       'broken_when_missed': sum(m['reference_moves'][i] == 1 for m in missed for i in idx),
                       'missed_mutants_touching_it': sum(any(m['reference_moves'][i] == 1 for i in idx) for m in missed),
                       'broken_when_caught': sum(m['reference_moves'][i] == 1 for m in bad if m['class'] == CAUGHT for i in idx)})
    groups.sort(key=lambda g: -g['broken_when_missed'] / g['reference_items'])
    score = tally(mutants)
    prompts = {it['prompt'] for it in reference}
    return {
        'app': 'eval-mutation', 'command': 'run', 'engine': engine.name, 'verdict': verdict(score), 'score': score,
        'thresholds': {'sensitive': SENSITIVE, 'blind': BLIND, 'enough': ENOUGH},
        'settings': {'families': list(families), 'seeds': list(seeds), 'max_mutants': max_mutants, 'targets': targets or 'every layer tensor',
                     'skip': list(skip or [])},
        'left_out': [{'id': m['id'], 'tensor': m['tensor'], 'family': m['family'], 'level': m['level']} for m in left_out],
        'classes': {c: sum(m['class'] == c for m in mutants) for c in (VANISHED, HARMLESS, CAUGHT, MISSED)},
        'alarms_without_shown_harm': sum(m['class'] == HARMLESS and m['alarm'] for m in mutants),
        'severity': {s: tally([m for m in bad if m['severity'] == s]) for s in ('subtle', 'catastrophic')},
        'halves': [tally([m for m in mutants if m['half'] == h]) for h in (1, 2)],
        'by': {'family': breakdown(mutants, lambda m: m['family']), 'level': breakdown(mutants, lambda m: label(m['family'], m['level'])),
               'layer': breakdown(mutants, lambda m: m['layer']), 'kind': breakdown(mutants, lambda m: m['kind'])},
        'clean': {'battery_right': sum(r['ok'] for r in clean_b), 'battery_items': len(battery),
                  'reference_right': right_r, 'reference_items': len(reference)},
        'items_without_expect': dropped, 'shared_prompts': sum(it['prompt'] in prompts for it in battery),
        'calibration': calibration, 'controls': ctl, 'groups': groups, 'not_applicable': skipped,
        'battery': battery, 'battery_clean_ok': [r['ok'] for r in clean_b], 'reference': reference,
        'kill_matrix': {'mutants': [m['id'] for m in asked], 'rows': [[int(v == 1) for v in m['battery_moves']] for m in asked]},
        'mutants': mutants}


# ---------- distill ----------

def choose(net, size, need, clean_ok):
    """Greedy cover. net = mutants x items (1 broke, -1 fixed itself). Each step adds the item that brings the most
    not-yet-caught mutants to the alarm; ties go to the lowest index. When nothing new can be caught, a new round starts
    with the items left, so the extra items give a second chance instead of being arbitrary."""
    chosen, this_round = [], np.zeros(len(net), int)
    while len(chosen) < size:
        left = [i for i in range(net.shape[1]) if i not in chosen]

        def gain(i):
            after = this_round + net[:, i]
            return (int((after >= need).sum() - (this_round >= need).sum()),
                    int(np.minimum(after, need).sum() - np.minimum(this_round, need).sum()))
        best = max(left, key=lambda i: (gain(i), -i))
        if max(gain(best)) <= 0:
            if this_round.any():
                this_round = np.zeros(len(net), int)
                continue
            best = max(left, key=lambda i: (bool(clean_ok[i]), -i))
        chosen.append(best)
        this_round = this_round + net[:, best]
    return chosen


def distill(rep, size, seed=0, random_subsets=200):
    if rep.get('app') != 'eval-mutation' or rep.get('command') != 'run':
        raise AppError('--from needs the JSON report of "eval_mutation.py run".')
    n = len(rep['battery'])
    if not 1 <= size <= n:
        raise AppError(f'--size must be between 1 and {n}, the number of items in the battery.')
    if random_subsets < 1:
        raise AppError('--random-subsets must be 1 or more.')
    bad = [m for m in rep['mutants'] if m['class'] in (CAUGHT, MISSED)]
    a, b = halves(bad, seed)
    if not a or not b:
        raise AppError('The run has degrading mutants in fewer than two tensors, so there is nothing to hold out. Run more mutants.')
    need = rep['calibration']['alarm_drop_used']
    net = {m['id']: m['battery_moves'] for m in bad}
    A, B = (np.array([net[i] for i in ids]) for ids in (a, b))
    chosen = choose(A, size, need, rep['battery_clean_ok'])
    subsets = [np.random.default_rng([seed, k]).choice(n, size, replace=False) for k in range(random_subsets)]

    def measure(M):
        def share(items):
            return float((M[:, items].sum(1) >= need).mean())
        rnd = [share(s) for s in subsets]
        mine = share(chosen)
        return {'mutants': len(M), 'chosen': mine, 'full': share(list(range(n))), 'random_mean': float(np.mean(rnd)),
                'random_best': max(rnd), 'random_at_least_as_good': sum(r >= mine for r in rnd)}
    sel, held = measure(A), measure(B)
    if held['mutants'] < ENOUGH:
        word = 'not enough degrading mutants to judge'
    elif held['chosen'] <= held['random_mean']:
        word = 'no better than random'
    else:
        word = 'useful' if held['chosen'] >= 0.8 * held['full'] else 'partial'
    return {'app': 'eval-mutation', 'command': 'distill', 'verdict': word, 'size': size, 'battery_items': n, 'seed': seed,
            'random_subsets': random_subsets, 'alarm_drop': need, 'chosen': chosen, 'items': [rep['battery'][i] for i in chosen],
            'selection': sel, 'held_out': held, 'selection_mutants': a, 'held_out_mutants': b}


# ---------- reports ----------

def pct(x):
    return 'n/a' if x is None else f'{100 * x:.0f}%'


def frac(t):
    return f'{t["caught"]} of {t["degraded"]} ({pct(t["score"])})'


def control_summary(rep):
    s = [c['score'] for c in rep['controls'] if c['score'] is not None]
    f = [c for c in rep['controls'] if c['fair_score'] is not None]
    out = {'n': len(s)}
    if s:
        out.update(mean=float(np.mean(s)), low=min(s), high=max(s))
    if f:
        out.update(fair=float(np.mean([c['fair_score'] for c in f])), fair_user=float(np.mean([c['fair_user'] for c in f])))
    return out


def blind_spots(rep):
    return [g for g in rep['groups'] if g['broken_when_missed']]


def run_notes(rep):
    c, out = rep['calibration'], []
    if rep.get('left_out'):
        names = sorted({m['tensor'] for m in rep['left_out']})
        out.append(f'{len(rep["left_out"])} planned mutants were left out on request (--skip), on {len(names)} tensors: '
                   f'{", ".join(names[:6])}{" ..." if len(names) > 6 else ""}. Nothing is known about damage there.')
    if c['alarm_drop_used'] != c['alarm_drop_asked']:
        out.append(f'The untouched model raised the alarm in {pct(c["false_alarm_rate_asked"])} of the no-op runs, so the alarm now '
                   f'needs a drop of {c["alarm_drop_used"]} items instead of {c["alarm_drop_asked"]}.')
    if c['min_drop_used'] != c['min_drop_asked']:
        out.append(f'The reference itself moved in no-op runs, so harm now means a drop of {c["min_drop_used"]} items instead of {c["min_drop_asked"]}.')
    if rep['shared_prompts']:
        out.append(f'{rep["shared_prompts"]} battery items are also in the reference. The reference is not independent for them, which inflates the score.')
    if rep['clean']['battery_items'] >= rep['clean']['reference_items']:
        out.append('No random batteries to compare with: the reference must have more items than the battery.')
    wrong = rep['clean']['battery_items'] - rep['clean']['battery_right']
    if wrong:
        out.append(f'{wrong} battery items are already wrong on the clean model and can never raise the alarm.')
    for what, k in rep['items_without_expect'].items():
        if k:
            out.append(f'{k} {what} items have no "expect" answer and were left out.')
    if rep['alarms_without_shown_harm']:
        out.append(f'{rep["alarms_without_shown_harm"]} mutants set off the battery while the reference showed no harm; the reference may be too narrow there.')
    for s in rep['not_applicable']:
        out.append(f'Not applicable: {s["family"]} on {s["type"]} tensors ({s["combinations"]} tensor and level combinations), because that type cannot be written back.')
    return out


def run_text(rep):
    k, c, cs = rep['classes'], rep['calibration'], control_summary(rep)
    out = [f'Battery: {rep["verdict"]}. Caught {frac(rep["score"])} of the real degradations.',
           f'  subtle        {frac(rep["severity"]["subtle"])}', f'  catastrophic  {frac(rep["severity"]["catastrophic"])}',
           f'  half 1 / 2    {frac(rep["halves"][0])} / {frac(rep["halves"][1])}']
    if 'mean' in cs:
        out.append(f'  random batteries of the same size: mean {pct(cs["mean"])}, from {pct(cs["low"])} to {pct(cs["high"])} ({cs["n"]} drawn from the reference)')
    if 'fair' in cs:
        out.append(f'  same, harm judged only by items outside the random battery: random {pct(cs["fair"])}, yours {pct(cs["fair_user"])}')
    out.append(f'Mutants: {len(rep["mutants"])} = {k[CAUGHT]} caught + {k[MISSED]} missed + {k[HARMLESS]} no degradation shown + {k[VANISHED]} vanished.')
    out.append(f'False alarms on {len(c["noops"])} no-op runs: {pct(c["false_alarm_rate_used"])} at a drop of {c["alarm_drop_used"]} item(s).')
    spots = blind_spots(rep)
    if spots:
        out.append('Broken in the reference while the battery stayed silent: ' + ', '.join(
            f'{g["group"]} ({g["broken_when_missed"]} item breaks; {g["battery_items"]} battery items)' for g in spots) + '.')
    return '\n'.join(out + run_notes(rep))


def run_html(rep):
    k, c, cs = rep['classes'], rep['calibration'], control_summary(rep)
    tone = {'sensitive': 'good', 'partial': 'warn', 'blind': 'bad'}.get(rep['verdict'], 'plain')
    blocks = [
        ('verdict', rep['verdict'], f'The battery noticed {frac(rep["score"])} of the changes that really made the model worse. '
         f'Sensitive: {pct(SENSITIVE)} or more. Blind: under {pct(BLIND)}. Fewer than {ENOUGH} degrading mutants: no verdict.', tone),
        ('cards', [('Subtle degradations', frac(rep['severity']['subtle']), 'the ones that matter'),
                   ('Catastrophic', frac(rep['severity']['catastrophic']), 'reference lost half or more of its accuracy'),
                   ('Mutants', len(rep['mutants']), f'{k[HARMLESS]} no degradation shown, {k[VANISHED]} vanished: neither counts'),
                   ('False alarms', pct(c['false_alarm_rate_used']), f'{len(c["noops"])} no-op runs, alarm at a drop of {c["alarm_drop_used"]}'),
                   ('Clean model', f'{rep["clean"]["battery_right"]}/{rep["clean"]["battery_items"]}',
                    f'battery; reference {rep["clean"]["reference_right"]}/{rep["clean"]["reference_items"]}')])]
    has_controls = 'mean' in cs or 'fair' in cs
    bars = [('Your battery', rep['score']['score'] or 0, frac(rep['score']))]
    if 'mean' in cs:
        bars += [('Random batteries, mean', cs['mean'], pct(cs['mean'])), ('Random batteries, best', cs['high'], pct(cs['high'])),
                 ('Random batteries, worst', cs['low'], pct(cs['low']))]
    if 'fair' in cs:
        bars += [('Random, judged by the other items', cs['fair'], pct(cs['fair'])), ('Yours, judged by the same items', cs['fair_user'], pct(cs['fair_user']))]
    blocks.append(('bars', 'Against random batteries of the same size', bars))
    if has_controls:
        blocks.append(('text', 'How to read the controls', 'The random batteries are drawn from the reference, which also decides what counts as harm, so the first '
                'comparison favours them. The last two bars remove that edge: harm is judged only by the reference items outside each random battery.'))
    blocks += [('bars', 'The two halves of the mutants', [(f'Half {i + 1}', h['score'] or 0, frac(h)) for i, h in enumerate(rep['halves'])]),
               ('text', 'About the halves', 'Mutants were split before any result was known, keeping each tensor in one half. Nothing was tuned on either half. '
                'If the two scores are far apart, the score depends on which tensors were hit. Treat this report as exploratory.')]
    for key, title in (('family', 'By family'), ('level', 'By level'), ('layer', 'By layer'), ('kind', 'By tensor kind')):
        blocks.append(('table', title, [key, 'caught', 'degraded', 'score'],
                       [[r['name'], r['caught'], r['degraded'], pct(r['score'])] for r in rep['by'][key]]))
    if rep['groups']:
        blocks.append(('table', 'Blind spots: reference groups that broke', ['group', 'items in your battery', 'reference items',
                       'item breaks when missed', 'missed mutants', 'item breaks when caught'],
                       [[g['group'], g['battery_items'], g['reference_items'], (g['broken_when_missed'], 'bad' if g['broken_when_missed'] else 'plain'),
                         g['missed_mutants_touching_it'], g['broken_when_caught']] for g in rep['groups']]))
    missed = sorted((m for m in rep['mutants'] if m['class'] == MISSED), key=lambda m: -m['reference_drop'])
    blocks.append(('table', 'Degradations your battery missed', ['tensor', 'change', 'severity', 'reference drop', 'p', 'reference items that broke'],
                   [[m['tensor'], label(m['family'], m['level']), m['severity'], m['reference_drop'], f'{m["reference_p"]:.3g}',
                     '; '.join(rep['reference'][i]['prompt'][:80] for i, v in enumerate(m['reference_moves']) if v == 1)] for m in missed]))
    blocks.append(('text', 'Rules used', f'Harm: the reference loses {c["min_drop_used"]} or more items, net, against the clean model. Alarm: the battery loses '
                   f'{c["alarm_drop_used"]} or more. p is the exact paired test on the reference for that one mutant, not corrected for the number of '
                   'mutants; with a deterministic engine a drop of one item is a real change in the answers, but a small p needs a larger reference.'))
    notes = run_notes(rep)
    if notes:
        blocks.append(('table', 'Notes', ['note'], [[n] for n in notes]))
    return report.page('eval-mutation', 'If the model silently got worse, would this battery notice?', blocks)


ROWS = (('Chosen items', 'chosen'), ('Full battery', 'full'), ('Random subsets, mean', 'random_mean'), ('Random subsets, best', 'random_best'))


def distill_text(d):
    out = [f'Smoke test of {d["size"]} of {d["battery_items"]} items: {d["verdict"]}.',
           f'{"":24}{"selection half":>16}{"held-out half":>16}', f'{"degrading mutants":24}{d["selection"]["mutants"]:>16}{d["held_out"]["mutants"]:>16}']
    out += [f'{name.lower():24}{pct(d["selection"][k]):>16}{pct(d["held_out"][k]):>16}' for name, k in ROWS]
    out.append(f'Random subsets at least as good on the held-out half: {d["held_out"]["random_at_least_as_good"]} of {d["random_subsets"]}.')
    return '\n'.join(out)


def distill_html(d):
    tone = {'useful': 'good', 'partial': 'warn', 'no better than random': 'bad'}.get(d['verdict'], 'plain')
    h = d['held_out']
    return report.page('eval-mutation: smoke test', f'{d["size"]} of {d["battery_items"]} items', [
        ('verdict', d['verdict'], f'On mutants the selection never saw, the chosen items caught {pct(h["chosen"])}, the full battery {pct(h["full"])} and random '
         f'subsets {pct(h["random_mean"])} on average. Useful: above the random mean and at least 80% of the full battery.', tone),
        ('bars', f'Confirmation: held-out half ({h["mutants"]} mutants)', [(n, h[k], pct(h[k])) for n, k in ROWS]),
        ('bars', f'Search: selection half ({d["selection"]["mutants"]} mutants)', [(n, d['selection'][k], pct(d['selection'][k])) for n, k in ROWS]),
        ('text', 'How to read it', f'Only the held-out half says how the smoke test may do on new damage. {h["random_at_least_as_good"]} of the '
         f'{d["random_subsets"]} random subsets did at least as well there. No tensor is in both halves.'),
        ('table', 'Chosen items, in order of choice', ['item', 'prompt', 'group'], [[i, it['prompt'][:120], it.get('group', '')] for i, it in zip(d['chosen'], d['items'])])])


# ---------- command line ----------

def save(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def parse_levels(words):
    out = {}
    for w in words or []:
        fam, _, vals = w.partition('=')
        try:
            if fam not in FAMILIES[1:]:
                raise ValueError
            out[fam] = [float(v) for v in vals.split(',')]
        except ValueError:
            raise AppError(f'"{w}" is not a level list. Write for example noise=0.1,0.5 precision=6,4 bitflip=16.')
    return out


def open_engine(spec):
    return engines.open_engine('toy:' + os.path.abspath(spec[4:]) if spec.startswith('toy:') else spec)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Mutation testing for model evaluations.')
    sub = ap.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='damage the model on purpose and see whether the battery notices')
    r.add_argument('--engine', required=True, help='toy:PATH, panel, live or live:PID')
    r.add_argument('--battery', required=True, help='the battery being judged')
    r.add_argument('--reference', required=True, help='an independent, broader battery that decides what is real harm')
    r.add_argument('--families', default=','.join(FAMILIES))
    r.add_argument('--levels', nargs='+', metavar='FAMILY=A,B', help='default: noise=0.1,0.3,1 precision=6,4,3 bitflip=1,16,256')
    r.add_argument('--targets', nargs='+', metavar='PATTERN', help='tensor names, * allowed (default: every layer tensor)')
    r.add_argument('--max-mutants', type=int, default=120)
    r.add_argument('--seeds', default='0', help='comma list; each seed is another draw of noise and bitflip, the first also drives every random choice')
    r.add_argument('--min-drop', type=int, default=1, help='items the reference must lose to call it harm')
    r.add_argument('--alarm-drop', type=int, default=1, help='items the battery must lose to raise the alarm')
    r.add_argument('--alarm', type=float, default=0.0, help='false-alarm rate allowed on the no-op runs')
    r.add_argument('--noops', type=int, default=4, help='runs on the unchanged model')
    r.add_argument('--control-batteries', type=int, default=20)
    r.add_argument('--journal', help='default: next to --out')
    r.add_argument('--checkpoint', help='keeps every measured mutant, so the same command continues a run that died '
                                        '(default: next to --out; removed when the report is written)')
    r.add_argument('--skip', nargs='+', metavar='PATTERN', help='tensors not to touch in this run; planned mutants on them that were '
                                                                 'not measured yet are left out and listed in the report')
    r.add_argument('--pace', metavar='WORK,REST', help='seconds of work, then seconds of rest with every weight back in place')
    r.add_argument('--out', default='report.json')
    r.add_argument('--html')
    d = sub.add_parser('distill', help='pick a small smoke test from a run report')
    d.add_argument('--from', dest='source', required=True, help='JSON report of a run')
    d.add_argument('--size', type=int, required=True)
    d.add_argument('--write', help='battery file for the chosen items')
    d.add_argument('--seed', type=int, default=0)
    d.add_argument('--random-subsets', type=int, default=200)
    d.add_argument('--out')
    d.add_argument('--html')
    b = sub.add_parser('restore', help='put the weights back after a run that was killed')
    b.add_argument('--engine', required=True)
    b.add_argument('--journal', default='report.journal')
    a = ap.parse_args(argv)
    if a.command == 'run':
        # asked to stop (kill, service stop): leave through the normal way out, so every weight goes back first
        try:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        except ValueError:
            pass                                # not the main thread: whoever started this handles the stop
    try:
        if a.command == 'restore':
            names = work.recover(open_engine(a.engine), a.journal)
            print(f'Restored and checked {len(names)} tensors.' if names else 'Nothing to put back: there is no pending journal, or the '
                  'model was loaded again since (loading brings back the weights of the file).')
            return 0
        if a.command == 'run':
            try:
                seeds = [int(s) for s in a.seeds.split(',')]
            except ValueError:
                raise AppError('--seeds takes whole numbers separated by commas.')
            try:
                pace = [float(x) for x in a.pace.split(',')] if a.pace else None
            except ValueError:
                pace = [0]
            if pace and (len(pace) != 2 or min(pace) <= 0):
                raise AppError('--pace takes two numbers above zero: seconds of work, seconds of rest.')
            partial = a.checkpoint or os.path.splitext(a.out)[0] + '.partial.json'
            rep = run_mutation(open_engine(a.engine), work.load_battery(a.battery), work.load_battery(a.reference),
                               a.journal or os.path.splitext(a.out)[0] + '.journal', [f for f in a.families.split(',') if f],
                               parse_levels(a.levels), a.targets, a.max_mutants, seeds, a.alarm, a.alarm_drop, a.min_drop, a.noops,
                               a.control_batteries, lambda text: print(text, file=sys.stderr, flush=True), partial, pace, a.skip)
            text, html = run_text(rep), run_html
        else:
            with open(a.source, encoding='utf-8') as f:
                rep = distill(json.load(f), a.size, a.seed, a.random_subsets)
            if a.write:
                save(a.write, json.dumps(rep['items'], indent=1, ensure_ascii=False))
            text, html = distill_text(rep), distill_html
        if a.out:
            save(a.out, json.dumps(rep, ensure_ascii=False))
        if a.html:
            save(a.html, html(rep))
        if a.command == 'run' and os.path.exists(partial):
            os.remove(partial)
        print(text)
        return 0
    except (AppError, engines.EngineError, work.WorkError, gguf_io.GgufError, OSError, json.JSONDecodeError) as e:
        print(f'Error: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
