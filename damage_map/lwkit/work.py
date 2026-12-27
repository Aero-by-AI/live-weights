"""Shared by every app: writes that always come back, a battery of questions, and the paired statistics.

Swap     every write goes through it. Before the first write to a tensor it records how to put the old bytes back
         (from the engine's own file when memory and file agree, else from a spill file) in a journal on disk. Leaving the
         `with` block restores everything and checks it byte by byte. If the program dies, `recover(engine, journal)` does
         the same from the journal.
Battery  questions with an expected answer (or none: then only "did the answer change" is measured).
compare  paired comparison of two runs of the same battery: wins, losses, exact McNemar p.
"""
import hashlib
import json
import math
import os
import time

CHUNK = 16 << 20


class WorkError(Exception):
    pass


# ---------- writes that come back ----------

def _digest(engine, name):
    t = engine.tensors()[name]
    h = hashlib.sha256()
    for p in range(0, t['bytes'], CHUNK):
        h.update(engine.read(name, p, min(CHUNK, t['bytes'] - p)))
    return h.hexdigest()


def _file_digest(path, pos, size):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        f.seek(pos)
        for p in range(0, size, CHUNK):
            h.update(f.read(min(CHUNK, size - p)))
    return h.hexdigest()


def copy_from_file(engine, name, path, pos, size=None):
    """Raw bytes of a file into a tensor of the engine, in chunks. Exact: nothing is decoded or re-quantized."""
    size = engine.tensors()[name]['bytes'] if size is None else size
    with open(path, 'rb') as f:
        f.seek(pos)
        for p in range(0, size, CHUNK):
            engine.write(name, f.read(min(CHUNK, size - p)), p)


class Swap:
    def __init__(self, engine, journal, who='app', what=''):
        self.e, self.journal, self.who, self.what = engine, journal, who, what
        self.kept = {}       # name -> how to restore
        self.spill = os.path.splitext(journal)[0] + '.spill'

    def __enter__(self):
        if os.path.exists(self.journal):
            raise WorkError(f'An earlier run left {self.journal}. Run the restore command first: the weights may still be changed.')
        self.e.hold(self.who, self.what)
        self._save()
        return self

    def __exit__(self, *exc):
        try:
            self.restore_all()
        finally:
            self.e.release()
        return False

    def _save(self):
        tmp = self.journal + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'who': self.who, 'what': self.what, 'when': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'identity': self.e.identity(), 'kept': self.kept}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.journal)

    def keep(self, name):
        """Records how to restore `name`. Must run before the first write to it; put() and copy() call it."""
        if name in self.kept:
            return
        t = self.e.tensors().get(name)
        if t is None:
            raise WorkError(f'The engine has no tensor called "{name}".')
        now, src = _digest(self.e, name), self.e.source(name)
        if _file_digest(src['file'], src['pos'], t['bytes']) == now:
            rec = {'from': 'file', 'file': src['file'], 'pos': src['pos'], 'sha': now}
        else:                                   # the tensor already had a live edit: keep those exact bytes aside
            os.makedirs(self.spill, exist_ok=True)
            path = os.path.join(self.spill, hashlib.sha1(name.encode()).hexdigest() + '.bin')
            with open(path, 'wb') as f:
                for p in range(0, t['bytes'], CHUNK):
                    f.write(self.e.read(name, p, min(CHUNK, t['bytes'] - p)))
                f.flush()
                os.fsync(f.fileno())
            rec = {'from': 'spill', 'file': path, 'pos': 0, 'sha': now}
        self.kept[name] = rec
        self._save()                            # the journal is on disk before any byte changes

    def put(self, name, data, start=0):
        self.keep(name)
        self.e.write(name, data, start)

    def copy(self, name, path, pos):
        """Whole tensor from another file (same size), raw."""
        self.keep(name)
        copy_from_file(self.e, name, path, pos)

    def restore(self, name):
        _restore_one(self.e, name, self.kept[name])
        self.e.settle()

    def restore_all(self):
        bad = _restore_all(self.e, self.kept)
        if bad:
            raise WorkError('Restore did not match for: ' + ', '.join(bad) + f'. The journal was kept: {self.journal}')
        _cleanup(self.journal, self.kept, self.spill)


def _restore_one(engine, name, rec):
    copy_from_file(engine, name, rec['file'], rec['pos'])


def _restore_all(engine, kept):
    for name, rec in kept.items():
        _restore_one(engine, name, rec)
    engine.settle()
    return [name for name, rec in kept.items() if _digest(engine, name) != rec['sha']]


def _cleanup(journal, kept, spill):
    for rec in kept.values():
        if rec['from'] == 'spill' and os.path.exists(rec['file']):
            os.remove(rec['file'])
    if os.path.isdir(spill) and not os.listdir(spill):
        os.rmdir(spill)
    if os.path.exists(journal):
        os.remove(journal)


def recover(engine, journal):
    """After a crash: puts back every tensor the journal lists and checks it. Returns the names restored.
    If the model was loaded again since the journal was written, the changed weights no longer exist (a load brings the
    file's weights back): nothing is written, the journal is cleared, and the answer is an empty list."""
    if not os.path.exists(journal):
        return []
    with open(journal, encoding='utf-8') as f:
        j = json.load(f)
    kept = j['kept']
    if j.get('identity') is not None and j['identity'] != engine.identity():
        _cleanup(journal, kept, os.path.splitext(journal)[0] + '.spill')
        return []
    engine.hold('restore', journal)
    try:
        bad = _restore_all(engine, kept)
    finally:
        engine.release()
    if bad:
        raise WorkError('Restore did not match for: ' + ', '.join(bad))
    _cleanup(journal, kept, os.path.splitext(journal)[0] + '.spill')
    return sorted(kept)


# ---------- battery ----------

def load_battery(path):
    """JSON list of {"prompt": ..., "expect": ... (optional), "group": ... (optional)}, or one JSON object per line."""
    with open(path, encoding='utf-8') as f:
        text = f.read().strip()
    items = json.loads(text) if text.startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]
    for it in items:
        if 'prompt' not in it:
            raise WorkError(f'Every item of {path} needs a "prompt".')
    return items


def right(text, expect):
    """True if the expected answer is in the model's answer, ignoring case and outer spaces. A list = any of them."""
    if isinstance(expect, (list, tuple)):
        return any(right(text, x) for x in expect)
    return str(expect).strip().lower() in str(text).strip().lower()


def run(engine, items):
    """One answer per item: {'text', 'logprob', 'ok' (None when the item has no expected answer), 'top'}."""
    out = []
    for it in items:
        r = engine.ask(it['prompt'])
        out.append({'text': r['text'], 'logprob': r.get('logprob', 0.0), 'top': r.get('top', {}),
                    'ok': right(r['text'], it['expect']) if 'expect' in it else None})
    return out


def accuracy(results):
    scored = [r['ok'] for r in results if r['ok'] is not None]
    return sum(scored) / len(scored) if scored else None


def kl(p_top, q_top):
    """KL(p || q) over the tokens both runs report, in nats. Tokens missing from q get the smallest value q reported."""
    if not p_top or not q_top:
        return 0.0
    floor = min(q_top.values())
    return float(sum(math.exp(lp) * (lp - q_top.get(tok, floor)) for tok, lp in p_top.items()))


# ---------- paired statistics ----------

def mcnemar(losses, wins):
    """Exact two-sided p for the paired counts (items that got worse, items that got better)."""
    n = losses + wins
    if n == 0:
        return 1.0
    k = min(losses, wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(before, after):
    """Paired comparison of two runs of the same battery.
    With expected answers: losses = right before and wrong after, wins = the reverse.
    'changed' counts items whose answer text is different, with or without an expected answer."""
    losses = sum(1 for a, b in zip(before, after) if a['ok'] is True and b['ok'] is False)
    wins = sum(1 for a, b in zip(before, after) if a['ok'] is False and b['ok'] is True)
    changed = sum(1 for a, b in zip(before, after) if a['text'] != b['text'])
    drift = [kl(a['top'], b['top']) for a, b in zip(before, after)]
    return {'n': len(before), 'losses': losses, 'wins': wins, 'changed': changed, 'p': mcnemar(losses, wins),
            'kl_mean': sum(drift) / len(drift) if drift else 0.0, 'kl_max': max(drift) if drift else 0.0}


def holm(ps):
    """Holm correction; returns the adjusted p values in the original order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out
