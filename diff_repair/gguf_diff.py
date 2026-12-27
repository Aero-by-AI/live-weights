"""gguf-diff: what changed between two GGUF files of the same model, tensor by tensor, and what each change looks like.

    python gguf_diff.py BASE.gguf VARIANT.gguf [--out report.json] [--html report.html] [--plan plan.json] [--progress]

A model split into several files is given by its first part (...-00001-of-0000N.gguf) and compared as one model.

Offline: reads the two files, loads no model, needs no GPU, writes only the outputs you ask for.
Exit code: 0 = same tensors and same metadata, 1 = they differ, 2 = error.

From a script:  r = compare(base, variant);  plan(r);  text(r);  html(r)
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwkit import diff, gguf_io, report

CHUNK = 4 << 20                 # elements decoded at a time
MAX_SVD = 16_000_000
ENERGY = 0.99                   # the rank is the number of singular values that hold this share of the delta's energy
SHARE = 0.90                    # share of the energy a shape must carry to be named in the hint
# storage: (elements per block, bytes per block). The kit measures the types of the second line by the distance to the
# next tensor, which includes padding; the exact size is needed to decode them and to compare them.
BLOCK = dict(gguf_io.PLAIN, Q4_0=(32, 18), Q4_1=(32, 20), Q5_0=(32, 22), Q5_1=(32, 24), Q2_K=(256, 84),
             Q3_K=(256, 110), Q4_K=(256, 144), Q5_K=(256, 176), Q6_K=(256, 210))
# from the most to the least precise
PRECISION = ['F32', 'F16', 'BF16', 'Q8_0', 'Q6_K', 'Q5_K', 'Q5_1', 'Q5_0', 'Q4_K', 'Q4_1', 'Q4_0', 'Q3_K', 'Q2_K']
CAN_ENCODE = {'F16', 'Q8_0'}
AGREES = 'agrees within quantization error'
EXCEEDS = 'differs by more than quantization explains'
NOT_COMPARED = 'not compared against the expected quantization error'
TOO_LARGE = 'rank not computed (too large)'
OUTSIDE = 'outside'             # the "layer" of tensors that belong to no layer (embeddings, output)


# ---------- metadata ----------

def meta_digests(path):
    """{key: (stored type, sha256 of the stored value)}. The kit skips long number arrays (token scores, token types),
    so a change inside them is only visible here."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    end = os.path.getsize(path)
    with open(path, 'rb') as f:
        def take(n):
            if n > end - f.tell():
                raise gguf_io.GgufError(f'{path} ends in the middle of its header. Is the download complete?')
            return f.read(n)

        def number(fmt):
            return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

        def value(t, h):
            if t == 8:
                n = take(8)
                h.update(n)
                h.update(take(struct.unpack('<Q', n)[0]))
            elif t == 9:
                head = take(12)
                h.update(head)
                it, n = struct.unpack('<IQ', head)
                if it in size:
                    h.update(take(size[it] * n))
                else:
                    for _ in range(n):
                        value(it, h)
            elif t in size:
                h.update(take(size[t]))
            else:
                raise gguf_io.GgufError(f'{path} has a metadata value of unknown type {t}.')

        if take(4) != b'GGUF':
            raise gguf_io.GgufError(f'{path} is not a GGUF file.')
        _, _, keys = number('<I'), number('<Q'), number('<Q')
        out = {}
        for _ in range(keys):
            key, t, h = take(number('<Q')).decode('utf-8', 'replace'), number('<I'), hashlib.sha256()
            value(t, h)
            out[key] = (t, h.hexdigest())
    return out


def _short(v):
    """A metadata value that fits on a line, or its size when it is long."""
    if isinstance(v, list):
        return f'<list of {len(v)}>'
    if isinstance(v, str) and len(v) > 60:
        return f'<text of {len(v)} characters>'
    return v


def compare_meta(a, b, meta_a, meta_b):
    """a, b = the meta_digests of each side. The split.* keys say how a model is cut into files, not what it is."""
    a, b = ({k: v for k, v in x.items() if not k.startswith('split.')} for x in (a, b))
    rows = []
    for k in list(a) + [k for k in b if k not in a]:
        if a.get(k) == b.get(k):
            continue
        status = 'only_in_variant' if k not in a else 'only_in_base' if k not in b else 'differs'
        rows.append({'key': k, 'status': status, 'base': _short(meta_a.get(k)), 'variant': _short(meta_b.get(k))})
    keys = [r['key'] for r in rows]
    arch = {str(m.get('general.architecture')) for m in (meta_a, meta_b)}
    groups = [('chat template', [k for k in keys if 'chat_template' in k]),
              ('tokenizer', [k for k in keys if k.startswith('tokenizer.') and 'chat_template' not in k]),
              ('architecture settings', [k for k in keys if k == 'general.architecture' or k.split('.')[0] in arch])]
    warnings = [f'The {what} differs ({", ".join(ks[:4])}{", ..." if len(ks) > 4 else ""}): '
                'a difference in behaviour may not come from the weights.' for what, ks in groups if ks]
    return rows, warnings


# ---------- one tensor ----------

def _exact(t):
    """Bytes the tensor really takes, without padding; None when the type is not known here."""
    per, size = BLOCK.get(t['type'], (0, 0))
    return t['n'] // per * size if per else None


def _undecodable(*types):
    """Why these types cannot be read as numbers, or None when they can."""
    for tn in types:
        if tn not in BLOCK:
            return f'type {tn} cannot be decoded by this tool'
        if tn in gguf_io.PACKAGE:
            try:
                import gguf.quants  # noqa: F401
            except ImportError:
                return f'decoding {tn} needs the gguf package (pip install gguf)'
    return None


def _rows(*ts):
    """Walks tensors of the same shape together, a few rows at a time: yields (first row, matrix, matrix...)."""
    cols = ts[0]['dims'][0] if ts[0]['dims'] else 1
    rows = ts[0]['n'] // cols if cols else 0
    step = max(1, CHUNK // max(1, cols))
    if any(cols % BLOCK[t['type']][0] for t in ts):
        step = max(1, rows)                         # rows do not start on a block: only the whole tensor can be decoded
    for r in range(0, rows, step):
        k, out = min(step, rows - r), []
        for t in ts:
            per, size = BLOCK[t['type']]
            x = gguf_io.to_numbers(t['type'], gguf_io.raw(t, r * cols // per * size, k * cols // per * size))[:k * cols]
            if len(x) != k * cols:
                raise gguf_io.GgufError(f'A {t["type"]} tensor of shape {t["dims"]} in {t["file"]} is not a whole number of blocks.')
            out.append(x.reshape(k, cols))
        yield (r, *out)


def _shape(rows, cols):
    return {'rows': len(rows), 'cols': len(cols), 'rows_changed': int((rows > 0).sum()), 'cols_changed': int((cols > 0).sum())}


def _top(energy, k):
    """Share of the energy held by the k strongest entries."""
    return float(np.sort(energy)[-k:].sum() / energy.sum())


def rank_of(delta):
    """(singular values needed for 99% of the energy, share of the first one). Uses the eigenvalues of the smaller Gram
    matrix, which are the squared singular values: same answer as an SVD for shares of energy, much faster."""
    d = delta.astype(np.float64)
    d /= np.abs(d).max()
    e = np.linalg.eigvalsh(d @ d.T if d.shape[0] <= d.shape[1] else d.T @ d)[::-1].clip(0)
    share = np.cumsum(e) / e.sum()
    return min(len(e), int(np.searchsorted(share, ENERGY)) + 1), float(share[0])


def measure(ta, tb, max_svd=MAX_SVD):
    """Size and shape of the change between two tensors of the same type and shape."""
    why = _undecodable(ta['type'])
    if why:
        return {'measured': False, 'note': why}
    matrix = len(ta['dims']) == 2 and min(ta['dims']) > 1
    nr, nc = (ta['dims'][1], ta['dims'][0]) if matrix else (0, 0)
    row_e, col_e = np.zeros(nr), np.zeros(nc)
    keep = np.empty((nr, nc), np.float32) if matrix and ta['n'] <= max_svd else None
    base2 = delta2 = largest = 0.0
    changed = 0
    for r, a, b in _rows(ta, tb):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return {'measured': False, 'note': 'the tensor has NaN or infinite values'}
        a = a.astype(np.float64)
        d = b - a
        e = d * d
        base2 += float((a * a).sum())
        delta2 += float(e.sum())
        largest = max(largest, float(np.abs(d).max()))
        changed += int(np.count_nonzero(d))
        if matrix:
            row_e[r:r + len(d)] = e.sum(1)
            col_e += e.sum(0)
        if keep is not None:
            keep[r:r + len(d)] = d
    m = {'measured': True, 'delta_norm': delta2 ** 0.5, 'base_norm': base2 ** 0.5,
         'relative': (delta2 / base2) ** 0.5 if base2 else None, 'largest': largest, 'elements_changed': changed / ta['n']}
    if not delta2:
        return dict(m, hints=[], hint='no change in the numbers (only the stored bytes differ)')
    if not matrix:
        return dict(m, hints=[], hint='not a 2-D matrix: rows and rank do not apply')
    kr, kc = max(1, nr // 100), max(1, nc // 100)
    m.update(_shape(row_e, col_e), top_row=_top(row_e, 1), top_rows=_top(row_e, kr), top_rows_n=kr,
             top_col=_top(col_e, 1), top_cols=_top(col_e, kc), top_cols_n=kc, rank=None, first_share=None, rank_note=None)
    if keep is None:
        m['rank_note'] = TOO_LARGE
    else:
        m['rank'], m['first_share'] = rank_of(keep)
    # one row or one column alone is always rank 1 too, so the more specific shape comes first
    hints = [h for h, yes in (('few rows', m['top_rows'] >= SHARE), ('few columns', m['top_cols'] >= SHARE),
                              ('low rank', m['rank'] is not None and m['first_share'] >= SHARE)) if yes]
    m['hints'] = hints
    m['hint'] = hints[0] if hints else 'spread over the tensor' if keep is not None else 'not in few rows or columns; ' + TOO_LARGE
    return m


def measure_types(ta, tb):
    """Same shape, different storage. Is the difference what storing the more precise side in the other type would cause?"""
    why = _undecodable(ta['type'], tb['type'])
    if why:
        return {'measured': False, 'note': why}
    base_is_hi = PRECISION.index(ta['type']) <= PRECISION.index(tb['type'])
    hi, lo = (ta, tb) if base_is_hi else (tb, ta)
    encode = lo['type'] in CAN_ENCODE and lo['type'] != hi['type'] and not (hi['dims'] or [1])[0] % BLOCK[lo['type']][0]
    base2 = err2 = want2 = 0.0
    fits = True
    for _, x, y in _rows(hi, lo):
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return {'measured': False, 'note': 'the tensor has NaN or infinite values'}
        x64 = x.astype(np.float64)
        e = ((x64 - y) ** 2).sum(1)
        base2 += float(((x if base_is_hi else y).astype(np.float64) ** 2).sum())
        err2 += float(e.sum())
        if encode:
            with np.errstate(over='ignore'):
                again = gguf_io.to_numbers(lo['type'], gguf_io.to_bytes(lo['type'], x)).reshape(x.shape)
            w = ((x64 - again) ** 2).sum(1)
            want2 += float(w.sum())
            # per row as well, so an edit in one row is not lost in the average of a large tensor
            fits = fits and bool((e <= 4 * w + 1e-12 * (x64 ** 2).sum(1)).all())
    m = {'measured': True, 'relative': (err2 / base2) ** 0.5 if base2 else None, 'expected': None}
    if not encode:
        m['agreement'] = NOT_COMPARED
        if ta['type'] == tb['type']:
            m['note'] = 'same type, but the stored sizes differ (it can be only padding)'
        return m
    m['expected'] = (want2 / base2) ** 0.5 if base2 else None
    m['agreement'] = AGREES if fits and err2 <= 1.25 ** 2 * want2 + 1e-12 * base2 else EXCEEDS
    return m


# ---------- the two files ----------

def parts_of(path):
    """The files of a model: all the parts when `path` is the first one of a split model, else only `path`."""
    m = re.match(r'(.*)-00001-of-(\d{5})\.gguf$', path)
    if not m:
        return [path]
    parts = [f'{m[1]}-{i + 1:05d}-of-{m[2]}.gguf' for i in range(int(m[2]))]
    missing = [os.path.basename(p) for p in parts if not os.path.exists(p)]
    if missing:
        raise gguf_io.GgufError(f'{len(missing)} of the {len(parts)} parts of this model are missing: {missing[0]}')
    return parts


def load(path):
    """({'meta', 'tensors'} of the whole model, digests of its metadata). Each tensor says which file it is in."""
    meta, tensors, digests = {}, {}, {}
    for p in parts_of(path):
        digests = {**meta_digests(p), **digests}            # first: clear messages for broken headers before the kit reads them
        g, size = gguf_io.read_gguf(p), os.path.getsize(p)
        if any(t['bytes'] < 0 or t['pos'] + (_exact(t) or t['bytes']) > size for t in g['tensors'].values()):
            raise gguf_io.GgufError(f'{p} is shorter than its tensor table says. Is the download complete?')
        meta = {**g['meta'], **meta}
        tensors.update(g['tensors'])
    return {'meta': meta, 'tensors': tensors}, digests


def _same_bytes(ta, tb):
    """Same type and same stored bytes, padding aside. Stops at the first piece that differs, and decodes nothing."""
    n = _exact(ta)
    if ta['type'] != tb['type'] or n is None and ta['bytes'] != tb['bytes'] or n is not None and n > min(ta['bytes'], tb['bytes']):
        return False
    n = ta['bytes'] if n is None else n
    return all(gguf_io.raw(ta, p, min(CHUNK, n - p)) == gguf_io.raw(tb, p, min(CHUNK, n - p)) for p in range(0, n, CHUNK))


def _row(name, ta, tb, max_svd):
    """One line of the report. Only a tensor that differs is decoded and measured."""
    t = tb or ta
    r = {'name': name, 'status': 'same', 'type': t['type'], 'dims': t['dims'], 'bytes': t['bytes'], 'swappable': False}
    if ta is None or tb is None:
        r['status'] = 'only_in_variant' if ta is None else 'only_in_base'
    elif ta['dims'] != tb['dims']:
        r.update(status='shape_differs', base_type=ta['type'], variant_type=tb['type'])
    elif _same_bytes(ta, tb):
        pass
    elif ta['type'] != tb['type'] or ta['bytes'] != tb['bytes']:
        r.update(status='type_differs', base_type=ta['type'], variant_type=tb['type'], change=measure_types(ta, tb))
    else:
        r.update(status='changed', swappable=True, change=measure(ta, tb, max_svd))
    return r


def _group(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(key(r['name']), []).append(r)
    out = []
    for g, rs in groups.items():
        ch = [r for r in rs if r['status'] == 'changed']
        ms = [r['change'] for r in ch if r['change']['measured']]
        base = sum(m['base_norm'] ** 2 for m in ms)
        out.append({'group': g, 'tensors': len(rs), 'changed': len(ch), 'measured': len(ms),
                    'other': sum(r['status'] not in ('same', 'changed') for r in rs),
                    'relative': (sum(m['delta_norm'] ** 2 for m in ms) / base) ** 0.5 if base else None})
    return out


def _layer(name):
    n = diff.layer_of(name)
    return OUTSIDE if n is None else n


def compare(base, variant, max_svd=MAX_SVD, progress=None):
    """progress(tensors done, tensors in all, share of the bytes done) is called after each tensor."""
    base, variant = os.path.abspath(base), os.path.abspath(variant)
    (a, da), (b, db) = load(base), load(variant)
    meta, warnings = compare_meta(da, db, a['meta'], b['meta'])
    if any(len(parts_of(p)) == 1 and int(g['meta'].get('split.count') or 1) > 1 for p, g in ((base, a), (variant, b))):
        warnings.append('This is one part of a model split into several files: only the tensors in these two files were compared. '
                        'Give the first part (-00001-of-) of each model to compare all of them.')
    a, b, rows, done = a['tensors'], b['tensors'], [], 0
    names = list(a) + [n for n in b if n not in a]
    total = sum((b.get(n) or a[n])['bytes'] for n in names) or 1
    for n in names:
        rows.append(_row(n, a.get(n), b.get(n), max_svd))
        done += rows[-1]['bytes']
        if progress:
            progress(len(rows), len(names), done / total)
    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'base': base, 'variant': variant, 'identical': not meta and set(counts) <= {'same'}, 'counts': counts,
            'metadata': meta, 'warnings': warnings, 'max_svd': max_svd, 'tensors': rows,
            'by_layer': sorted(_group(rows, _layer), key=lambda g: (g['group'] == OUTSIDE, g['group'] if g['group'] != OUTSIDE else 0)),
            'by_kind': _group(rows, diff.kind_of)}


def plan(r):
    """The tensors whose bytes can be exchanged between the two files, for model-bisect."""
    names = [t['name'] for t in r['tensors'] if t['swappable']]
    out = {'base': r['base'], 'variant': r['variant'], 'swappable': names, 'by_layer': {}, 'by_kind': {},
           'not_swappable': [{'name': t['name'], 'status': t['status']} for t in r['tensors']
                             if not t['swappable'] and t['status'] != 'same']}
    for n in names:
        out['by_layer'].setdefault(str(_layer(n)), []).append(n)
        out['by_kind'].setdefault(diff.kind_of(n), []).append(n)
    return out


# ---------- what people read ----------

def _safe(v):
    """Names and values come from the files: nothing in them may control the terminal or fail to print."""
    return v.encode('ascii', 'backslashreplace').decode().translate({i: '?' for i in [*range(32), 127]}) if isinstance(v, str) else str(v)


def _pct(x):
    return '-' if x is None else '0%' if x == 0 else f'{100 * x:.2g}%' if x < 0.1 else f'{100 * x:.0f}%' if x < 0.995 or x == 1 else f'{100 * x:.4g}%'


def _verdict(r):
    if r['identical']:
        return 'Identical', 'Same tensors, same metadata.', 'good'
    c, total = r['counts'], len(r['tensors'])
    bits = [f'{c[s]} {w}' for s, w in (('changed', 'changed'), ('type_differs', 'stored in another type'),
            ('shape_differs', 'with another shape'), ('only_in_base', 'only in the base'), ('only_in_variant', 'only in the variant')) if s in c]
    said = f'Of {total} tensors: {", ".join(bits)}.' if bits else f'All {total} tensors are the same.'
    return 'Different', f'{said} Metadata keys that differ: {len(r["metadata"])}.', 'warn'


def _by_size(r):
    def size(t):
        m = t['change']
        return float('inf') if not m['measured'] or m['relative'] is None else m['relative']
    return sorted((t for t in r['tensors'] if t['status'] == 'changed'), key=size, reverse=True)


def _rank(m):
    if m.get('rank_note'):
        return m['rank_note']
    return f'{m["rank"]} of {min(m["rows"], m["cols"])} (first {_pct(m["first_share"])})' if m.get('rank') else '-'


def _types_line(t):
    m = t['change']
    if not m['measured']:
        return f'not measured: {m["note"]}'
    want = f', expected {_pct(m["expected"])}' if m['expected'] is not None else ''
    return f'{m["agreement"]} (relative error {_pct(m["relative"])}{want})' + (f'; {m["note"]}' if m.get('note') else '')


def _group_name(g):
    return 'outside the layers' if g['group'] == OUTSIDE else f'layer {g["group"]}' if isinstance(g['group'], int) else _safe(g['group'])


def _group_line(g):
    s = f'{g["changed"]} of {g["tensors"]} changed'
    if g['changed']:
        s += f', relative delta {_pct(g["relative"])}'
        if g['measured'] < g['changed']:
            s += f' ({g["changed"] - g["measured"]} not measured)'
    return s + (f', {g["other"]} not comparable byte by byte' if g['other'] else '')


def text(r, top=15):
    word, sentence, _ = _verdict(r)
    out = [f'{word}. {sentence}'] + [f'WARNING: {_safe(w)}' for w in r['warnings']]

    def section(title, lines):
        if lines:
            out.extend(['', title] + ['  ' + s for s in lines[:top]])
            if len(lines) > top:
                out.append(f'  ... and {len(lines) - top} more (see --out or --html)')

    section('Metadata', [f'{_safe(m["key"])}: ' + (f'{_safe(m["base"])} -> {_safe(m["variant"])}' if m['status'] == 'differs'
                         else m['status'].replace('_', ' ')) for m in r['metadata']])
    lines = []
    for t in _by_size(r):
        m = t['change']
        if not m['measured']:
            lines.append(f'{_safe(t["name"])}  {t["type"]}  not measured: {m["note"]}')
            continue
        s = f'{_safe(t["name"])}  {t["type"]}  delta {_pct(m["relative"])}  elements {_pct(m["elements_changed"])}'
        if 'rows' in m:
            s += f'  rows {m["rows_changed"]}/{m["rows"]}  rank {_rank(m)}'
        lines.append(s + f'  hint: {m["hint"]}')
    section('Changed tensors, largest relative delta first (the hint describes the shape, not the intent)', lines)
    section('Stored in different types (cannot be swapped)',
            [f'{_safe(t["name"])}  {t["base_type"]} -> {t["variant_type"]}  {_types_line(t)}' for t in r['tensors'] if t['status'] == 'type_differs'])
    section('Other tensors', [f'{_safe(t["name"])}  {t["status"].replace("_", " ")}' for t in r['tensors']
                              if t['status'] in ('shape_differs', 'only_in_base', 'only_in_variant')])
    for title, groups in (('By layer (relative delta over the changed tensors)', r['by_layer']), ('By kind of tensor', r['by_kind'])):
        section(title, [f'{_group_name(g)}: {_group_line(g)}' for g in groups if g['changed'] or g['other']])
    return '\n'.join(out)


def html(r):
    c = r['counts']
    blocks = [('verdict', *_verdict(r))] + [('verdict', 'Warning', w, 'warn') for w in r['warnings']]
    blocks.append(('cards', [('Tensors', len(r['tensors']), 'in either file'), ('Same', c.get('same', 0), 'same bytes'),
                             ('Changed', c.get('changed', 0), 'same type and shape'),
                             ('Swappable', sum(t['swappable'] for t in r['tensors']), 'listed by --plan'),
                             ('Not swappable', sum(n for s, n in c.items() if s not in ('same', 'changed')), 'type, shape or presence differs'),
                             ('Metadata', len(r['metadata']), 'keys that differ')]))
    if r['metadata']:
        blocks.append(('table', 'Metadata differences', ['Key', 'Status', 'Base', 'Variant'],
                       [[m['key'], m['status'].replace('_', ' '), '-' if m['status'] == 'only_in_variant' else m['base'],
                         '-' if m['status'] == 'only_in_base' else m['variant']] for m in r['metadata']]))
    changed = _by_size(r)
    if changed:
        most = max((g['relative'] or 0 for g in r['by_layer']), default=0) or 1
        blocks.append(('bars', 'By layer: relative delta over the changed tensors (longest bar = largest)',
                       [(_group_name(g), (g['relative'] or 0) / most, _group_line(g)) for g in r['by_layer']]))
        rows = []
        for t in changed:
            m = t['change']
            head = [t['name'], f'{t["type"]} {" x ".join(map(str, t["dims"][::-1]))}']
            if not m['measured']:
                rows.append(head + ['-'] * 7 + [('not measured: ' + m['note'], 'warn')])
                continue
            is2d = 'rows' in m
            rows.append(head + [_pct(m['relative']), f'{m["largest"]:.3g}', _pct(m['elements_changed']),
                                f'{m["rows_changed"]} of {m["rows"]}' if is2d else '-',
                                f'{_pct(m["top_row"])} / {_pct(m["top_rows"])}' if is2d else '-',
                                f'{_pct(m["top_col"])} / {_pct(m["top_cols"])}' if is2d else '-', _rank(m), m['hint']])
        blocks.append(('table', 'Changed tensors, largest relative delta first',
                       ['Tensor', 'Type, rows x columns', 'Relative delta', 'Largest change', 'Elements changed', 'Rows changed',
                        'Energy in top row / top 1%', 'Energy in top column / top 1%', 'Rank for 99%', 'Shape hint'], rows))
    kinds = [g for g in r['by_kind'] if g['changed'] or g['other']]
    if kinds:
        blocks.append(('table', 'By kind of tensor', ['Kind', 'Tensors', 'Changed', 'Relative delta', 'Not comparable byte by byte'],
                       [[g['group'], g['tensors'], g['changed'], _pct(g['relative']), g['other']] for g in kinds]))
    odd = [t for t in r['tensors'] if t['status'] not in ('same', 'changed')]
    if odd:
        blocks.append(('table', 'Not swappable', ['Tensor', 'Status', 'Types', 'What was found'],
                       [[t['name'], t['status'].replace('_', ' ')] + ([f'{t["base_type"]} -> {t["variant_type"]}', _types_line(t)]
                        if t['status'] == 'type_differs' else [t['type'], '-']) for t in odd]))
    blocks.append(('text', 'How to read this', 'Relative delta is the norm of the change divided by the norm of the base tensor. Energy is the sum of '
                   'squared changes. The shape hint only describes where the change sits; it cannot show why the edit was made or what it does '
                   'to the answers of the model.'))
    return report.page('gguf-diff', f'{r["base"]}  ->  {r["variant"]}', blocks)


def _write(path, content):
    """Whole or not at all: whoever waits for the file never finds half of it."""
    with open(path + '.tmp', 'w', encoding='utf-8', newline='\n') as f:
        f.write(content)
    os.replace(path + '.tmp', path)


def _dump(path, data):
    _write(path, json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog='gguf_diff.py', description='Compare two GGUF files of the same model, tensor by tensor.',
                                epilog='Exit code: 0 = identical tensors and metadata, 1 = they differ, 2 = error.')
    p.add_argument('base', help='the reference GGUF')
    p.add_argument('variant', help='the GGUF to compare with it')
    p.add_argument('--out', metavar='report.json', help='write everything as JSON')
    p.add_argument('--html', metavar='report.html', help='write a page to read in a browser')
    p.add_argument('--plan', metavar='plan.json', help='write the list of swappable tensors, for model-bisect')
    p.add_argument('--max-svd', type=int, default=MAX_SVD, metavar='N', help='largest tensor, in elements, whose rank is computed (default %(default)s)')
    p.add_argument('--progress', action='store_true', help='say on stderr how many tensors were compared (always on in a terminal)')
    p.add_argument('--top', type=int, default=15, metavar='N', help='lines per section on the terminal (default %(default)s)')
    o = p.parse_args(argv)
    outputs = [os.path.realpath(x) for x in (o.out, o.html, o.plan) if x]
    try:
        inputs = {os.path.realpath(p) for x in (o.base, o.variant) for p in parts_of(x)}
        if inputs & set(outputs) or len(set(outputs)) < len(outputs):
            raise gguf_io.GgufError('Each output needs its own file name, different from the two GGUF files.')
        say = (lambda k, n, x: print(f'{k} of {n} tensors compared ({100 * x:.1f}% of the bytes)', file=sys.stderr, flush=True)) if o.progress or sys.stderr.isatty() else None
        r = compare(o.base, o.variant, o.max_svd, say)
        if o.out:
            _dump(o.out, r)
        if o.html:
            _write(o.html, html(r).encode('utf-8', 'replace').decode())
        if o.plan:
            _dump(o.plan, plan(r))
    except (gguf_io.GgufError, OSError, struct.error, ValueError, KeyError, OverflowError, MemoryError, RecursionError) as e:
        print(f'error: {_safe(str(e)) or type(e).__name__}', file=sys.stderr)
        return 2
    print(text(r, max(1, o.top)))
    return 0 if r['identical'] else 1


if __name__ == '__main__':
    sys.exit(main())
