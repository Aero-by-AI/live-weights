"""A sentence -> what the PLE table delivers at each token, from disk only.   ple_query.py PASTA_DA_INSPECAO ARQUIVO_DOS_SORTEIOS TEXTO < tensores.json
The input says where the tensors are: {name: [file, position, [columns, rows], type]}. It splits the text with the vocabulary and merges that Model inspection saved and reads only the requested rows from the table. The last line of the output is the JSON."""
import json
import os
import re
import sys
import unicodedata

import numpy as np

from ple_reader import PleReader, TensorPlace, QT, NO_TOKEN, hash_ngram_rows

MOST, DRAWS, SEED = 80, 200, 26                      # tokens per sentence; random trios used for comparison


def cut(text):
    """The same split as the Qwen expression (contraction, letters, one digit at a time, symbols, spaces), without the regex library."""
    k = {c: unicodedata.category(c)[0] for c in set(text)}
    of = lambda q: ''.join(re.escape(c) for c in k if k[c] == q)
    L, N = of('L'), of('N')
    some = lambda s: f'[{s}]' if s else '(?!)'
    return re.findall(rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n{L}{N}]?{some(L)}+|{some(N)}| ?[^\s{L}{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", text)


def tokenize(text, vocab, merges):
    """IDs of the text by pair merging, oldest merge first. vocab and merges: the lists from Model inspection."""
    ids, rank = {p[1]: p[0] for p in vocab}, {p[4]: p[0] for p in merges}
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    byte = {b: chr(b) for b in plain}
    byte.update({b: chr(256 + n) for n, b in enumerate(b for b in range(256) if b not in byte)})
    out = []
    for w in cut(text):
        p = [byte[b] for b in w.encode()]
        while len(p) > 1:
            r, i = min((rank.get(p[i] + ' ' + p[i + 1], len(rank)), i) for i in range(len(p) - 1))
            if r == len(rank):
                break
            p[i:i + 2] = [p[i] + p[i + 1]]
        out += [ids[x] for x in p]
    return out


def open_reader(tensors, card):
    """The reader, with the tensor locations and the keys the panel has already read."""
    return PleReader(places={n: TensorPlace(a, p, d[0], d[1], QT[k]) for n, (a, p, d, k) in tensors.items()}, meta={x['chave']: x['valor'] for x in card['chaves'] if 'valor' in x})


def draws(reader, path):
    """Size of the delivery of random trios: one random row per part, within its range. Saved, because it depends only on the file."""
    t = reader.table
    st = os.stat(t.path)
    mark = [t.path, st.st_size, st.st_mtime_ns, t.offset, DRAWS, SEED]
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if d['mark'] == mark:
            return d['sizes']
    except (OSError, ValueError, KeyError):
        pass
    c = reader.cfg
    rows = np.array(c.offsets, dtype=np.int64) + (np.random.default_rng(SEED).random((DRAWS, c.heads)) * np.array(c.vocab)).astype(np.int64)
    v = reader._matvec('value', reader.value_place, reader.read_rows(rows).reshape(DRAWS, -1))
    sizes = sorted(np.linalg.norm(v.astype(np.float64), axis=1).round(4).tolist())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump({'mark': mark, 'sizes': sizes}, f)
    os.replace(path + '.tmp', path)
    return sizes


def deliver(reader, ids):
    """Per token: the rows, the size of the delivery (the vector the table sends to the layer) and each part's share of it. The shares add up to 1."""
    c = reader.cfg
    rows, _ = hash_ngram_rows(c, ids)
    parts = reader.read_rows(rows).astype(np.float64)                        # [T, partes, largura]
    value = reader._matvec('value', reader.value_place, parts.astype(np.float32).reshape(len(ids), -1)).astype(np.float64)
    W = reader._weights['value'].reshape(c.hidden, c.heads, c.head_dim)
    size2 = (value ** 2).sum(1)
    pull = np.einsum('dhk,thk,td->th', W, parts, value, optimize=True)
    return rows, np.sqrt(size2), pull / np.where(size2 > 0, size2, 1)[:, None]


def main(folder, path, text):
    le = lambda n: json.load(open(os.path.join(folder, n + '.json'), encoding='utf-8'))
    card, vocab = le('card'), le('vocabulary')
    ids = tokenize(text, vocab, le('merges'))
    if len(ids) > MOST:
        sys.exit(f'A frase tem {len(ids)} tokens. O limite é {MOST}.')
    r = open_reader(json.load(sys.stdin), card)
    rows, size, share = deliver(r, ids)
    c, past = r.cfg, [NO_TOKEN] * (r.cfg.ngram_size - 1)
    out = []
    for t, i in enumerate(ids):
        out.append({'id': i, 'linhas': rows[t].tolist(), 'tamanho': round(float(size[t]), 4), 'fatias': share[t].round(4).tolist(), 'antes': (past + ids)[t:t + c.ngram_size - 1]})
    print(json.dumps({'tokens': out, 'palavras': {i: vocab[i][2] for i in ids}, 'sorteio': draws(r, path), 'camada': c.layer, 'grupos': list(range(2, c.ngram_size + 1)),
                      'por_grupo': c.heads_per_ngram, 'portas': c.hc_count, 'linhas_da_tabela': r.table.rows, 'gb': round(r.table.rows * r.table.row_bytes / 1e9, 1)}))


if __name__ == '__main__':
    main(*sys.argv[1:])
