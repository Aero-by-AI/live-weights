"""Reader of the Qwen4 PLE (qwen4exp): IDs -> 16 rows, vector, key and value per position.

Only NumPy and gguf, no engine and no GPU. The table is not loaded: only the requested rows are read from the file.

  ple_reader.py --parts modelo-00001-of-00003.gguf --ids 10,20,30 --out ple.npz [--project 20]
"""
import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize

ARCH = 'qwen4exp'
TABLE = 'per_layer_token_embd.weight'
NO_TOKEN = -1        # NgramHistory::kNone
MAX_NGRAM = 3        # Config::kMaxPleNgram; the engine's history always has MAX_NGRAM - 1 positions
MAX_HEADS = 16       # Config::kMaxPleHeads
PENDING = ['portas (4, uma por fluxo): pendente: precisa de captura (leem o residuo)',
           'convolucao da PLE: pendente: precisa de captura (depende das portas e das 9 posicoes anteriores)']


@dataclass
class PleConfig:
    layer: int
    ngram_size: int
    heads_per_ngram: int
    head_dim: int
    hidden: int
    hc_count: int
    eos: int
    multipliers: list
    offsets: list
    vocab: list

    @property
    def heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def rows(self):
        return max(o + v for o, v in zip(self.offsets, self.vocab))

    def check(self):
        """The same refusals as Config::Validated."""
        if not (2 <= self.ngram_size <= MAX_NGRAM and 0 < self.heads <= MAX_HEADS and self.head_dim > 0):
            raise ValueError('geometria da PLE fora do que o motor aceita')
        if len(self.multipliers) != self.ngram_size or not len(self.offsets) == len(self.vocab) == self.heads:
            raise ValueError('listas de hash nao batem com o numero de cabecas')
        if any(v <= 0 or o < 0 or o + v > 0xFFFFFFFF for o, v in zip(self.offsets, self.vocab)):
            raise ValueError('faixa de cabeca nao cabe em 32 bits')
        return self


@dataclass
class TensorPlace:
    path: str
    offset: int        # absolute in the file
    cols: int          # ne[0]
    rows: int          # ne[1]
    type: QT

    @property
    def row_bytes(self):
        block, size = GGML_QUANT_SIZES[self.type]
        return self.cols // block * size


def hash_ngram_rows(cfg, ids, history=None):
    """Replica of HashNgramRows. `history`: previous tokens, NEWEST first (-1 = none).

    Returns (rows [T, heads] uint32, history after the last token).
    """
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    if ids.size and (ids.min() < -2**31 or ids.max() >= 2**31):
        raise ValueError('ID fora de int32')
    past = [NO_TOKEN] * (MAX_NGRAM - 1) if history is None else [int(t) for t in history]
    if len(past) != MAX_NGRAM - 1:
        raise ValueError('historico precisa de %d IDs, o mais novo primeiro' % (MAX_NGRAM - 1))
    full = np.concatenate([np.array(past[::-1], dtype=np.int64), ids])
    first = len(past)

    rows = np.empty((ids.size, cfg.heads), dtype=np.uint32)
    mixed = ids.astype(np.uint64) * np.uint64(cfg.multipliers[0])   # wraps around at 2^64, as in the engine
    cut = np.zeros(ids.size, dtype=bool)                            # the token's own EOS does not cut
    for s in range(1, cfg.ngram_size):
        t = full[first - s:full.size - s]
        cut = cut | (t < 0) | (t == cfg.eos)
        mixed = mixed ^ (np.where(cut, cfg.eos, t).astype(np.uint64) * np.uint64(cfg.multipliers[s]))
        for g in range(cfg.heads_per_ngram):
            h = (s - 1) * cfg.heads_per_ngram + g
            rows[:, h] = (mixed % np.uint64(cfg.vocab[h])).astype(np.uint32) + np.uint32(cfg.offsets[h])
    return rows, [int(t) for t in full[::-1][:first]]


def expand_parts(parts):
    """Accepts one part (finds its siblings), several, a wildcard or a folder."""
    out = []
    for p in [parts] if isinstance(parts, (str, os.PathLike)) else parts:
        p = os.fspath(p)
        if os.path.isdir(p):
            out += glob.glob(os.path.join(glob.escape(p), '*.gguf'))
        elif os.path.exists(p):
            out.append(p)
        else:
            out += glob.glob(p)
    m = re.fullmatch(r'(.*)-\d{5}-of-(\d{5})\.gguf', out[0]) if len(out) == 1 else None
    if m:
        out = ['%s-%05d-of-%s.gguf' % (m[1], i + 1, m[2]) for i in range(int(m[2]))]
    missing = [p for p in out if not os.path.exists(p)]
    if missing or not out:
        raise FileNotFoundError('faltam partes do GGUF: %s' % (missing or parts))
    return sorted(set(out))


class PleReader:
    def __init__(self, parts=None, places=None, meta=None):
        """From the GGUF parts, or straight from the tensor table and the keys, when the caller already has them."""
        if parts is None:
            self.places = places
            return self._setup(meta)
        self.places, meta = {}, {}
        paths = expand_parts(parts)
        for path in paths:
            g = GGUFReader(path)        # only maps; nothing from the table is read here
            for name, field in g.fields.items():
                if name.startswith(ARCH + '.') or name in ('general.architecture', 'split.count'):
                    meta.setdefault(name, field.contents())
            for t in g.tensors:
                shape = [int(n) for n in t.shape] + [1]
                self.places[t.name] = TensorPlace(path, int(t.data_offset), shape[0], shape[1], t.tensor_type)
        if meta.get('general.architecture') != ARCH:
            raise ValueError('arquitetura %r, esperada %s' % (meta.get('general.architecture'), ARCH))
        if meta.get('split.count', len(paths)) not in (0, len(paths)):
            raise ValueError('o modelo tem %s partes, recebi %d' % (meta['split.count'], len(paths)))
        self._setup(meta)

    def _setup(self, meta):
        def key(k):
            if ARCH + '.' + k not in meta:
                raise ValueError('falta %s.%s no GGUF' % (ARCH, k))
            return meta[ARCH + '.' + k]
        layers = key('ple.layers')
        if len(layers) != 1:
            raise ValueError('esperada uma camada de PLE, achei %s' % layers)
        self.layer = layers[0]
        places = [self._place('blk.%d.ple_%s.weight' % (self.layer, k)) for k in ('key', 'value')]
        self.key_place, self.value_place = places
        hidden = key('embedding_length')
        self.cfg = PleConfig(self.layer, key('ple.ngram_size'), key('ple.heads_per_ngram'),
                             key('embedding_length_per_layer_input'), hidden, self.key_place.rows // hidden,
                             key('ple.eos_token_id'), key('ple.layer_multipliers'),
                             key('ple.head_offsets'), key('ple.head_vocab_sizes')).check()
        self.table = self._place(TABLE)
        width = self.cfg.heads * self.cfg.head_dim
        if self.table.type not in (QT.IQ4_NL, QT.Q8_0, QT.BF16):
            raise ValueError('formato da tabela que o motor nao aceita: %s' % self.table.type.name)
        if self.table.cols != self.cfg.head_dim or self.table.rows < self.cfg.rows:
            raise ValueError('tabela da PLE com forma errada ou curta')
        if places[0].cols != width or places[1].cols != width or places[1].rows != hidden \
                or places[0].rows % hidden:
            raise ValueError('ple_key/ple_value com forma errada')
        self._weights = {}

    def _place(self, name):
        if name not in self.places:
            raise ValueError('falta o tensor ' + name)
        return self.places[name]

    def read_rows(self, rows):
        """Table rows in float32, in the shape of `rows` + [head_dim]; each row is read once."""
        rows = np.asarray(rows)
        unique, back = np.unique(rows, return_inverse=True)
        if unique.size and int(unique[-1]) >= self.table.rows:
            raise ValueError('linha fora da tabela')
        n = self.table.row_bytes
        raw = np.empty((unique.size, n), dtype=np.uint8)
        with open(self.table.path, 'rb') as f:
            for i, r in enumerate(unique.tolist()):
                f.seek(self.table.offset + r * n)
                if f.readinto(memoryview(raw[i])) != n:
                    raise OSError('leitura curta na linha %d da tabela' % r)
        if not unique.size:
            return np.empty(rows.shape + (self.cfg.head_dim,), dtype=np.float32)
        return dequantize(raw, self.table.type)[back.reshape(rows.shape)]

    def load_matrix(self, place, start=0, count=None):
        """Rows [start, start + count) of a matrix, in float32."""
        count = place.rows - start if count is None else min(count, place.rows - start)
        n = place.row_bytes
        raw = np.fromfile(place.path, dtype=np.uint8, count=count * n, offset=place.offset + start * n)
        if raw.size != count * n:
            raise OSError('leitura curta em ' + place.path)
        return dequantize(raw.reshape(count, n), place.type)

    def _matvec(self, name, place, x):
        """W @ x in float64 and float32 only at the end, like cpu::MatVec."""
        if name not in self._weights:
            self._weights[name] = self.load_matrix(place).astype(np.float64)
        return (x.astype(np.float64) @ self._weights[name].T).astype(np.float32)

    def read(self, ids, history=None):
        """Everything the IDs alone already determine, per position."""
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        rows, after = hash_ngram_rows(self.cfg, ids, history)
        vector = self.read_rows(rows).reshape(ids.size, self.cfg.heads * self.cfg.head_dim)
        return {'ids': ids.astype(np.int32),
                'history_in': np.array([NO_TOKEN] * (MAX_NGRAM - 1) if history is None else history, dtype=np.int32),
                'history_out': np.array(after, dtype=np.int32),
                'rows': rows, 'vector': vector,
                'key': self._matvec('key', self.key_place, vector),
                'value': self._matvec('value', self.value_place, vector),
                'pending': np.array(PENDING)}

    def project(self, value, top, chunk=4096):
        """Product of the value with each row of output.weight: the `top` tokens of each pole per position.

        score = (product - mean) / deviation, over the whole vocabulary at that position. This is a direct
        lexical reading: in the engine the value still goes through a gate, layers, stream mixing and a norm.
        """
        place = self.places.get('output.weight') or self._place('token_embd.weight')   # same swap as the engine
        if place.cols != value.shape[1]:
            raise ValueError('output.weight com largura diferente do valor')
        if not 0 < top <= place.rows:
            raise ValueError('numero de tokens da projecao fora do vocabulario')
        x = value.astype(np.float64).T
        total, square = np.zeros(x.shape[1]), np.zeros(x.shape[1])
        best = {+1: None, -1: None}
        for start in range(0, place.rows, chunk):
            dots = self.load_matrix(place, start, chunk).astype(np.float64) @ x
            total += dots.sum(0)
            square += (dots * dots).sum(0)
            ids = np.broadcast_to(np.arange(start, start + len(dots))[:, None], dots.shape)
            for sign, old in best.items():
                d, i = (dots, ids) if old is None else (np.vstack([old[0], dots]), np.vstack([old[1], ids]))
                order = np.argsort(-sign * d, axis=0, kind='stable')[:top]   # empate: o menor ID
                best[sign] = np.take_along_axis(d, order, 0), np.take_along_axis(i, order, 0)
        mean = total / place.rows
        std = np.sqrt(np.maximum(square / place.rows - mean**2, 0))
        out = {'proj_mean': mean, 'proj_std': std}
        for sign, name in ((+1, 'top'), (-1, 'bottom')):
            dots, ids = best[sign]
            out['proj_%s_ids' % name] = ids.T.astype(np.int32)
            out['proj_%s_dot' % name] = dots.T
            out['proj_%s_score' % name] = ((dots - mean) / np.where(std > 0, std, 1)).T
        return out


def parse_ids(text, path=None):
    if path and path.endswith('.npy'):
        return np.load(path)
    if path:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    return np.array([int(t) for t in re.split(r'[\s,;]+', text.strip()) if t], dtype=np.int64)


def add_input_args(ap, required=True):
    ap.add_argument('--parts', nargs='+', required=required, help='partes do GGUF, uma parte, curinga ou pasta')
    ids = ap.add_mutually_exclusive_group(required=required)
    ids.add_argument('--ids', help='IDs separados por virgula')
    ids.add_argument('--ids-file', help='.npy ou texto com os IDs')
    ap.add_argument('--history', type=int, nargs=MAX_NGRAM - 1, metavar='ID',
                    help='IDs anteriores, o MAIS NOVO primeiro (-1 = nao ha)')


def main():
    ap = argparse.ArgumentParser(description='Leitor da PLE do Qwen4')
    add_input_args(ap)
    ap.add_argument('--project', type=int, default=0, metavar='N', help='N tokens de cada polo em output.weight')
    ap.add_argument('--out', required=True, help='.npz de saida')
    a = ap.parse_args()
    reader = PleReader(a.parts)
    got = reader.read(parse_ids(a.ids, a.ids_file), a.history)
    if a.project:
        got.update(reader.project(got['value'], a.project))
    np.savez(a.out, **got)
    print('%d posicoes gravadas em %s' % (len(got['ids']), a.out))
    for line in PENDING:
        print(' ', line)


if __name__ == '__main__':
    sys.exit(main())
