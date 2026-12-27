"""GGUF on disk: read the tensor table, read a tensor's raw bytes or its numbers, and write a small GGUF for tests.

read_gguf(path)            -> {'meta': {key: value}, 'tensors': {name: {dims, type, file, pos, bytes, n}}}
raw(t)                     -> the tensor's bytes exactly as stored
numbers(t)                 -> float32 array with the stored values, decoded
write_gguf(path, tensors)  -> writes {name: (array, 'F32' | 'F16' | 'Q8_0')}; only for small test files

Nothing here loads a model, and read_gguf never writes.
"""
import os
import struct

import numpy as np

TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
         10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS',
         17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S',
         23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16'}
CODES = {v: k for k, v in TYPES.items()}
# types decoded with plain numpy: (elements per block, bytes per block)
PLAIN = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34)}
# types that need the decoder of the `gguf` package
PACKAGE = {'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K'}
# every storage type: (elements per block, bytes per block). The size of a tensor comes from here, not from the distance
# to the next tensor, which also counts the padding between them.
BLOCK = dict(PLAIN, Q4_0=(32, 18), Q4_1=(32, 20), Q5_0=(32, 22), Q5_1=(32, 24), Q8_1=(32, 36), Q2_K=(256, 84),
             Q3_K=(256, 110), Q4_K=(256, 144), Q5_K=(256, 176), Q6_K=(256, 210), Q8_K=(256, 292), IQ2_XXS=(256, 66),
             IQ2_XS=(256, 74), IQ3_XXS=(256, 98), IQ1_S=(256, 50), IQ4_NL=(32, 18), IQ3_S=(256, 110), IQ2_S=(256, 82),
             IQ4_XS=(256, 136), IQ1_M=(256, 56), I8=(1, 1), I16=(1, 2), I32=(1, 4), I64=(1, 8), F64=(1, 8))
Q8 = np.dtype([('d', '<f2'), ('q', 'i1', 32)])
_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


class GgufError(Exception):
    pass


def read_gguf(path):
    with open(path, 'rb') as f:
        def u32():
            return struct.unpack('<I', f.read(4))[0]

        def u64():
            return struct.unpack('<Q', f.read(8))[0]

        def text():
            return f.read(u64()).decode('utf-8', 'replace')

        def value(t):
            if t == 8:
                return text()
            if t == 9:
                it, n = u32(), u64()
                if it in _SIZE:              # long arrays of numbers (token scores...) are skipped, only counted
                    f.seek(_SIZE[it] * n, 1)
                    return f'<{n} values>'
                return [value(it) for _ in range(n)]
            return struct.unpack(_FMT[t], f.read(_SIZE[t]))[0]

        if f.read(4) != b'GGUF':
            raise GgufError(f'{path} is not a GGUF file')
        u32()
        nt, nk, align = u64(), u64(), 32
        meta = {}
        for _ in range(nk):
            k, t = text(), u32()
            meta[k] = value(t)
        align = int(meta.get('general.alignment', 32))
        table = []
        for _ in range(nt):
            name, nd = text(), u32()
            dims = [u64() for _ in range(nd)]
            table.append((name, dims, u32(), u64()))
        base = (f.tell() + align - 1) // align * align
    tensors = {}
    for name, dims, code, off in table:
        tn = TYPES.get(code, str(code))
        n = int(np.prod(dims)) if dims else 1
        nbytes = exact_bytes(tn, n)
        tensors[name] = {'dims': dims, 'type': tn, 'file': path, 'pos': base + off, 'bytes': nbytes, 'n': n}
    order = sorted(tensors.values(), key=lambda t: t['pos'])
    total = os.path.getsize(path)
    for i, t in enumerate(order):
        if t['bytes'] is None:              # unknown type: size = distance to the next tensor (padding included)
            t['bytes'] = (order[i + 1]['pos'] if i + 1 < len(order) else total) - t['pos']
    return {'meta': meta, 'tensors': tensors}


def exact_bytes(type_name, n):
    """Bytes that n elements take in this storage type, or None for a type this file does not know."""
    if type_name not in BLOCK:
        return None
    e, b = BLOCK[type_name]
    return -(-n // e) * b


def raw(t, start=0, size=None):
    with open(t['file'], 'rb') as f:
        f.seek(t['pos'] + start)
        return f.read(t['bytes'] - start if size is None else size)


def can_decode(type_name):
    return type_name in PLAIN or type_name in PACKAGE


def to_numbers(type_name, data):
    if type_name == 'F32':
        return np.frombuffer(data, '<f4').copy()
    if type_name == 'F16':
        return np.frombuffer(data, '<f2').astype(np.float32)
    if type_name == 'BF16':
        return (np.frombuffer(data, '<u2').astype(np.uint32) << 16).view(np.float32)
    if type_name == 'Q8_0':
        a = np.frombuffer(data, Q8)
        return (a['d'].astype(np.float32)[:, None] * a['q']).reshape(-1)
    if type_name in PACKAGE:
        import gguf
        from gguf.quants import dequantize
        return dequantize(np.frombuffer(data, 'u1'), gguf.GGMLQuantizationType[type_name]).astype(np.float32).reshape(-1)
    raise GgufError(f'Type {type_name} cannot be read as numbers.')


def numbers(t, data=None):
    """Stored values of tensor t as float32 (from `data` if given, else from the file), cut to the tensor's size."""
    return to_numbers(t['type'], raw(t) if data is None else data)[:t['n']]


def q8_0(x):
    """float32 -> Q8_0 bytes (blocks of 32: one float16 scale and 32 int8)."""
    x = np.asarray(x, np.float32).reshape(-1, 32)
    d = (np.abs(x).max(1) / 127.0).astype('<f2').astype(np.float32)[:, None]   # the scale as it will be stored
    q = np.where(d > 0, np.round(x / np.where(d > 0, d, 1)), 0)                # a scale stored as zero means a block of zeros
    out = np.zeros(len(x), Q8)
    out['d'], out['q'] = d[:, 0].astype('<f2'), np.clip(q, -127, 127).astype('i1')
    return out.tobytes()


def to_bytes(type_name, x):
    if type_name == 'F32':
        return np.asarray(x, '<f4').tobytes()
    if type_name == 'F16':
        return np.asarray(x, '<f2').tobytes()
    if type_name == 'Q8_0':
        return q8_0(x)
    raise GgufError(f'Writing {type_name} is not supported here.')


def write_gguf(path, tensors, meta=None, align=32):
    """Small GGUF for tests. tensors = {name: (array, type)}; GGUF stores dims innermost first, as numpy shape reversed."""
    def s(v):
        b = v.encode()
        return struct.pack('<Q', len(b)) + b
    meta = dict({'general.architecture': 'toy'}, **(meta or {}))
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(meta))
    for k, v in meta.items():
        if isinstance(v, str):
            head += s(k) + struct.pack('<I', 8) + s(v)
        elif isinstance(v, bool):
            head += s(k) + struct.pack('<I?', 7, v)
        elif isinstance(v, int):
            head += s(k) + struct.pack('<II', 4, v)
        else:
            head += s(k) + struct.pack('<If', 6, float(v))
    blobs, off = [], 0
    for name, (arr, tn) in tensors.items():
        arr = np.asarray(arr, np.float32)
        data = to_bytes(tn, arr)
        dims = list(arr.shape)[::-1]
        head += s(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', CODES[tn], off)
        blobs.append((off, data))
        off = (off + len(data) + align - 1) // align * align
    base = (len(head) + align - 1) // align * align
    with open(path, 'wb') as f:
        f.write(head.ljust(base, b'\0'))
        for o, data in blobs:
            f.seek(base + o)
            f.write(data)
        f.truncate(base + off)
    return path
