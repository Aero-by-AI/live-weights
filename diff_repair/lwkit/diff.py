"""Which tensors differ between two GGUF files of the same model, by raw bytes. Nothing is decoded here.

table(base_path, variant_path) -> {'tensors': [{name, status, type, dims, bytes, swappable}], 'counts': {...}}

status     same | changed | type_differs | shape_differs | only_in_base | only_in_variant
swappable  True when the tensor is `changed` and has the same type, shape and byte size in both files, so the bytes of
           one file can replace the other's in a running engine exactly, with no re-quantization.
"""
import hashlib

from . import gguf_io

CHUNK = 16 << 20


def _sha(t):
    h = hashlib.sha256()
    with open(t['file'], 'rb') as f:
        f.seek(t['pos'])
        for p in range(0, t['bytes'], CHUNK):
            h.update(f.read(min(CHUNK, t['bytes'] - p)))
    return h.hexdigest()


def table(base_path, variant_path):
    a, b = gguf_io.read_gguf(base_path)['tensors'], gguf_io.read_gguf(variant_path)['tensors']
    rows, counts = [], {}
    for name in list(a) + [n for n in b if n not in a]:
        ta, tb = a.get(name), b.get(name)
        t = tb or ta
        if ta is None:
            status = 'only_in_variant'
        elif tb is None:
            status = 'only_in_base'
        elif ta['dims'] != tb['dims']:
            status = 'shape_differs'
        elif ta['type'] != tb['type'] or ta['bytes'] != tb['bytes']:
            status = 'type_differs'
        else:
            status = 'same' if _sha(ta) == _sha(tb) else 'changed'
        counts[status] = counts.get(status, 0) + 1
        rows.append({'name': name, 'status': status, 'type': t['type'], 'dims': t['dims'], 'bytes': t['bytes'],
                     'swappable': status == 'changed'})
    return {'base': base_path, 'variant': variant_path, 'tensors': rows, 'counts': counts}


def layer_of(name):
    """Layer number in a tensor name like blk.12.ffn.weight, or None for tensors outside the layers."""
    p = name.split('.')
    return int(p[1]) if len(p) > 2 and p[0] == 'blk' and p[1].isdigit() else None


def kind_of(name):
    """The tensor's name without the layer number: blk.12.ffn.weight -> ffn.weight."""
    p = name.split('.')
    return '.'.join(p[2:]) if layer_of(name) is not None else name
