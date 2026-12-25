#!/usr/bin/env python3
"""Cuts Qwen4-35B-A3B down to a small test model: the first 4 layers and 32 experts. Its text makes no sense; it only serves to test the engine.

  python3 make_test_model.py OUTPUT.gguf MODEL.gguf [MODEL-part-2.gguf ...]

Needs the `gguf` package. Start the engine with GUFO_QWEN4EXP_REDUCED=1 or it refuses the file."""
import argparse
import re

from gguf import GGUFReader, GGUFWriter

ARCH = 'qwen4exp'

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument('output')
a.add_argument('model', nargs='+', help='every part of the model, in order')
a.add_argument('--layers', type=int, default=4, help='a multiple of 4 (default 4)')
a.add_argument('--experts', type=int, default=32, help='16 or more (default 32)')
a = a.parse_args()

parts = [GGUFReader(p) for p in a.model]
total = parts[0].fields[ARCH + '.expert_count'].contents()
out = GGUFWriter(a.output, ARCH)
for key, field in parts[0].fields.items():
    if key.startswith(('GGUF.', 'split.')) or key == 'general.architecture':
        continue
    value = field.contents()
    if key == ARCH + '.attention.compress_ratios':
        value = value[:a.layers]
    elif key == ARCH + '.block_count':
        value = a.layers
    elif key == ARCH + '.expert_count':
        value = a.experts
    out.add_key_value(key, value, *field.types)
for part in parts:
    for t in part.tensors:
        m = re.match(r'blk\.(\d+)\.', t.name)
        if m and int(m[1]) >= a.layers:
            continue
        data = t.data
        if t.name.endswith(('_exps.weight', 'ffn_gate_inp.weight')) and data.shape[0] == total:
            data = data[:a.experts]
        out.add_tensor(t.name, data, raw_dtype=t.tensor_type)
out.write_header_to_file()
out.write_kv_data_to_file()
out.write_tensors_to_file()
out.close()
