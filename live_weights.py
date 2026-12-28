#!/usr/bin/env python3
"""live_weights: reads and edits the weights of the loaded model, directly in GPU memory.

The runtime (gufo) keeps each tensor in a GPU block mapped into its own process
(/dev/dri/renderD128, rw-s). The bytes are the same as in the GGUF. This program matches
each GGUF tensor to its address and reads/writes through /proc/<pid>/mem.
The GGUF on disk is the copy used to undo (restore). It only changes if you export an edit into it.

Run with sudo on the model's machine:
  sudo python3 live_weights.py mapa [filtro]
  sudo python3 live_weights.py ler TENSOR [--linha N] [--bloco N] [--n 16]
  sudo python3 live_weights.py por TENSOR COLUNA LINHA VALOR [--bloco N]
  sudo python3 live_weights.py escala TENSOR FATOR [--linha N] [--bloco N]
  sudo python3 live_weights.py diff
  sudo python3 live_weights.py restaurar TENSOR|tudo
"""
import argparse
import bisect
import contextlib
import copy
import glob
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import zlib
from functools import lru_cache

import numpy as np


# ===== live_weights (was pesos_vivo.py) =====
TIPOS = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
         10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS',
         17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S',
         23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16'}
# types this program can read as numbers and write back: (elements per block, bytes per block)
EDITAVEIS = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34)}
# types that can be read as numbers (those not in EDITAVEIS go through the gguf package decoder)
LEITURA = dict(EDITAVEIS, Q4_0=(32, 18), Q4_1=(32, 20), Q5_0=(32, 22), Q5_1=(32, 24), Q4_K=(256, 144),
               Q5_K=(256, 176), Q6_K=(256, 210), Q3_K=(256, 110), Q2_K=(256, 84))
Q8 = np.dtype([('d', '<f2'), ('q', 'i1', 32)])
NUM_TIPO = {v: k for k, v in TIPOS.items()}
_GGML = None


def _ggml():
    """Official llama.cpp quantizer (libggml-base), to write back Q4_K, Q5_1, Q5_K..."""
    global _GGML
    if _GGML is None:
        import ctypes
        aqui = os.path.dirname(os.path.abspath(__file__))
        for c in (aqui + '/lib/libggml-base.so', os.environ.get('PESOS_GGML', '')):
            if os.path.exists(c):
                lib = ctypes.CDLL(c)
                lib.ggml_quantize_chunk.restype = ctypes.c_size_t
                lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                _GGML = lib
                break
        else:
            _GGML = False
    return _GGML


if _ggml():
    EDITAVEIS = dict(LEITURA)   # with the quantizer, everything that can be read can also be written
ESTADO = '/var/tmp/pesos_vivo'
PEDACO = 32 << 20  # elements per chunk in whole-tensor operations


def fim(msg):
    print(msg)
    e = SystemExit(1)
    e.msg = msg
    raise e


# ---------- process and GGUF ----------

def achar_processo(pid=None):
    if pid is None:
        r = subprocess.run(['pgrep', '-f', r'(gufo serve|llama-server).* --model |llama-server.* -m '],
                           capture_output=True, text=True)
        cands, na_cpu = [], []
        for p in r.stdout.split():
            try:
                arq = sum(1 for l in open(f'/proc/{p}/maps') if '/dev/dri/' in l)
                gguf = len(mapas_arquivo(p))
            except OSError:
                continue
            if arq:
                cands.append((arq, int(p)))
            elif gguf:
                na_cpu.append((gguf, int(p)))
        if not cands and len(na_cpu) > 1:
            fim('More than one CPU-only engine is running (pids ' + ', '.join(str(p) for _, p in sorted(na_cpu, key=lambda c: c[1]))
                + '). Pass --pid to choose one.')
        if not cands and not na_cpu:
            fim('No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found. Pass --pid.')
        pid = max(cands or na_cpu)[1]                  # the GPU takes precedence; without one, the only engine on the CPU
    args = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')
    modelo = None
    for i, a in enumerate(args):
        if a in ('--model', '-m') and i + 1 < len(args):
            modelo = args[i + 1]
            break
    if not modelo:
        fim(f'Process {pid} has no --model on its command line.')
    inicio = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[19]
    return pid, modelo, inicio


def arquivos_do_modelo(pid, modelo):
    """Paths as seen from outside the container (through /proc/<pid>/root)."""
    raiz = f'/proc/{pid}/root' if modelo.startswith('/') else f'/proc/{pid}/cwd/'
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', modelo)
    if m:
        return sorted(glob.glob(f'{raiz}{m.group(1)}-*-of-{m.group(2)}.gguf'))
    return [raiz + modelo]


def ler_gguf(caminho):
    f = open(caminho, 'rb')
    tam = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def u32():
        return struct.unpack('<I', f.read(4))[0]

    def u64():
        return struct.unpack('<Q', f.read(8))[0]

    def texto():
        return f.read(u64()).decode('utf-8', 'replace')

    def valor(t):
        if t == 8:
            return texto()
        if t == 9:
            it, n = u32(), u64()
            if it in tam:
                f.seek(tam[it] * n, 1)
                return None
            return [valor(it) for _ in range(n)]
        return f.read(tam[t])

    if f.read(4) != b'GGUF':
        fim(f'{caminho} is not a GGUF')
    u32()
    nt, nk, alin = u64(), u64(), 32
    for _ in range(nk):
        k, t = texto(), u32()
        v = valor(t)
        if k == 'general.alignment':
            alin = struct.unpack('<I', v)[0]
    ts = []
    for _ in range(nt):
        nome, nd = texto(), u32()
        dims = [u64() for _ in range(nd)]
        ts.append((nome, dims, u32(), u64()))
    base = (f.tell() + alin - 1) // alin * alin
    saida = {}
    for nome, dims, tipo, off in ts:
        tn = TIPOS.get(tipo, str(tipo))
        n = int(np.prod(dims)) if dims else 1
        if tn in EDITAVEIS:
            e, b = EDITAVEIS[tn]
            nbytes = n // e * b
        else:
            nbytes = None  # size comes from the distance to the next tensor
        saida[nome] = {'dims': dims, 'tipo': tn, 'arq': caminho, 'pos': base + off, 'bytes': nbytes, 'n': n}
    ordem = sorted(saida.values(), key=lambda t: t['pos'])
    total = os.path.getsize(caminho)
    for i, t in enumerate(ordem):
        if t['bytes'] is None:
            t['bytes'] = (ordem[i + 1]['pos'] if i + 1 < len(ordem) else total) - t['pos']
    return saida


# ---------- process memory ----------

def ate_a_pagina(end, falta):
    """How much fits in one request: up to the next 4 KB boundary, and from there on pieces that start on it.
    amdgpu copies 4 KB at a time straight from the address asked for, without checking whether the block of video memory ends halfway: what goes past the end lands in the neighboring tensor."""
    return min(falta, -end % 4096 or 64 << 20)


class Memoria:
    proibido = ()   # ranges that are the GGUF file mapped shared: writing there could change the file

    def __init__(self, pid, escrever=False):
        self.fd = os.open(f'/proc/{pid}/mem', os.O_RDWR if escrever else os.O_RDONLY)

    def ler(self, end, n):
        partes, lido = [], 0
        while lido < n:
            b = os.pread(self.fd, ate_a_pagina(end + lido, n - lido), end + lido)
            if not b:
                raise OSError(f'short read at {end + lido:#x}')
            partes.append(b)
            lido += len(b)
        return b''.join(partes)

    ao_gravar = None   # hook(end, n) called before each write (undo history)

    def gravar(self, end, dados):
        for a, b in self.proibido:
            if a <= end < b:
                fim('This llama.cpp uses the GGUF file straight from memory (mmap), read-only. Use "Make editable" before editing.')
        if self.ao_gravar:
            self.ao_gravar(end, len(dados))
        feito = 0
        dados = memoryview(dados)
        while feito < len(dados):
            feito += os.pwrite(self.fd, dados[feito:feito + ate_a_pagina(end + feito, len(dados) - feito)], end + feito)


def mapas_gpu(pid):
    saida = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.split()
        if len(p) >= 6 and p[1].startswith('rw') and '/dev/dri/' in p[5]:
            a, b = (int(x, 16) for x in p[0].split('-'))
            saida.append((a, b))
    return saida


def amostra_disco(t, pos, n):
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'] + pos)
        return f.read(n)


def confere(mem, t, end):
    """Compares the start, middle and end of the tensor in memory against the disk."""
    for pos in (0, t['bytes'] // 2, max(0, t['bytes'] - 4096)):
        n = min(4096, t['bytes'] - pos)
        if mem.ler(end + pos, n) != amostra_disco(t, pos, n):
            return False
    return True


def mapas_arquivo(pid):
    """Mappings of the GGUF file itself in the process (llama.cpp on CPU): (start, end, permissions, offset, path)."""
    saida = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.rstrip('\n').split(None, 5)
        if len(p) == 6 and p[5].endswith('.gguf'):
            a, b = (int(x, 16) for x in p[0].split('-'))
            saida.append((a, b, p[1], int(p[2], 16), p[5]))
    return saida


def localizar_arquivo(pid, tensores):
    achados = {}
    for a, b, perm, desl, caminho in mapas_arquivo(pid):
        base = os.path.basename(caminho)
        for nome, t in tensores.items():
            if os.path.basename(t['arq']) == base and desl <= t['pos'] and t['pos'] + t['bytes'] <= desl + (b - a):
                achados[nome] = a + t['pos'] - desl
    return achados


def localizar_dentro(pid, mem, tensores, ja):
    """llama.cpp packs several tensors into the same GPU block: search for each one by its start, inside the blocks."""
    cab, grupos = {}, {}
    for n, t in tensores.items():
        if n not in ja and t['bytes'] >= 16:
            cab[n] = amostra_disco(t, 0, min(4096, t['bytes']))
            grupos.setdefault((cab[n], t['bytes']), []).append(n)
    chaves = {}
    for g in grupos.values():
        if len(g) == 1 and cab[g[0]][:8] != b'\0' * 8:      # repeated content: no way to tell which is which
            chaves.setdefault(int.from_bytes(cab[g[0]][:8], 'little'), []).append(g[0])
    if not chaves:
        return {}
    arr = np.array(sorted(chaves), dtype=np.uint64)
    achados = {}
    for a, b in mapas_gpu(pid):
        for p in range(a, b, 64 << 20):
            try:
                d = mem.ler(p, min(64 << 20, b - p))
            except OSError:
                break
            v = np.frombuffer(d, '<u8', len(d) // 8)
            for j in np.flatnonzero(np.isin(v, arr)):
                end = p + int(j) * 8
                for n in chaves[int(v[j])]:
                    t = tensores[n]
                    if n in achados or end + t['bytes'] > b:
                        continue
                    try:
                        if mem.ler(end, len(cab[n])) == cab[n] and confere(mem, t, end):
                            achados[n] = end
                    except OSError:
                        pass
    return achados


def _args(pid):
    return open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')


def info_motor(pid):
    args = _args(pid)
    motor = 'gufo' if any('gufo' in a for a in args[:4]) else 'llama'
    porta = 8091 if motor == 'gufo' else 8080
    for i, a in enumerate(args):
        if a == '--port' and i + 1 < len(args) and args[i + 1].isdigit():
            porta = int(args[i + 1])
    return motor, porta


def config_motor():
    """URL, model id and key of the engine: the same for the panel, the command line and the startup diagnosis.
    LIVE_WEIGHTS_URL is only needed when the process port is not the one reachable from here (container, another machine)."""
    return {'url': (os.environ.get('LIVE_WEIGHTS_URL') or '').rstrip('/') or None,
            'modelo': os.environ.get('LIVE_WEIGHTS_MODEL') or None,
            'chave': os.environ.get('LIVE_WEIGHTS_API_KEY') or None}


def url_motor(porta):
    return config_motor()['url'] or f'http://127.0.0.1:{porta}'


def cabecalhos():
    c = {'Content-Type': 'application/json'}
    if config_motor()['chave']:
        c['Authorization'] = 'Bearer ' + config_motor()['chave']
    return c


def _abre(url, espera):
    import urllib.request
    return urllib.request.urlopen(urllib.request.Request(url, headers=cabecalhos()), timeout=espera)


def saude(url, espera=2):
    """'pronto' (200, ready), 'carregando' (503 while the model loads), 'sem chave' (401/403: up, but it refused the key),
    'erro' (any other error response, such as 500) or 'fora' (unreachable: nobody answered).
    /health tells readiness; for an engine without that route (404), /v1/models is used."""
    import urllib.error
    for rota in ('/health', '/v1/models'):
        try:
            _abre(url + rota, espera).close()
            return 'pronto'
        except urllib.error.HTTPError as e:
            if e.code == 404 and rota == '/health':
                continue
            return 'carregando' if e.code == 503 else 'sem chave' if e.code in (401, 403) else 'erro'
        except Exception:
            return 'fora'
    return 'fora'


_ID_MODELO = {}


def id_modelo(url, carga=None):
    """The id the engine gives the model (/v1/models). Cached only while the model load (pid:start) is the same:
    after switching models on the same port, the id is read again."""
    if config_motor()['modelo']:
        return config_motor()['modelo']
    if carga is not None and _ID_MODELO.get(url, (None,))[0] == carga:
        return _ID_MODELO[url][1]
    try:
        dados = json.load(_abre(url + '/v1/models', 10)).get('data') or []
    except (OSError, ValueError, AttributeError) as e:
        fim(f'The engine at {url} did not say which model is loaded ({type(e).__name__}).')
    if not dados or not dados[0].get('id'):
        fim(f'The engine at {url} has no model loaded right now.')
    if carga is not None:
        _ID_MODELO[url] = (carga, dados[0]['id'])
    return dados[0]['id']


def motor_pronto(pid, porta, inicio):
    """Has the engine finished loading? It answers on its port; or the process is more than 15 min old (port out of reach)."""
    estado = saude(url_motor(porta))
    if estado != 'fora':
        return estado in ('pronto', 'sem chave')         # refusing the key means the engine is up; a server error (500) does not
    try:
        idade = float(open('/proc/uptime').read().split()[0]) - int(inicio) / os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError):
        return True
    return idade > 900


def listar_processos():
    r = subprocess.run(['pgrep', '-f', r'gufo serve|llama-server'], capture_output=True, text=True)
    saida = []
    for p in r.stdout.split():
        try:
            args = _args(p)
            modelo = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ('--model', '-m')), None)
            if not modelo or not any(x in args[0] for x in ('gufo', 'llama-server')):
                continue
            dri = len(mapas_gpu(p))
            arq = mapas_arquivo(p)
        except OSError:
            continue
        motor, porta = info_motor(p)
        if dri:
            modo = 'GPU'
        elif any('s' in m[2] for m in arq):
            modo = 'CPU, read-only'
        elif arq:
            modo = 'CPU, editable'
        else:
            modo = 'no visible weights'
        saida.append({'pid': int(p), 'motor': motor, 'porta': porta, 'modelo': os.path.basename(modelo), 'modo': modo})
    return saida


def tornar_editavel(pid):
    """Inside the process, replaces the shared GGUF mapping with a private copy at the same address.
    Edits then live only in the process memory; the file does not change. Pauses the process briefly (gdb)."""
    alvos = [m for m in mapas_arquivo(pid) if 's' in m[2]]
    if not alvos:
        return 0
    cmds = ['gdb', '-p', str(pid), '-batch', '-nx']
    for i, (a, b, perm, desl, caminho) in enumerate(alvos):
        cmds += ['-ex', f'set $fd{i} = (int)open("{caminho}", 0)',
                 '-ex', f'printf "FD{i}=%d\\n", $fd{i}',
                 '-ex', f'printf "MAPA{i}=%lx\\n", (unsigned long)mmap((void*){a:#x}, (unsigned long){b - a}, 3, 0x12, $fd{i}, (long){desl})',
                 '-ex', f'call (int)close($fd{i})']
    r = subprocess.run(cmds, capture_output=True, text=True, timeout=120)
    feitos = sum(1 for i, m in enumerate(alvos) if f'MAPA{i}={m[0]:x}' in r.stdout)
    if feitos != len(alvos):
        fim('Could not make it editable: ' + (r.stdout + r.stderr)[-400:])
    if any('s' in m[2] for m in mapas_arquivo(pid)):
        fim('The mapping is still shared after the swap.')
    return feitos


def localizar(pid, mem, tensores):
    mapas = mapas_gpu(pid)
    inicio = {}
    for a, b in mapas:
        try:
            inicio.setdefault(mem.ler(a, 32), []).append((a, b))
        except OSError:
            pass
    achados, usados = {}, set()
    for nome, t in tensores.items():
        cab = amostra_disco(t, 0, min(32, t['bytes']))
        for a, b in inicio.get(cab, []) if len(cab) == 32 else []:
            if a not in usados and b - a >= t['bytes'] and confere(mem, t, a):
                achados[nome] = a
                usados.add(a)
                break
    return achados


def bate(mem, t, end):
    """Is the tensor really at this address? Compares with the file; memory that already left the process counts as no."""
    try:
        mem.ler(end, 1)
        mem.ler(end + t['bytes'] - 1, 1)
    except OSError:
        return False
    return confere(mem, t, end)


def localizar_colados(mem, tensores, ende):
    """gufo keeps attn_q, attn_k and attn_v in a single block, one after the other and with the bytes unchanged: the address comes from attn_q."""
    achados = {}
    for q, end in ende.items():
        if not q.endswith('.attn_q.weight'):
            continue
        end += tensores[q]['bytes']
        for letra in 'kv':
            n = q[:-len('q.weight')] + letra + '.weight'
            if n in ende or n not in tensores or not bate(mem, tensores[n], end):
                break
            achados[n] = end
            end += tensores[n]['bytes']
    return achados


def conferir_enderecos(mem, tensores, est):
    """Once per model load, with the model already loaded: drops the addresses that no longer hold the tensor and adds the adjacent ones.
    gufo uploads some tensors (ffn_gate_inp) only to convert them and then frees the memory; writing there would corrupt something else.
    A tensor that was edited or pulled in Partial load differs from the file on purpose and stays as it is."""
    puxadas = est.get('carga') or {}
    fora = [n for n, e in est['ende'].items()
            if n not in est['editados'] and not puxadas.get(n) and not bate(mem, tensores[n], e)]
    for n in fora:
        del est['ende'][n]
    novos = localizar_colados(mem, tensores, est['ende'])
    est['ende'].update(novos)
    est['colados'], est['conferido'] = sorted(novos), True
    return fora, novos


FICHA_CAMPOS = """hc_attn_norm hc_attn_down hc_attn_up hc_attn_inject hc_ffn_norm hc_ffn_down hc_ffn_up hc_ffn_inject
ssm_qkv ssm_gate ssm_conv1d ssm_dt.bias ssm_a ssm_norm ssm_out ssm_in ssm_alpha_beta attn_q attn_k attn_v attn_output attn_q_norm attn_k_norm
indexer.q_proj indexer.k_proj indexer.q_norm indexer.k_norm attn_qkv ple_key ple_value ple_norm_key ple_norm_query ple_norm_conv ple_conv1d
router ffn_gate_exps ffn_up_exps ffn_down_exps""".split()

FICHA, FICHA_CAB, CAMADA = 40, 32, 1992

FICHA_TIPO = {'F32': 0, 'F16': 1, 'Q8_0': 8, 'BF16': 30}


def ram_do_motor(pid):
    """Ranges of the process's own RAM already in use, the heap first. Pages it never touched are left out."""
    regioes = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.split(None, 5)
        nome = p[5].strip() if len(p) > 5 else ''
        if p[1].startswith('rw') and nome in ('[heap]', ''):
            a, b = (int(x, 16) for x in p[0].split('-'))
            regioes.append((nome == '', a, b))
    pag = os.sysconf('SC_PAGE_SIZE')
    with open(f'/proc/{pid}/pagemap', 'rb') as f:
        for _, a, b in sorted(regioes):
            f.seek(a // pag * 8)
            usada = np.frombuffer(f.read((b - a) // pag * 8), '<u8') >> 63
            corte = np.flatnonzero(np.diff(np.concatenate(([0], usada.astype(np.int8), [0]))))
            for i, j in corte.reshape(-1, 2).tolist():
                yield a + i * pag, a + j * pag


def _primeira_camada(mem, ende, ram):
    """Where the record of layer 0 starts: the ffn_down_exps addresses of three layers must appear with the right spacing between them."""
    camadas = sorted(int(n.split('.')[1]) for n in ende if n.startswith('blk.') and n.endswith('.ffn_down_exps.weight'))
    if len(camadas) < 3:
        return None
    tres = (camadas[0], camadas[1], camadas[-1])
    procura = {k: struct.pack('<Q', ende[f'blk.{k}.ffn_down_exps.weight']) for k in tres}
    desloca = FICHA_CAB + FICHA_CAMPOS.index('ffn_down_exps') * FICHA
    bases = {k: set() for k in tres}
    for a, b in ram:
        for x in range(a, b, 8 << 20):
            d = mem.ler(x, min(8 << 20, b - x))
            for k, v in procura.items():
                p = d.find(v)
                while p >= 0:
                    bases[k].add(x + p - desloca - k * CAMADA)
                    p = d.find(v, p + 1)
        certas = set.intersection(*bases.values())
        if certas:
            return certas.pop() if len(certas) == 1 else None
    return None


def localizar_fichas(mem, tensores, ende, ram, gpu):
    """The small tensors gufo copies unchanged (norms, ssm_a, ssm_dt.bias, ssm_conv1d, indexer.k_proj): the address comes from the record
    the engine itself uses. Only tensors identical to the whole file are added. If the record disagrees with an already known address, nothing is added."""
    base = _primeira_camada(mem, ende, ram)
    if base is None:
        return {}
    achados, tomado = {}, sorted((e, e + tensores[n]['bytes']) for n, e in ende.items())
    for k in range(1 + max(int(n.split('.')[1]) for n in tensores if n.startswith('blk.'))):
        try:
            d = mem.ler(base + k * CAMADA + FICHA_CAB, FICHA * len(FICHA_CAMPOS))
        except OSError:
            break
        for i, campo in enumerate(FICHA_CAMPOS):
            nome = f'blk.{k}.{campo}' + ('' if campo in ('ssm_a', 'ssm_dt.bias') else '.weight')
            end, tipo = struct.unpack_from('<QH', d, i * FICHA)
            if not end or nome not in tensores:
                continue
            t = tensores[nome]
            if nome in ende:
                if ende[nome] != end:
                    return {}
            elif tipo == FICHA_TIPO.get(t['tipo']) and any(a <= end and end + t['bytes'] <= b for a, b in gpu):
                j = bisect.bisect_left(tomado, (end,))
                livre = (j == 0 or tomado[j - 1][1] <= end) and (j == len(tomado) or end + t['bytes'] <= tomado[j][0])
                if livre and mem.ler(end, t['bytes']) == amostra_disco(t, 0, t['bytes']):
                    achados[nome] = end
                    tomado.insert(j, (end, end + t['bytes']))
    return achados


class Sessao:
    def __init__(self, pid=None, escrever=False):
        if os.geteuid() != 0:
            fim('Run with sudo.')
        self.pid, self.modelo, self.inicio = achar_processo(pid)
        self.tensores = {}
        for arq in arquivos_do_modelo(self.pid, self.modelo):
            self.tensores.update(ler_gguf(arq))
        self.mem = Memoria(self.pid, escrever)
        self.motor, self.porta = info_motor(self.pid)
        self.mem.proibido = [(m[0], m[1]) for m in mapas_arquivo(self.pid) if 's' in m[2]]
        os.makedirs(ESTADO, exist_ok=True)
        self.arq_estado = f'{ESTADO}/{self.pid}.json'
        est = {}
        if os.path.exists(self.arq_estado):
            est = json.load(open(self.arq_estado))
        nova = est.get('inicio') != self.inicio or est.get('modelo') != self.modelo
        if nova or est.get('carregando'):
            pronto = motor_pronto(self.pid, self.porta, self.inicio)   # before mapping
            ende = localizar(self.pid, self.mem, self.tensores)
            if self.motor == 'llama':
                ende.update(localizar_dentro(self.pid, self.mem, self.tensores, ende))
                for n, e in localizar_arquivo(self.pid, self.tensores).items():
                    ende.setdefault(n, e)
            if nova:
                # fresh model load: addresses changed and nothing is edited
                est = {'inicio': self.inicio, 'modelo': self.modelo, 'editados': {}, 'ende': ende}
            else:
                # map taken while the model was still loading: add what showed up later (addresses already found do not change)
                for n, e in ende.items():
                    est['ende'].setdefault(n, e)
            # the engine answers on its port before it finishes loading: the map only counts after two equal looks in a row
            visto = [len(est['ende']), sum(1 for l in open(f'/proc/{self.pid}/maps') if '/dev/dri/' in l)]
            ant = est.get('carregando') or {}
            iguais = ant.get('iguais', 0) + 1 if pronto and ant.get('visto') == visto else 0
            if iguais >= 2:
                est.pop('carregando', None)
            else:
                est['carregando'] = {'visto': visto, 'iguais': iguais}
            self.salvar(est)
        if not est.get('carregando') and not est.get('conferido'):
            conferir_enderecos(self.mem, self.tensores, est)
            self.salvar(est)
        if self.motor == 'gufo' and not est.get('carregando') and 'fichas' not in est:
            try:
                novos = localizar_fichas(self.mem, self.tensores, est['ende'], ram_do_motor(self.pid), mapas_gpu(self.pid))
            except OSError:                       # the engine exited or changed its memory midway: go without them, the rest of the map is valid
                novos = {}
            est['ende'].update(novos)
            est['fichas'] = sorted(novos)
            self.salvar(est)
        self.est = est
        self.ende = est['ende']

    def salvar(self, est=None):
        e = est or self.est
        # a tensor edited in this load stays listed after it is restored: this is the list the restore check compares
        e.setdefault('tocados_desde', time.strftime('%d/%m %H:%M:%S'))
        tocados = e.setdefault('tocados', {})
        for n in e.get('editados', {}):
            tocados.setdefault(n, time.strftime('%d/%m %H:%M:%S'))
        json.dump(e, open(self.arq_estado, 'w'))

    def tensor(self, nome):
        if nome not in self.tensores:
            perto = [n for n in self.tensores if nome in n][:8]
            fim(f'Tensor "{nome}" does not exist.' + (' Similar: ' + ', '.join(perto) if perto else ''))
        if nome not in self.ende:
            fim(f'"{nome}" was not found: it lives on the CPU or is a small tensor stored together with others (not mapped yet).')
        return self.tensores[nome], self.ende[nome]

    def marcar(self, nome, texto):
        self.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + texto)
        self.salvar()


# ---------- numbers <-> bytes ----------

def para_numeros(tipo, bruto):
    if tipo == 'F32':
        return np.frombuffer(bruto, '<f4').copy()
    if tipo == 'F16':
        return np.frombuffer(bruto, '<f2').astype(np.float32)
    if tipo == 'BF16':
        return (np.frombuffer(bruto, '<u2').astype(np.uint32) << 16).view(np.float32)
    if tipo == 'Q8_0':
        a = np.frombuffer(bruto, Q8)
        return (a['d'].astype(np.float32)[:, None] * a['q']).reshape(-1)
    import gguf
    from gguf.quants import dequantize
    return dequantize(np.frombuffer(bruto, 'u1'), gguf.GGMLQuantizationType[tipo]).astype(np.float32).reshape(-1)


def para_bytes(tipo, novo, antigo, bruto):
    """Rewrites only the blocks where some number changed; the rest stays byte-for-byte identical."""
    if tipo == 'F32':
        return novo.astype('<f4').tobytes()
    if tipo == 'F16':
        return novo.astype('<f2').tobytes()
    if tipo == 'BF16':
        saida = np.frombuffer(bruto, '<u2').copy()
        mudou = novo != antigo
        u = novo[mudou].astype(np.float32).view(np.uint32).astype(np.uint64)
        saida[mudou] = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        return saida.tobytes()
    if tipo != 'Q8_0':
        e, b = LEITURA[tipo]
        x, x0 = novo.reshape(-1, e), antigo.reshape(-1, e)
        mudou = (x != x0).any(1)
        if not mudou.any():
            return bruto
        fonte = np.ascontiguousarray(x[mudou], dtype=np.float32).ravel()
        dst = np.zeros(int(mudou.sum()) * b, np.uint8)
        lib = _ggml()
        lib.ggml_quantize_init(NUM_TIPO[tipo])
        n = lib.ggml_quantize_chunk(NUM_TIPO[tipo], fonte.ctypes.data, dst.ctypes.data, 0, 1, len(fonte), None)
        if n != len(dst):
            fim(f'quantizer returned {n} bytes, expected {len(dst)}')
        saida = np.frombuffer(bruto, 'u1').reshape(-1, b).copy()
        saida[mudou] = dst.reshape(-1, b)
        return saida.tobytes()
    saida = np.frombuffer(bruto, Q8).copy()
    x, x0 = novo.reshape(-1, 32), antigo.reshape(-1, 32)
    mudou = (x != x0).any(1)
    xm = x[mudou]
    d = np.abs(xm).max(1) / 127.0
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    bl = np.zeros(len(xm), Q8)
    bl['d'] = d.astype('<f2')
    bl['q'] = np.clip(np.round(xm * inv[:, None]), -127, 127).astype(np.int8)
    saida[mudou] = bl
    return saida.tobytes()


def faixa(t, linha, bloco):
    """(first element, count) of the requested row/block; no row = whole tensor."""
    d = t['dims'] + [1] * (3 - len(t['dims']))
    if linha is None and bloco is None:
        return 0, t['n']
    if bloco is not None and not 0 <= bloco < d[2]:
        fim(f'block ranges from 0 to {d[2] - 1}')
    if linha is None:
        return d[0] * d[1] * bloco, d[0] * d[1]
    if not 0 <= linha < d[1]:
        fim(f'row ranges from 0 to {d[1] - 1}')
    return d[0] * (linha + d[1] * (bloco or 0)), d[0]


def checar_editavel(t, ini, n):
    if t['tipo'] not in EDITAVEIS:
        fim(f'Type {t["tipo"]} cannot be read as numbers here yet (only {", ".join(EDITAVEIS)}). '
            'It can still be restored and compared against the disk.')
    e, b = EDITAVEIS[t['tipo']]
    if ini % e or n % e:
        fim(f'A row of this tensor does not align to blocks of {e}; edit the whole tensor.')
    return e, b


def conferir_saida(s, nome, tipo, novo, saida, gravou):
    """The numbers the model will read from the output bytes. Stops BEFORE the write if any is not a number:
    the math can give infinity or NaN, and the tensor type may not hold the value (F16 above 65504 becomes infinity).
    gravou = this operation already wrote to this tensor: the edited mark stays, so that restore can reach it."""
    lido = para_numeros(tipo, saida) if np.all(np.isfinite(novo)) else None
    if lido is None or not np.all(np.isfinite(lido)):
        if gravou:
            s.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + 'edit stopped midway: value that is not a number')
            s.salvar()
        fim(f'{nome}: the value is not a number or does not fit the tensor type {tipo} (it would become infinity); '
            + ('the edit stopped midway, restore the tensor.' if gravou else 'nothing was written.'))
    return lido


def percorrer(s, nome, linha, bloco, funcao=None):
    """Reads the range in chunks; if funcao is given, writes funcao(numbers) back. Returns statistics."""
    t, end = s.tensor(nome)
    ini, n = faixa(t, linha, bloco)
    e, b = checar_editavel(t, ini, n)
    mudados, primeiro, gravou = 0, None, False
    for p in range(ini, ini + n, PEDACO):
        q = min(PEDACO, ini + n - p)
        pos, tam = p // e * b, q // e * b
        bruto = s.mem.ler(end + pos, tam)
        x = para_numeros(t['tipo'], bruto)
        if primeiro is None:
            primeiro = x
        if funcao is not None:
            with np.errstate(over='ignore', invalid='ignore'):
                novo = np.asarray(funcao(x.copy())).astype(np.float32)
                saida = para_bytes(t['tipo'], novo, x, bruto)
            if saida != bruto:
                lido = conferir_saida(s, nome, t['tipo'], novo, saida, gravou)
                s.mem.gravar(end + pos, saida)
                gravou = True
                mudados += int((lido != x).sum())    # counts what was stored, not what was asked for (the type rounds)
    return t, primeiro, mudados


def _blocos(t, ini, n):
    if t['tipo'] not in LEITURA:
        fim(f'Type {t["tipo"]} cannot be read as numbers yet.')
    e, b = LEITURA[t['tipo']]
    b0, b1 = ini // e, -(-(ini + n) // e)
    return e, b, b0, b1


def ler_faixa(s, nome, ini, n):
    """n numbers starting at element ini, read from GPU memory (any type in LEITURA)."""
    t, end = s.tensor(nome)
    e, b, b0, b1 = _blocos(t, ini, n)
    x = para_numeros(t['tipo'], s.mem.ler(end + b0 * b, (b1 - b0) * b))
    return x[ini - b0 * e: ini - b0 * e + n]


def ler_disco(t, ini, n):
    """The same numbers, read from the GGUF on disk (the original)."""
    e, b, b0, b1 = _blocos(t, ini, n)
    x = para_numeros(t['tipo'], amostra_disco(t, b0 * b, (b1 - b0) * b))
    return x[ini - b0 * e: ini - b0 * e + n]


def editar_indices(s, nome, idx, funcao):
    """Applies funcao(values) -> values to elements idx (sorted) of the tensor. Returns how many changed."""
    t, end = s.tensor(nome)
    e, b = checar_editavel(t, 0, t['n'])
    idx = np.asarray(idx, dtype=np.int64)
    mudados, gravou = 0, False
    for p in range(0, t['n'], PEDACO):
        q = min(PEDACO, t['n'] - p)
        sel = idx[(idx >= p) & (idx < p + q)] - p
        if not len(sel):
            continue
        pos, tam = p // e * b, q // e * b
        bruto = s.mem.ler(end + pos, tam)
        x = para_numeros(t['tipo'], bruto)
        novo = x.copy()
        with np.errstate(over='ignore', invalid='ignore'):
            novo[sel] = funcao(x[sel])
            novo = novo.astype(np.float32)
            saida = para_bytes(t['tipo'], novo, x, bruto)
        if saida != bruto:
            lido = conferir_saida(s, nome, t['tipo'], novo, saida, gravou)
            s.mem.gravar(end + pos, saida)
            gravou = True
            mudados += int((lido != x).sum())        # counts what was stored, not what was asked for (the type rounds)
    return mudados


def copiar_bloco(s, origem, bloco_o, destino, bloco_d):
    """Copies a whole block (expert) onto another, byte for byte, without re-quantizing."""
    to, eo = s.tensor(origem)
    td, ed = s.tensor(destino)
    if to['tipo'] != td['tipo'] or to['dims'][:2] != td['dims'][:2] or len(to['dims']) < 3 or len(td['dims']) < 3:
        fim('Source and destination must have the same type and the same block shape.')
    e, b = LEITURA[to['tipo']]
    n = to['dims'][0] * to['dims'][1]
    if n % e:
        fim('A block of this tensor does not align to quantization blocks.')
    if not (0 <= bloco_o < to['dims'][2] and 0 <= bloco_d < td['dims'][2]):
        fim('block out of range')
    tam = n // e * b
    s.mem.gravar(ed + bloco_d * tam, s.mem.ler(eo + bloco_o * tam, tam))
    return tam


def localizar_pequenos(s, progresso=None):
    """Finds the tensors that do not start a GPU block (they sit together in larger blocks). Takes minutes."""
    faltam = {n: t for n, t in s.tensores.items() if n not in s.ende and 16 <= t['bytes'] <= (64 << 20)}
    conteudo, grupos = {}, {}
    for n, t in faltam.items():
        conteudo[n] = amostra_disco(t, 0, t['bytes'])
        grupos.setdefault(conteudo[n], []).append(n)
    unicos = {n for g in grupos.values() if len(g) == 1 for n in g}   # repeated content = no way to tell which is which
    chaves = {}
    for n in unicos:
        k = conteudo[n][:8]
        if k != b'\0' * 8:
            chaves.setdefault(int.from_bytes(k, 'little'), []).append(n)
    arr = np.array(sorted(chaves), dtype=np.uint64)
    usados = set(s.ende.values())
    achados = {}
    mapas = [(a, b) for a, b in mapas_gpu(s.pid) if a not in usados]
    for i, (a, b) in enumerate(mapas):
        for p in range(a, b, 64 << 20):
            try:
                d = s.mem.ler(p, min(64 << 20, b - p))
            except OSError:
                break
            for desl in (0, 4):
                v = np.frombuffer(d, '<u8', (len(d) - desl) // 8, desl)
                for j in np.flatnonzero(np.isin(v, arr)):
                    end = p + desl + int(j) * 8
                    for n in chaves[int(v[j])]:
                        if n not in achados:
                            try:
                                if s.mem.ler(end, len(conteudo[n])) == conteudo[n]:
                                    achados[n] = end
                            except OSError:
                                pass
        if progresso:
            progresso(i + 1, len(mapas), len(achados))
    return achados, len(faltam), len(faltam) - len(unicos)


def copiar_do_disco(s, nome):
    """Copies the whole tensor from the file to memory. Checks the file size before the first write and requires
    every chunk in full; if something is missing it stops with an error and the caller does NOT clear the edited mark."""
    t, end = s.tensor(nome)
    with open(t['arq'], 'rb') as f:
        tem = f.seek(0, 2) - t['pos']
        if tem < t['bytes']:
            fim(f'{nome}: the model file only has {max(tem, 0)} of the {t["bytes"]} bytes of this tensor; nothing was restored.')
        f.seek(t['pos'])
        for p in range(0, t['bytes'], 64 << 20):
            n = min(64 << 20, t['bytes'] - p)
            d = f.read(n)
            if len(d) != n:
                fim(f'{nome}: the file read came short ({p + len(d)} of {t["bytes"]} bytes); '
                    + ('incomplete restore, the tensor stays marked as edited.' if p else 'nothing was restored.'))
            s.mem.gravar(end + p, d)


def restaurar(s, nome):
    """Copies the tensor from disk and checks it. The edited mark (and, in posse_restaurar, the ownership) is only cleared with zero differences."""
    copiar_do_disco(s, nome)
    resto = difere(s, nome)
    if resto:
        fim(f'{nome}: the restore did not take, {resto} bytes still differ from the disk; the edited mark and the ownership stay.')
    s.est['editados'].pop(nome, None)
    s.salvar()


# ---------- export: the edit in memory goes to the GGUF, at the position of each tensor ----------

def crc_arquivo(arq, pos, n):
    """Checksum of a stretch of the file, read from the disk and not from the cache."""
    c = 0
    with open(arq, 'rb') as f:
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(f.fileno(), pos, n, os.POSIX_FADV_DONTNEED)
        f.seek(pos)
        while n:
            b = f.read(min(32 << 20, n))
            if not b:
                fim(f'{os.path.basename(arq)}: the file ends before the tensor does.')
            c, n = zlib.crc32(b, c), n - len(b)
    return c


def exportar_tensor(s, nome, f):
    """Memory -> open file f, at the position of the tensor. Only these bytes are written. Returns the checksum of what was written."""
    t, end = s.tensor(nome)
    c = 0
    f.seek(t['pos'])
    for p in range(0, t['bytes'], 32 << 20):
        b = s.mem.ler(end + p, min(32 << 20, t['bytes'] - p))
        f.write(b)
        c = zlib.crc32(b, c)
    return c


def mesmo_formato(s, origem, destino):
    """Does the target have the same tensors, at the same positions, as the source file? Otherwise the write would land in the wrong place."""
    if os.path.getsize(origem) != os.path.getsize(destino):
        return False
    so = lambda a: {n: (t['pos'], t['bytes'], t['tipo'], t['dims']) for n, t in ler_gguf(a).items()}
    d = so(destino)
    return d == so(origem) and all(d.get(n) == (t['pos'], t['bytes'], t['tipo'], t['dims']) for n, t in s.tensores.items() if t['arq'] == origem)


def copiar_em_volta(ent, sai, tam, pulos, andou, mb_s=300):
    """Copies ent -> sai except the stretches [(start, end)] already written. Limited speed, and it lets go of the cache: a saturated disk stalls the machine."""
    p, desde, t0, feito = 0, 0, time.time(), 0
    solta = lambda a, n: hasattr(os, 'posix_fadvise') and (os.posix_fadvise(ent.fileno(), a, n, os.POSIX_FADV_DONTNEED), os.posix_fadvise(sai.fileno(), a, n, os.POSIX_FADV_DONTNEED))
    for a, b in [*sorted(pulos), (tam, tam)]:
        while p < a:
            x = ent_ler(ent, p, min(8 << 20, a - p))
            sai.seek(p)
            sai.write(x)
            p, feito = p + len(x), feito + len(x)
            andou(len(x))
            if p - desde >= 256 << 20:
                sai.flush()
                os.fsync(sai.fileno())
                solta(desde, p - desde)
                desde = p
            time.sleep(max(0, feito / (mb_s << 20) - (time.time() - t0)))
        p = max(p, b)
    sai.flush()
    os.fsync(sai.fileno())
    solta(0, tam)


def ent_ler(f, pos, n):
    f.seek(pos)
    b = f.read(n)
    if not b:
        fim('the model file ended sooner than expected')
    return b


# ---------- commands ----------

def cmd_mapa(a):
    s = Sessao(a.pid)
    nomes = [n for n in s.tensores if not a.filtro or a.filtro in n]
    print(f'pid {s.pid}  model {os.path.basename(s.modelo)}')
    print(f'tensors {len(s.tensores)}  found on GPU {len(s.ende)}  '
          f'({sum(s.tensores[n]["bytes"] for n in s.ende) / 2**30:.1f} GB)  edited {len(s.est["editados"])}')
    if a.filtro or a.tudo:
        for n in nomes:
            t = s.tensores[n]
            end = f'{s.ende[n]:#x}' if n in s.ende else 'not mapped'
            marca = ' *edited' if n in s.est['editados'] else ''
            print(f'{end:>16}  {t["tipo"]:7} {str(t["dims"]):22} {t["bytes"] / 2**20:8.1f} MB  {n}{marca}')
    else:
        por_tipo = {}
        for n in s.ende:
            por_tipo[s.tensores[n]['tipo']] = por_tipo.get(s.tensores[n]['tipo'], 0) + 1
        print('by type:', ', '.join(f'{k} {v}' for k, v in sorted(por_tipo.items())),
              '| editable as numbers:', ', '.join(EDITAVEIS))
        print('use: mapa FILTER (e.g. mapa blk.47) or mapa --tudo')


def cmd_ler(a):
    s = Sessao(a.pid)
    t, x, _ = percorrer(s, a.tensor, a.linha if a.linha is not None else 0, a.bloco)
    np.set_printoptions(precision=5, suppress=True, linewidth=150)
    print(f'{a.tensor}  {t["tipo"]} {t["dims"]}  row {a.linha or 0} block {a.bloco or 0}')
    print(x[:a.n])
    print(f'row: min {x.min():.5f}  max {x.max():.5f}  mean {x.mean():.6f}  norm {np.linalg.norm(x):.5f}')


def cmd_por(a):
    s = Sessao(a.pid, escrever=True)
    t, _ = s.tensor(a.tensor)
    if not 0 <= a.coluna < t['dims'][0]:
        fim(f'column ranges from 0 to {t["dims"][0] - 1}')

    def f(x):
        x[a.coluna] = a.valor
        return x
    _, x, m = percorrer(s, a.tensor, a.linha, a.bloco, f)
    _, depois, _ = percorrer(s, a.tensor, a.linha, a.bloco)
    if m:
        s.marcar(a.tensor, f'set [{a.coluna},{a.linha},{a.bloco or 0}] = {a.valor}')
    print(f'{a.tensor}[{a.coluna},{a.linha},{a.bloco or 0}]: {x[a.coluna]:.6f} -> {depois[a.coluna]:.6f} (requested {a.valor})')


def cmd_escala(a):
    s = Sessao(a.pid, escrever=True)
    t0 = time.time()
    t, _, m = percorrer(s, a.tensor, a.linha, a.bloco, lambda x: x * a.fator)
    if m:
        s.marcar(a.tensor, f'scale x{a.fator} row {a.linha} block {a.bloco}')
    print(f'{a.tensor}: {m} numbers changed (x{a.fator}) in {time.time() - t0:.1f}s')


def difere(s, nome):
    t, end = s.tensor(nome)
    dif = 0
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'])
        for p in range(0, t['bytes'], 64 << 20):
            n = min(64 << 20, t['bytes'] - p)
            m, d = s.mem.ler(end + p, n), f.read(n)
            if len(d) != n:                              # file shorter than the tensor: no way to say it matches
                fim(f'{nome}: the model file read came short ({len(d)} of {n} bytes); could not compare with disk.')
            if m != d:
                dif += int((np.frombuffer(m, 'u1') != np.frombuffer(d, 'u1')).sum())
    return dif


def cmd_diff(a):
    s = Sessao(a.pid)
    nomes = list(s.ende) if a.tudo else list(s.est['editados'])
    if not nomes:
        print('Nothing edited in this model load. (diff --tudo compares all against the disk)')
        return
    achou = 0
    for n in nomes:
        d = difere(s, n)
        if d:
            achou += 1
            print(f'{d:>12} bytes differ  {n}')
            for l in s.est['editados'].get(n, []):
                print(' ' * 14 + l)
    print(f'{achou} tensor(s) differ from the disk, out of {len(nomes)} checked')


def cmd_restaurar(a):
    s = Sessao(a.pid, escrever=True)
    nomes = list(s.est['editados']) if a.tensor == 'tudo' else [a.tensor]
    falhou = []
    for n in nomes:
        try:
            restaurar(s, n)                              # the same check as the panel: only clears the mark with zero differences
        except SystemExit:
            falhou.append(n)
            continue
        print(f'{n}: restored from disk (0 bytes differ)')
    if not nomes:
        print('Nothing to restore.')
    if falhou:
        fim(f'{len(falhou)} of {len(nomes)} tensors did not go back to the disk version: ' + ', '.join(falhou))


def _independentes(r, tol=1e-5):
    """Rows of r that bring a new direction. A repeated or null row, or one that is a sum of the previous ones, is left out: QR would invent another in its place."""
    fica, base = [], np.zeros((0, r.shape[1]))
    for i, v in enumerate(r):
        n = np.linalg.norm(v)
        if not n:
            continue
        v = v / n
        for _ in range(2):                       # two passes: the first one leaves rounding residue
            v = v - base.T @ (base @ v)
        n = np.linalg.norm(v)
        if n > tol:
            fica.append(i)
            base = np.vstack([base, v / n])
    return fica


ESCREVEM_NO_FLUXO = ('attn_output', 'ffn_down', 'ffn_down_shexp', 'ssm_out')     # families whose output goes to the residual stream


def alvos_de_direcao(s, largura, alvos=None):
    """{family: [tensors]} that aplicar_direcao writes in this model, by its own rule.
    Without `alvos`, the list comes from what the model has: in a dense model (Llama), attn_output and ffn_down;
    in a model with experts, the ffn_down that counts is the shared one (ffn_down_shexp)."""
    if alvos is None:
        tem = {m.group(1) for m in (re.match(r'blk\.\d+\.(.+)\.weight$', n) for n in s.tensores) if m}
        alvos = [a for a in ESCREVEM_NO_FLUXO if a in tem]
        if 'ffn_down_shexp' in tem or 'ffn_down_exps' in tem:
            alvos = [a for a in alvos if a != 'ffn_down']
    saida = {a: [] for a in alvos}
    for nome in sorted(s.ende):
        t = s.tensores[nome]
        if t['tipo'] not in EDITAVEIS or len(t['dims']) != 2 or t['dims'][1] != largura:
            continue
        for a in alvos:
            if nome.endswith(a + '.weight'):
                saida[a].append(nome)
                break
    return saida


def capacidades(s, repack=False, efeito=None):
    """Per tensor, what can be done in THIS model load: {name: {backend, ler, escrever, restaurar, efeito, motivo}}.
    Writing is only announced when the address was found, the type has a converter back, the memory accepts writes
    and no measurement says the engine uses another copy of the tensor.
    efeito: 'medido' (the edit changes the answer), 'sem efeito' (measured, does not change it) or 'nao medido' (not measured)."""
    try:
        gpu, lidos = mapas_gpu(s.pid), True
        arquivo = [(m[0], m[1]) for m in mapas_arquivo(s.pid)]
    except OSError:                                      # the process exited or its maps cannot be read from here
        gpu, arquivo, lidos = [], [], False
    saida = {}
    for nome, t in s.tensores.items():
        end = s.ende.get(nome)
        if end is None:
            saida[nome] = {'backend': None, 'ler': False, 'escrever': False, 'restaurar': False, 'efeito': 'nao medido',
                           'motivo': 'not found in the engine memory'}
            continue
        if not lidos:
            backend = 'nao lido'
        elif any(a <= end < b for a, b in gpu):
            backend = 'GPU'
        elif any(a <= end < b for a, b in arquivo):
            backend = 'CPU, arquivo mapeado'
        else:
            backend = 'CPU'
        ler = t['tipo'] in LEITURA
        travado = any(a <= end < b for a, b in s.mem.proibido)
        copia = repack and backend != 'GPU' and t['tipo'] == 'Q4_K' and len(t['dims']) == 2
        if efeito is not None:
            ef = efeito(nome, t)
        else:
            ef = 'nao medido'
        if copia:
            ef = 'sem efeito'
        if t['tipo'] not in EDITAVEIS:
            motivo = f'type {t["tipo"]} ' + ('is read-only' if ler else 'has no converter')
        elif travado:
            motivo = 'the file is mapped read-only: use "Make editable"'
        elif copia:
            motivo = 'the engine repacks this tensor into its own copy: editing the original does not change the answer'
        else:
            motivo = ''
        saida[nome] = {'backend': backend, 'ler': ler, 'escrever': not motivo, 'restaurar': not travado, 'efeito': ef, 'motivo': motivo}
    return saida


def aplicar_direcao(s, r, forca, alvos, quieto=False):
    """W' = W - forca * r (r^T W) on the tensors that write to the residual stream (rows = residual).
    Always starts from the ORIGINAL bytes on disk, so repeating with another strength does not accumulate.
    r with several rows = several directions together on the same matrix (made orthonormal first, so a shared part does not count twice); forca can be one per direction."""
    varias = np.ndim(r) == 2
    r0 = np.asarray(r)                           # as given: a single direction is normalized in its own type
    r = np.asarray(r, np.float64)                # everything is checked here, before the first write
    if not np.all(np.isfinite(r)):
        fim('The direction has a value that is not a number (NaN or infinity). Nothing was written.')
    if not np.all(np.isfinite(np.asarray(forca, np.float64))):
        fim('The strength has a value that is not a number (NaN or infinity). Nothing was written.')
    if varias:
        if np.size(forca) not in (1, len(r)):
            fim(f'Sao {len(r)} directions and {np.size(forca)} strengths: give one strength, or one per direction. Nothing was written.')
        fica = _independentes(r)
        if not fica:
            fim('Every direction is null. Nothing was written.')
        forca = float(np.ravel(forca)[0]) if np.size(forca) == 1 else np.ravel(forca)[fica]
        r = np.linalg.qr(r[fica].T)[0].T.astype(np.float32)
    else:
        if np.size(forca) != 1:
            fim(f'A single direction takes one strength, {np.size(forca)}. Nothing was written.')
        forca = float(np.ravel(forca)[0])
        n = np.linalg.norm(r0)
        if not n:
            fim('The direction is null. Nothing was written.')
        r = (r0 / n).astype(np.float32)
    feitos, sobrou = 0, []
    for nome in sorted(s.ende):
        t = s.tensores[nome]
        if not any(nome.endswith(a + '.weight') for a in alvos):
            continue
        if t['tipo'] not in EDITAVEIS or len(t['dims']) != 2 or t['dims'][1] != r.shape[-1]:
            continue
        bruto = amostra_disco(t, 0, t['bytes'])
        x = para_numeros(t['tipo'], bruto)
        W = x.reshape(t['dims'][1], t['dims'][0])
        proj = r @ W
        novo = (W - (r.T @ (np.reshape(forca, (-1, 1)) * proj) if varias else forca * np.outer(r, proj))).astype(np.float32).ravel()
        if not np.all(np.isfinite(novo)):
            s.salvar()                           # the previous ones were already written and stay in the record
            fim(f'{nome}: the calculation gave a value that is not a number; this tensor was not written ({feitos} already written before it).')
        with np.errstate(over='ignore'):
            saida = para_bytes(t['tipo'], novo, x, bruto)
        lido = para_numeros(t['tipo'], saida)    # what the model will really read
        if not np.all(np.isfinite(lido)):
            s.salvar()
            fim(f'{nome}: the value does not fit the type {t["tipo"]} of the tensor (it would become infinite); this tensor was not written ({feitos} already written before it).')
        s.mem.gravar(s.ende[nome], saida)
        depois = r @ lido.reshape(W.shape)
        sobrou.append(float(np.linalg.norm(depois) / max(np.linalg.norm(proj), 1e-12)))
        s.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + f'direction strength {forca}')
        feitos += 1
    s.salvar()
    if not quieto:
        fs = np.ravel(forca)
        ficou = f'{np.mean(sobrou) * 100:.1f}%' if sobrou else 'sem medida'
        if len(fs) == 1:
            espera = f'expected {abs(1 - fs[0]) * 100:.1f}%'
        else:
            espera = 'expected per direction: ' + ', '.join(f'{abs(1 - f) * 100:.1f}%' for f in fs)
        print(f'{feitos} tensors edited (strength {", ".join(f"{f:g}" for f in fs)}); '
              f'component along the direction is now {ficou} of the original ({espera})')
    return feitos, sobrou


def cmd_direcao(a):
    s = Sessao(a.pid, escrever=True)
    r = np.load(a.vetor).astype(np.float32).ravel()
    alvos = alvos_de_direcao(s, r.shape[-1], a.alvos.split(',') if a.alvos else None)
    for fam, nomes in alvos.items():
        print(f'{fam}: {len(nomes)} tensors')
    if not any(alvos.values()):
        fim(f'No tensor of this model takes a direction of {r.shape[-1]} numbers, among {", ".join(alvos) or "the known families"}. Nothing was written.')
    aplicar_direcao(s, r, a.forca, list(alvos))


def main():
    p = argparse.ArgumentParser(description='Weight editor for the loaded model (GPU memory).')
    p.add_argument('--pid', type=int)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('mapa'); c.add_argument('filtro', nargs='?'); c.add_argument('--tudo', action='store_true'); c.set_defaults(f=cmd_mapa)
    c = sub.add_parser('ler'); c.add_argument('tensor'); c.add_argument('--linha', type=int); c.add_argument('--bloco', type=int); c.add_argument('--n', type=int, default=16); c.set_defaults(f=cmd_ler)
    c = sub.add_parser('por'); c.add_argument('tensor'); c.add_argument('coluna', type=int); c.add_argument('linha', type=int); c.add_argument('valor', type=float); c.add_argument('--bloco', type=int); c.set_defaults(f=cmd_por)
    c = sub.add_parser('escala'); c.add_argument('tensor'); c.add_argument('fator', type=float); c.add_argument('--linha', type=int); c.add_argument('--bloco', type=int); c.set_defaults(f=cmd_escala)
    c = sub.add_parser('direcao'); c.add_argument('vetor'); c.add_argument('--forca', type=float, default=1.0); c.add_argument('--alvos', help='families separated by commas; without it, the ones this model has'); c.set_defaults(f=cmd_direcao)
    c = sub.add_parser('diff'); c.add_argument('--tudo', action='store_true'); c.set_defaults(f=cmd_diff)
    c = sub.add_parser('restaurar'); c.add_argument('tensor'); c.set_defaults(f=cmd_restaurar)
    a = p.parse_args()
    a.f(a)


# ===== correcao (was correcao.py) =====
"""Answer checker and statistics, a single one for the whole panel. Do not change what it calculates by default: the measurements
already saved by regras.py depend on it. The extras only apply when asked for: type 'hora' and one-sided mcnemar."""

ALFA = .05
VERSAO = 2                                   # goes in the 'corretor' field of the results; no field = the old checker from entorno.py (1)


def corrigir(resposta, gabarito, tipo):
    linha = resposta.strip()
    marca = re.fullmatch(r'RESPOSTA:[ \t]*([^\r\n]+)', linha, re.I)
    valor = (marca[1] if marca else linha).strip()
    envoltorios = "*`'\"“”‘’"
    valor = valor.strip(envoltorios).removesuffix('.').strip(envoltorios)
    padrao = {'int': r'-?[0-9]+', 'data': r'[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}',
              'hora': r'[0-9]{1,2}:[0-9]{2}', 'texto': r'\w+(?: \w+)*'}[tipo]
    valido = bool(re.fullmatch(padrao, valor))
    def normal(s):
        if tipo == 'data':
            dia, mes, ano = s.split('/')
            return dia.zfill(2), mes.zfill(2), ano
        if tipo == 'hora':
            return s.zfill(5)
        return ''.join(c for c in unicodedata.normalize('NFD', s.casefold())
                       if not unicodedata.combining(c))
    certo = valido and normal(valor) in [normal(g) for g in gabarito.split('|')]
    return dict(resposta=resposta, valor=valor, acerto=int(certo),
                formato=bool(marca and valido))


def mcnemar(perdas, ganhos, unilateral=False):
    """Exact p. unilateral = one-sided, only counts gains: chance of at least `ganhos` among the disagreements if it were fifty-fifty."""
    n = perdas + ganhos
    if unilateral:
        return sum(math.comb(n, i) for i in range(perdas + 1)) / 2**n
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(perdas, ganhos) + 1)) / 2**n)


def holm(valores):
    aceitos = set()
    for i, k in enumerate(sorted(valores, key=valores.get)):
        if valores[k] > ALFA / (len(valores) - i):
            break
        aceitos.add(k)
    return aceitos


@lru_cache(maxsize=1024)
def intervalo(perdas, ganhos, n):
    """Conservative bounds for gain minus loss, in percentage points.
    Two exact 95% binomial intervals, joint coverage of at least 90%.
    """
    lc = [math.lgamma(n+1) - math.lgamma(i+1) - math.lgamma(n-i+1) for i in range(n+1)]   # log of comb(n, i): as an integer it overflows with a large n

    def inferior(k):
        if not k:
            return 0.
        a, b = 0., 1.
        for _ in range(45):
            p = (a + b) / 2
            lp, lq = math.log(p), math.log1p(-p)
            cauda = math.fsum(math.exp(lc[i] + i*lp + (n-i)*lq) for i in range(k, n+1))
            if cauda < .025:
                a = p
            else:
                b = p
        return a
    return [100*(inferior(ganhos)+inferior(n-perdas)-1),
            100*(1-inferior(n-ganhos)-inferior(perdas))]


# ===== trabalho (was trabalho.py) =====
"""Single reservation of the weights (23/12): one job at a time in the whole panel, whichever tab it comes from.
Whoever runs a job that writes to the weights, or measures with them, takes the reservation; if it is taken, the refusal says
who holds it and since when. It lives only in memory: restarting the server clears it.
Not to be confused with SRV.TRAVA, the short lock of each request: the reservation lasts the whole job and never waits."""

_T = threading.Lock()                        # guards DONO for an instant; never held during a job
DONO = None                                  # ticket of whoever holds the reservation


def _frase(f):
    return f"The weights are in use by {f['quem']}" + (f" ({f['oque']})" if f['oque'] else '') + f" since {f['hora']}."


def nascimento(pid):
    """When the process was born (changes if the number is reused), or None if it no longer exists."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError, ValueError, TypeError):
        return None


def _da_vez():
    """The ticket that counts now. The one of an outside script (pid) dies with it: it never gets stuck."""
    f = DONO
    return None if f and f['pid'] and nascimento(f['pid']) != f['nasceu'] else f


def _tenta(quem, oque, passa, visita, pid):
    """(new ticket, None) or (None, ticket of whoever is ahead)."""
    global DONO
    with _T:
        f = _da_vez()
        nova = {'quem': quem, 'oque': oque, 'hora': time.strftime('%H:%M'), 'desde': time.time(), 'passa': passa, 'visita': None,
                'pid': pid, 'nasceu': nascimento(pid) if pid else None}
        if f is None:
            DONO = nova
        elif visita and quem in f['passa'] and f['visita'] is None:
            f['visita'] = nova
        else:
            return None, (f['visita'] or f) if visita and quem in f['passa'] else f
        return nova, None


def pegar(quem, oque='', passa=(), visita=False, pid=None):
    """Returns the reservation ticket, or refuses right away.
    passa   who may work while this ticket holds the reservation: 'Editor' (its writes) and whoever asks with visita=True.
    visita  (visit) enters the reservation of a holder that lets it through, one at a time; if the host leaves first, the visit inherits it.
    pid     outside process (script) that owns it; if it dies, the reservation is free."""
    nova, frente = _tenta(quem, oque, passa, visita, pid)
    return nova or fim(_frase(frente))


def tentar(quem, oque=''):
    """pegar without the refusal: None if it is taken."""
    return _tenta(quem, oque, (), False, None)[0]


def soltar(ficha, estado=None):
    """Releases only if the ticket is still the current one. estado = job shown on screen: 'rodando' drops together with it, so nobody sees one without the other."""
    global DONO
    with _T:
        if ficha is None or DONO is None:
            return
        if DONO is ficha:
            if estado is not None:
                estado['rodando'] = False
            DONO = ficha['visita']
        elif DONO['visita'] is ficha:
            DONO['visita'] = None


def soltar_pid(pid):
    f = DONO
    if f and f['pid'] == pid:
        soltar(f)


def ocupado():
    """'' if the weights are free; otherwise the sentence saying who is using them."""
    f = _da_vez()
    return _frase(f) if f else ''


def exigir_livre():
    """For the Editor: a short write does not take the reservation, it just stays out of other people's jobs. Call with SRV.TRAVA held."""
    f = _da_vez()
    if f and 'Editor' not in f['passa']:
        fim(_frase(f))


@contextlib.contextmanager
def reserva(quem, oque=''):
    f = pegar(quem, oque)
    try:
        yield f
    finally:
        soltar(f)

def insistir(quem, oque, fn, espera=10, vezes=60):
    """A restore that must happen: waits for the reservation as long as needed; only a run that failed counts as an attempt."""
    while vezes:
        f = tentar(quem, oque)
        if f:
            try:
                return fn()
            except BaseException:
                vezes -= 1
            finally:
                soltar(f)
        time.sleep(espera)


class Fila:
    """The reservation dressed as a threading.Lock: this is what troca.FILA, entorno.TRAVA_JOB and conhecer.OCUPADO are now."""
    def __init__(self, quem):
        self.quem, self.ficha = quem, None

    def pegar(self, quem=None, oque='', visita=False):
        self.ficha = pegar(quem or self.quem, oque, visita=visita)

    def acquire(self, blocking=True, timeout=-1):
        if blocking:
            self.pegar()                                     # the reservation never waits: it refuses, saying who holds it
            return True
        f = tentar(self.quem)
        self.ficha = f or self.ficha
        return f is not None

    def release(self):
        f, self.ficha = self.ficha, None
        soltar(f)

    def locked(self):
        return _da_vez() is not None

    def __enter__(self):
        self.pegar()

    def __exit__(self, *_):
        self.release()


def _erro(e):
    return (getattr(e, 'msg', None) or str(e) or 'error') if isinstance(e, SystemExit) else f'{type(e).__name__}: {e}'


def iniciar(job, fn, quem, oque='', antes=None, no_fim=None, passo=''):
    """The only background job starter for the tabs that show `job` (rodando, passo, pct, erro, fim).
    antes   saves the request to a file: runs with the reservation already held, so a refused request leaves no trace.
    no_fim  always runs, error or not, still holding the reservation (e.g. reapplying what is on)."""
    ficha = pegar(quem, oque)

    def roda():
        try:
            try:
                fn()
                job['fim'] = time.strftime('%H:%M:%S')
            except (Exception, SystemExit) as e:
                job['erro'] = _erro(e)
            if no_fim:
                try:
                    no_fim()
                except (Exception, SystemExit) as e:
                    job['erro'] = (job['erro'] + ' | ' if job['erro'] else '') + 'while reapplying: ' + (getattr(e, 'msg', None) or str(e))
        finally:
            soltar(ficha, job)
    try:
        job.update(rodando=True, erro='', pct=0, fim='', passo=passo)
        if antes:
            antes()
        threading.Thread(target=roda, daemon=True).start()
    except BaseException:
        soltar(ficha, job)
        raise
    return {'ok': True}


# ===== posse (was posse.py) =====
"""Ownership of edited parts (23/12): which tab edited which tensor and which rows, in a single record.
Before writing, the tab takes ownership; if another tab already owns one of those rows, it refuses, saying which one and what to do.
Turning off gives it back. The original of any part is always the GGUF on disk: nobody keeps a private copy.

The record lives in s.est['posse'], next to 'editados', and follows it: a tensor missing from 'editados' has no owner (this covers
Restore everything and an engine that reloaded). For an edited tensor with no record (old edit, job that only measures and gives back)
the owner is deduced from the last note; failing that, it is the Editor.

Row = running row of the tensor (row + rows per block * block). Ranges (trechos) = [[first, one past the last], ...].
Everything here is called with SRV.TRAVA held."""

COMO = {'Troca': 'turn off the swap in the Answer swap tab', 'Áreas': 'turn off the area in the Areas tab', 'Poda': 'turn off the pruning in the Neural pruning tab',
        'Receitas': 'turn off the recipe in the Recipes tab', 'Carga parcial': 'pull or empty that part again in the Partial load tab',
        'Linguagem': 'remove the program in the Weight DSL tab'}
PISTAS = (('poda: ', 'Poda'), ('receita: ', 'Receitas'), ('troca de respostas', 'Troca'), ('sonda de estado', 'Troca'), ('areas ligadas', 'Áreas'),
          ('triagem: ', 'Triagem'), ('zerado para o teste de nomes', 'Nomes'), ('teste de nomes', 'Nomes'), ('restauração pendente nas regras', 'Nomes'),
          ('caminho: ', 'Caminho'), ('entorno: ', 'Entorno'), ('carga parcial: ', 'Carga parcial'), ('linguagem: ', 'Linguagem'))


# ---------------------------------------------------------------- range arithmetic

def trechos(linhas):
    """[3, 4, 9] -> [[3, 5], [9, 10]]"""
    v = np.unique(np.asarray(list(linhas) if not isinstance(linhas, np.ndarray) else linhas, np.int64))
    if not len(v):
        return []
    corte = np.flatnonzero(np.diff(v) > 1)
    return [[int(a), int(b) + 1] for a, b in zip(v[np.r_[0, corte + 1]], v[np.r_[corte, len(v) - 1]])]


def _junta(a, b):
    saida = []
    for i, f in sorted([*a, *b]):
        if saida and i <= saida[-1][1]:
            saida[-1][1] = max(saida[-1][1], f)
        else:
            saida.append([i, f])
    return saida


def _comum(a, b):
    """a and b sorted and without overlaps, as trechos and _junta return them: a single pass (there may be tens of thousands)."""
    saida, i, k = [], 0, 0
    while i < len(a) and k < len(b):
        ini, fim = max(a[i][0], b[k][0]), min(a[i][1], b[k][1])
        if ini < fim:
            saida.append([ini, fim])
        if a[i][1] < b[k][1]:
            i += 1
        else:
            k += 1
    return saida


def _menos(a, b):
    saida, k = [], 0
    for i, f in a:
        while k < len(b) and b[k][1] <= i:
            k += 1
        j = k
        while j < len(b) and b[j][0] < f:
            if i < b[j][0]:
                saida.append([i, b[j][0]])
            i = max(i, b[j][1])
            j += 1
        if i < f:
            saida.append([i, f])
    return saida


# ---------------------------------------------------------------- record

def _tudo(s, nome):
    t = s.tensores[nome]
    return [[0, t['n'] // t['dims'][0]]]


def _deduz(notas):
    n = notas[-1][15:] if notas else ''                              # without the 'dd/mm hh:mm:ss '
    return next((aba for p, aba in PISTAS if n.startswith(p)), 'Editor')


def _refaz(s, nome, aba):
    """Owner of a tensor edited before the record existed. output.weight may have more than one: what differs from disk and is
    a word of a swap or area that is on belongs to it; the rest is the Editor's. For the other tensors the last note decides."""
    import tabs
    if nome != 'output.weight' or aba not in ('Troca', 'Áreas', 'Editor'):
        return {aba: _tudo(s, nome)}
    dif = diferentes(s, nome, _tudo(s, nome))
    da_troca = _comum(dif, trechos(e['alvo'] for t in tabs._answer_edit_carrega()['trocas'] if t.get('ligada') for e in t['estados']))
    resto = _menos(dif, da_troca)
    da_area = _comum(resto, trechos(a['tok'] for a in tabs._steering_carrega()['areas'] if a.get('ligada') and a.get('pronta')))
    return {k: v for k, v in (('Troca', da_troca), ('Áreas', da_area), ('Editor', _menos(resto, da_area))) if v}


def livro(s):
    """{tensor: {aba: trechos}} already checked against 'editados'."""
    p, ed = s.est.setdefault('posse', {}), s.est['editados']
    for n in [n for n in p if n not in ed]:
        del p[n]
    for n in ed:
        if n not in p and n in s.tensores:
            p[n] = _refaz(s, n, _deduz(ed[n]))
    return p


def de(s, aba, nome):
    return livro(s).get(nome, {}).get(aba, [])


def exigir(s, aba, nome, tr=None):
    """Only checks. tr None = whole tensor."""
    tr = _tudo(s, nome) if tr is None or not _linha(s, nome) else tr
    for outra, dela in livro(s).get(nome, {}).items():
        c = _comum(tr, dela) if outra != aba else []
        if c:
            onde = '' if dela == _tudo(s, nome) else f' (row {c[0][0]})'
            fim(f'Part {nome}{onde} is already edited by {outra}. First, {COMO.get(outra, "restore that part in the Weight editor")}.')


def tomar(s, aba, nome, tr=None):
    """Checks and records. Call right before writing and marking: ownership without 'editados' does not count."""
    exigir(s, aba, nome, tr)
    dela = livro(s).get(nome, {})
    novo = _junta(dela.get(aba, []), _tudo(s, nome) if tr is None or not _linha(s, nome) else tr)
    if novo != dela.get(aba, []):
        livro(s).setdefault(nome, {})[aba] = novo
        s.salvar()


def posse_restaurar(s, nome):
    """The whole tensor goes back to disk and has no owner."""
    restaurar(s, nome)
    livro(s)
    s.salvar()                                   # the ownership without this tensor also goes to disk


def _linha(s, nome):
    """Bytes of a row, or None if it does not fill whole quantization blocks: then the part is only taken and given back whole."""
    t = s.tensores[nome]
    linhas = t['n'] // t['dims'][0]
    return None if t['dims'][0] % LEITURA.get(t['tipo'], (1, 0))[0] or t['bytes'] % linhas else t['bytes'] // linhas


def em_bytes(s, nome, tr):
    lb = _linha(s, nome)
    return [[i * lb, f * lb] for i, f in tr] if lb else [[0, s.tensores[nome]['bytes']]] if tr else []


def nao_zero(x, p0, lb):
    """Rows (running numbers) with some nonzero byte in x, which starts at byte p0 of the tensor."""
    if not len(x):
        return np.zeros(0, np.int64)
    corte = np.arange((p0 // lb + 1) * lb, p0 + len(x), lb) - p0
    return p0 // lb + np.flatnonzero(np.bitwise_or.reduceat(x, np.r_[0, corte]))


def diferentes(s, nome, tr):
    """The ranges of tr where memory differs from disk, row by row. Reads in chunks of up to 64 MB, joining neighbouring ranges."""
    lb = _linha(s, nome)
    if not lb or not tr:
        return tr if tr and difere(s, nome) else []
    (t, end), cabe, linhas, k = s.tensor(nome), max(1, (64 << 20) // lb), [], 0
    pedacos = [[a, min(a + cabe, f)] for i, f in tr for a in range(i, f, cabe)]
    while k < len(pedacos):
        i, f = pedacos[k]
        k += 1
        while k < len(pedacos) and pedacos[k][1] - i <= cabe and (pedacos[k][0] - f) * lb <= 1 << 20:
            f = pedacos[k][1]
            k += 1
        disco = np.frombuffer(amostra_disco(t, i * lb, (f - i) * lb), 'u1')
        if len(disco) != (f - i) * lb:                   # short read: a single byte would be repeated in the comparison and the row would pass as intact
            fim(f'{nome}: the model file read came short ({len(disco)} of {(f - i) * lb} bytes); '
                'could not compare with the disk, nothing was given back and the ownership stays.')
        linhas.append(nao_zero(np.frombuffer(s.mem.ler(end + i * lb, (f - i) * lb), 'u1') ^ disco, i * lb, lb))
    return _comum(trechos(np.concatenate(linhas)), tr)


def _guarda(s, nome, aba, tr):
    dela = livro(s).get(nome, {})
    if tr:
        dela[aba] = tr
    else:
        dela.pop(aba, None)
    s.salvar()


def devolver(s, aba, nome, so=None, menos=(), solta=True):
    """Puts back from disk, byte by byte, the rows owned by the tab (all, or only `so`), except `menos`. Rows of other tabs are not touched.
    solta=False: only the bytes; ownership and the edited mark stay, and the model's port does not reopen in the middle of a job."""
    meu = de(s, aba, nome)
    if meu and not _linha(s, nome):                                  # a part only taken whole goes back whole (and has a single owner)
        if so is None and not menos:
            posse_restaurar(s, nome)
        return
    fora = _menos(meu if so is None else _comum(meu, so), menos)
    if not fora:
        return
    resto = _menos(meu, fora)
    if solta and not resto and len(livro(s)[nome]) == 1:             # last owner leaving: check the whole tensor against disk
        return posse_restaurar(s, nome)
    t, end = s.tensor(nome)
    volta = em_bytes(s, nome, diferentes(s, nome, fora))
    tem = os.path.getsize(t['arq']) - t['pos']                       # checks the file before the first write
    if volta and tem < volta[-1][1]:
        fim(f'{nome}: the model file only has {max(tem, 0)} of the {volta[-1][1]} bytes this give-back needs; '
            'nothing was given back and the ownership stays.')
    for a, b in volta:
        for q in range(a, b, 64 << 20):
            n = min(64 << 20, b - q)
            d = amostra_disco(t, q, n)
            if len(d) != n:                                          # short read: stops before writing the chunk; ownership only leaves at the end
                fim(f'{nome}: the file read came short ({len(d)} of {n} bytes); incomplete give-back, the ownership stays.')
            s.mem.gravar(end + q, d)
    if solta:
        _guarda(s, nome, aba, resto)


def conferir_escrita(s, partes, pedido=None):
    """What an operation really changed, against what it asked for.
    partes: [(address, bytes before)] of each write of the operation. pedido: {'tensor': name or None, 'linhas': [[a, b]] or None}.
    Row = d[0] consecutive numbers, counted over the whole tensor (the same unit as the ownership). Compares the bytes from before with the memory now."""
    ini = sorted((e, n) for n, e in s.ende.items())
    por = {}
    for end, velho in partes:
        i = bisect.bisect_right(ini, (end, '\uffff')) - 1
        nome = ini[i][1] if i >= 0 and end < ini[i][0] + s.tensores[ini[i][1]]['bytes'] else None
        r = por.setdefault(nome, {'escritos': 0, 'mudados': 0, 'linhas': []})
        dif = np.flatnonzero(np.frombuffer(s.mem.ler(end, len(velho)), 'u1') != np.frombuffer(velho, 'u1'))
        r['escritos'] += len(velho)
        r['mudados'] += int(len(dif))
        lb = _linha(s, nome) if nome else None
        if lb and len(dif):
            r['linhas'].append(np.unique((end - s.ende[nome] + dif) // lb))
        elif len(dif):
            r['sem_linha'] = True                        # tensor that does not divide into rows: all we can say is that it changed
    quer_t, quer_l = (pedido or {}).get('tensor'), (pedido or {}).get('linhas')
    saida, fora = [], False
    for nome, r in por.items():
        linhas = trechos(np.concatenate(r['linhas'])) if r['linhas'] else []
        item = {'tensor': nome or 'outside any tensor', 'bytes_escritos': r['escritos'], 'bytes_mudados': r['mudados'],
                'linhas_mudadas': sum(b - a for a, b in linhas), 'onde': linhas[:20]}
        if not r['mudados']:
            item['veredito'] = 'nada mudou'
        elif nome is None or (quer_t and nome != quer_t):
            item['veredito'], fora = 'FORA do pedido: outro tensor', True
        elif quer_l is None or r.get('sem_linha'):
            item['veredito'] = 'no tensor pedido; sem linhas para conferir' if quer_t else 'sem alcance declarado'
        else:
            sobra = _menos(linhas, quer_l)
            item['veredito'] = 'dentro do pedido' if not sobra else 'FORA do pedido: linhas a mais'
            if sobra:
                item['linhas_a_mais'], item['a_mais_onde'], fora = sum(b - a for a, b in sobra), sobra[:20], True
        saida.append(item)
    pediu = None if not pedido else {'tensor': quer_t, 'linhas': None if quer_l is None else sum(b - a for a, b in quer_l), 'onde': (quer_l or [])[:20]}
    if fora:
        veredito = 'FORA do pedido'
    elif not any(i['bytes_mudados'] for i in saida):
        veredito = 'nada mudou'
    elif all(i['veredito'] == 'dentro do pedido' for i in saida if i['bytes_mudados']):
        veredito = 'dentro do pedido'
    else:
        veredito = 'sem alcance para conferir'
    return {'veredito': veredito, 'pedido': pediu, 'tensores': saida}


def aparar(s, aba, nome):
    """Drops the tab's rows that already equal the disk (edit that changed nothing, or was undone)."""
    meu = de(s, aba, nome)
    fica = diferentes(s, nome, meu)
    if fica != meu and (fica or len(livro(s)[nome]) > 1):            # only owner of a tensor still marked: stays the owner
        _guarda(s, nome, aba, fica)


def repor(s, nome, antes):
    """After an Undo: whoever owned it before the operation owns it again, except what someone took since then."""
    if nome not in s.est['posse']:                                   # it was restored: the owners go back exactly as they were
        s.est['posse'][nome] = copy.deepcopy(antes)
        return
    dela, eram = livro(s)[nome], livro(s)[nome].copy()
    for aba, tr in antes.items():
        for outra, x in eram.items():
            tr = _menos(tr, x) if outra not in (aba, 'Editor') else tr
        if aba == 'Editor':
            dela[aba] = _junta(dela.get(aba, []), tr)
        elif tr:
            dela[aba] = _junta(dela.get(aba, []), tr)
            if 'Editor' in dela:
                dela['Editor'] = _menos(dela['Editor'], tr)
    for aba in [a for a in dela if not dela[a]]:
        del dela[aba]
    aparar(s, 'Editor', nome)


if __name__ == '__main__':
    main()
