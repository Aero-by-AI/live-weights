#!/usr/bin/env python3
"""pesos_vivo: reads and edits the weights of the loaded model, directly in GPU memory.

The runtime (gufo) keeps each tensor in a GPU block mapped into its own process
(/dev/dri/renderD128, rw-s). The bytes are the same as in the GGUF. This program matches
each GGUF tensor to its address and reads/writes through /proc/<pid>/mem.
The GGUF on disk is never touched: it is the copy used to undo (restore).

Run with sudo on the model's machine:
  sudo python3 pesos_vivo.py mapa [filtro]
  sudo python3 pesos_vivo.py ler TENSOR [--linha N] [--bloco N] [--n 16]
  sudo python3 pesos_vivo.py por TENSOR COLUNA LINHA VALOR [--bloco N]
  sudo python3 pesos_vivo.py escala TENSOR FATOR [--linha N] [--bloco N]
  sudo python3 pesos_vivo.py diff
  sudo python3 pesos_vivo.py restaurar TENSOR|tudo
"""
import argparse
import glob
import json
import os
import re
import struct
import subprocess
import sys
import time

import numpy as np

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
        cands = []
        for p in r.stdout.split():
            try:
                arq = sum(1 for l in open(f'/proc/{p}/maps') if '/dev/dri/' in l)
            except OSError:
                continue
            if arq:
                cands.append((arq, int(p)))
        if not cands:
            fim('No runtime with a model on the GPU was found. Pass --pid.')
        pid = max(cands)[1]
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
    raiz = f'/proc/{pid}/root'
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

class Memoria:
    proibido = ()   # ranges that are the GGUF file mapped shared: writing there could change the file

    def __init__(self, pid, escrever=False):
        self.fd = os.open(f'/proc/{pid}/mem', os.O_RDWR if escrever else os.O_RDONLY)

    def ler(self, end, n):
        partes, lido = [], 0
        while lido < n:
            b = os.pread(self.fd, min(n - lido, 64 << 20), end + lido)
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
            feito += os.pwrite(self.fd, dados[feito:feito + (64 << 20)], end + feito)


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


def motor_pronto(pid, porta, inicio):
    """Has the engine finished loading? It answers on its port; or the process is more than 15 min old (port out of reach)."""
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(f'http://127.0.0.1:{porta}/v1/models', timeout=2).close()
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        pass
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
        self.est = est
        self.ende = est['ende']

    def salvar(self, est=None):
        json.dump(est or self.est, open(self.arq_estado, 'w'))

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


def percorrer(s, nome, linha, bloco, funcao=None):
    """Reads the range in chunks; if funcao is given, writes funcao(numbers) back. Returns statistics."""
    t, end = s.tensor(nome)
    ini, n = faixa(t, linha, bloco)
    e, b = checar_editavel(t, ini, n)
    mudados, primeiro = 0, None
    for p in range(ini, ini + n, PEDACO):
        q = min(PEDACO, ini + n - p)
        pos, tam = p // e * b, q // e * b
        bruto = s.mem.ler(end + pos, tam)
        x = para_numeros(t['tipo'], bruto)
        if primeiro is None:
            primeiro = x
        if funcao is not None:
            novo = funcao(x.copy()).astype(np.float32)
            saida = para_bytes(t['tipo'], novo, x, bruto)
            if saida != bruto:
                s.mem.gravar(end + pos, saida)
                mudados += int((novo != x).sum())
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
    mudados = 0
    for p in range(0, t['n'], PEDACO):
        q = min(PEDACO, t['n'] - p)
        sel = idx[(idx >= p) & (idx < p + q)] - p
        if not len(sel):
            continue
        pos, tam = p // e * b, q // e * b
        bruto = s.mem.ler(end + pos, tam)
        x = para_numeros(t['tipo'], bruto)
        novo = x.copy()
        novo[sel] = funcao(x[sel])
        saida = para_bytes(t['tipo'], novo.astype(np.float32), x, bruto)
        if saida != bruto:
            s.mem.gravar(end + pos, saida)
            mudados += int((novo != x).sum())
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


def restaurar(s, nome):
    t, end = s.tensor(nome)
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'])
        for p in range(0, t['bytes'], 64 << 20):
            s.mem.gravar(end + p, f.read(min(64 << 20, t['bytes'] - p)))
    s.est['editados'].pop(nome, None)
    s.salvar()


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
    for n in nomes:
        t, end = s.tensor(n)
        with open(t['arq'], 'rb') as f:
            f.seek(t['pos'])
            for p in range(0, t['bytes'], 64 << 20):
                s.mem.gravar(end + p, f.read(min(64 << 20, t['bytes'] - p)))
        resto = difere(s, n)
        s.est['editados'].pop(n, None)
        s.salvar()
        print(f'{n}: restored from disk ({resto} bytes differ)')
    if not nomes:
        print('Nothing to restore.')


def aplicar_direcao(s, r, forca, alvos, quieto=False):
    """W' = W - forca * r (r^T W) on the tensors that write to the residual stream (rows = residual).
    Always starts from the ORIGINAL bytes on disk, so repeating with another strength does not accumulate."""
    r = (r / np.linalg.norm(r)).astype(np.float32)
    feitos, sobrou = 0, []
    for nome in sorted(s.ende):
        t = s.tensores[nome]
        if not any(nome.endswith(a + '.weight') for a in alvos):
            continue
        if t['tipo'] not in EDITAVEIS or len(t['dims']) != 2 or t['dims'][1] != len(r):
            continue
        bruto = amostra_disco(t, 0, t['bytes'])
        x = para_numeros(t['tipo'], bruto)
        W = x.reshape(t['dims'][1], t['dims'][0])
        proj = r @ W
        novo = (W - forca * np.outer(r, proj)).astype(np.float32).ravel()
        saida = para_bytes(t['tipo'], novo, x, bruto)
        s.mem.gravar(s.ende[nome], saida)
        depois = r @ para_numeros(t['tipo'], saida).reshape(W.shape)
        sobrou.append(float(np.linalg.norm(depois) / max(np.linalg.norm(proj), 1e-12)))
        s.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + f'direction strength {forca}')
        feitos += 1
    s.salvar()
    if not quieto:
        print(f'{feitos} tensors edited (strength {forca}); component along the direction is now '
              f'{np.mean(sobrou) * 100:.1f}% of the original (expected {abs(1 - forca) * 100:.1f}%)')
    return feitos, sobrou


def cmd_direcao(a):
    s = Sessao(a.pid, escrever=True)
    aplicar_direcao(s, np.load(a.vetor).astype(np.float32).ravel(), a.forca, a.alvos.split(','))


def main():
    p = argparse.ArgumentParser(description='Weight editor for the loaded model (GPU memory).')
    p.add_argument('--pid', type=int)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('mapa'); c.add_argument('filtro', nargs='?'); c.add_argument('--tudo', action='store_true'); c.set_defaults(f=cmd_mapa)
    c = sub.add_parser('ler'); c.add_argument('tensor'); c.add_argument('--linha', type=int); c.add_argument('--bloco', type=int); c.add_argument('--n', type=int, default=16); c.set_defaults(f=cmd_ler)
    c = sub.add_parser('por'); c.add_argument('tensor'); c.add_argument('coluna', type=int); c.add_argument('linha', type=int); c.add_argument('valor', type=float); c.add_argument('--bloco', type=int); c.set_defaults(f=cmd_por)
    c = sub.add_parser('escala'); c.add_argument('tensor'); c.add_argument('fator', type=float); c.add_argument('--linha', type=int); c.add_argument('--bloco', type=int); c.set_defaults(f=cmd_escala)
    c = sub.add_parser('direcao'); c.add_argument('vetor'); c.add_argument('--forca', type=float, default=1.0); c.add_argument('--alvos', default='attn_output,ffn_down_shexp'); c.set_defaults(f=cmd_direcao)
    c = sub.add_parser('diff'); c.add_argument('--tudo', action='store_true'); c.set_defaults(f=cmd_diff)
    c = sub.add_parser('restaurar'); c.add_argument('tensor'); c.set_defaults(f=cmd_restaurar)
    a = p.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
